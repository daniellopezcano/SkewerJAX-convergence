"""The machine around a production run: is it quiet before the run starts, and did anything else use it while the run
went on? Copied from SkewerJAX-fake_spectra (``skewerjax_fs/monitor.py`` and ``worker_env`` of ``skewerjax_fs/measure.py``,
2026-12-02) and adapted to the launcher of this repository (``campaign``, ``launcher.Launcher(hooks=)``).

A long campaign of stored skewers runs unattended: another process on the same cores, a job on the GPU, someone reading
the same disk or filling the memory changes its time, or kills it, without a trace in the run's own record. The
campaign's hooks therefore watch the whole machine around every run, from the launcher's process (never from the run's):

* **before** a run, ``wait_until_quiet`` samples the machine (``machine_state``: every process's CPU over a window, the
  available memory, swap, the GPU's other compute processes and its utilisation, the data disk's traffic) until every
  ``Limits`` holds (``min_avail_GB`` per run: ``campaign.min_available_GB``), or gives up after ``max_wait_s`` (the
  launcher then stops, saying why), or stops when ``should_stop()`` says so (a signal). The run's record keeps what was
  checked;
* **during** a run, ``InterferenceMonitor`` (a thread of the launcher, every ``interval`` s) attributes everything to
  the run's process tree or to the others: the other processes' CPU (kernel threads apart: they work for the run too,
  its disk reads and page faults), their memory and its growth, the system's available memory and swap, the GPU's
  other compute processes (and its utilisation, for a run that does not use it), the data disk's traffic beyond the
  run's own reads and writes, the clock of the CPUs and their temperature; and the run's own resident memory and GPU
  memory (its peaks). A limit exceeded for ``sustain_s`` seconds in all is an **interference**: the run is ``flagged``
  with the reasons and the culprits (process, user, how much). A flagged run keeps its skewers (the interference
  changes the time, not tau). When a run fails, ``diagnose`` says why (the OOM killer, a signal, an exception) and what
  the rest of the machine was doing.

Everything here reads ``/proc`` through ``psutil`` and the GPU through NVML (``nvidia-ml-py``); without NVML the GPU is
not watched (said in the summary).
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass

import psutil

GB = 1e9
MB = 1e6


@dataclass
class Limits:
    """What a quiet machine is (``machine_state``, ``wait_until_quiet``) and what counts as interference during a run
    (``InterferenceMonitor``)."""

    others_cpu_cores: float = 1.0  # the other processes' CPU, in cores (kernel threads apart)
    min_avail_GB: float = 90.0  # before a run: the system's available memory
    others_growth_GB: float = 4.0  # during a run: how much the other processes' memory may grow
    swap_growth_GB: float = 0.5  # during a run: how much more swap the system may use
    gpu_foreign_MB: float = 200.0  # another compute process on the GPU holding more than this
    gpu_util_pct: float = 15.0  # the GPU's utilisation, for a run that does not use it (and before every run)
    disk_MBps: float = 30.0  # the data disk's traffic that is not the run's (reads + writes)
    sustain_s: float = 30.0  # during a run: a limit exceeded this long in all is an interference
    window_s: float = 10.0  # before a run: the window the CPU and the disk are averaged over


def data_device(path) -> str | None:
    """The block device (as ``psutil.disk_io_counters(perdisk=True)`` names it, e.g. ``nvme1n1p1``) of the filesystem
    holding ``path``, or None."""
    path = os.path.realpath(str(path))
    best, dev = "", None
    for p in psutil.disk_partitions(all=False):
        mp = p.mountpoint.rstrip("/") or "/"
        if (path == mp or path.startswith(mp + "/") or mp == "/") and len(mp) > len(best):
            best, dev = mp, os.path.basename(p.device)
    counters = psutil.disk_io_counters(perdisk=True) or {}
    return dev if dev in counters else None


def _disk(dev) -> tuple:
    """(read bytes, written bytes) of the device so far."""
    if dev is None:
        return (0, 0)
    c = (psutil.disk_io_counters(perdisk=True) or {}).get(dev)
    return (0, 0) if c is None else (int(c.read_bytes), int(c.write_bytes))


class _GPU:
    """GPU 0 through NVML: utilisation and the compute processes, or nothing without NVML."""

    def __init__(self):
        self.h = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:  # noqa: BLE001
            self.h = None

    @property
    def available(self) -> bool:
        return self.h is not None

    def state(self) -> dict:
        """dict(util_pct, used_MB, procs {pid: MB}) or {} without NVML."""
        if self.h is None:
            return {}
        try:
            util = float(self.nv.nvmlDeviceGetUtilizationRates(self.h).gpu)
            used = float(self.nv.nvmlDeviceGetMemoryInfo(self.h).used) / MB
            procs = {int(p.pid): float(p.usedGpuMemory or 0) / MB for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.h)}
            return dict(util_pct=util, used_MB=used, procs=procs)
        except Exception:  # noqa: BLE001
            return {}


def _is_kernel(info: dict) -> bool:
    return info.get("pid") == 2 or info.get("ppid") == 2


def _processes() -> dict:
    """{pid: dict(pid, ppid, name, user, cpu_s, rss)} of every process (those that vanish while read are skipped)."""
    out = {}
    for p in psutil.process_iter(["pid", "ppid", "name", "username", "cpu_times", "memory_info"]):
        i = p.info
        ct, mi = i.get("cpu_times"), i.get("memory_info")
        if ct is None:
            continue
        out[i["pid"]] = dict(
            pid=i["pid"],
            ppid=i.get("ppid"),
            name=i.get("name") or "?",
            user=i.get("username") or "?",
            cpu_s=float(ct.user + ct.system),
            rss=float(mi.rss) if mi is not None else 0.0,
        )
    return out


def _tree(pid) -> set:
    """The process ``pid`` and its descendants (empty once it has ended)."""
    try:
        p = psutil.Process(pid)
        return {pid} | {c.pid for c in p.children(recursive=True)}
    except psutil.Error:
        return set()


def _tree_io(pids) -> tuple:
    """(read bytes, written bytes) from storage of the processes ``pids`` so far."""
    r = w = 0
    for pid in pids:
        try:
            io = psutil.Process(pid).io_counters()
            r, w = r + int(io.read_bytes), w + int(io.write_bytes)
        except (psutil.Error, AttributeError):
            pass
    return r, w


def _label(info: dict) -> str:
    return f"{info['name']} (pid {info['pid']}, {info['user']})"


def machine_state(limits: Limits | None = None, *, exclude=(), device=None, window_s: float | None = None) -> dict:
    """The machine now, against ``limits`` (default ``Limits()``): the other processes' CPU over ``window_s`` (default
    ``limits.window_s``; ``exclude``: pids not counted, e.g. the launcher), the available memory, swap, the GPU and the
    data disk ``device``. Returns dict(quiet, blockers [str], ...the measurements, top [the five busiest processes])."""
    lim = limits or Limits()
    w = lim.window_s if window_s is None else float(window_s)
    excl = set(exclude) | {os.getpid()}
    a, d0, t0 = _processes(), _disk(device), time.perf_counter()
    time.sleep(max(w, 0.5))
    b, d1, t1 = _processes(), _disk(device), time.perf_counter()
    dt = t1 - t0
    use = []
    for pid, i in b.items():
        if pid in excl or _is_kernel(i):
            continue
        c0 = a.get(pid, {}).get("cpu_s", i["cpu_s"] if pid not in a else 0.0)
        use.append((max(i["cpu_s"] - c0, 0.0) / dt, i))
    use.sort(key=lambda x: -x[0])
    others_cpu = sum(u for u, _ in use)
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    gpu = _GPU()
    g = gpu.state()
    foreign = {pid: mb for pid, mb in g.get("procs", {}).items() if pid not in excl}
    disk = ((d1[0] - d0[0]) + (d1[1] - d0[1])) / dt / MB if device else 0.0
    blockers = []
    if others_cpu > lim.others_cpu_cores:
        blockers.append(
            f"other processes use {others_cpu:.1f} cores (> {lim.others_cpu_cores:g}): "
            + ", ".join(f"{_label(i)} {u:.1f}" for u, i in use[:3])
        )
    if vm.available / GB < lim.min_avail_GB:
        blockers.append(f"available memory {vm.available / GB:.0f} GB (< {lim.min_avail_GB:g} GB)")
    big = {pid: mb for pid, mb in foreign.items() if mb > lim.gpu_foreign_MB}
    if big:
        blockers.append("other processes on the GPU: " + ", ".join(f"pid {p} {mb:.0f} MB" for p, mb in big.items()))
    if g and g.get("util_pct", 0) > lim.gpu_util_pct:
        blockers.append(f"the GPU is {g['util_pct']:.0f} % busy (> {lim.gpu_util_pct:g} %)")
    if disk > lim.disk_MBps:
        blockers.append(f"the data disk ({device}) moves {disk:.0f} MB/s (> {lim.disk_MBps:g})")
    return dict(
        quiet=not blockers,
        blockers=blockers,
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
        others_cpu_cores=round(others_cpu, 3),
        top=[
            dict(pid=i["pid"], name=i["name"], user=i["user"], cores=round(u, 3), rss_GB=round(i["rss"] / GB, 3))
            for u, i in use[:5]
        ],
        avail_GB=round(vm.available / GB, 2),
        total_GB=round(vm.total / GB, 2),
        swap_used_GB=round(sw.used / GB, 3),
        load_avg=[round(x, 2) for x in os.getloadavg()],
        gpu=dict(available=gpu.available, util_pct=g.get("util_pct"), used_MB=g.get("used_MB"), foreign_MB=foreign),
        disk=dict(device=device, MBps=round(disk, 2)),
        users=sorted({u.name for u in psutil.users()}),
    )


def wait_until_quiet(
    limits: Limits | None = None,
    *,
    max_wait_s: float = 6 * 3600,
    poll_s: float = 60.0,
    exclude=(),
    device=None,
    log=print,
    should_stop=None,
) -> dict:
    """Wait until ``machine_state`` finds the machine quiet, checking every ``poll_s`` seconds for at most ``max_wait_s``;
    ``log(text)`` hears every new set of blockers; ``should_stop()`` (checked every second) ends the wait early. Returns
    dict(quiet, stopped, waited_s, checks, blockers_seen, state: the last)."""
    t0 = time.perf_counter()
    seen, checks, last = [], 0, None
    stop = should_stop or (lambda: False)
    while True:
        st = machine_state(limits, exclude=exclude, device=device)
        checks += 1
        out = dict(waited_s=round(time.perf_counter() - t0, 1), checks=checks, blockers_seen=seen, state=st, stopped=False)
        if st["quiet"]:
            return dict(out, quiet=True)
        key = "; ".join(st["blockers"])
        if key != last:
            log("waiting for a quiet machine: " + key)
            last = key
        if key not in seen:
            seen.append(key)
        if time.perf_counter() - t0 + poll_s > max_wait_s:
            return dict(out, quiet=False)
        t_end = time.perf_counter() + poll_s
        while time.perf_counter() < t_end:
            if stop():
                return dict(out, quiet=False, stopped=True)
            time.sleep(min(1.0, max(t_end - time.perf_counter(), 0.0)))


class InterferenceMonitor(threading.Thread):
    """Watches the machine around the process ``pid`` (and its children) from the launcher, every ``interval`` s
    (module docstring). ``uses_gpu``: the run uses the GPU (its utilisation is then not a sign of others); ``cpus``: the
    run's CPUs (their clock is recorded); ``exclude``: pids that are neither the run nor others (the launcher).
    ``stage`` may be set from outside (the run's current stage, from its markers): every sample and event carries it.
    ``stop()`` ends it; ``summary()`` and ``timeline()`` give what it saw."""

    def __init__(
        self, pid: int, limits: Limits | None = None, *, device=None, cpus=None, uses_gpu=False, exclude=(), interval: float = 2.0
    ):
        super().__init__(daemon=True)
        self.pid, self.lim, self.device = int(pid), limits or Limits(), device
        self.cpus = sorted(cpus) if cpus is not None else None
        self.uses_gpu, self.interval = bool(uses_gpu), float(interval)
        self.exclude = set(exclude) | {os.getpid()}
        self.stage = None
        self.samples, self.events = [], []
        self._stop_ev = threading.Event()
        self._over = defaultdict(float)  # criterion -> seconds over its limit
        self._culprits = defaultdict(lambda: defaultdict(float))  # criterion -> label -> amount
        self._gpu = _GPU()
        self._baseline_rss = None  # the other processes' memory when the run started
        self._swap0 = psutil.swap_memory().used
        self._prev = None

    def stop(self):
        self._stop_ev.set()
        self.join(timeout=10)

    def run(self):
        self._prev = (time.perf_counter(), _processes(), _disk(self.device), _tree_io(_tree(self.pid)))
        while not self._stop_ev.wait(self.interval):
            try:
                self._sample()
            except Exception as e:  # noqa: BLE001 - the monitor never stops the run
                self.events.append(dict(t=self._t(), stage=self.stage, kind="monitor_error", what=f"{type(e).__name__}: {e}"))

    def _t(self) -> float:
        return round(time.perf_counter() - self._t0, 2)

    def start(self):
        self._t0 = time.perf_counter()
        super().start()

    def _sample(self):
        t1, procs, d1 = time.perf_counter(), _processes(), _disk(self.device)
        tree = _tree(self.pid)
        io1 = _tree_io(tree)
        t0, procs0, d0, io0 = self._prev
        self._prev = (t1, procs, d1, io1)
        dt = max(t1 - t0, 1e-3)
        others, kernel, mine, rss_others, rss_mine = [], 0.0, 0.0, 0.0, 0.0
        for pid, i in procs.items():
            c0 = procs0.get(pid, {}).get("cpu_s", 0.0)
            u = max(i["cpu_s"] - c0, 0.0) / dt
            if pid in tree:
                mine += u
                rss_mine += i["rss"]
            elif _is_kernel(i):
                kernel += u
            elif pid not in self.exclude:
                others.append((u, i))
                rss_others += i["rss"]
        others.sort(key=lambda x: -x[0])
        others_cpu = sum(u for u, _ in others)
        if self._baseline_rss is None:
            self._baseline_rss = rss_others
            self._rss0 = {i["pid"]: i["rss"] for _, i in others}
        vm, sw = psutil.virtual_memory(), psutil.swap_memory()
        g = self._gpu.state()
        foreign = {pid: mb for pid, mb in g.get("procs", {}).items() if pid not in tree and pid not in self.exclude}
        gpu_mine = sum(mb for pid, mb in g.get("procs", {}).items() if pid in tree) if g else None
        disk_all = ((d1[0] - d0[0]) + (d1[1] - d0[1])) / dt / MB if self.device else 0.0
        disk_mine = ((io1[0] - io0[0]) + (io1[1] - io0[1])) / dt / MB
        disk_foreign = max(disk_all - disk_mine, 0.0)
        freq = None
        try:
            f = psutil.cpu_freq(percpu=True)
            sel = [f[c].current for c in (self.cpus or range(len(f))) if c < len(f)]
            freq = round(sum(sel) / len(sel), 0) if sel else None
        except Exception:  # noqa: BLE001
            pass
        temp = None
        try:
            ts = psutil.sensors_temperatures().get("coretemp") or []
            temp = max((x.current for x in ts), default=None)
        except Exception:  # noqa: BLE001
            pass
        growth = (rss_others - self._baseline_rss) / GB
        s = dict(
            t=self._t(),
            stage=self.stage,
            run_cores=round(mine, 2),
            run_rss_GB=round(rss_mine / GB, 2),
            run_gpu_MB=None if gpu_mine is None else round(gpu_mine, 1),
            gpu_used_MB=g.get("used_MB"),
            others_cores=round(others_cpu, 2),
            kernel_cores=round(kernel, 2),
            others_rss_GB=round(rss_others / GB, 2),
            avail_GB=round(vm.available / GB, 2),
            swap_GB=round(sw.used / GB, 3),
            gpu_util=g.get("util_pct"),
            gpu_foreign_MB=round(sum(foreign.values()), 1) if g else None,
            disk_MBps=round(disk_all, 1),
            disk_foreign_MBps=round(disk_foreign, 1),
            freq_MHz=freq,
            temp_C=temp,
        )
        self.samples.append(s)
        # the criteria: seconds over each limit, and who was responsible
        if others_cpu > self.lim.others_cpu_cores:
            self._over["cpu"] += dt
            for u, i in others[:3]:
                self._culprits["cpu"][_label(i)] += u * dt  # core-seconds
        big = {pid: mb for pid, mb in foreign.items() if mb > self.lim.gpu_foreign_MB}
        if big:
            self._over["gpu"] += dt
            for pid, mb in big.items():
                info = procs.get(pid, dict(pid=pid, name="?", user="?"))
                self._culprits["gpu"][_label(info)] = max(self._culprits["gpu"][_label(info)], mb)
        if not self.uses_gpu and g and g.get("util_pct", 0) > self.lim.gpu_util_pct:
            self._over["gpu_util"] += dt
        if disk_foreign > self.lim.disk_MBps:
            self._over["disk"] += dt
            self._culprits["disk"]["MB moved by others"] += disk_foreign * dt
        if growth > self.lim.others_growth_GB:
            self._over["memory"] += dt
            grew = sorted((((i["rss"] - self._rss0.get(i["pid"], 0.0)) / GB, i) for _, i in others), key=lambda x: x[0])[-3:]
            for gb, i in grew:
                if gb > 0.5:
                    self._culprits["memory"][_label(i)] = max(self._culprits["memory"][_label(i)], gb)
        if (sw.used - self._swap0) / GB > self.lim.swap_growth_GB:
            self._over["swap"] += dt
        for k, secs in self._over.items():  # an event when a criterion first passes sustain_s
            if secs >= self.lim.sustain_s and not any(e["kind"] == k for e in self.events):
                self.events.append(dict(t=s["t"], stage=self.stage, kind=k, sample=s))

    REASONS = {
        "cpu": "other processes used more than {lim} cores for {s:.0f} s",
        "gpu": "another process held the GPU (> {lim} MB) for {s:.0f} s",
        "gpu_util": "the GPU was busy (> {lim} %) for {s:.0f} s although the run does not use it",
        "disk": "others moved more than {lim} MB/s on the data disk for {s:.0f} s",
        "memory": "the other processes' memory grew by more than {lim} GB for {s:.0f} s",
        "swap": "the system swapped (> {lim} GB more) for {s:.0f} s",
    }
    _LIMIT_OF = dict(
        cpu="others_cpu_cores",
        gpu="gpu_foreign_MB",
        gpu_util="gpu_util_pct",
        disk="disk_MBps",
        memory="others_growth_GB",
        swap="swap_growth_GB",
    )

    def summary(self) -> dict:
        """dict(flagged, reasons [str], culprits {criterion: {process: amount}}, seconds_over {criterion: s}, the means
        and extremes of the samples, events, limits)."""
        S = self.samples
        col = lambda k: [x[k] for x in S if x.get(k) is not None]
        mean = lambda k: round(sum(col(k)) / len(col(k)), 3) if col(k) else None
        mx = lambda k: max(col(k)) if col(k) else None
        mn = lambda k: min(col(k)) if col(k) else None
        reasons = []
        for k, secs in self._over.items():
            if secs >= self.lim.sustain_s:
                lim = getattr(self.lim, self._LIMIT_OF[k])
                r = self.REASONS[k].format(lim=f"{lim:g}", s=secs)
                top = sorted(self._culprits.get(k, {}).items(), key=lambda x: -x[1])[:3]
                if top:
                    r += " (" + ", ".join(f"{name}: {v:,.1f}" for name, v in top) + ")"
                reasons.append(r)
        return dict(
            flagged=bool(reasons),
            reasons=reasons,
            culprits={k: dict(sorted(v.items(), key=lambda x: -x[1])[:5]) for k, v in self._culprits.items()},
            seconds_over={k: round(v, 1) for k, v in self._over.items()},
            n_samples=len(S),
            interval_s=self.interval,
            run_cores_mean=mean("run_cores"),
            run_rss_GB_max=mx("run_rss_GB"),
            run_gpu_MB_max=mx("run_gpu_MB"),
            gpu_used_MB_max=mx("gpu_used_MB"),
            gpu_util_mean=mean("gpu_util"),
            others_cores_mean=mean("others_cores"),
            others_cores_max=mx("others_cores"),
            kernel_cores_mean=mean("kernel_cores"),
            others_rss_growth_GB=round((mx("others_rss_GB") or 0) - (S[0]["others_rss_GB"] if S else 0), 2),
            min_avail_GB=mn("avail_GB"),
            swap_growth_GB=round(((mx("swap_GB") or 0) - self._swap0 / GB), 3),
            gpu_watched=self._gpu.available,
            gpu_foreign_MB_max=mx("gpu_foreign_MB"),
            disk_foreign_MBps_mean=mean("disk_foreign_MBps"),
            freq_MHz_mean=mean("freq_MHz"),
            freq_MHz_min=mn("freq_MHz"),
            temp_C_max=mx("temp_C"),
            events=self.events[:20],
            limits=asdict(self.lim),
        )

    def timeline(self, max_samples: int = 600) -> list:
        """The samples, thinned to at most ``max_samples`` (evenly)."""
        S = self.samples
        if len(S) <= max_samples:
            return list(S)
        step = len(S) / max_samples
        return [S[int(i * step)] for i in range(max_samples)]


def diagnose(
    status: str, exit_code, *, guard=None, monitor: dict | None = None, log_tail: str = "", timeout_h=None, stage=None
) -> str:
    """A sentence on why a run did not finish, from what the launcher knows: its status and exit code, the memory
    guard's report, the monitor's summary, the end of its log and the stage it was in."""
    mon = monitor or {}
    where = f" in stage {stage!r}" if stage else ""
    others = ""
    if mon.get("others_rss_growth_GB", 0) and mon["others_rss_growth_GB"] > 2:
        top = mon.get("culprits", {}).get("memory", {})
        others = f"; meanwhile other processes grew by {mon['others_rss_growth_GB']:.0f} GB" + (
            " (" + ", ".join(f"{k}: +{v:.0f} GB" for k, v in top.items()) + ")" if top else ""
        )
    if status == "out_of_memory":
        g = guard or {}
        own = f"the run held {g.get('anon_GB', float('nan')):.1f} GB" if g else "the run's memory"
        cause = "other processes took the memory" if others else "the run's own memory"
        return f"the memory guard stopped it{where}: {g.get('avail_GB', float('nan')):.1f} GB available, {own}{others}. Likely cause: {cause}."
    if status == "timeout":
        return (
            f"it exceeded the timeout of {timeout_h} h{where} and was killed"
            + (f"; {mon['reasons'][0]}" if mon.get("reasons") else "")
            + "."
        )
    if status == "interrupted":
        return f"the launcher was stopped while it ran{where} (Ctrl-C or a signal); it runs again next time."
    if isinstance(exit_code, int) and exit_code < 0:
        sig = -exit_code
        name = {9: "SIGKILL", 15: "SIGTERM", 11: "SIGSEGV", 6: "SIGABRT", 7: "SIGBUS"}.get(sig, f"signal {sig}")
        if sig == 9:
            return (
                f"killed by SIGKILL{where}: the kernel's OOM killer or another user (minimum available memory "
                f"{mon.get('min_avail_GB', float('nan'))} GB){others}."
            )
        return f"killed by {name}{where}{others}."
    err = [ln for ln in log_tail.splitlines() if ln.strip() and ("Error" in ln or "Exception" in ln)]
    return f"exit {exit_code}{where}: " + (err[-1].strip()[:300] if err else "see its log") + others + "."


MEMORY_ERRORS = (
    "MemoryError",
    "RESOURCE_EXHAUSTED",
    "Out of memory",
    "out of memory",
    "std::bad_alloc",
    "Cannot allocate memory",
)


def memory_failure(exit_code, log_tail: str = "", monitor: dict | None = None, *, low_avail_GB: float = 8.0) -> bool:
    """Whether a run that did not finish failed for memory: killed by SIGKILL while the available memory fell below
    ``low_avail_GB`` (the kernel's OOM killer), or an allocation error in its log (host or GPU). The
    campaign does not redo such a run unless ``--retry-memory``."""
    mon = monitor or {}
    if isinstance(exit_code, int) and exit_code == -9:
        low = mon.get("min_avail_GB")
        return low is None or float(low) < low_avail_GB
    return any(s in log_tail for s in MEMORY_ERRORS)


def worker_env(base: dict | None = None, threads: int | None = None, *, gpu: bool = False) -> dict:
    """The environment of a run's child process: ``threads`` threads (default every logical CPU) for OpenMP, numba's
    parallel loops and BLAS; for a GPU run, no preallocation of the GPU's memory and the CUDA libraries of the pip
    wheels on the library path (SkewerJAX-fake_spectra's ``measure.worker_env``). JAX's platforms are left to the child
    (``runs.execute``: ``skewerjax.config.configure_parallel`` sets them from the run's device)."""
    import site
    from pathlib import Path

    n = str(int(threads) if threads else os.cpu_count())
    env = dict(os.environ if base is None else base)
    env.update(OMP_NUM_THREADS=n, NUMBA_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, MKL_NUM_THREADS=n, PYTHONDONTWRITEBYTECODE="1")
    if gpu:
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        libs = sorted(str(p) for s in site.getsitepackages() for p in Path(s).glob("nvidia/*/lib"))
        if libs:
            env["LD_LIBRARY_PATH"] = ":".join(libs + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    return env
