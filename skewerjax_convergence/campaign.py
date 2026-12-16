"""The GPU campaign of stored skewers (``sweeps.GPU_CAMPAIGN``), run by the launcher of this repository with a monitor
around every run (``monitor``; ``docs/production.md``, "The GPU campaign"). Its command line is
``scripts/run_campaign.py``:

    python scripts/run_campaign.py plan                  # the dry run of the campaign: runs, actions, disk, time, memory
    python scripts/run_campaign.py check [--tiny]        # the environment, the GPU, the data, the output, the machine now
    python scripts/run_campaign.py smoke --out DIR       # the whole chain on a few TNG50-4 skewers, into a scratch folder
    python scripts/run_campaign.py run                   # the campaign (resumable: run it again to resume)
    python scripts/run_campaign.py status                # from another terminal: the runs, the one in progress, problems
    python scripts/run_campaign.py pending               # how many runs are left (that did not fail for memory)

**The engine is the launcher** (``launcher.Launcher.run_sweep``): its child processes, ``run.json``, ``index.json`` and
``sweep.log``, its disk check, its memory gate, its resumption. This module adds, through ``Launcher(hooks=)``
(``MonitorHooks``), around each child:

1. **before**: the dirty pages flushed (``sync``), then ``monitor.wait_until_quiet``: other processes under 1 core, no
   other compute process on the GPU, the data disk idle, and enough memory available (``min_available_GB``: at least the
   launcher's own gate, one tile x 1.2 + 4 GB; at most what the dry run's pass plan assumed, the planned pass /
   ``memory_fraction``, capped at ``--max-min-avail-gb``). A run that reuses its lattice (nothing to compute) is not
   checked. After ``--max-wait-h`` the launcher stops (exit 3);
2. **during**: ``monitor.InterferenceMonitor`` on the child's process tree (every 2 s; the run's resident and GPU memory,
   who else used the machine), and the child's log followed for its stage and progress (``current.json``);
3. **after**: ``environment`` in the run's ``run.json`` (the check before it, the monitor's summary and timeline, the
   exit code, ``diagnose``'s sentence when it did not finish, whether it failed for memory), and in ``index.json`` the
   flag and its reasons; the status files are rewritten.

**Files** (``<out>/_campaign/``, next to the store so that they stay with the data): ``runs.log`` (this launcher's log),
``current.json`` (the run in progress, its stage and progress, or what the launcher waits for), ``plan.json`` (the dry
run at the first launch: the estimates the runs are compared with), ``status.json`` and ``status.md`` (every run,
rewritten after each), ``launcher.lock`` (``flock``: one campaign launcher at a time). The launcher's own output (its
plan and runs) is on stdout.

A run that failed for memory (``monitor.memory_failure``: the OOM killer, an allocation error) is not redone by a
later ``run`` unless ``--retry-memory``; any other failed or interrupted run is (the launcher's resumption: the stored
batches are kept). Exit codes: 0 done, 1 a run failed, 2 another campaign launcher runs, 3 refused or the machine never
became quiet, 130 stopped by a signal.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from skewerjax_convergence import launcher as rp  # sets JAX_PLATFORMS=cpu for this process (it only plans)
from skewerjax_convergence import monitor as M
from skewerjax_convergence import runs as pr
from skewerjax_convergence import sweeps as ps

STATE_DIR = "_campaign"
OUT_NAME = "SKEWERS_convergence"  # the default output: $SKEWERJAX_DATA/SKEWERS_convergence (next to the simulations)
MAX_MIN_AVAIL_GB = 90.0
TIMELINE_SAMPLES = 300  # the monitor's samples kept per run (thinned evenly)


# --------------------------------------------------------------------------- small helpers
def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def save_json(path: Path, obj) -> None:
    """Write ``obj`` as JSON atomically (a temporary file renamed)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def load_json(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def default_out() -> Path:
    from skewerjax.utils.paths import DATA_DIR

    return Path(os.environ.get("SKEWERJAX_CAMPAIGN_OUT") or Path(DATA_DIR) / OUT_NAME)


def campaign_steps() -> list:
    """[(sweep, [RunConfig])] in the campaign's order (``sweeps.GPU_CAMPAIGN``)."""
    out = []
    for sweep, only in ps.GPU_CAMPAIGN:
        runs = ps.sweep_runs(sweep)
        out.append((sweep, [r for r in runs if only is None or r.name in only]))
    return out


def smoke_steps() -> list:
    """The smoke test's steps: TNG50-4 with the campaign's options, 4^2 then 8^2 skewers (the second extends the first's
    dataset; tiles of 4 and 16 skewers: several batches), then a 4^2 run in another sweep (a reuse)."""
    base = ps.GPU_BASE.replace(sim="TNG50-4")
    return [
        ("smoke_gpu", [base.replace(name="n_0004", n=4, tile=4), base.replace(name="n_0008", n=8, tile=16)]),
        ("smoke_gpu_reuse", [base.replace(name="TNG50-4", n=4)]),
    ]


def min_available_GB(cfg: pr.RunConfig, est: dict, cap_GB: float = MAX_MIN_AVAIL_GB) -> float:
    """The available memory a run waits for before it starts (module docstring): at least the launcher's gate (one tile
    x ``MEMORY_MARGIN`` + ``MEMORY_RESERVE``), at most the memory its planned pass assumed (``peak_GB / memory_fraction``)
    capped at ``cap_GB``."""
    gate = rp.MEMORY_MARGIN * float(est.get("min_pass_GB") or 0.0) + rp.MEMORY_RESERVE / 1e9
    planned = float(est.get("peak_GB") or 0.0) / max(float(cfg.memory_fraction), 1e-3)
    return round(max(gate, min(planned, cap_GB)), 1)


def run_dirs(out: Path, steps: list) -> list:
    """[(sweep, cfg, run folder)] of the steps, without repetition."""
    seen, rows = set(), []
    for sweep, runs in steps:
        for cfg in runs:
            if (sweep, cfg.name) not in seen:
                seen.add((sweep, cfg.name))
                rows.append((sweep, cfg, out / sweep / cfg.name))
    return rows


def memory_failed(rec: dict | None) -> bool:
    """Whether a run's record says it did not finish for memory (``environment.memory_failure``)."""
    rec = rec or {}
    return rec.get("status") != "done" and bool((rec.get("environment") or {}).get("memory_failure"))


# --------------------------------------------------------------------------- following the child's log
_STAGES = (
    (re.compile(r"^run [^/ ]+/[^: ]+: "), lambda m, t: "start: the snapshot's header, the dataset"),
    (re.compile(r"^N = (\d+): .* to compute in (\d+) pass"), lambda m, t: f"N = {m[1]}: {m[2]} pass(es) planned"),
    (re.compile(r"^N = (\d+): \d+ skewers, all stored"), lambda m, t: f"N = {m[1]}: all stored (reuse)"),
    (re.compile(r"^ pass (\d+)/(\d+): (\d+) skewers"), lambda m, t: f"pass {m[1]}/{m[2]} ({m[3]} skewers): reading the snapshot"),
    (re.compile(r"^  the pass over the snapshot: ([\d.]+) s"), None),
    (re.compile(r"^ pass (\d+)/(\d+) done in (.+?) \("), lambda m, t: f"pass {m[1]}/{m[2]} done in {m[3]}"),
    (re.compile(r"^run done in"), lambda m, t: "done: writing the record"),
    (re.compile(r"^run (failed|interrupted)"), lambda m, t: f"{m[1]}"),
)
_BATCH = re.compile(
    r"^  batch \S+: (\d+) skewers in ([\d.]+) s; N = (\d+): (\d+)/(\d+); new (\d+)/(\d+) \(([\d.]+) %\), ([\d.]+) skewers/s, ETA (.+?)(;|$)"
)


class LogFollower(threading.Thread):
    """Reads a run's ``run.log`` as it grows (every ``interval`` s) and keeps its stage (the pass, reading the snapshot
    or summing tau) and progress (the last batch: skewers done, rate, ETA); ``on_update(stage, progress)`` hears both."""

    def __init__(self, path: Path, on_update=None, interval: float = 2.0):
        super().__init__(daemon=True)
        self.path, self.on_update, self.interval = Path(path), on_update, float(interval)
        self.stage, self.progress, self._pos, self._pass = None, None, 0, None
        self._stop_ev = threading.Event()

    def feed(self, line: str) -> None:
        text = line.split("] ", 1)[1] if line.startswith("[") and "] " in line else line
        text = text.rstrip("\n")
        m = _BATCH.match(text)
        if m:
            self.progress = f"N = {m[3]}: {m[4]}/{m[5]}; new skewers {m[6]}/{m[7]} ({m[8]} %), {m[9]} skewers/s, ETA {m[10]}"
            return
        for rx, fn in _STAGES:
            m = rx.match(text)
            if not m:
                continue
            if fn is None:  # the pass over the snapshot is over: the tiles (tau) follow
                self.stage = (self._pass or "pass") + f": tau, tile by tile (the snapshot read in {float(m[1]):.0f} s)"
            else:
                self.stage = fn(m, text)
                if text.startswith(" pass") and "reading" in self.stage:
                    self._pass = self.stage.split(" (")[0]
            return

    def poll(self) -> None:
        try:
            with open(self.path, errors="replace") as f:
                f.seek(self._pos)
                chunk = f.read()
                self._pos = f.tell()
        except OSError:
            return
        if not chunk:
            return
        for line in chunk.splitlines():
            self.feed(line)
        if self.on_update is not None:
            self.on_update(self.stage, self.progress)

    def run(self):
        while not self._stop_ev.wait(self.interval):
            self.poll()

    def stop(self):
        self._stop_ev.set()
        self.join(timeout=10)
        self.poll()


# --------------------------------------------------------------------------- the hooks of the launcher
class MonitorHooks:
    """The monitor around every child of ``launcher.Launcher`` (module docstring). ``state``: the folder of
    ``runs.log`` and ``current.json``; ``limits``: ``monitor.Limits`` (``min_avail_GB`` is set per run);
    ``on_finished()``: called after each run (the status files)."""

    def __init__(
        self,
        state: Path,
        limits: M.Limits | None = None,
        *,
        data_dir=None,
        preflight: bool = True,
        max_wait_h: float = 6.0,
        poll_s: float = 60.0,
        settle_s: float = 5.0,
        max_min_avail_GB: float = MAX_MIN_AVAIL_GB,
        interval: float = 2.0,
        on_finished=None,
    ):
        self.state = Path(state)
        self.lim = limits or M.Limits()
        self.device = M.data_device(data_dir) if data_dir is not None else None
        self.preflight, self.max_wait_h, self.poll_s, self.settle_s = preflight, max_wait_h, poll_s, settle_s
        self.max_min_avail_GB, self.interval, self.on_finished = max_min_avail_GB, interval, on_finished
        self.pre, self.mon, self.follow, self.t0, self.current = None, None, None, None, {}

    # -- the log and current.json
    def log(self, text: str) -> None:
        line = f"{_now()}  {text}"
        print(line, flush=True)
        with open(self.state / "runs.log", "a") as f:
            f.write(line + "\n")

    def set_current(self, **kw) -> None:
        self.current = dict(launcher_pid=os.getpid(), updated=_now(), **kw)
        save_json(self.state / "current.json", self.current)

    def _update(self, stage, progress) -> None:
        if self.mon is not None:
            self.mon.stage = stage
        if self.current.get("state") == "running":
            self.current.update(stage=stage, progress=progress, elapsed_s=round(time.time() - self.t0, 1), updated=_now())
            save_json(self.state / "current.json", self.current)

    # -- the hooks
    def before(self, launcher, row) -> int | None:
        cfg, e = row["cfg"], row["est"]
        sweep = row["dir"].parent.name
        if not e["n_new"]:
            self.pre = dict(skipped="the lattice is stored: nothing to compute, no check")
            return None
        need = min_available_GB(cfg, e, self.max_min_avail_GB)
        lim = M.Limits(**{**self.lim.__dict__, "min_avail_GB": need})
        if not self.preflight:
            self.pre = dict(skipped="--no-preflight", min_avail_GB=need)
            return None
        self.set_current(state="waiting", sweep=sweep, run=cfg.name, waiting_since=_now(), min_avail_GB=need)
        os.sync()
        time.sleep(self.settle_s)
        pre = M.wait_until_quiet(
            lim,
            max_wait_s=self.max_wait_h * 3600,
            poll_s=self.poll_s,
            exclude={os.getpid()},
            device=self.device,
            log=lambda t: self.log(f"{sweep}/{cfg.name}: {t}"),
            should_stop=lambda: launcher.stop,
        )
        self.pre = dict(
            waited_s=pre["waited_s"],
            checks=pre["checks"],
            blockers_seen=pre["blockers_seen"],
            min_avail_GB=need,
            state={k: v for k, v in pre["state"].items() if k != "users"},
        )
        if pre["stopped"]:
            return None  # the launcher's stop flag ends the sweep
        if not pre["quiet"]:
            self.log(
                f"STOPPED: the machine was not quiet for {self.max_wait_h:g} h before {sweep}/{cfg.name}: "
                + "; ".join(pre["state"]["blockers"])
            )
            return 3
        if pre["waited_s"] > 60:
            self.log(f"{sweep}/{cfg.name}: the machine is quiet after {rp._fmt_s(pre['waited_s'])}")
        return None

    def env(self, cfg: pr.RunConfig, env: dict) -> dict:
        return M.worker_env(env, cfg.threads, gpu=cfg.device == "gpu")

    def started(self, pid: int, run_dir: Path, template: dict) -> None:
        cfg, e = pr.RunConfig.from_dict(template["config"]), template["estimate"]
        self.t0 = time.time()
        self.mon = M.InterferenceMonitor(pid, self.lim, device=self.device, uses_gpu=cfg.device == "gpu", interval=self.interval)
        self.mon.start()
        self.set_current(
            state="running",
            sweep=template["sweep"],
            run=template["name"],
            pid=pid,
            started=_now(),
            t0=self.t0,
            estimate_s=e.get("wall_s"),
            n_new=e.get("n_new"),
            n_passes=e.get("n_passes"),
            stage="starting",
            progress=None,
            log=str(Path(run_dir) / pr.LOG_FILE),
        )
        self.log(
            f"{template['sweep']}/{template['name']}: started (pid {pid}; {e.get('n_new')} new skewers, estimate "
            f"{rp._fmt_s(e.get('wall_s', float('nan')))})"
        )
        self.follow = LogFollower(Path(run_dir) / pr.LOG_FILE, self._update, interval=self.interval)
        self.follow.start()

    def finished(self, run_dir: Path, code, template: dict) -> dict:
        run_dir = Path(run_dir)
        stage = None
        if self.follow is not None:
            self.follow.stop()
            stage = self.follow.stage
        summary, timeline = {}, []
        if self.mon is not None:
            self.mon.stop()
            summary, timeline = self.mon.summary(), self.mon.timeline(TIMELINE_SAMPLES)
        rec = pr.read_record(run_dir) or {}
        done = rec.get("status") == "done"
        tail = ""
        try:
            tail = "".join((run_dir / pr.LOG_FILE).read_text(errors="replace").splitlines(keepends=True)[-80:])
        except OSError:
            pass
        status = "interrupted" if rec.get("status") == "interrupted" else ("done" if done else "failed")
        diagnosis = None if done else M.diagnose(status, code, monitor=summary, log_tail=tail, stage=stage)
        mem = False if done else M.memory_failure(code, tail, summary)
        env = dict(
            preflight=self.pre,
            monitor=summary,
            monitor_timeline=timeline,
            exit_code=code,
            launcher_s=round(time.time() - (self.t0 or time.time()), 1),
            last_stage=stage,
            diagnosis=diagnosis,
            memory_failure=mem,
            threads=template["config"].get("threads") or os.cpu_count(),  # the child's pools (monitor.worker_env)
        )
        name = f"{template['sweep']}/{template['name']}"
        if done:
            t, m = rec.get("timings") or {}, rec.get("memory") or {}
            self.log(
                f"{name}: done in {rp._fmt_s(rec.get('wall_s', float('nan')))}: {t.get('computed')} computed, "
                f"{t.get('reused')} reused, peak RSS {m.get('peak_rss_GB', float('nan')):.1f} GB, GPU "
                f"{summary.get('run_gpu_MB_max') or 0:.0f} MB"
                + (f" -- FLAGGED: {'; '.join(summary['reasons'])}" if summary.get("flagged") else "")
            )
        else:
            self.log(f"{name}: {status.upper()} (exit {code}{', memory' if mem else ''}) -- {diagnosis}")
        self.set_current(state="between", last=name, last_state=status, last_exit=code)
        self.mon = self.follow = None
        if rec:  # stored now (the launcher stores it again) so that the status files below see it
            pr.write_record(run_dir, dict(rec, environment=env))
        if self.on_finished is not None:
            try:
                self.on_finished()
            except Exception as ex:  # noqa: BLE001 - the status files never stop the campaign
                self.log(f"WARNING: the status files: {type(ex).__name__}: {ex}")
        return env


# --------------------------------------------------------------------------- the plan and the status files
def _launcher_args(a) -> SimpleNamespace:
    return SimpleNamespace(
        force=False, reserve_gb=getattr(a, "reserve_gb", 10.0), parallel="auto", ranks=1, mpi_launch=None, only=None
    )


def plan_rows(out: Path, steps: list, a) -> list:
    """The dry run of the steps (``Launcher.rows`` with the lattices planned by the steps before): [(sweep, rows)]."""
    L = rp.Launcher(out, _launcher_args(a))
    planned, out_rows = {}, []
    for sweep, runs in steps:
        out_rows.append((sweep, L.rows(sweep, runs, planned)))
    return out_rows


def plan_record(rows_by_step: list) -> dict:
    runs = []
    for sweep, rows in rows_by_step:
        for r in rows:
            e = r["est"]
            runs.append(
                dict(
                    sweep=sweep,
                    name=r["cfg"].name,
                    sim=r["cfg"].sim,
                    n=r["cfg"].n,
                    state=r["state"],
                    action=rp.Launcher.action(r),
                    n_new=e["n_new"],
                    disk_bytes=e["disk_bytes"],
                    wall_s=e["wall_s"],
                    peak_GB=e["peak_GB"],
                    n_passes=e["n_passes"],
                    dataset=e["dataset"],
                    min_avail_GB=min_available_GB(r["cfg"], e) if e["n_new"] else None,
                )
            )
    todo = [x for x in runs if x["action"] != "skip"]
    return dict(
        created=_now(),
        runs=runs,
        totals=dict(
            n_new=sum(x["n_new"] for x in todo),
            disk_bytes=sum(x["disk_bytes"] for x in todo),
            wall_s=sum(x["wall_s"] for x in todo),
            peak_GB=max([0.0] + [x["peak_GB"] for x in todo]),
        ),
    )


def status_record(out: Path, steps: list) -> dict:
    """Every run of the steps: its state, its record's essentials and the plan's estimate (``plan.json``)."""
    plan = {(x["sweep"], x["name"]): x for x in (load_json(out / STATE_DIR / "plan.json") or {}).get("runs", [])}
    runs = []
    for sweep, cfg, d in run_dirs(out, steps):
        rec = pr.read_record(d) or {}
        env, t, m = rec.get("environment") or {}, rec.get("timings") or {}, rec.get("memory") or {}
        mon = env.get("monitor") or {}
        runs.append(
            dict(
                sweep=sweep,
                name=cfg.name,
                sim=cfg.sim,
                n=cfg.n,
                state=pr.run_state(d),
                wall_s=rec.get("wall_s"),
                computed=t.get("computed"),
                reused=t.get("reused"),
                n_passes=t.get("n_passes"),
                peak_rss_GB=m.get("peak_rss_GB"),
                run_rss_GB_max=mon.get("run_rss_GB_max"),
                gpu_peak_MB=mon.get("run_gpu_MB_max"),
                flagged=mon.get("flagged"),
                flags=mon.get("reasons"),
                diagnosis=env.get("diagnosis"),
                memory_failure=env.get("memory_failure"),
                dataset=(rec.get("dataset") or {}).get("hash"),
                bytes=(rec.get("outputs") or {}).get("bytes"),
                finished=rec.get("finished"),
                estimate=dict(
                    plan=plan.get((sweep, cfg.name)),
                    launch={k: (rec.get("estimate") or {}).get(k) for k in ("n_new", "wall_s", "peak_GB", "n_passes")},
                ),
            )
        )
    return dict(updated=_now(), out=str(out), runs=runs)


def write_status(out: Path, steps: list) -> dict:
    st = status_record(out, steps)
    save_json(out / STATE_DIR / "status.json", st)
    rows = [
        "| run | state | wall | computed | reused | peak RSS | GPU | flagged / problem |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in st["runs"]:
        note = r["diagnosis"] or ("; ".join(r["flags"] or []) if r["flagged"] else "")
        wall = rp._fmt_s(r["wall_s"]) if r["wall_s"] else ""
        rss = f"{r['peak_rss_GB']:.1f} GB" if r["peak_rss_GB"] else ""
        gpu = f"{r['gpu_peak_MB']:.0f} MB" if r["gpu_peak_MB"] else ""
        comp = "" if r["computed"] is None else r["computed"]
        reus = "" if r["reused"] is None else r["reused"]
        rows.append(f"| {r['sweep']}/{r['name']} | {r['state']} | {wall} | {comp} | {reus} | {rss} | {gpu} | {note} |")
    (out / STATE_DIR / "status.md").write_text(f"# GPU campaign, {st['updated']}\n\n" + "\n".join(rows) + "\n")
    return st


# --------------------------------------------------------------------------- the commands
def _hooks(a, out: Path, steps: list) -> MonitorHooks:
    from skewerjax.utils.paths import DATA_DIR

    lim = M.Limits(
        others_cpu_cores=a.max_others_cores, gpu_util_pct=a.max_gpu_util, disk_MBps=a.max_disk_mbps, sustain_s=a.sustain_s
    )
    return MonitorHooks(
        out / STATE_DIR,
        lim,
        data_dir=DATA_DIR,
        preflight=not a.no_preflight,
        max_wait_h=a.max_wait_h,
        poll_s=a.poll_s,
        settle_s=a.settle_s,
        max_min_avail_GB=a.max_min_avail_gb,
        on_finished=lambda: write_status(out, steps),
    )


def cmd_plan(a, steps=None) -> int:
    out = rp.resolve_out(a.out)
    steps = _steps(a) if steps is None else steps
    L = rp.Launcher(out, _launcher_args(a))
    rows = plan_rows(out, steps, a)
    for sweep, r in rows:
        L.print_plan(sweep, r)
    p = plan_record(rows)
    from skewerjax_convergence import extraction as se

    t = p["totals"]
    print(
        f"campaign: {sum(1 for x in p['runs'] if x['action'] in ('compute', 'extend'))} run(s) to compute, "
        f"{sum(1 for x in p['runs'] if x['action'] == 'reuse')} reuse(s), {t['n_new']:,} skewers, disk "
        f"{rp._fmt_b(t['disk_bytes'])} ({rp._fmt_b(rp._free_bytes(out))} free on {out}), time {rp._fmt_s(t['wall_s'])}, "
        f"peak {t['peak_GB']:.1f} GB (RAM: {se.memory_available() / 1e9:.0f} GB available); nothing written"
    )
    return 0


def cmd_run(a, steps=None) -> int:
    out = rp.resolve_out(a.out)
    steps = _steps(a) if steps is None else steps
    state = out / STATE_DIR
    state.mkdir(parents=True, exist_ok=True)
    lock = open(state / "launcher.lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.seek(0)
        print(
            f"another campaign launcher holds {state / 'launcher.lock'} ({lock.read().strip()}): one at a time.", file=sys.stderr
        )
        return 2
    lock.seek(0)
    lock.truncate()
    lock.write(f"pid {os.getpid()} since {_now()}\n")
    lock.flush()
    hooks = _hooks(a, out, steps)
    L = rp.Launcher(out, _launcher_args(a), hooks=hooks)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, L._signal)
    try:
        if a.replan or not (state / "plan.json").exists():
            save_json(state / "plan.json", plan_record(plan_rows(out, steps, a)))
        todo = []
        for sweep, runs in steps:
            keep = []
            for cfg in runs:
                rec = pr.read_record(out / sweep / cfg.name)
                if memory_failed(rec) and not a.retry_memory:
                    hooks.log(
                        f"{sweep}/{cfg.name}: skipped, it failed for memory ({rec['environment'].get('diagnosis')}); --retry-memory redoes it"
                    )
                    continue
                keep.append(cfg)
            if keep:
                todo.append((sweep, keep))
        n_runs = sum(len(r) for _, r in todo)
        hooks.log(f"campaign launcher pid {os.getpid()}: {n_runs} run(s) in {len(todo)} step(s), out {out}")
        write_status(out, steps)
        status = 0
        for sweep, runs in todo:
            if L.stop:
                break
            s = L.run_sweep(sweep, runs)
            status = s if s and not status else status
            if s in (3, 130):
                break
        write_status(out, steps)
        if L.stop:
            hooks.log("stopped by a signal: the run in progress is recorded as interrupted; `run` again resumes it")
            hooks.set_current(state="stopped", stopped=_now())
            return 130
        left = [f"{s}/{c.name}" for s, c, d in run_dirs(out, steps) if pr.run_state(d) != "done"]
        hooks.log(f"campaign launcher: exit {status}; " + (f"not done: {', '.join(left)}" if left else "every run is done"))
        hooks.set_current(state="finished" if not left else "stopped", exit=status, not_done=left, finished=_now())
        return status
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def cmd_smoke(a) -> int:
    """The whole chain (the check before each run, the monitor, the child, the records, the status files) on a few
    TNG50-4 skewers with the campaign's options, into ``--out`` (a scratch folder)."""
    if not a.out:
        raise SystemExit("smoke: give --out, a scratch folder (not the campaign's)")
    if Path(a.out).expanduser().resolve() == default_out().resolve():
        raise SystemExit("smoke: --out must not be the campaign's folder")
    a.max_wait_h = min(a.max_wait_h, 0.25)
    a.replan = True
    return cmd_run(a, smoke_steps())


def cmd_pending(a, steps=None) -> int:
    """Print the number of runs left that did not fail for memory (``supervise.sh`` relaunches only for those)."""
    out = rp.resolve_out(a.out)
    steps = _steps(a) if steps is None else steps
    n = sum(1 for _, _, d in run_dirs(out, steps) if pr.run_state(d) != "done" and not memory_failed(pr.read_record(d)))
    print(n)
    return 0


def _steps(a) -> list:
    return smoke_steps() if getattr(a, "steps", "campaign") == "smoke" else campaign_steps()


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def cmd_status(a, steps=None) -> int:
    out = rp.resolve_out(a.out)
    steps = _steps(a) if steps is None else steps
    st = status_record(out, steps)
    for r in st["runs"]:
        wall = rp._fmt_s(r["wall_s"]) if r["wall_s"] else ""
        extra = r["diagnosis"] or ("FLAGGED: " + "; ".join(r["flags"] or []) if r["flagged"] else "")
        print(
            f"{r['sweep'] + '/' + r['name']:<30} {r['state']:<12} {wall:>9} computed {r['computed'] if r['computed'] is not None else '-':>8}  "
            f"peak {r['peak_rss_GB'] or 0:5.1f} GB  GPU {r['gpu_peak_MB'] or 0:6.0f} MB  {extra}"
        )
    cur = load_json(out / STATE_DIR / "current.json") or {}
    print()
    if cur and _alive(cur.get("launcher_pid")):
        if cur.get("state") == "running":
            el = time.time() - float(cur.get("t0", time.time()))
            print(
                f"running: {cur['sweep']}/{cur['run']} (pid {cur.get('pid')}) for {rp._fmt_s(el)} of ~{rp._fmt_s(cur.get('estimate_s') or float('nan'))}; "
                f"stage: {cur.get('stage')}; progress: {cur.get('progress') or '-'}"
            )
        elif cur.get("state") == "waiting":
            print(
                f"waiting for a quiet machine before {cur['sweep']}/{cur['run']} since {cur.get('waiting_since')} (runs.log says why)"
            )
        else:
            print(
                f"launcher alive (pid {cur['launcher_pid']}), {cur.get('state')}; last {cur.get('last')} ({cur.get('last_state')})"
            )
    else:
        print(f"no campaign launcher running (last state: {cur.get('state') or 'never started'})")
    try:
        print("\nlast lines of runs.log:\n" + "\n".join((out / STATE_DIR / "runs.log").read_text().splitlines()[-a.tail :]))
    except OSError:
        pass
    return 0


def cmd_check(a) -> int:
    """The environment, the GPU, the data, the output folder and the machine now; with ``--tiny``, a 2 x 2 TNG50-4 run on
    the GPU with the campaign's options in a temporary folder, read back (SkewerJAX-fake_spectra's ``tests/check.py``)."""
    from importlib import metadata

    from skewerjax.utils.paths import DATA_DIR

    ok = {}
    for pkg in ("skewerjax", "skewerjax-convergence", "jax", "jaxlib", "psutil", "nvidia-ml-py", "h5py"):
        try:
            print(f"  {pkg} {metadata.version(pkg)}")
            ok[f"installed: {pkg}"] = True
        except metadata.PackageNotFoundError:
            ok[f"installed: {pkg}"] = False
    gpu = M._GPU()
    ok["NVML sees the GPU (the monitor watches it)"] = gpu.available
    env = M.worker_env(gpu=True)
    env.pop("JAX_PLATFORMS", None)
    p = subprocess.run(
        [
            sys.executable,
            "-c",
            "from skewerjax import config as c; c.configure_parallel('gpu'); print([str(d) for d in c.devices('gpu')])",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    print(f"  JAX's GPU devices: {p.stdout.strip() or p.stderr.strip()[-300:]}")
    ok["JAX sees the GPU (configure_parallel('gpu'))"] = p.returncode == 0 and "cuda" in p.stdout.lower()
    for sim in ps.GPU_SIMULATIONS:
        ok[f"data: {sim} snapshot 25"] = (Path(DATA_DIR) / sim / "snapdir_025").is_dir()
    try:
        out = rp.resolve_out(a.out)
        ok[f"output allowed: {out}"] = True
        need = plan_record(plan_rows(out, campaign_steps(), a))["totals"]["disk_bytes"] * rp.DISK_MARGIN + a.reserve_gb * 1e9
        free = rp._free_bytes(out)
        print(f"  disk: the campaign needs {rp._fmt_b(need)} with the reserve, {rp._fmt_b(free)} free")
        ok["disk space for the campaign"] = free >= need
    except SystemExit as e:
        print(f"  {e}")
        ok["output allowed"] = False
    st = M.machine_state(M.Limits(min_avail_GB=a.max_min_avail_gb), device=M.data_device(DATA_DIR))
    print(
        f"  machine now: {'quiet' if st['quiet'] else 'NOT quiet: ' + '; '.join(st['blockers'])}; {st['avail_GB']:.0f} GB "
        f"available, others {st['others_cpu_cores']:.2f} cores, GPU {st['gpu']}"
    )
    if a.tiny:
        from skewerjax_convergence.store import load_run

        with tempfile.TemporaryDirectory(prefix="sjx_campaign_check_") as tmp:
            cfg = ps.GPU_BASE.replace(sim="TNG50-4", n=2)
            cmd = [sys.executable, "-m", "skewerjax_convergence.launcher", "--run", "tiny", "--sim", "TNG50-4", "--n", "2"]
            cmd += [
                "--points-cMpc",
                str(cfg.points_cMpc),
                "--opt",
                "frame=exact",
                "--device",
                "gpu",
                "--threads",
                str(cfg.threads),
            ]
            q = subprocess.run([*cmd, "--out", tmp], capture_output=True, text=True, timeout=900, env=env)
            good = q.returncode == 0
            if good:
                rec = pr.read_record(Path(tmp) / "single" / "tiny") or {}
                s = load_run(Path(tmp) / "single" / "tiny")
                print(f"  tiny run: {s.tau.shape}, devices {rec.get('devices')}, {rec.get('wall_s', 0):.0f} s")
                good = s.tau.shape[1] == 4 and any("cuda" in x.lower() for x in rec.get("devices", []))
            else:
                print(q.stdout[-1500:], q.stderr[-1500:])
            ok["a tiny run on the GPU, read back"] = good
    for k, v in ok.items():
        print(f"[{'OK' if v else 'FAIL'}] {k}")
    return 0 if all(ok.values()) else 1


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[3:10]),
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", help=f"the output folder (default $SKEWERJAX_CAMPAIGN_OUT or $SKEWERJAX_DATA/{OUT_NAME})")
    common.add_argument("--reserve-gb", type=float, default=10.0, help="free space [GB] to keep on the output disk")
    common.add_argument(
        "--steps", choices=("campaign", "smoke"), default="campaign", help="the campaign's runs or the smoke test's"
    )
    common.add_argument("--max-min-avail-gb", type=float, default=MAX_MIN_AVAIL_GB, help="the cap of the memory a run waits for")
    runp = argparse.ArgumentParser(add_help=False)
    d = M.Limits()
    runp.add_argument("--max-others-cores", type=float, default=d.others_cpu_cores, help="other processes' CPU, cores")
    runp.add_argument("--max-gpu-util", type=float, default=d.gpu_util_pct, help="the GPU's utilisation before a run, %%")
    runp.add_argument("--max-disk-mbps", type=float, default=d.disk_MBps, help="others' traffic on the data disk, MB/s")
    runp.add_argument("--sustain-s", type=float, default=d.sustain_s, help="seconds over a limit that make an interference")
    runp.add_argument("--max-wait-h", type=float, default=6.0, help="how long to wait for a quiet machine before stopping")
    runp.add_argument("--poll-s", type=float, default=60.0, help="how often to check while waiting")
    runp.add_argument("--settle-s", type=float, default=5.0, help="seconds after sync before the check")
    runp.add_argument("--no-preflight", action="store_true", help="do not wait for a quiet machine (the monitor still runs)")
    runp.add_argument("--retry-memory", action="store_true", help="redo the runs that failed for memory too")
    runp.add_argument("--replan", action="store_true", help="rewrite plan.json (the estimates the runs are compared with)")
    sub.add_parser("plan", parents=[common], help="the dry run of the campaign")
    p = sub.add_parser("check", parents=[common], help="the environment, the GPU, the data, the output, the machine now")
    p.add_argument("--tiny", action="store_true", help="also a 2 x 2 TNG50-4 run on the GPU in a temporary folder")
    sub.add_parser("run", parents=[common, runp], help="the campaign (resumable)")
    sub.add_parser("smoke", parents=[common, runp], help="the whole chain on a few TNG50-4 skewers, into --out")
    p = sub.add_parser("status", parents=[common], help="the runs, the one in progress, the last lines of runs.log")
    p.add_argument("--tail", type=int, default=8)
    sub.add_parser("pending", parents=[common], help="the number of runs left that did not fail for memory")
    return ap


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    if a.out is None and a.cmd != "smoke":
        a.out = str(default_out())
    return dict(plan=cmd_plan, check=cmd_check, run=cmd_run, smoke=cmd_smoke, status=cmd_status, pending=cmd_pending)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
