"""The cost of a production run before it starts: its disk size, wall time and peak memory (``scripts/run_production.py
--dry-run``; ``docs/production.md``, "Estimates"). Nothing here runs SkewerJAX's engine: the times come from the
measurements in ``CALIBRATION``, the memory from the pass's memory model of ``extraction``, the disk from the store's
format.

**Disk** (exact up to the HDF5 overhead): every skewer stores ``tau`` of every line as float32 over N_pix pixels, its
indices (2 int32) and its position (3 float64), so n^2 (4 n_lines N_pix + 32) bytes, plus ~0.1 MB per batch file
(HDF5 headers, attributes, chunk index) and the JSON records.

**Wall time** of the default streaming route (``pieces`` "crossings"; "chords" for the "matched" preset), from the
scaling measurements of ``CALIBRATION`` (cold page cache, float32, the CPU as two JAX devices):

* TNG50-2 at 1 km/s: the measured totals of the entry ("SkewerJAX default, CPU" / "GPU", "SkewerJAX matched, CPU")
  at 4^2, 16^2, 32^2, 64^2, 128^2 and 256^2 skewers, interpolated linearly in log(number of skewers) (beyond 256^2:
  extrapolated linearly in the number of skewers from the last two points; below 4^2: the 4^2 value);
* the pixel width: only the tau stage depends on it; its ratio to 1 km/s at 128^2 (block C1: 1, 2, 4, 8, 16 km/s) is
  interpolated in log(dv) and applied to the tau stage of the interpolated total (the tau stage's share of the total at
  the nearest record);
* another simulation: the TNG50-2 estimate times the ratio of that simulation's measured total at 128^2 to TNG50-2's
  (TNG50-3, TNG50-4 at 128^2; a simulation without records: the ratio of its number of cells, an assumption);
* plus the compilation (the record's ``jit_s`` nearest in skewers: each run is a fresh process), plus one extra pass per
  extra pass over the snapshot when the memory model splits the run (``extraction.pass_size``);
* float64: the tau stage doubled (an assumption, not measured).

Pixels finer than the records (below 1 km/s): the tau stage at 1 km/s times 1 / dv (the evaluations grow as the pixels
in the windows; rough).

The sampled route (``pieces="segments"``): per pass the gather selection (``SAMPLED_SELECT_S``, one read of the snapshot,
scaled by the number of cells, plus ``SAMPLED_S_PER_CELL`` per selected cell), plus ``SAMPLED_S_PER_PIECE`` per piece (the
dual-segment pieces, their contributions and tau; a skewer's pieces ~ its points + its cell crossings); calibrated on
one tile of TNG50-2. Rough.

Every estimate is calibrated, run after run, by the finished runs of the same route (``launcher.calibration``:
the median of measured / estimated).

**Peak memory**: ``extraction.pass_memory`` (5.7 GB + 92 B per cell within reach + the pass's tau), the model that
splits a run into passes; against SkewerJAX-fake_spectra's measurements (its notebook 4) it is conservative (TNG50-2:
37 GB modelled / 29.8 GB measured at 128^2, 68 / 65.7 GB at 256^2). The sampled route: ``SAMPLED_BASE_BYTES`` + per
selected cell (``sampled_cells``: within 2.5 h + ds / 2 of a point) + per point."""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path

HDF5_BATCH_OVERHEAD = 1e5  # bytes per batch file (headers, attributes, chunk index), measured on TNG50-4 batches ~ 3e4
ENTRIES = {
    ("default", "cpu"): "SkewerJAX default, CPU",
    ("default", "gpu"): "SkewerJAX default, GPU",
    ("matched", "cpu"): "SkewerJAX matched, CPU",
    ("matched", "gpu"): "SkewerJAX matched, CPU",
}
NBINS_1KMS = {"TNG50-2": 3961, "TNG50-3": 3961, "TNG50-4": 3961}  # pixels of 1 km/s over one box at z = 3 (the records)
N_GAS = {"TNG50-2": 1205098922, "TNG50-3": 152305397, "TNG50-4": 19250411}  # the records' snapshots (snapshot 25)
BOX_CMPC = 51.67  # TNG50's box (35 cMpc/h), when no header can be read
U_KMS_PER_CMPC = 76.6  # aH at z = 3 [km/s per cMpc], when no header can be read
# The sampled route (``pieces="segments"``), measured on TNG50-2 (stem 20261121_1641): the gather selection reads the
# snapshot once per pass; the pieces and contributions cost per sampling point
# (one tile of 1,024 skewers at 0.01 cMpc, 5,168 points per skewer: the selection 83 s for 18.8 M cells, the pieces 31 s,
# tau 202 s with the compilation): ~27 us per piece, the pieces of a skewer ~ its points + its cell crossings
SAMPLED_SELECT_S = 85.0  # per pass: the snapshot read and the prefilter
SAMPLED_S_PER_CELL = 1.0e-6  # per selected cell: the rows read and the gas physics
SAMPLED_S_PER_PIECE = 27e-6
SAMPLED_CROSSINGS = 1200.0  # cell crossings per TNG50-2 skewer (C2's pieces at coarse spacing); x (n_gas / TNG50-2)^(1/3)


CALIBRATION = {  # fmt: skip
    "TNG50-2_n128_dv1-2-4-8-16": dict(
        sim="TNG50-2",
        n_skewers=16384,
        jit_s=99.193302,
        grids={"1": 1.00013785, "2": 2.00078083, "4": 4.00156165, "8": 8.0031233, "16": 16.0386479},
        entries={
            "SkewerJAX default, CPU|1": (134.605056, 58.3716495),
            "SkewerJAX default, GPU|1": (105.109285, 28.5962029),
            "SkewerJAX matched, CPU|1": (180.07847, 103.007154),
            "SkewerJAX default, CPU|2": (118.519112, 41.794576),
            "SkewerJAX default, GPU|2": (103.137769, 26.5632582),
            "SkewerJAX default, CPU|4": (109.660684, 33.527588),
            "SkewerJAX default, GPU|4": (102.213821, 24.1198217),
            "SkewerJAX default, CPU|8": (104.855958, 28.6495972),
            "SkewerJAX default, GPU|8": (101.15915, 22.0174687),
            "SkewerJAX default, CPU|16": (102.702294, 24.9000172),
            "SkewerJAX default, GPU|16": (100.242213, 20.2371481),
        },
    ),
    "TNG50-2_n16_dv1": dict(
        sim="TNG50-2",
        n_skewers=256,
        jit_s=25.9620156,
        grids={"1": 1.00013785},
        entries={
            "SkewerJAX default, CPU|1": (45.4336597, 1.15027997),
            "SkewerJAX default, GPU|1": (44.5270562, 0.223409358),
            "SkewerJAX matched, CPU|1": (46.6458161, 2.34645168),
        },
    ),
    "TNG50-2_n256_dv1": dict(
        sim="TNG50-2",
        n_skewers=65536,
        jit_s=31.1928932,
        grids={"1": 1.00013785},
        entries={
            "SkewerJAX default, CPU|1": (385.455312, 239.89957),
            "SkewerJAX default, GPU|1": (272.99764, 127.339674),
            "SkewerJAX matched, CPU|1": (562.011142, 414.39711),
        },
    ),
    "TNG50-2_n32_dv1": dict(
        sim="TNG50-2",
        n_skewers=1024,
        jit_s=30.9993578,
        grids={"1": 1.00013785},
        entries={
            "SkewerJAX default, CPU|1": (58.7608942, 3.49610557),
            "SkewerJAX default, GPU|1": (56.1192183, 0.848214401),
            "SkewerJAX matched, CPU|1": (61.6355278, 6.46032078),
        },
    ),
    "TNG50-2_n4_dv1": dict(
        sim="TNG50-2",
        n_skewers=16,
        jit_s=17.4515769,
        grids={"1": 1.00013785},
        entries={
            "SkewerJAX default, CPU|1": (25.7108393, 0.223691802),
            "SkewerJAX default, GPU|1": (25.5459563, 0.056172771),
            "SkewerJAX matched, CPU|1": (26.1026219, 0.202244012),
        },
    ),
    "TNG50-2_n64_dv1": dict(
        sim="TNG50-2",
        n_skewers=4096,
        jit_s=31.1128825,
        grids={"1": 1.00013785},
        entries={
            "SkewerJAX default, CPU|1": (69.1047778, 13.0278968),
            "SkewerJAX default, GPU|1": (60.1647946, 4.83761056),
            "SkewerJAX matched, CPU|1": (80.7300894, 25.4130113),
        },
    ),
    "TNG50-3_n128_dv1": dict(
        sim="TNG50-3",
        n_skewers=16384,
        jit_s=31.0906121,
        grids={"1": 1.00013785},
        entries={
            "SkewerJAX default, CPU|1": (51.0189076, 34.6077797),
            "SkewerJAX default, GPU|1": (30.7498041, 14.4011832),
            "SkewerJAX matched, CPU|1": (76.564297, 60.3087505),
        },
    ),
    "TNG50-4_n128_dv1": dict(
        sim="TNG50-4",
        n_skewers=16384,
        jit_s=31.2347571,
        grids={"1": 1.00013785},
        entries={
            "SkewerJAX default, CPU|1": (25.2716951, 21.629278),
            "SkewerJAX default, GPU|1": (10.4103309, 6.77484341),
            "SkewerJAX matched, CPU|1": (42.4334323, 38.9810569),
        },
    ),
}
"""The scaling benchmark's measurements of the SkewerJAX entries (SkewerJAX at commit ``92a5196``, 2026-11-10; i9-13900KF,
32 threads, RTX 3060; cold, float32, Lya + Si III, TNG snapshot 25): per point, the simulation, the skewers, the
compilation (``jit_s``), the pixel grids {label: dv [km/s]} and, per "entry|grid", (total [s], tau stage [s])."""


@cache
def load_records(records_dir=None) -> dict:
    """The scaling measurements as records ({id: record}, the fields this model reads): ``CALIBRATION``, unless
    ``records_dir`` names a folder of scaling records (``<records_dir>/scaling/*.json``, the original benchmark's format)."""
    if records_dir is not None:
        out = {}
        for p in sorted((Path(records_dir) / "scaling").glob("*.json")):
            try:
                r = json.loads(p.read_text())
                out[r.get("id", p.stem)] = r
            except (OSError, json.JSONDecodeError):
                continue
        return out
    return {
        k: dict(
            id=k,
            config=dict(sim=c["sim"], n_skewers=c["n_skewers"]),
            jit_s=c["jit_s"],
            grids={g: dict(dv_kms=dv) for g, dv in c["grids"].items()},
            entries={e: dict(total=t, stages=dict(tau=tau)) for e, (t, tau) in c["entries"].items()},
        )
        for k, c in CALIBRATION.items()
    }


def _interp(x, xs, ys, log_x=True):
    """Linear interpolation of ``ys`` at ``x`` over increasing ``xs`` (in log x by default); constant below, linear in x
    (not log) from the last two points above."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        if len(xs) < 2:
            return ys[-1]
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return ys[-1] + slope * (x - xs[-1])
    f = (lambda v: math.log(v)) if log_x else (lambda v: v)
    for i in range(1, len(xs)):
        if x <= xs[i]:
            t = (f(x) - f(xs[i - 1])) / (f(xs[i]) - f(xs[i - 1]))
            return ys[i - 1] + t * (ys[i] - ys[i - 1])
    return ys[-1]


def _sim_points(records: dict, sim: str, entry: str) -> list:
    """[(n_skewers, total_s, tau_s, jit_s)] of the 1 km/s grid of ``sim`` for ``entry``, by number of skewers."""
    pts = []
    for r in records.values():
        c = r.get("config", {})
        if c.get("sim") != sim or "grids" not in r:
            continue
        g = next((k for k, v in r["grids"].items() if abs(float(v["dv_kms"]) - 1.0) < 0.01), None)
        e = r.get("entries", {}).get(f"{entry}|{g}") if g is not None else None
        if e is None:
            continue
        pts.append((int(c["n_skewers"]), float(e["total"]), float(e["stages"]["tau"]), float(r.get("jit_s", 0.0))))
    return sorted(pts)


def _dv_ratio(records: dict, entry: str, dv: float) -> float:
    """The tau stage at ``dv`` over the tau stage at 1 km/s, from the 128^2 TNG50-2 record of block C1."""
    r = records.get("TNG50-2_n128_dv1-2-4-8-16")
    if r is None:
        return 1.0
    pts = []
    for g, v in r["grids"].items():
        e = r["entries"].get(f"{entry}|{g}")
        if e is not None:
            pts.append((float(v["dv_kms"]), float(e["stages"]["tau"])))
    pts.sort()
    if len(pts) < 2:
        return 1.0
    t1 = _interp(1.0, [p[0] for p in pts], [p[1] for p in pts])
    if dv < pts[0][0]:  # finer than the records: the evaluations grow as the pixels in the windows, ~ 1 / dv (rough)
        return pts[0][1] / t1 * (pts[0][0] / dv)
    return _interp(dv, [p[0] for p in pts], [p[1] for p in pts]) / t1


def streaming_time(
    sim: str, n_skewers: int, dv_kms: float, *, mode="default", device="cpu", precision="float32", records=None
) -> dict:
    """The estimated wall time [s] of one pass of the streaming route (module docstring): dict(total_s, compute_s,
    tau_s, pass_s, jit_s, basis)."""
    records = load_records() if records is None else records
    entry = ENTRIES.get((mode, device), ENTRIES[("default", "cpu")])
    base = _sim_points(records, "TNG50-2", entry)
    if not base:
        return dict(
            total_s=float("nan"),
            compute_s=float("nan"),
            tau_s=float("nan"),
            pass_s=float("nan"),
            jit_s=30.0,
            basis="no benchmark records found",
        )
    xs = [p[0] for p in base]
    total = _interp(n_skewers, xs, [p[1] for p in base])
    tau1 = _interp(n_skewers, xs, [p[2] for p in base])
    jit = base[min(range(len(xs)), key=lambda i: abs(math.log(xs[i]) - math.log(max(n_skewers, 1))))][3]
    tau = tau1 * _dv_ratio(records, entry, dv_kms)
    basis = f"TNG50-2 '{entry}' records at {xs[0]}-{xs[-1]} skewers (log-interpolated), the tau stage scaled to {dv_kms:g} km/s"
    if dv_kms < 1.0:
        basis += " (below 1 km/s as 1 / dv: rough)"
    scale = 1.0
    if sim != "TNG50-2":
        own = {p[0]: p[1] for p in _sim_points(records, sim, entry)}
        ref = {p[0]: p[1] for p in base}
        common = sorted(set(own) & set(ref))
        if common:
            n0 = common[-1]
            scale = own[n0] / ref[n0]
            basis += f"; x {scale:.3f} = {sim} / TNG50-2 at {n0} skewers"
        else:
            scale = N_GAS.get(sim, N_GAS["TNG50-2"]) / N_GAS["TNG50-2"]
            basis += f"; x {scale:.3f} = the ratio of cells (no {sim} record: an assumption)"
    pass_s = max(total - tau1, 0.0)
    if precision == "float64":
        tau *= 2.0
        basis += "; tau doubled for float64 (not measured)"
    compute = scale * (pass_s + tau)
    return dict(total_s=compute + jit, compute_s=compute, tau_s=scale * tau, pass_s=scale * pass_s, jit_s=jit, basis=basis)


def sampled_time(
    sim: str, n_skewers: int, points_per_skewer: int, cells_per_pass: float = 0.0, *, precision="float32", records=None
) -> dict:
    """The estimated wall time [s] of the sampled route (module docstring): dict(total_s (one pass), compute_s, tau_s,
    pass_s (the selection of one pass), jit_s, basis). Rough: calibrated on one tile of TNG50-2 (``SAMPLED_*``), then by
    the finished runs (``launcher.calibration``)."""
    st = streaming_time(sim, max(n_skewers, 1), 1.0, records=records, precision=precision)
    ratio = N_GAS.get(sim, N_GAS["TNG50-2"]) / N_GAS["TNG50-2"]
    sel = ratio * SAMPLED_SELECT_S + SAMPLED_S_PER_CELL * float(cells_per_pass)
    pieces = points_per_skewer + SAMPLED_CROSSINGS * ratio ** (1 / 3)
    tau = n_skewers * pieces * SAMPLED_S_PER_PIECE * (2.0 if precision == "float64" else 1.0)
    compute = sel + tau
    basis = (
        f"sampled route: per pass the selection ({ratio * SAMPLED_SELECT_S:.0f} s + {SAMPLED_S_PER_CELL * 1e6:.0f} us per selected "
        f"cell), then {SAMPLED_S_PER_PIECE * 1e6:.0f} us per piece (~{pieces:.0f} per skewer: the points + the crossings); "
        "calibrated on one 1,024-skewer tile of TNG50-2 at 0.01 cMpc: rough"
    )
    return dict(total_s=compute + st["jit_s"], compute_s=compute, tau_s=tau, pass_s=sel, jit_s=st["jit_s"], basis=basis)


def disk_bytes(n_skewers: int, n_lines: int, n_pix: int, tile: int) -> float:
    """The bytes a run writes: tau float32, the indices and positions of every skewer, the batch overhead, the JSON."""
    batches = max(1, math.ceil(n_skewers / max(int(tile), 1)))
    return n_skewers * (4.0 * n_lines * n_pix + 32.0) + batches * HDF5_BATCH_OVERHEAD + 2e5


def n_pix_estimate(sim: str, dv_kms: float | None, n_pix: int | None) -> int:
    """The pixels of a run without reading its snapshot (the records' grid at 1 km/s scaled by dv; the exact value comes
    from ``extraction.dataset_options`` when the header is read)."""
    if n_pix:
        return int(n_pix)
    return max(2, int(NBINS_1KMS.get(sim, 3961) / float(dv_kms or 1.0)))
