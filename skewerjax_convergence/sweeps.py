"""The named sweeps of the launcher (``scripts/run_production.py --sweep NAME``, ``scripts/run_campaign.py``): the GPU
campaign of stored skewers that the convergence tests read (``docs/production.md``).

**The runs** (``GPU_BASE``): TNG50 snapshot 25, Lya + Si III 1206, along y, 1 km/s pixels, the default route (the exact
cell crossings, the integrated profile) in the exact light-cone frame with its a(s) table every 0.03 cMpc, float32, the
tau sum on the GPU, 32 threads for the pass.

* ``gpu_skewers``: TNG50-2 at 64^2, 128^2, 256^2, 512^2, 1024^2, one dataset (each lattice extends the one before): the
  number of skewers (notebook 02);
* ``gpu_simulations_512``: TNG50-4, TNG50-3, TNG50-2 at 512^2 (``GPU_SIMULATIONS_N``; TNG50-2 is the dataset of
  ``gpu_skewers/n_0512``, a reuse): the simulation's resolution (notebook 03); 512^2 is converged
  against 1024^2 in notebook 02;
* ``GPU_CAMPAIGN``: the order of the campaign, cheap and foundational first: TNG50-4 and TNG50-3 at 512^2, then
  ``gpu_skewers`` ascending, then ``gpu_simulations_512/TNG50-2``;
* ``smoke``: TNG50-4, 2^2 then 4^2 skewers (the second extends the first's dataset) and one 4^2 run of the sampled route,
  8 km/s pixels, on the CPU: a test of the launcher in about a minute.
"""

from __future__ import annotations

from skewerjax_convergence.runs import RunConfig

FIDUCIAL = RunConfig(  # the base of every run: the default route in the exact frame, its a(s) table every 0.05 cMpc
    name="fiducial",
    sim="TNG50-2",
    snap=25,
    n=128,
    axis=2,
    dv_kms=1.0,
    points_cMpc=0.05,
    options={"frame": "exact"},
    precision="float32",
    device="cpu",
)
SAMPLED = {"frame": "exact", "pieces": "segments"}  # the options of the sampled route (the dual segments of the points)
GPU_BASE = FIDUCIAL.replace(points_cMpc=0.03, device="gpu", threads=32)  # the GPU campaign (module docstring)
GPU_SKEWERS_N = (64, 128, 256, 512, 1024)
GPU_SIMULATIONS = ("TNG50-4", "TNG50-3", "TNG50-2")
GPU_SIMULATIONS_N = 512  # the skewers per axis of the simulations' sweep (converged: notebook 02)
GPU_CAMPAIGN = (  # (sweep, the runs of this step, None: all), in the order they run
    ("gpu_simulations_512", ("TNG50-4", "TNG50-3")),
    ("gpu_skewers", None),
    ("gpu_simulations_512", ("TNG50-2",)),
)


def gpu_skewers() -> list:
    return [GPU_BASE.replace(name=f"n_{n:04d}", n=n) for n in GPU_SKEWERS_N]


def gpu_simulations_512() -> list:
    return [GPU_BASE.replace(name=s, sim=s, n=GPU_SIMULATIONS_N) for s in GPU_SIMULATIONS]


def smoke() -> list:
    base = FIDUCIAL.replace(sim="TNG50-4", dv_kms=8.0, tile=8)
    return [base.replace(name=f"n_{n:04d}", n=n) for n in (2, 4)] + [
        base.replace(name="dx_0p5cMpc", n=4, points_cMpc=0.5, options=dict(SAMPLED))
    ]


SWEEPS = {  # name: (the runs, the field the sweep varies, description)
    "gpu_skewers": (gpu_skewers, "n", "GPU campaign: TNG50-2 at 64^2 to 1024^2, one dataset (dx 0.03 cMpc, GPU)"),
    "gpu_simulations_512": (gpu_simulations_512, "sim", "GPU campaign: TNG50-4, -3, -2 at 512^2 (dx 0.03 cMpc, GPU)"),
    "smoke": (smoke, "n", "a test of the launcher on TNG50-4 (2^2, 4^2 skewers, one sampled run; 8 km/s, CPU)"),
}


def sweep_runs(name: str, overrides: dict | None = None) -> list:
    """The runs of the sweep ``name`` (``SWEEPS``), every field of ``overrides`` (e.g. {"device": "cpu"}) applied to each
    (the varied field of the sweep cannot be overridden)."""
    if name not in SWEEPS:
        raise ValueError(f"unknown sweep {name!r}; the sweeps: {sorted(SWEEPS)}.")
    make, varied, _ = SWEEPS[name]
    overrides = dict(overrides or {})
    if varied in overrides:
        raise ValueError(f"the sweep {name!r} varies {varied!r}: it cannot be overridden.")
    runs = [r.replace(**overrides) if overrides else r for r in make()]
    names = [r.name for r in runs]
    if len(set(names)) != len(names):
        raise RuntimeError(f"the sweep {name!r} has duplicate run names: {names}")
    return [r.validate() for r in runs]
