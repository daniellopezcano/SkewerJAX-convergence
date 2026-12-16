#!/usr/bin/env python
"""The quick check of SkewerJAX-convergence (about 25 s with the campaign's data, 15 s without; exit status 1 on any
failure):

1. **install**: the dependencies import, with their versions: SkewerJAX-core (``skewerjax``), SkewerJAX-stats
   (``skewerjax_stats``) and this package; JAX's devices (a GPU is optional: it is needed only to compute new skewers);
   CLASS's ``classy`` (P_lin of notebooks 02 to 04) and the campaign monitor's ``psutil`` / ``pynvml`` are reported,
   not required;
2. **toy**: the chain of the notebooks on a toy store (``toy.py``): the 4 x 4 and 8 x 8 lattices written and read back
   (nested), the statistics of a run (``run_statistics``) and its comparison with itself (every difference 0);
3. **data**: the TNG50 snapshots in ``$SKEWERJAX_DATA`` and the GPU campaign in ``$SKEWERJAX_CAMPAIGN``: every run of its
   sweeps done, and its 64 x 64 sub-lattice read back with a finite tau; the same for fake_spectra's run (notebook 04)
   when it is there. Skipped (not failed) without the data. fake_spectra's build (``scripts/build_fake_spectra.sh``) is
   reported in step 1, not required.

    python tests/check.py
"""

import importlib
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parent))
REQUIRED = ("jax", "numpy", "scipy", "matplotlib", "h5py", "skewerjax", "skewerjax_stats", "skewerjax_convergence")
OPTIONAL = {
    "classy": "CLASS: P_lin in notebooks 02 to 04",
    "psutil": "the campaign monitor",
    "pynvml": "the campaign monitor's GPU",
}


def report(checks: dict) -> bool:
    for k, ok in checks.items():
        print(f"[{'OK' if ok else 'FAIL'}]   {k}")
    return all(checks.values())


def _version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    mod = importlib.import_module(name)
    v = getattr(mod, "__version__", "")
    if not v:
        try:
            v = version(name.replace("_", "-"))
        except PackageNotFoundError:
            v = ""
    return f"{v} ({Path(mod.__file__).parent})" if name.startswith("skewerjax") else v


def check_install() -> bool:
    ok = True
    for name in REQUIRED:
        try:
            print(f"[OK]     {name} {_version(name)}")
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL]   {name}: {type(e).__name__}: {e}")
            ok = False
    for name, what in OPTIONAL.items():
        try:
            importlib.import_module(name)
            print(f"[OK]     {name} ({what})")
        except Exception:  # noqa: BLE001
            print(f"[absent] {name}: needed for {what}")
    try:  # fake_spectra's build in external/builds/ (scripts/run_fake_spectra.py): reported, not required
        from skewerjax_convergence.fake_spectra import FS_VERSION, build_info, spectra_class

        spectra_class()
        info = build_info()
        print(f"[OK]     fake_spectra {FS_VERSION} built {info['built']} (OpenMP {info['openmp']}): scripts/run_fake_spectra.py")
    except Exception as e:  # noqa: BLE001
        print(f"[absent] fake_spectra: needed only to compute its skewers ({type(e).__name__}: {e})")
    if ok:
        import jax

        print(
            f"[OK]     JAX devices: {', '.join(sorted({d.platform for d in jax.devices()}))} (JAX_PLATFORMS={os.environ['JAX_PLATFORMS']})"
        )
    return ok


def check_toy() -> bool:
    import numpy as np

    from skewerjax_convergence import store
    from skewerjax_convergence.convergence import StatsSettings, compare_runs, run_statistics

    from toy import extract_toy, toy_config

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="sjx_check_") as root:
        ds = store.SkewerDataset.create(root, toy_config())
        compute = extract_toy(ds, [4, 8])
        tau = ds.load(8).tau
        S = StatsSettings.for_sweep(ds.config["snapshot"]["box_cMpc"], [8], n_los_3d=tau.shape[-1], dlogk_mu=None)
        st = run_statistics(ds, 8, S)
    cmp = compare_runs(st, st)
    T = np.exp(-tau.astype(np.float64))
    print(f"toy: 8 x 8 skewers, {tau.shape[-1]} pixels, in {time.perf_counter() - t0:.0f} s")
    return report(
        {
            "toy: doubling 4 x 4 to 8 x 8 computed only the new skewers": compute.skewers == 64,
            "toy: the mean transmission of the run": bool(np.allclose(st["mean_flux"][:2], T.mean(axis=(1, 2)), rtol=1e-6)),
            "toy: P1D and P(k, mu) of the total measured": bool(
                np.any(np.isfinite(st["P_mu"]["total"])) and np.any(st["p1d"]["total"] > 0)
            ),
            "toy: a run against itself differs by 0": bool(np.all(np.asarray(cmp["mean_flux"]["rel"], float) == 0)),
        }
    )


def check_data() -> bool:
    import numpy as np
    from skewerjax.utils.paths import DATA_DIR

    from skewerjax_convergence import runs as pr
    from skewerjax_convergence.campaign import campaign_steps
    from skewerjax_convergence.paths import CAMPAIGN_DIR
    from skewerjax_convergence.store import load_run

    snaps = {s: (DATA_DIR / s / "snapdir_025").is_dir() for s in ("TNG50-4", "TNG50-3", "TNG50-2")}
    print(
        "snapshots: "
        + ", ".join(f"{s} {'found' if ok else 'absent'}" for s, ok in snaps.items())
        + f" ({DATA_DIR}, $SKEWERJAX_DATA)"
    )
    if not (CAMPAIGN_DIR / "store").is_dir():
        print(
            f"[skip]   no GPU campaign in {CAMPAIGN_DIR} ($SKEWERJAX_CAMPAIGN): the notebooks need it (python scripts/run_campaign.py run)"
        )
        return True
    checks = {}
    seen = set()
    for sweep, runs in campaign_steps():
        for cfg in runs:
            if (sweep, cfg.name) in seen:
                continue
            seen.add((sweep, cfg.name))
            d = CAMPAIGN_DIR / sweep / cfg.name
            state = pr.run_state(d)
            ok = state == "done"
            if ok:
                st = load_run(d, n_per_axis=min(64, cfg.n))
                ok = st.tau.shape[1] == min(64, cfg.n) ** 2 and bool(np.isfinite(st.tau).all())
            checks[f"campaign: {sweep}/{cfg.name} ({cfg.sim}, {cfg.n}^2) {state}, read back"] = ok
    from skewerjax_convergence.fake_spectra import FS_SWEEP, REFERENCE

    d = CAMPAIGN_DIR / FS_SWEEP / REFERENCE[1]  # fake_spectra on the skewers of the target run (notebook 04): reported if there
    if (d / "run.json").exists():
        state = pr.run_state(d)
        ok = state == "done"
        if ok:
            st = load_run(d, n_per_axis=64)
            ok = st.tau.shape[1] == 64**2 and bool(np.isfinite(st.tau).all())
        checks[f"campaign: {FS_SWEEP}/{REFERENCE[1]} (fake_spectra) {state}, read back"] = ok
    else:
        print(f"[skip]   no fake_spectra run in {d} (scripts/run_fake_spectra.py run): notebook 04 needs it")
    return report(checks)


def main() -> int:
    ok = check_install()
    ok = ok and check_toy()
    ok = ok and check_data()
    print("check: PASS" if ok else "check: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
