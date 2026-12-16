# Changelog

## 0.2.0 — 2026-12-16

A simple repository for the two convergence tests and the comparison with fake_spectra, laid out as SkewerJAX-core.

- **The GPU campaign.** The skewers of the notebooks come from one campaign (`sweeps.GPU_CAMPAIGN`,
  `scripts/run_campaign.py plan | check | smoke | run | status | pending`): `gpu_skewers` (TNG50-2 at 64² to 1024²) and
  `gpu_simulations_512` (TNG50-4, -3, -2 at 512², which is converged against 1024²). `monitor.py`, from
  SkewerJAX-fake_spectra, watches the machine around every run. The CPU resolution campaign of 0.1.0 and its sweeps are
  removed; `smoke` stays as the launcher's test.
- **fake_spectra on the same skewers.** `scripts/build_fake_spectra.sh` builds fake_spectra `bee01c8` (2026-12-12, the
  head of upstream pull request #77) into `external/builds/`, and `scripts/run_fake_spectra.py` runs it, resumably, with
  every option at its default on the 512² skewers of TNG50-2, on 0.5 km/s pixels averaged to 1 km/s. The result goes to
  the campaign's store as two datasets (preset `fake_spectra`), read back as the launcher's runs are. A pixel test on
  64² skewers covers 1, 0.5 and 0.25 km/s.
- **The statistics** (`convergence`), on SkewerJAX-stats' estimators: `run_statistics` streams a lattice from the store
  and measures P1D and P(k, μ) by order and by term; `cached_run_statistics` keeps them in `<out>/_statistics`;
  `compare_runs` gives every run against the reference, as measured (no error bars: one line of sight is no ensemble),
  also for runs on other pixels (`p1d_match`); `linear_power_cells` and `ratio_to_linear` divide P(k, μ) by CLASS's
  linear power. `target_mean_flux` rescales the τ of every line to the mean flux of DESI DR1 (the notebooks'
  `TARGET_MEAN_FLUX`; `--mean-flux` on the command line).
- **The notebooks**, rewritten on the campaign: `01_TNG_skewers` (was 17), `02_convergence_number_of_skewers` (was 20),
  `03_convergence_simulation_resolution` (was 21), and the new `04_differences_wrt_fake_spectra`. One figure per
  quantity for P1D and for P(k, μ). Every notebook saves its figures in `notebooks/figures/<notebook>/`, under the same
  names (`plotting.figure_name`; the README lists them). Notebooks 02 and 04 rescale τ to the DESI DR1 mean
  flux; 03 keeps it as simulated.
- **Installation**: `scripts/install.sh` does everything (the sibling repositories, the conda environment, fake_spectra,
  the kernel, the check); `classy` comes with `environment.yml`.
- **Checks**: `tests/check.py` (the install, a toy store, the campaign's data), `tests/test_basics.py`, and one workflow
  (`.github/workflows/ci.yml`: the pre-commit hooks of SkewerJAX-core, then both) replace the larger suite of 0.1.0.
- **Documentation**: the README, `docs/production.md` and `docs/store.md` rewritten around the above.

## 0.1.0 — 2026-11-23

First version of SkewerJAX-convergence, split from SkewerJAX at commit `92a5196` (2026-11-23), the single repository
that held the core, the summary statistics, the comparison with fake_spectra and the production runs.

**From SkewerJAX:**

- `scripts/production/` → the package `skewerjax_convergence`: `skewer_store.py` → `store`, `skewer_extraction.py` →
  `extraction`, `production_runs.py` → `runs`, `production_sweeps.py` → `sweeps` (with the quick campaign, `--sweep
  quick`: the four checks around a 32² TNG50-4 fiducial, minutes), `production_estimates.py` → `estimates` (calibrated
  on `CALIBRATION`, the original benchmark's measurements as constants, instead of reading `benchmarks/results`),
  `run_production.py` → `launcher` with `scripts/run_production.py` as its command line, `extract_skewers.py` →
  `extract` (`python -m skewerjax_convergence.extract`). No `sys.path` manipulation; the store's format, the datasets'
  hashes and the run records are unchanged, so the existing campaign reads back and its datasets are reused.
- `skewerjax/summary_stats/convergence.py` → `skewerjax_convergence.convergence`; `flux_statistics`,
  `lattice_convergence` and `binned_p1d` (the chain of an earlier notebook 17, unused) were dropped.
- `skewerjax/utils/plotting.py`: the figures of notebooks 17–21 → `skewerjax_convergence.plotting`, on SkewerJAX-core's
  style and SkewerJAX-stats' figures; the lattice-convergence figures (`plot_p1d_convergence`, ...) were dropped.
- `skewerjax/utils/paths.py`: `PRODUCTION_DIR` → `skewerjax_convergence.paths`.
- Notebooks 17–21, with a `QUICK` switch for the quick campaign.
- Tests: `tests/production/*` and the convergence tests, with package imports; the tests of the dropped functions were
  dropped; `tests/check.py`.
- Docs: `scripts/production/README.md` → `docs/production.md`, `STORE.md` → `docs/store.md`.
