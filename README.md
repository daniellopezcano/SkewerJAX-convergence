# SkewerJAX-convergence

SkewerJAX-convergence tests how the summary statistics of the Lyman-α forest and of Si III 1206, computed with
SkewerJAX from IllustrisTNG snapshots, converge with the two numerical choices that set the cost of a production run,
**the number of skewers** and **the resolution of the simulation**, and how far they are from those of
**fake_spectra** (S. Bird, https://github.com/sbird/fake_spectra), the reference code, on the same skewers.

The skewers are computed once and kept on disk in a **skewer store**: the optical depth τ of nested N × N lattices of
axis-aligned skewers, where doubling N reuses every skewer already stored. The notebooks read them back and compare
every run with a reference, with the statistics of SkewerJAX-stats: P1D and P(k, μ), total and split into the Lyα and Si
III autos and their cross.

| test | runs (TNG50 snapshot 25, z = 3, along y, 1 km/s pixels) | mean flux | notebook |
|---|---|---|---|
| the number of skewers | TNG50-2 at 64², 128², 256², 512² against 1024² | DESI DR1 | `02_convergence_number_of_skewers` |
| the simulation's resolution | TNG50-4 and TNG50-3 against TNG50-2, all at 512² skewers | as simulated | `03_convergence_simulation_resolution` |
| the code | fake_spectra (`bee01c8`) against SkewerJAX on the TNG50-2 512² skewers | DESI DR1 | `04_differences_wrt_fake_spectra` |

Each of these notebooks has one switch for the mean flux, `TARGET_MEAN_FLUX`: `"DESI DR1"` rescales the τ of every line
to the mean flux measured by DESI, `None` keeps τ as computed.

## Quick start

```bash
git clone https://github.com/daniellopezcano/SkewerJAX-convergence.git
cd SkewerJAX-convergence
bash scripts/install.sh                                # everything, once (a few minutes; Installation)
conda activate sjx-convergence
export SKEWERJAX_CAMPAIGN=/path/to/SKEWERS_convergence # where the skewers are (The data)
python tests/check.py                                  # the install and the data are ready
cd notebooks && jupyter lab                            # start with 01_TNG_skewers
```

The notebooks read skewers that are already computed, so they need **the data** of the GPU campaign (below): copy it, or
compute it from the snapshots. The install itself is checked without data.

## Installation

Linux, conda, git, `make`, and a C and C++ compiler with OpenMP (`gcc`, `g++`). SkewerJAX-core and SkewerJAX-stats live
next to this repository (`../SkewerJAX-core`, `../SkewerJAX-stats`). One command does everything and can be run again:

```bash
bash scripts/install.sh                    # --env NAME: another environment name; --no-fake-spectra: without it
```

It clones the two siblings when they are missing, creates the conda environment `sjx-convergence`, builds fake_spectra,
registers the notebooks' kernel and runs `tests/check.py`. The same by hand, from the repository root:

```bash
git clone https://github.com/daniellopezcano/SkewerJAX-core.git ../SkewerJAX-core
git clone https://github.com/daniellopezcano/SkewerJAX-stats.git ../SkewerJAX-stats
conda env create -f environment.yml        # the environment sjx-convergence: the three repositories, editable
conda activate sjx-convergence
python -m ipykernel install --user --name sjx-convergence --display-name sjx-convergence   # the notebooks' kernel
bash scripts/build_fake_spectra.sh         # fake_spectra, only to compute its skewers
python tests/check.py
```

- `environment.yml` pins the versions SkewerJAX is validated with (Python 3.11, JAX 0.6.2 with the CUDA 12 plugin). JAX
  runs on the CPU unless `JAX_PLATFORMS=cuda,cpu`; a GPU is needed only to compute new skewers.
- **CLASS** gives the linear power spectrum that divides P(k, μ) in notebooks 02 to 04. Its Python wrapper `classy` is
  in `environment.yml` and is compiled on installation.
- **fake_spectra** is needed only to compute its skewers: notebook 04 reads them from the campaign. It is built from
  source at the commit `bee01c8` (2026-12-12, the head of upstream pull request #77, SkewerJAX-fake_spectra's default
  version) into `external/builds/fs_bee01c8/`; nothing is installed into the environment.
- Without conda, in a Python 3.11 environment (JAX on the CPU; add `"jax[cuda12]==0.6.2"` for NVIDIA GPUs):
  `pip install -e ../SkewerJAX-core -e ../SkewerJAX-stats -e ".[dev,notebooks,class]"`.

## The data

| sweep | runs | skewers computed | wall time | disk |
|---|---|---:|---:|---:|
| `gpu_skewers` | TNG50-2 at 64², 128², 256², 512², 1024² (one dataset, each lattice extends the one before) | 1,048,576 | 69 min (GPU) | 33 GB |
| `gpu_simulations_512` | TNG50-4, TNG50-3 at 512²; TNG50-2 reuses `gpu_skewers/n_0512` | 524,288 | 4.7 min (GPU) | 16 GB |
| `fake_spectra_512` | fake_spectra on the skewers of `gpu_simulations_512/TNG50-2`, and its pixel test at 64² | 262,144 | 110 min (CPU, 32 threads) | 25 GB |

They live in one folder outside the repository, `$SKEWERJAX_CAMPAIGN` (default `/home/STORAGE/SKEWERS_convergence`).

**Copy it** (72 GB with the cached statistics; its paths are relative, so it works from any place) and set
`SKEWERJAX_CAMPAIGN`. Nothing else is needed: no snapshots, no GPU, no fake_spectra.

**Or compute it** from snapshot 25 of TNG50-2, -3 and -4 (350, 44 and 5 GB, https://www.tng-project.org/data) in
`$SKEWERJAX_DATA/TNG50-2/snapdir_025/`, and so on. Every command is resumable:

```bash
python scripts/run_campaign.py check                          # the environment, the GPU, the snapshots, the output
python scripts/run_campaign.py run                            # gpu_skewers and gpu_simulations_512
python scripts/run_fake_spectra.py run --chunk 129024         # fake_spectra_512 (25 GB of RAM; smaller chunks, less)
python scripts/run_fake_spectra.py run --n 64 --factor 1      # its pixel test, at 1 km/s ...
python scripts/run_fake_spectra.py run --n 64 --factor 4      # ... and at 0.25 km/s
```

The notebooks compute the statistics of every run the first time (about 4 minutes for 512² skewers, 25 minutes for
1024²) and cache them beside the skewers, in `_statistics/`. `docs/production.md` has the details, `docs/store.md` the
format.

| variable | default | what |
|---|---|---|
| `SKEWERJAX_CAMPAIGN` | `/home/STORAGE/SKEWERS_convergence` | the GPU campaign: its store, run folders, `_statistics/` and `_campaign/` |
| `SKEWERJAX_DATA` | `/home/STORAGE` | the snapshots, read only; needed only to compute skewers |
| `SKEWERJAX_STORE` | `$SKEWERJAX_CAMPAIGN/store` | the store notebook 01 reads |
| `SKEWERJAX_PRODUCTION` | `~/skewerjax_production` | the default output of `scripts/run_production.py` |

## How to verify

```bash
python tests/check.py          # ~25 s: the install, a toy store through the statistics, every run of the campaign read back
pytest                         # ~10 s: the store, the statistics and the figures on a toy store; the README, the notebooks
```

Both run on the CPU and need no data (`check.py` skips its data step without the campaign). The convergence itself is
examined in the notebooks.

**Continuous integration.** On every push and pull request, GitHub Actions (`.github/workflows/ci.yml`) runs the
pre-commit hooks on every file, and `check.py` and `pytest` on a clean machine without data, with SkewerJAX-core and
SkewerJAX-stats cloned next to this repository. The hooks locally:

```bash
pre-commit install             # once per clone: the hooks then run on every commit
pre-commit run --all-files     # what CI's lint job runs
```

## Documentation

| document | what it holds |
|---|---|
| `docs/production.md` | the GPU campaign and fake_spectra's runs: how to run and resume them, their cost, the statistics' cache, the launcher underneath, the output layout |
| `docs/store.md` | the skewer store: layout, identity of a dataset (the hash of its options), the nested lattice, reading, validation |
| `CHANGELOG.md` | the changes; `LICENSE`: MIT |

## Notebooks

Run from `notebooks/` with the kernel `sjx-convergence`. Runtimes measured headless on an i9-13900KF (32 threads), CPU,
with the statistics cached. Every notebook saves its figures as PNGs in `notebooks/figures/<notebook>/` (not in git; `SAVE_FIGURES = False`: only
shown), with the same names in every folder:

| file | figure |
|---|---|
| `P1D_<quantity>.png` | P1D |
| `P3D_kmu_over_Plin_<quantity>.png` | P(k, μ) / P_lin(k) in four wedges of μ |
| `P3D_kmu_<quantity>.png` | P(k, μ) in four wedges of μ (the cross, which changes sign) |
| `skewer_transmission_and_overflux.png` | 01: one skewer |
| `skewer_<number>_tau_and_flux.png` | 04: τ, F and ΔF of one skewer in both codes |

`<quantity>`: `total`, `order2`, `LyA_auto`, `SiIII_auto`, `LyA_x_SiIII_cross`.

| notebook | what it demonstrates | runtime | data | parent in SkewerJAX |
|---|---|---:|---|---|
| `01_TNG_skewers` | one lattice loaded from the campaign's store: the nesting, the checks, one skewer | 20 s | `gpu_skewers` | 17_TNG_skewers |
| `02_convergence_number_of_skewers` | TNG50-2 from 64² to 1024² skewers (nested): every run against 1024² in P1D and P(k, μ) (the total, order 2, the Lyα and Si III autos, their cross), residuals with ±1/3/5 % bands | 25 s | `gpu_skewers` | 20_convergence_number_of_skewers |
| `03_convergence_simulation_resolution` | TNG50-4 and TNG50-3 against TNG50-2 at the same 512² skewers, the same figures | 35 s | `gpu_simulations_512` | 21_convergence_simulation_resolution |
| `04_differences_wrt_fake_spectra` | fake_spectra against SkewerJAX on the same 512² skewers of TNG50-2: ten random skewers of both codes (τ, F, ΔF over the whole box), fake_spectra's pixel test (1, 0.5, 0.25 km/s), the same figures, the converged range | 45 s | `fake_spectra_512`, `gpu_simulations_512` | — |

## Pipeline

The ingredients of SkewerJAX-core and SkewerJAX-stats, and the store and convergence of this repository:

<!-- BEGIN pipeline -->
```mermaid
flowchart LR
    subgraph core_band["core"]
        lines["<b>lines</b><br/>LineBundle<br/><code>skewerjax.core.lines</code>"]
        cosmology["<b>cosmology</b><br/>Cosmology, a(x)<br/><code>skewerjax.core.cosmology</code>"]
        skewers["<b>skewers</b><br/>SkewerBundle; lattice of paths<br/><code>skewerjax.core.skewers</code>"]
        fields["<b>gas cells</b><br/>Cells: n, T, v<br/><code>skewerjax.core.cells</code>"]
        deposition["<b>deposition</b><br/>cells → pieces<br/><code>skewerjax.core.absorbers, skewerjax.core.deposition</code>"]
        profiles["<b>line profiles</b><br/>Voigt φ_j(v) per piece<br/><code>skewerjax.core.line_profiles</code>"]
        tau["<b>optical depth</b><br/>τ(v), T = e^−τ<br/><code>skewerjax.core.optical_depth</code>"]
    end
    subgraph simulations_band["simulations"]
        samplers["<b>toy fields</b><br/>PowerLawGRF → cells<br/><code>skewerjax.simulations.grf, skewerjax.simulations.toy_cells</code>"]
        simulation["<b>simulation outputs</b><br/>TNG snapshot → cells<br/><code>skewerjax.simulations.snapshot_cells</code>"]
    end
    subgraph summary_stats_band["skewerjax_stats"]
        normalisation["<b>mean transmission</b><br/>T̄ = ⟨T⟩ over a set of pixels<br/><code>skewerjax_stats.overflux</code>"]
        overflux["<b>overflux</b><br/>δ = T/T̄ − 1, per line and total<br/><code>skewerjax_stats.overflux</code>"]
        stats_1d["<b>1D statistics</b><br/>P1D, ξ1D (by order and term)<br/><code>skewerjax_stats.lattice, skewerjax_stats.stats_1d</code>"]
        stats_3d["<b>3D statistics</b><br/>P3D, ξ3D on the lattice of skewers<br/><code>skewerjax_stats.lattice, skewerjax_stats.grid3d</code>"]
        field_stats["<b>field statistics</b><br/>P, ξ of the cells' density: mesh (MAS + interlacing)<br/><code>skewerjax_stats.field_stats, skewerjax_stats.mesh</code>"]
    end
    subgraph convergence_band["skewerjax_convergence"]
        store["<b>skewer store</b><br/>nested lattices of τ on disk (HDF5)<br/><code>skewerjax_convergence.store</code>"]
        runs["<b>production runs</b><br/>runs and sweeps of the launcher<br/><code>skewerjax_convergence.runs, skewerjax_convergence.sweeps</code>"]
        convergence["<b>convergence</b><br/>X_run / X_ref − 1 (1D and 3D, by order and term; cached)<br/><code>skewerjax_convergence.convergence</code>"]
        fake_spectra["<b>fake_spectra</b><br/>its τ on the target run's skewers<br/><code>skewerjax_convergence.fake_spectra</code>"]
    end
    cosmology -.->|"SkewerBundle<br/>a(x)"| skewers
    lines -.->|"Ion, get_mass_amu"| simulation
    samplers -->|"grf_cells<br/>Cells (N³)"| fields
    simulation -->|"snapshot_cells<br/>Cells (N_cells)"| fields
    fields -->|"cell_pieces, voronoi_segments"| deposition
    skewers -->|"bundle_frame, lattice_points<br/>points (N_sk, N_pt, 3)"| deposition
    deposition -->|"optical_depth_kernel"| profiles
    deposition -->|"compute_optical_depth<br/>Pieces (N_lines, N_sk, N_p)"| tau
    lines -->|"voigt_widths_GHz"| profiles
    lines -->|"frequency_offset_GHz, wrap_to_ref_line"| tau
    profiles -->|"line_profiles"| tau
    tau -->|"ensemble_mean_transmissions<br/>τ (N_lines, N_sk, N_v)"| normalisation
    normalisation -->|"DeltaFieldBuilder<br/>T̄ (N_lines + 1, N_sk, N_v)"| overflux
    overflux -->|"skewer_p1d, skewer_xi1d, decompose_1d<br/>δ (N_lines + 1, N_sk, N_v)"| stats_1d
    overflux -->|"measure_lattice<br/>δ on (n_x, N_v, n_z)"| stats_3d
    fields -->|"cell_weights, fourier_mesh<br/>n_X V (N_cells) → mesh (N_mesh³)"| field_stats
    tau -->|"extract<br/>τ (N_lines, N_sk, N_pix)"| store
    runs -->|"execute"| store
    fake_spectra -->|"run"| store
    store -->|"load_run<br/>τ of a run"| convergence
    stats_1d -->|"run_statistics"| convergence
    stats_3d -->|"run_statistics"| convergence
```
<!-- END pipeline -->

## Repository layout

```
SkewerJAX-convergence/
  skewerjax_convergence/  the package (below)
  scripts/                install.sh: the installation; run_campaign.py: the GPU campaign; run_production.py: the launcher
                          (one run or a sweep); build_fake_spectra.sh, run_fake_spectra.py: fake_spectra's build and runs
  notebooks/              01-04 (outputs cleared); figures/: the PNGs they save (not in git)
  tests/                  check.py: the quick check; test_basics.py: pytest; toy.py: the toy store they use
  docs/                   production.md (the campaign), store.md (the skewer store's format)
  external/               fake_spectra: its git clone and its build (made by scripts/build_fake_spectra.sh, not in git)
  environment.yml         the conda environment sjx-convergence;  pyproject.toml: the package, ruff and pytest
  .github/workflows/      ci.yml;  .pre-commit-config.yaml: the hooks
```

<!-- BEGIN tree -->
```
skewerjax_convergence/        # SkewerJAX-convergence: how the summary statistics of skewers through TNG50 …
├── campaign.py               # The GPU campaign of stored skewers (``sweeps.GPU_CAMPAIGN``), run by the launcher …
├── convergence.py            # The statistics of the stored skewers of a run and their convergence between the …
├── dag.py                    # The pipeline of SkewerJAX-convergence as data: SkewerJAX-stats' specification …
├── estimates.py              # The cost of a production run before it starts: its disk size, wall time and peak …
├── extract.py                # Compute skewers through a TNG snapshot and store them (the skewer store …
├── extraction.py             # Filling the skewer store: the options of a dataset, written out in full, and the …
├── fake_spectra.py           # The runs of fake_spectra on the skewers of a run of the GPU campaign, stored in …
├── launcher.py               # The launcher of SkewerJAX production runs: one run, or a named sweep of runs …
├── monitor.py                # The machine around a production run: is it quiet before the run starts, and did …
├── paths.py                  # Where the production runs go, outside the repository: ``PRODUCTION_DIR`` …
├── plotting.py               # The figures of notebooks 02 to 04: every run of a sweep against its reference, in …
├── runs.py                   # One production run: its configuration (``RunConfig``), its folder and record …
├── store.py                  # A store of skewers on disk: the optical depth of nested lattices of axis-aligned …
└── sweeps.py                 # The named sweeps of the launcher (``scripts/run_production.py --sweep NAME`` …
```
<!-- END tree -->

## Sibling repositories

| repository | package | content | depends on |
|---|---|---|---|
| SkewerJAX-core | `skewerjax` | τ and F from fields, the streaming route; the figure style | — |
| SkewerJAX-stats | `skewerjax_stats` | the summary statistics and their decomposition; reference data (DESI DR1, ForestFlow) | core |
| SkewerJAX-fake_spectra | `skewerjax_fs` | the comparison with fake_spectra, option by option | core + fake_spectra |
| **SkewerJAX-convergence** (this one) | `skewerjax_convergence` | the skewer store, the GPU campaign, the convergence tests, fake_spectra on the same skewers | core + stats (+ fake_spectra) |

## Provenance

This repository starts from SkewerJAX at commit `92a5196` (2026-11-23): its `scripts/production/` (now the package),
`summary_stats/convergence.py`, and its notebooks 17, 20 and 21 (now 01, 02 and 03). `CHANGELOG.md` has what changed
since.

## License

MIT (LICENSE).
