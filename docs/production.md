# Producing the skewers

The convergence tests read skewers computed once and kept on disk: the GPU campaign, a set of runs of SkewerJAX-core's
streaming route through the TNG50 snapshots, written into a skewer store (`docs/store.md`). This document is how the
campaign is defined, run and resumed, what it costs, and where everything goes. Nothing here changes what SkewerJAX-core
computes: the package composes its public API (`skewerjax.simulations`, `skewerjax.core`, `skewerjax.config`).

| file | what it does |
|---|---|
| `sweeps.py` | the campaign: the run options (`GPU_BASE`), the sweeps `gpu_skewers` and `gpu_simulations_512`, their order (`GPU_CAMPAIGN`) |
| `scripts/run_campaign.py`, `campaign.py`, `monitor.py` | the campaign's command line: plan, check, run, status; a monitor around every run |
| `scripts/run_production.py`, `launcher.py`, `runs.py` | the launcher underneath: one run or a sweep, each in a child process, resumable, with a dry run and a memory gate |
| `estimates.py` | the disk, time and memory of a run before it starts |
| `scripts/run_fake_spectra.py`, `fake_spectra.py` | fake_spectra on the skewers of the campaign's TNG50-2 512² run (last sections) |
| `extraction.py`, `store.py` | the computation of a dataset's skewers and the store they go to (`docs/store.md`) |
| `extract.py` | `python -m skewerjax_convergence.extract`: several lattices and axes into a store, without run folders |

## The campaign

Every run: snapshot 25 ($z = 3$), Lyα and Si III 1206, 1 km/s pixels, the exact cell crossings with the integrated
profile and the exact light-cone frame (its a(s) table every 0.03 cMpc), float32, along y, the τ sum on the GPU
(`sweeps.GPU_BASE`). Two sweeps, one per convergence test:

| sweep | runs | the test | notebook |
|---|---|---|---|
| `gpu_skewers` | TNG50-2 at 64², 128², 256², 512², 1024² skewers, one dataset (each lattice extends the one before) | the number of skewers | `02_convergence_number_of_skewers` |
| `gpu_simulations_512` | TNG50-4, TNG50-3, TNG50-2 at 512² skewers (TNG50-2: the lattice of `gpu_skewers/n_0512`, reused) | the simulation's resolution | `03_convergence_simulation_resolution` |

The lattice x_i = i L / N puts the skewers at the same places in the three boxes (one box size, 51.7 cMpc). 512² is
converged against 1024² (notebook 02), so the simulations' sweep uses 512².

```bash
C=scripts/run_campaign.py
python $C plan                    # the dry run: every run, its action (compute, extend, reuse, skip), disk, time, memory
python $C check --tiny            # the environment, the GPU (NVML and JAX), the data, the output, the machine now, a 2² GPU run
python $C smoke --out /tmp/smoke  # the whole chain on a few TNG50-4 skewers, into a scratch folder
python $C run                     # the campaign: resumable, run it again to resume (--replan: a new plan.json)
python $C status                  # from another terminal: the runs, the one in progress (stage, progress), runs.log
```

The output is `$SKEWERJAX_CAMPAIGN` (default `/home/STORAGE/SKEWERS_convergence`): never inside a repository or a
simulation's folder.

**Cost** on this machine (i9-13900KF, 125 GB, RTX 3060 12 GB):

| run | skewers computed | wall | peak RSS | disk |
|---|---:|---:|---:|---:|
| `gpu_skewers` 64² → 512² (TNG50-2) | 262,144 | 31 min | 35 GB | 8.3 GB |
| `gpu_skewers/n_1024` (TNG50-2) | 786,432 | 38 min | 18 GB | 24 GB |
| `gpu_simulations_512/TNG50-4` | 262,144 | 106 s | 14 GB | 8.3 GB |
| `gpu_simulations_512/TNG50-3` | 262,144 | 2.9 min | 22 GB | 8.3 GB |

**The monitor** (`monitor.py`, from SkewerJAX-fake_spectra). Before a run that computes anything, the campaign waits for
a quiet machine (`monitor.wait_until_quiet`: other processes under 1 core, no other compute process on the GPU, the data
disk idle, enough memory available). During the run it samples the run's memory and anyone else's CPU, memory, GPU and
disk use every 2 s, and flags the run if another process interfered. Afterwards the run's `run.json` gets `environment`:
the check, the monitor's summary, and a diagnosis if it failed. The state is in `<out>/_campaign/`: `runs.log`,
`current.json` (the run in progress), `plan.json`, `status.md`, `launcher.lock` (one campaign launcher at a time).

## The statistics

The notebooks compute the statistics of every run once and cache them in
`<out>/_statistics/<sim>/snap_<NNN>/axis_<a>/<hash>/` (`convergence.cached_run_statistics`: one file per dataset,
lattice and settings, `n<NNNN>_<key>.npz`; the linear P of CLASS binned per cell beside it, `plin_*.npz`). A notebook
computes what is missing; from a terminal, on the CPU:

```bash
nice python -m skewerjax_convergence.convergence --sweep gpu_skewers --linear                             # notebook 02
nice python -m skewerjax_convergence.convergence --sweep gpu_simulations_512 --mean-flux none --linear   # notebook 03
nice python -m skewerjax_convergence.convergence --sweep fake_spectra_512 --runs TNG50-2 --linear        # notebook 04
```

A 512² run takes about 4 minutes, a 1024² run about 25 minutes (~40 GB of RAM). By default τ is rescaled line by line to
the DESI DR1 mean flux before every statistic, as in notebooks 02 and 04 (`--mean-flux`, the notebooks'
`TARGET_MEAN_FLUX`; `none`: τ as computed, as in notebook 03), and P(k, μ) is measured in the 4 wedges of
SkewerJAX-stats' notebook 04 (`--pk-mu-edges`, `--dlogk-mu`). Other settings are cached under another key; a change of
the 3D bins only recomputes the 3D statistics.

## The launcher

The campaign runs on the launcher (`launcher.Launcher.run_sweep`), which also runs any single configuration
(`runs.RunConfig`) into `<out>/single/<name>/`:

```bash
P=scripts/run_production.py
python $P --list                                                         # the sweeps and their runs
python $P --sweep smoke                                                  # a 1-minute test of the launcher on TNG50-4
python $P --run my_run --sim TNG50-3 --n 128 --device gpu --dry-run      # one run: what it would cost
python $P --run my_run --sim TNG50-3 --n 128 --device gpu --out DIR      # one run
python $P --run my_run --n 256 --parallel mpi-cpu --ranks 4 --out DIR    # one run on 4 MPI ranks (needs mpi4py)
```

**Runs share datasets.** A run is an N × N lattice of a dataset of the store `<out>/store`, named by the hash of its
resolved options. A run identical to a finished one, or a coarser lattice of a finer one, computes nothing (`reuse`); a
finer lattice computes only the skewers the dataset does not hold (`extend`).

**Resuming** is rerunning the same command. A finished run (`run.json` status `done`, every batch file of its lattice
present) is skipped. An interrupted, failed or damaged run is redone, from the batches already stored: each batch is
written atomically, so only the tiles in progress are lost. Ctrl-C, SIGTERM or a closed terminal stop the launcher and
its child, and the run is recorded as `interrupted`. `--force` deletes a run's dataset and recomputes it.

**Safety.** One run at a time, each in its own child process. Before each run, the available memory is checked against
its smallest pass (it waits until it fits), and the free disk against its estimate × 1.1 plus `--reserve-gb` (it refuses
if it would not fit). The child sizes its passes to `memory_fraction` (0.6) of the available memory. One launcher per
sweep folder and one writer per dataset (locks). A dataset is deleted only inside `<out>/store`; the snapshots are only
read.

**Estimates** (`estimates.py`, printed by the dry run and the campaign's `plan`): the disk is exact (the new skewers ×
4 n_lines N_pix bytes); the time is interpolated from measured runs and scaled by the median measured / estimated ratio
of the finished runs; the memory is a bound of the streaming pass (5.7 GB + 92 B per cell within reach).

## fake_spectra on the target run's skewers (notebook 04)

`scripts/run_fake_spectra.py` (`skewerjax_convergence.fake_spectra`) runs fake_spectra `bee01c8` (built by
`scripts/build_fake_spectra.sh` into `external/builds/fs_bee01c8/`) with every option at its default on the skewers of
`gpu_simulations_512/TNG50-2`: the same 512² lattice along y, given to fake_spectra as the same indices on the N_ref
lattice. It runs on the CPU (OpenMP, every thread) and needs no GPU.

```bash
python scripts/run_fake_spectra.py run --dry-run          # the datasets, what is stored, the chunks, the disk
python scripts/run_fake_spectra.py run --chunk 129024     # the 512² run (resumable: a second run computes only what is missing)
python scripts/run_fake_spectra.py run --n 64 --factor 1  # the pixel test: 64² skewers at 1 km/s (--factor 4: 0.25 km/s)
python scripts/run_fake_spectra.py status                 # every run folder of fake_spectra_512/: status, chunks, time
```

fake_spectra computes on 0.5 km/s pixels (`nbins` = 2 int(v_max) = 7,922 on TNG50-2, `--factor` pixels per km/s), one
`get_tau` per line and per chunk; the first chunk is the 64² lattice, then the rest in chunks of `--chunk` skewers
(handed over shuffled, for fake_spectra's static OpenMP schedule), each written to the store as soon as it is done.
Memory: about 3 × 8 B × chunk × nbins per line (25 GB for 129,024 skewers at 0.5 km/s). Two datasets of the store
(preset `fake_spectra`), each with its run folder `<out>/fake_spectra_512/<run>/run.json` in the launcher's format
(status, dataset, snapshot, cosmology, sampling, chunks and their times, the versions), read by `load_run` and
`convergence.campaign_run`:

| run | pixels | lines | what |
|---|---|---|---|
| `TNG50-2_native` | 7,922 of 0.50007 km/s | each on its own axis | τ as fake_spectra returns it (stored float32) |
| `TNG50-2` | 3,961 of 1.00014 km/s | on the Lyα axis, as SkewerJAX's datasets | the average of τ over each pixel (`shift_rebin_matrix`; Si III moved by Δv = 2,269.98 km/s): notebook 04 |
| `TNG50-2_px1p00`, `TNG50-2_px0p25` (and `_native`) | computed at 1 and 0.25 km/s, 64² | as above | the pixel test of notebook 04 |

fake_spectra's box spans (aH) L = 3,961.55 km/s (the snapshot's epoch), SkewerJAX's exact frame 3,949.82 km/s: the
pixels differ, and `convergence.compare_runs(p1d_match="k")` compares P1D at the same k.

## Output layout and reading back

```
<out>/
  store/<sim>/snap_<NNN>/axis_<a>/<hash>/   the skewer store, one dataset per configuration (docs/store.md)
  gpu_skewers/, gpu_simulations_512/        one folder per sweep (and fake_spectra_512/, its run.json only):
    index.json, sweep.log                   the sweep's runs, states, estimates; the launcher's log
    <run>/run.json, run.log                 the run: configuration, status, its dataset and lattice, the package
                                            version, the snapshot, the hardware, the timings, the peak memory
  _statistics/                              the statistics cached by the notebooks
  _campaign/                                the campaign launcher's state
```

Everything is JSON and HDF5, readable without the package. With it:

```python
from skewerjax_convergence.paths import CAMPAIGN_DIR
from skewerjax_convergence.store import load_run

st = load_run(CAMPAIGN_DIR / "gpu_simulations_512" / "TNG50-3")  # its 512² lattice; load_run(dir, 64): a nested sub-lattice
st.tau, st.v, st.dv, st.L, st.u, st.positions, st.columns, st.config  # tau (n_lines, N², N_pix), a-major
```
