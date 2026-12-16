"""The runs of fake_spectra on the skewers of a run of the GPU campaign, stored in the campaign's skewer store as
SkewerJAX's are, so that notebook 04 compares the two codes with the statistics and figures of notebook 03
(``scripts/run_fake_spectra.py``). fake_spectra is the code of S. Bird, https://github.com/sbird/fake_spectra.

**Which fake_spectra.** ``FS_VERSION`` = ``bee01c8`` (2026-12-12), the head of upstream pull request #77 (branch
``bugfixes``) and the version SkewerJAX-fake_spectra runs by default (its ``skewerjax_fs/versions.py``): the top hat
keeps the whole column of a cell in tau, the atomic masses are in amu, the samples across each particle follow its
thermal width, metal lines stop each particle at ``tautail / 1000``, the self-shielding fit is given the hydrogen
density. It is built once, apart, in ``external/builds/fs_bee01c8/`` (``scripts/build_fake_spectra.sh``, from the clone
``external/fake_spectra``), and ``spectra_class`` puts that build first on ``sys.path``; nothing is installed into the
environment.

**The run** (``run``, as SkewerJAX-fake_spectra's ``sweeps.run_fake_spectra``): fake_spectra's ``Spectra`` with every
option at its default (on TNG: the top-hat kernel, ``tautail`` 1e-7, the star-forming gas neutral, self-shielding),
``get_tau`` once per line (Lya: ``("H", 1, 1215)``, Si III 1206: ``("Si", 3, 1206)``), on **the skewers of the
reference run** (``REFERENCE``: ``gpu_simulations_512/TNG50-2``, the 512^2 lattice along y of the GPU campaign): every
sightline at the reference's transverse position (i_a, i_b) L / N_ref, in fake_spectra's units (``BoxSize`` / N_ref per
index). The pixels are ``FS_SPACING_KMS`` = 0.5 km/s: ``nbins`` = 2 int(v_max / 1 km/s) = 7,922 on TNG50-2 (dv = 0.50007
km/s), so that two of them make one pixel of fake_spectra's own 1 km/s grid (int(v_max / res) pixels for res = 1). The
skewers are computed in chunks (``CHUNK``), the first the ``FIRST_N``^2 lattice (a check early), each handed to
fake_spectra shuffled (its static OpenMP schedule over the sightlines, as in SkewerJAX-fake_spectra) and written to the
store as soon as it is done: an interrupted run resumes from the skewers stored.

**Two datasets** in the campaign's store (``<CAMPAIGN_DIR>/store``, the layout of ``store``; preset ``fake_spectra``),
and one run folder for each, ``<CAMPAIGN_DIR>/<FS_SWEEP>/<run>/run.json``, which ``convergence.campaign_run`` and
``store.load_run`` read as they read the launcher's:

* ``TNG50-2_native``: tau as fake_spectra returns it (stored float32): 0.5 km/s, every line on **its own** axis
  (``line_frame`` "own", fake_spectra's frame);
* ``TNG50-2``: the one notebook 04 compares, on fake_spectra's 1 km/s pixels and with the lines on the reference line's
  axis, as the store's SkewerJAX datasets (``line_frame`` "reference"): each pixel the average of tau over it, from the
  0.5 km/s pixels (``shift_rebin_matrix``): for Lya the mean of two, for Si III over the pixel moved by delta_v = c
  ln(lambda_LyA / lambda_SiIII) = 2,269.97 km/s modulo the period, tau_ref(v) = tau_own(v + delta_v)
  (``skewerjax.core.optical_depth.wrap_to_ref_line``), tau taken uniform within each 0.5 km/s pixel at the two ends.
  fake_spectra's tau of a pixel is already the average of the profile over the pixel (``tau_kern_outer`` between its
  edges), so the 1 km/s pixels are the average over each of what fake_spectra computes on finer pixels.

**fake_spectra's pixels are not SkewerJAX's.** fake_spectra puts a whole snapshot at one epoch, v = a H(a) x + v_pec: a
box spans v_max = (aH) L = 3,961.55 km/s on TNG50-2 at z = 3 (3,961 pixels of 1.00014 km/s). The reference is computed
in SkewerJAX's exact light-cone frame, where one box spans 3,949.82 km/s (3,949 pixels of 1.00021 km/s). The P1D modes of
the two are then not the same: ``convergence.compare_runs(..., p1d_match=...)`` compares them at the same k [s/km] or
mode by mode (notebook 04).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FS_VERSION = "bee01c8"
FS_COMMIT = "bee01c8c547c9c7b98ef53e7e4acc95bd5f06a74"
FS_DATE = "2026-12-12"
FS_FETCH = "refs/pull/77/head"  # not on upstream master: the head of pull request #77 (branch bugfixes)
FS_URL = "https://github.com/sbird/fake_spectra.git"
FS_CLONE = REPO / "external" / "fake_spectra"
FS_BUILD = REPO / "external" / "builds" / f"fs_{FS_VERSION}"
FS_LINES = {"HI-LyA": ("H", 1, 1215), "SiIII-1206": ("Si", 3, 1206)}
"""The lines of the campaign and fake_spectra's ``get_tau`` arguments for them."""
LIGHT_KMS = 299792.458
FS_SPACING_KMS = 0.5  # fake_spectra's pixels: FS_FACTOR per pixel of its own 1 km/s grid
FS_COARSE_KMS = 1.0  # the pixels compared (those of the campaign)
FS_FACTOR = 2
FS_SWEEP = "fake_spectra_512"
REFERENCE = ("gpu_simulations_512", "TNG50-2")  # (sweep, run) of the GPU campaign whose skewers fake_spectra computes
FIRST_N = 64  # the first chunk: this lattice, complete early (a check)
CHUNK = 65536  # skewers per call of fake_spectra (memory ~ 3 x 8 B x CHUNK x nbins per line: 12.5 GB at 0.5 km/s)
BATCH = 2048  # skewers per batch file of the store
SHUFFLE_SEED = 20261214
SCHEMA = "skewerjax-fake_spectra-run/1"


# --------------------------------------------------------------------------- the build
def build_info() -> dict | None:
    """``BUILD.json`` of the build (commit, date, compiler, OpenMP), None when it is not built."""
    p = FS_BUILD / "BUILD.json"
    return json.loads(p.read_text()) if p.is_file() else None


def spectra_class():
    """fake_spectra's ``Spectra`` from the build ``FS_BUILD`` (put first on ``sys.path``), checked: a FileNotFoundError
    when it is not built (``bash scripts/build_fake_spectra.sh``), a RuntimeError when fake_spectra was imported from
    elsewhere already."""
    info = build_info()
    if info is None:
        raise FileNotFoundError(f"fake_spectra {FS_VERSION} is not built in {FS_BUILD}: bash scripts/build_fake_spectra.sh")
    if info["commit"] != FS_COMMIT:
        raise RuntimeError(f"{FS_BUILD} holds fake_spectra {info['commit']}, not {FS_COMMIT}: --force the build")
    mod = sys.modules.get("fake_spectra")
    if mod is None:
        path = str(FS_BUILD)
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)
    from fake_spectra.spectra import Spectra

    where = Path(sys.modules["fake_spectra"].__file__).resolve().parents[1]
    if where != FS_BUILD.resolve():
        raise RuntimeError(f"fake_spectra is imported from {where}, not from the build {FS_BUILD}")
    return Spectra


def fs_versions() -> dict:
    """The versions of a run: fake_spectra's build, SkewerJAX-core and the packages of the computation."""
    import skewerjax

    from skewerjax_convergence.extraction import git_commit, versions

    return dict(
        fake_spectra=dict(version=FS_VERSION, commit=FS_COMMIT, date=FS_DATE, build=str(FS_BUILD), build_info=build_info()),
        packages=versions(),
        skewerjax_core=git_commit(Path(skewerjax.__file__).resolve().parents[1]),
    )


# --------------------------------------------------------------------------- the pixels
def shift_rebin_matrix(n_fine: int, n_coarse: int, shift: float = 0.0):
    """The sparse (n_fine, n_coarse) matrix of the average of a periodic field, piecewise constant on ``n_fine`` pixels
    of one period, over each of ``n_coarse`` pixels of the same period moved by ``shift`` (in periods): coarse pixel i
    covers [i / n_coarse + shift, (i + 1) / n_coarse + shift) modulo 1, fine pixel j [j / n_fine, (j + 1) / n_fine).
    ``x_fine @ W`` is the average. With ``shift`` 0 and n_fine = 2 n_coarse: the mean of every two fine pixels, exactly."""
    from scipy import sparse

    n_f, n_c = int(n_fine), int(n_coarse)
    s = float(shift) % 1.0
    lo = (np.arange(n_c) / n_c + s) * n_f  # the coarse pixels' edges in fine pixels (not wrapped)
    hi = lo + n_f / n_c
    rows, cols, w = [], [], []
    for k in range(int(np.ceil(n_f / n_c)) + 2):  # every fine pixel a coarse one can touch
        j = np.floor(lo).astype(np.int64) + k
        ov = np.minimum(hi, j + 1) - np.maximum(lo, j)  # the overlap, in fine pixels
        ok = ov > 1e-12
        rows.append(j[ok] % n_f)
        cols.append(np.arange(n_c)[ok])
        w.append(ov[ok] * n_c / n_f)
    W = sparse.csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n_f, n_c))
    if not np.allclose(np.asarray(W.sum(axis=0)).ravel(), 1.0, rtol=0, atol=1e-12):
        raise AssertionError("shift_rebin_matrix: the weights of a coarse pixel do not sum to 1")
    return W


def own_frame(x, delta_v: float, period: float) -> np.ndarray:
    """x (..., n), one period of pixels on the reference line's axis (``line_frame="reference"``), on the line's own
    axis: x_own(v) = x_ref(v - delta_v), each pixel the average over it (``shift_rebin_matrix``, x taken uniform within a
    pixel at the two ends). A velocity shift is not the same fraction of the box in two frames of other periods (2,270
    km/s for Si III: 6.7 pixels apart between fake_spectra's snapshot frame and SkewerJAX's exact frame): to compare the
    skewers of the two codes position by position, every line goes back to its own axis first (notebook 04)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    W = shift_rebin_matrix(n, n, -float(delta_v) / float(period))
    return (x.reshape(-1, n) @ W).reshape(x.shape)


def pixel_grids(vmax_kms: float, factor: int = FS_FACTOR) -> dict:
    """fake_spectra's pixels for a box of v_max [km/s]: the coarse grid of its ``res`` = 1 km/s (int(v_max) pixels) and
    the fine one it computes on, ``factor`` pixels per coarse one."""
    n_c = int(vmax_kms / FS_COARSE_KMS)
    n_f = int(factor) * n_c
    return dict(
        vmax=float(vmax_kms),
        factor=int(factor),
        spacing=FS_COARSE_KMS / int(factor),
        n_coarse=n_c,
        dv_coarse=vmax_kms / n_c,
        n_fine=n_f,
        dv_fine=vmax_kms / n_f,
    )


def run_name(name: str, factor: int = FS_FACTOR) -> str:
    """The run folder of fake_spectra on the skewers of the reference run ``name`` computed on pixels 1 / ``factor`` km/s:
    ``name`` for ``FS_FACTOR`` (0.5 km/s), else ``<name>_px<spacing>`` (e.g. TNG50-2_px0p25, the pixel test)."""
    return name if int(factor) == FS_FACTOR else f"{name}_px{FS_COARSE_KMS / int(factor):.2f}".replace(".", "p")


def delta_v(fs) -> dict:
    """{line id: c ln(lambda_LyA / lambda_line)} [km/s] from fake_spectra's own line data (its ``atom.dat``)."""
    lam = {lid: fs.lines[(e, i)][ll].lambda_X for lid, (e, i, ll) in FS_LINES.items()}
    return {lid: float(LIGHT_KMS * np.log(lam["HI-LyA"] / lam[lid])) for lid in FS_LINES}


# --------------------------------------------------------------------------- the datasets
def _options(ref_options: dict, line_ids, grids: dict, fs_facts: dict, *, native: bool, dvs: dict) -> dict:
    """The options of a fake_spectra dataset (the input of its hash): the reference's lattice, fake_spectra's version and
    defaults, the pixels, the lines and their frame."""
    n_pix = grids["n_fine"] if native else grids["n_coarse"]
    dv = grids["dv_fine"] if native else grids["dv_coarse"]
    return dict(
        code=dict(
            name="fake_spectra",
            version=FS_VERSION,
            commit=FS_COMMIT,
            options="every option at its default (Spectra(num, base, cofm, axis, nbins=..., res=None))",
            **fs_facts,
        ),
        lattice=ref_options["lattice"],
        pixels=dict(
            spacing_kms=grids["spacing"] if native else FS_COARSE_KMS,
            n_pix=int(n_pix),
            dv_kms=float(dv),
            period_kms=float(grids["vmax"]),
            centres="(i + 1/2) dv, i = 0 .. n_pix - 1 (fake_spectra's pixel i covers [i dv, (i + 1) dv))"
            + ("" if native else ", on the reference line's axis"),
            computed_on=None if native else dict(n_pix=int(grids["n_fine"]), dv_kms=float(grids["dv_fine"])),
        ),
        lines=dict(line_ids=list(line_ids), ref_line_id=line_ids[0], fake_spectra=[list(FS_LINES[l]) for l in line_ids]),
        tau=dict(
            frame="snapshot (fake_spectra: v = a H(a) x + v_pec at the snapshot's a; v_max = BoxSize velfac)",
            line_frame="own" if native else "reference",
            rebin=None
            if native
            else "the average of tau over each pixel from the fine pixels (shift_rebin_matrix), every line moved by delta_v",
            delta_v_kms=None if native else {k: dvs[k] for k in line_ids},
        ),
        precision="float32 (stored; fake_spectra computes in float64)",
    )


def _config(ref_ds_config: dict, options: dict) -> dict:
    return dict(
        simulation=ref_ds_config["simulation"],
        preset="fake_spectra",
        snapshot=ref_ds_config["snapshot"],
        options=options,
    )


def _setup(campaign_dir, reference=REFERENCE, factor: int = FS_FACTOR, log=print):
    """The reference run, its dataset, fake_spectra's header facts and the two datasets (created when new)."""
    from skewerjax_convergence.convergence import campaign_run, run_dataset
    from skewerjax_convergence.store import SkewerDataset

    ref = campaign_run(campaign_dir, *reference)
    rds = run_dataset(ref)
    sim_path = Path(rds.config["simulation"]["path"])
    Spectra = spectra_class()
    (Path(campaign_dir) / FS_SWEEP).mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        probe = Spectra(
            int(rds.snap),
            str(sim_path),
            np.zeros((1, 3)),
            np.array([rds.axis]),
            nbins=16,
            res=None,
            savefile="probe.hdf5",
            savedir=str(Path(campaign_dir) / FS_SWEEP),
            reload_file=True,
            quiet=True,
        )
    grids = pixel_grids(float(probe.vmax), factor)
    snap = rds.config["snapshot"]
    L = float(snap["box_cMpc"])
    if abs(grids["vmax"] / (float(snap["u_kms_per_cMpc"]) * L) - 1) > 1e-6:
        raise RuntimeError(f"fake_spectra's v_max {grids['vmax']} is not (aH) L = {snap['u_kms_per_cMpc'] * L} of the store")
    facts = dict(
        kernel=int(probe.kernel_int),
        tautail=float(probe.tautail),
        tautail_metals=float(probe.tautail) / 1000,
        sf_neutral=True,
        turn_off_selfshield=bool(probe.turn_off_selfshield),
        box_code=float(probe.box),
        velfac=float(probe.velfac),
        atime=float(probe.atime),
        Hz=float(probe.Hz),
    )
    dvs = delta_v(probe)
    del probe
    line_ids = list(rds.line_ids)
    if set(line_ids) - set(FS_LINES):
        raise ValueError(f"lines {line_ids}: fake_spectra's lines here are {list(FS_LINES)}")
    root = ref["store"]
    native = SkewerDataset.create(
        root, _config(rds.config, _options(rds.config["options"], line_ids, grids, facts, native=True, dvs=dvs))
    )
    coarse = SkewerDataset.create(
        root, _config(rds.config, _options(rds.config["options"], line_ids, grids, facts, native=False, dvs=dvs))
    )
    log(
        f"fake_spectra {FS_VERSION} on {rds.sim} snapshot {rds.snap}, axis {rds.axis}: v_max {grids['vmax']:.4f} km/s, "
        f"{grids['n_fine']} pixels of {grids['dv_fine']:.6f} km/s -> {grids['n_coarse']} of {grids['dv_coarse']:.6f}; "
        f"delta_v {dvs}\n  native {native.path}\n  compared {coarse.path}"
    )
    return ref, rds, sim_path, grids, facts, dvs, native, coarse


# --------------------------------------------------------------------------- the run records
def _rel(path: Path, start: Path) -> str:
    return os.path.relpath(path, start)


def _record(ref: dict, ds, run_dir: Path, *, name: str, status: str, grids: dict, native: bool, extra: dict) -> dict:
    o = ds.config["options"]["pixels"]
    return dict(
        schema=SCHEMA,
        name=name,
        sweep=FS_SWEEP,
        code="fake_spectra",
        status=status,
        reference=dict(sweep=ref["sweep"], name=ref["name"], dataset=ref["dataset"]["hash"]),
        dataset=dict(
            root=_rel(ref["store"], run_dir),
            path=_rel(ds.path, run_dir),
            hash=ds.hash,
            sim=ds.sim,
            snap=ds.snap,
            axis=ds.axis,
            n_per_axis=int(ref["dataset"]["n_per_axis"]),
            line_ids=list(ds.line_ids),
        ),
        options=ds.config["options"],
        snapshot=ref["snapshot"],
        cosmology=ref["cosmology"],
        sampling=dict(
            dv_nominal_kms=float(o["spacing_kms"]),
            dv_kms=float(o["dv_kms"]),
            n_pix=int(o["n_pix"]),
            period_kms=float(o["period_kms"]),
            computed_dv_kms=float(grids["dv_fine"]),
            effect=(
                f"fake_spectra on {grids['n_fine']} pixels of {grids['dv_fine']:.5f} km/s, each line on its own axis (as computed)"
                if native
                else f"fake_spectra on {grids['n_fine']} pixels of {grids['dv_fine']:.5f} km/s, averaged over {grids['n_coarse']} "
                f"pixels of {grids['dv_coarse']:.5f} km/s, the lines on the reference line's axis"
            ),
        ),
        software=fs_versions(),
        host=socket.gethostname(),
        **extra,
    )


def _write_record(run_dir: Path, rec: dict) -> None:
    from skewerjax_convergence.store import _json_default, _write_atomic

    run_dir.mkdir(parents=True, exist_ok=True)
    _write_atomic(run_dir / "run.json", (json.dumps(rec, indent=1, default=_json_default) + "\n").encode())


# --------------------------------------------------------------------------- the run
class _Progress(io.TextIOBase):
    """fake_spectra's prints, swallowed: its "Interpolation x percent done" every file becomes a line of the log every
    ``every`` percent."""

    def __init__(self, log, what: str, every: float = 25.0):
        self.log, self.what, self.every, self.next = log, what, every, every

    def write(self, s):
        if "percent done" in s:
            try:
                p = float(s.split("Interpolation")[1].split("percent")[0])
            except (IndexError, ValueError):
                return len(s)
            if p >= self.next:
                self.log(f"    {self.what}: {p:.0f} %")
                self.next += self.every
        return len(s)


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def run(
    campaign_dir,
    *,
    reference=REFERENCE,
    chunk: int = CHUNK,
    first_n: int = FIRST_N,
    n: int | None = None,
    factor: int = FS_FACTOR,
    dry_run: bool = False,
    log=print,
) -> dict:
    """fake_spectra on the skewers of ``reference`` (module docstring): every skewer of its lattice (or of the coarser
    ``n``) not stored yet in both datasets, chunk by chunk, each written as soon as it is done; then the two run folders
    ``<campaign_dir>/<FS_SWEEP>/<run>/run.json``. Returns the record of the compared run."""
    from skewerjax_convergence.store import _keys, check_n, lattice_indices

    campaign_dir = Path(campaign_dir).expanduser()
    t_start = time.perf_counter()
    started = _now()
    ref, rds, sim_path, grids, facts, dvs, native, coarse = _setup(campaign_dir, reference, factor, log)
    name = run_name(ref["name"], factor)
    n = check_n(int(ref["dataset"]["n_per_axis"] if n is None else n), rds.n_ref)
    dirs = {"native": campaign_dir / FS_SWEEP / f"{name}_native", "compared": campaign_dir / FS_SWEEP / name}
    ind = lattice_indices(n, rds.n_ref)
    todo = ind[~(native.stored(ind) & coarse.stored(ind))]
    first = set(_keys(lattice_indices(min(first_n, n), rds.n_ref), rds.n_ref).tolist())
    keys = _keys(todo, rds.n_ref)
    in_first = np.fromiter((k in first for k in keys.tolist()), bool, count=keys.size)
    rng = np.random.default_rng(SHUFFLE_SEED)
    order = np.concatenate([rng.permutation(np.flatnonzero(in_first)), rng.permutation(np.flatnonzero(~in_first))])
    todo = todo[order]
    n_first = int(in_first.sum())
    chunks = [todo[:n_first]] if n_first else []
    rest = todo[n_first:]
    k_ch = max(1, int(np.ceil(len(rest) / chunk)))
    chunks += [c for c in np.array_split(rest, k_ch) if len(c)]
    log(
        f"{n}^2 lattice: {len(ind) - len(todo):,} skewers stored, {len(todo):,} to compute in {len(chunks)} chunks "
        f"({', '.join(f'{len(c):,}' for c in chunks) or '-'}); disk ~{len(todo) * (grids['n_fine'] + grids['n_coarse']) * 4 * len(rds.line_ids) / 1e9:.1f} GB"
    )
    if dry_run:
        return {}
    run_id = f"{dt.datetime.now():%Y%m%dT%H%M%S}_{os.getpid()}"
    W = {lid: shift_rebin_matrix(grids["n_fine"], grids["n_coarse"], dvs[lid] / grids["vmax"]) for lid in rds.line_ids}
    Spectra = spectra_class()
    chunk_log = []
    box = facts["box_code"]
    a, b = {1: (1, 2), 2: (0, 2), 3: (0, 1)}[rds.axis]

    def progress_record(status, err=None):
        extra = dict(
            run_id=run_id,
            started=started,
            updated=_now(),
            pid=os.getpid(),
            chunks=chunk_log,
            n_todo=int(len(todo)),
            n_chunks=len(chunks),
            error=err,
        )
        for kind, ds in (("native", native), ("compared", coarse)):
            _write_record(
                dirs[kind],
                _record(
                    ref, ds, dirs[kind], name=dirs[kind].name, status=status, grids=grids, native=kind == "native", extra=extra
                ),
            )

    (campaign_dir / FS_SWEEP).mkdir(parents=True, exist_ok=True)
    progress_record("running")
    try:
        with native.lock(), coarse.lock():
            for c, sk in enumerate(chunks):
                t0 = time.perf_counter()
                log(f"[{_now()}] chunk {c + 1}/{len(chunks)}: {len(sk):,} skewers")
                cofm = np.zeros((len(sk), 3))
                cofm[:, a], cofm[:, b] = sk[:, 0] * (box / rds.n_ref), sk[:, 1] * (box / rds.n_ref)
                axis = np.full(len(sk), rds.axis, dtype=np.int32)
                times = {}
                with contextlib.redirect_stdout(_Progress(log, "?")) as pr:
                    fs = Spectra(
                        int(rds.snap),
                        str(sim_path),
                        cofm,
                        axis,
                        nbins=grids["n_fine"],
                        res=None,
                        savefile="t.hdf5",
                        savedir=str(campaign_dir / FS_SWEEP),
                        reload_file=True,
                        quiet=True,
                    )
                    if abs(fs.vmax - grids["vmax"]) > 1e-9 * grids["vmax"] or fs.nbins != grids["n_fine"]:
                        raise RuntimeError("fake_spectra's pixels changed between chunks")
                    taus = []
                    for lid in rds.line_ids:
                        pr.what, pr.next = lid, pr.every
                        t1 = time.perf_counter()
                        taus.append(np.asarray(fs.get_tau(*FS_LINES[lid]), dtype=np.float64))
                        fs.tau.clear()
                        times[lid] = time.perf_counter() - t1
                del fs
                tau = taus  # per line (m, n_fine) float64, in the order of sk
                for lid, t in zip(rds.line_ids, tau):
                    if not np.all(np.isfinite(t)):
                        raise FloatingPointError(
                            f"chunk {c}: tau of {lid} not finite in {np.mean(~np.isfinite(t)):.2e} of the pixels"
                        )
                t1 = time.perf_counter()
                srt = np.argsort(_keys(sk, rds.n_ref))  # the batches in the lattice's order
                for bi, s0 in enumerate(range(0, len(sk), BATCH)):
                    sel = srt[s0 : s0 + BATCH]
                    attrs = dict(
                        code="fake_spectra",
                        fs_version=FS_VERSION,
                        fs_commit=FS_COMMIT,
                        run=run_id,
                        chunk=c,
                        precision="float64 (fake_spectra), stored float32",
                        device="cpu (OpenMP)",
                    )
                    bname = f"fs_{run_id}_{c:03d}_{bi:03d}"
                    native.write_batch(sk[sel], np.stack([t[sel] for t in tau]).astype(np.float32), name=bname, attrs=attrs)
                    tc = np.stack([tau[j][sel] @ W[lid] for j, lid in enumerate(rds.line_ids)])
                    coarse.write_batch(sk[sel], tc.astype(np.float32), name=bname, attrs=attrs)
                times["write"] = time.perf_counter() - t1
                times["chunk"] = time.perf_counter() - t0
                chunk_log.append(
                    dict(
                        chunk=c,
                        skewers=int(len(sk)),
                        finished=_now(),
                        seconds={k: round(v, 2) for k, v in times.items()},
                        tau_max={lid: float(tau[j].max()) for j, lid in enumerate(rds.line_ids)},
                        tau_min={lid: float(tau[j].min()) for j, lid in enumerate(rds.line_ids)},
                    )
                )
                del tau, taus
                log(
                    f"[{_now()}] chunk {c + 1}/{len(chunks)} done in {times['chunk']:.0f} s ("
                    + ", ".join(f"{k} {v:.0f} s" for k, v in times.items() if k != "chunk")
                    + ")"
                )
                progress_record("running")
    except BaseException as e:  # noqa: BLE001 - recorded, then raised again
        progress_record("interrupted" if isinstance(e, KeyboardInterrupt) else "failed", f"{type(e).__name__}: {e}")
        raise
    for ds in (native, coarse):
        if not ds.complete(n):
            progress_record("failed", f"{ds.path}: the {n}^2 lattice is not complete")
            raise RuntimeError(f"{ds.path}: the {n}^2 lattice is not complete")
    wall = time.perf_counter() - t_start
    seconds = {}
    for ch in chunk_log:
        for k, v in ch["seconds"].items():
            seconds[k] = seconds.get(k, 0.0) + v
    extra = dict(
        run_id=run_id,
        started=started,
        finished=_now(),
        wall_s=wall,
        chunks=chunk_log,
        n_chunks=len(chunks),
        timings=dict(wall_s=wall, computed=int(len(todo)), reused=int(len(ind) - len(todo)), **seconds),
        error=None,
    )
    out = None
    for kind, ds in (("native", native), ("compared", coarse)):
        rec = _record(ref, ds, dirs[kind], name=dirs[kind].name, status="done", grids=grids, native=kind == "native", extra=extra)
        rec["dataset"]["n_per_axis"] = n
        rec["outputs"] = dict(
            files={_rel(f, dirs[kind]): f.stat().st_size for f in ds.batch_files()}
        )  # as the launcher's (runs.run_state)
        _write_record(dirs[kind], rec)
        ds.write_run(dict(rec, run_id=run_id))
        out = rec if kind == "compared" else out
    log(f"[{_now()}] done: {len(todo):,} skewers in {wall:.0f} s; run folders {dirs['compared']}, {dirs['native']}")
    return out


def status(campaign_dir, reference=REFERENCE) -> str:
    """The state of the fake_spectra runs: each run folder's status, chunks and time."""
    campaign_dir = Path(campaign_dir).expanduser()
    lines = []
    for d in sorted((campaign_dir / FS_SWEEP).glob("*/run.json")):
        r = json.loads(d.read_text())
        done = sum(c["skewers"] for c in r.get("chunks", []))
        secs = sum(c["seconds"]["chunk"] for c in r.get("chunks", []))
        lines.append(
            f"{d.parent.name:<16} {r['status']:<11} chunks {len(r.get('chunks', []))}/{r.get('n_chunks')} "
            f"({done:,}/{r.get('n_todo', done):,} skewers, {secs / 60:.0f} min); updated {r.get('updated', r.get('finished'))}"
            + (f"; error {r['error']}" if r.get("error") else "")
        )
    return "\n".join(lines) or f"no fake_spectra run in {campaign_dir / FS_SWEEP}"


def main(argv=None) -> int:
    from skewerjax_convergence.paths import CAMPAIGN_DIR

    p = argparse.ArgumentParser(
        description="fake_spectra on the skewers of the GPU campaign's TNG50-2 512^2 run (skewerjax_convergence.fake_spectra)."
    )
    p.add_argument("command", choices=("run", "status"))
    p.add_argument("--out", default=str(CAMPAIGN_DIR), help="the campaign (default $SKEWERJAX_CAMPAIGN)")
    p.add_argument("--n", type=int, default=None, help="a coarser lattice than the reference's (a test)")
    p.add_argument("--chunk", type=int, default=CHUNK, help="skewers per call of fake_spectra")
    p.add_argument(
        "--factor",
        type=int,
        default=FS_FACTOR,
        help=f"fake_spectra's pixels per 1 km/s pixel (default {FS_FACTOR}: 0.5 km/s; 1 and 4 for the pixel test)",
    )
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.command == "status":
        print(status(a.out))
        return 0

    def log(s):  # the process's own stdout: fake_spectra's is redirected while it runs
        sys.__stdout__.write(s + "\n")
        sys.__stdout__.flush()

    run(a.out, n=a.n, chunk=a.chunk, factor=a.factor, dry_run=a.dry_run, log=log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
