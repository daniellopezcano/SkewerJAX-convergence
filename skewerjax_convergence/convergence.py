"""The statistics of the stored skewers of a run and their convergence between the runs of a sweep (notebooks 02 to
04), measured with SkewerJAX-stats' estimators: ``skewer_p1d`` and ``skewer_xi1d`` (P1D, xi1D along every skewer),
``decompose_1d`` (their split into orders and terms) and ``lattice_grid`` / ``measure_lattice`` (P and xi in 3D on the
lattice of skewers: isotropic, in the (par, perp) plane, in mu wedges). Nothing here re-implements an estimator.

**A run** (``campaign_run``): a folder ``<out>/<sweep>/<run>/`` of the launcher (``run.json``) that names its n x n
lattice in a dataset of the skewer store. ``run_statistics`` reads that lattice batch file by batch file (a 1024^2
lattice of TNG50-2 at 1 km/s is 33 GB of tau, never held at once) in two passes:

1. the transmission T_j = exp(-tau_j) of every line and their products over every subset B of the lines (the total
   transmission is the product of all), summed over the lattice (the means T_bar_j and T_bar of the lattice: one
   snapshot, every pixel at the same a, so the mean over every pixel, SkewerJAX-stats' ``mean="redshift"`` with one
   scale factor), and averaged over the ``n_los_3d`` pixels of the 3D lattice (``rebin_pixels``: each coarse pixel the
   overlap-weighted mean of the fine ones, the flux an instrument of that resolution would record);
2. with the means known: P1D and xi1D of the overflux delta = T / T_bar - 1 of every line and of the total
   (``skewer_p1d``, ``skewer_xi1d``) and of every order and pair of subset terms (``decompose_1d`` with the lattice's
   means), summed over the skewers.

**3D** (``measure_lattice`` on ``lattice_grid``): the subset fields F_A = delta_A / (1 + C), delta_A = prod_{j in A}
delta_j, C = T_bar / prod_j T_bar_j - 1 (``skewerjax_stats.decomposition``), are built on the 3D lattice from the averaged
products (delta_A is a polynomial in the T_j, so its average over a coarse pixel is the same polynomial of the averaged
products: the decomposition stays exact on the coarse pixels; ``decompose_fields`` would multiply averaged fields
instead). Every estimator is bilinear, so the symmetric cross term of two subset fields is P[F_A + F_B] - P[F_A] -
P[F_B] (polarisation): one ``measure_lattice`` per subset and per pair of subsets, every field scaled to unit rms
first (the float32 cancellation then stays near the rounding of the larger term: below 1e-5 of the Lya x Si III cross
term, ~1e-4 of the order-3 terms, against ``decompose(group="pair")`` without averaging). F_{} = -C / (1 + C) is a
constant with power at k = 0 only, which the 3D statistics drop: orders 0 and 1 vanish. The total is measured directly
and the sum of its terms checked against it (``meta["checks"]``); the overflux of a line is delta_j = (1 + C) F_j.

**Comparisons** (``compare_runs``): X_run / X_ref - 1 per bin, the difference normalised for display
(``normalised_difference``), and ``k_max_table``: the largest k up to which every bin is within a tolerance. No errors:
the runs are compared as measured (the statistics of one line of sight hold no ensemble).

The results of a run are cached (``cached_run_statistics``: ``<out>/_statistics``), keyed by the dataset, the lattice
and the ``StatsSettings``. ``python -m skewerjax_convergence.convergence --out <out> --sweep <sweep>`` computes them
from a terminal.

**The mean flux** (``StatsSettings.target_mean_flux``, ``target_mean_flux``): as SkewerJAX-stats' notebook 04
(``rescale_optical_depth``), tau of each line may be multiplied by the one factor A_j that brings its mean transmission
over the lattice to a target, <exp(-A_j tau_j)> = F_bar_j, before every statistic (the default of notebooks 02 and 04 and
of the command line: the DESI DR1 mean flux of Chaves-Montero et al. at the snapshot's z, Lya and Si III). A_j is solved
on a fine histogram of tau gathered in a first pass over the files (``_tau_histogram``, ``_solve_tau_scale``: the lattice
holds tens of GB of tau); ``meta["tau_scale"]`` keeps it, ``meta["mean_flux_sim"]`` the
means before. None: tau as computed (the simulation's own normalisation).

**The linear P** (``linear_power_cells``): P_lin(k, z) of CLASS for the run's cosmology binned over the modes of every
cell of its lattice, as SkewerJAX-stats' ``linear_power_on_grid``, cached beside the statistics; ``ratio_to_linear``
divides the comparisons of P(k, mu) by it, cell by cell (P_3D(k, mu) / P_lin(k), SkewerJAX-stats' notebook 04).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

STATS_VERSION = 2  # bump when the content of run_statistics changes: the cache keys change with it (2: no jackknife)
ZERO = "𝒞"  # skewerjax_stats.orders.ZERO_ORDER_KEY: the subset key of F_{} (the C term)


# --------------------------------------------------------------------------- small helpers
def _pad(x, n: int) -> np.ndarray:
    """``x`` (..., m) cut or padded with NaN to (..., n) (a lattice of fewer skewers has fewer |k| bins: a prefix of the
    reference's edges)."""
    x = np.asarray(x, dtype=float)
    if x.shape[-1] >= n:
        return x[..., :n]
    return np.concatenate([x, np.full(x.shape[:-1] + (n - x.shape[-1],), np.nan)], axis=-1)


def rebin_pixels(F, n_coarse: int) -> np.ndarray:
    """The average of F (..., N_fine), piecewise constant on N_fine pixels over one period, over each of ``n_coarse``
    pixels of the same period: every fine pixel weighted by its overlap with the coarse one (the grids need not nest; a
    fine pixel overlaps at most two coarse ones). The transmission of a coarser pixel grid seen by an instrument that
    averages the flux over each pixel."""
    F = np.asarray(F)
    flat = F.reshape(-1, F.shape[-1])
    out = (_rebin_matrix(F.shape[-1], n_coarse).T @ flat.astype(np.float64).T).T
    return out.reshape(F.shape[:-1] + (int(n_coarse),))


def _rebin_matrix(n_fine: int, n_coarse: int):
    """The sparse (n_fine, n_coarse) matrix of ``rebin_pixels``: column c holds the overlaps of the fine pixels with the
    coarse pixel c over its width."""
    from scipy import sparse

    n_f, n_c = int(n_fine), int(n_coarse)
    if not 1 <= n_c <= n_f:
        raise ValueError(f"n_coarse must be in [1, {n_f}], got {n_coarse}.")
    j = np.arange(n_f)
    lo, hi = j * n_c, (j + 1) * n_c  # the fine pixel j in units of 1 / (n_f n_c) of the period (a coarse pixel: n_f)
    c0 = lo // n_f
    split = np.minimum((c0 + 1) * n_f, hi)
    rows = np.concatenate([j, j])
    cols = np.concatenate([c0, np.minimum(c0 + 1, n_c - 1)])
    w = np.concatenate([split - lo, hi - split]) / n_f
    return sparse.csr_matrix((w, (rows, cols)), shape=(n_f, n_c))


def subsets(n_lines: int) -> list:
    """The non-empty subsets of the lines (tuples of indices), singles first, then pairs, ... (the order of
    ``skewerjax_stats.decomposition.subset_terms``)."""
    return [m for r in range(1, int(n_lines) + 1) for m in combinations(range(int(n_lines)), r)]


def subset_name(members, line_ids) -> str:
    """The name of a subset field: its line ids joined by "+" ("HI-LyA", "HI-LyA+SiIII-1206"); ``ZERO`` for the empty one."""
    return "+".join(line_ids[i] for i in members) if members else ZERO


def pair_name(a: str, b: str) -> str:
    """The name of the symmetric term of two subset fields, "A|B" (A before B in the order of ``subsets``)."""
    return f"{a}|{b}"


# --------------------------------------------------------------------------- the runs of a sweep
def campaign_run(out, sweep: str, name: str) -> dict:
    """The record of a finished run of the launcher, ``<out>/<sweep>/<name>/run.json``, with ``path`` (the folder) and
    ``store`` (the root of its dataset's store, resolved). A ValueError if the run is not done."""
    d = Path(out).expanduser() / sweep / name
    rec = json.loads((d / "run.json").read_text())
    if rec.get("status") != "done" or "dataset" not in rec:
        raise ValueError(f"{d}: the run is not finished (status {rec.get('status')!r}).")
    rec["path"] = d
    rec["store"] = (d / rec["dataset"]["root"]).resolve()
    return rec


def run_dataset(rec: dict):
    """The ``store.SkewerDataset`` of a run record (``campaign_run``)."""
    from skewerjax_convergence.store import SkewerDataset

    ds = rec["dataset"]
    return SkewerDataset.open(rec["store"], ds["sim"], ds["snap"], ds["axis"], ds["hash"])


CAMPAIGN_N_VALUES = (64, 128, 256, 512, 1024)  # the lattices of the GPU campaign: the bins of notebooks 02 to 04
# The wedges of P(k, mu) of notebooks 02 to 04, those of SkewerJAX-stats' notebook 04 (and of ForestFlow, Chaves-Montero
# et al.): 4 wedges linear in mu, and |k| bins of equal steps in log10 k, the first centred on k_f (``log_k_edges``)
CAMPAIGN_PK_MU_EDGES = (0.0, 0.25, 0.5, 0.75, 1.0)
CAMPAIGN_DLOGK_MU = 0.1225  # [dex]: the spacing of the points of ForestFlow's P_3D, about 8 per decade


# --------------------------------------------------------------------------- settings
def _floats(x) -> tuple:
    return tuple(float(v) for v in np.asarray(x, dtype=float).ravel())


def log_k_edges(k_f: float, k_max: float, dlog10k: float) -> np.ndarray:
    """|k| bins of equal steps ``dlog10k`` in log10 k, the first centred on ``k_f`` in log k (edges k_f 10^(dlog10k (i -
    1/2))), up to ``k_max``: the last edge the largest at or below it, then one narrower bin to ``k_max`` if more than
    half a step is left (SkewerJAX-stats' notebook 04, ``MU_EDGES_P_KBINS``)."""
    k_f, k_max, s = float(k_f), float(k_max), float(dlog10k)
    if not (s > 0 and k_max > k_f > 0):
        raise ValueError(f"log_k_edges needs dlog10k > 0 and k_max > k_f > 0, got {dlog10k}, {k_max}, {k_f}.")
    n = int(np.floor(np.log10(k_max / k_f) / s + 0.5))
    e = k_f * 10.0 ** (s * (np.arange(n + 1) - 0.5))
    if k_max / e[-1] > 10.0 ** (0.5 * s):
        e = np.append(e, k_max)
    return e


MEAN_FLUX_DESI_DR1 = "DESI DR1"  # ``target_mean_flux``: the mean flux of Chaves-Montero et al. (DESI DR1 P1D) at z


def target_mean_flux(spec, z: float, line_ids) -> tuple | None:
    """The targets of ``StatsSettings.target_mean_flux`` for the lines ``line_ids`` at redshift ``z``, as
    SkewerJAX-stats' notebook 04's ``TARGET_MEAN_FLUX``: "DESI DR1" (``MEAN_FLUX_DESI_DR1``) the fit of Chaves-Montero
    et al. to the DESI DR1 P1D (SkewerJAX-stats' ``reference_data.mean_flux_desi_dr1``; Lya its F_bar(z), Si III F_bar
    ** A, A = f_SiIII / (1 - F_bar); other lines unchanged); a dict {line id: F_bar or None} or a sequence of one
    F_bar (or None) per line; None: tau as computed. Returns ((line id, F_bar), ...) of the lines rescaled, or
    None."""
    if spec is None:
        return None
    line_ids = [str(x) for x in line_ids]
    if isinstance(spec, str):
        if spec.strip().lower().replace(" ", "") != MEAN_FLUX_DESI_DR1.lower().replace(" ", ""):
            raise ValueError(f"target_mean_flux: unknown target {spec!r} (only {MEAN_FLUX_DESI_DR1!r}, a dict, a list or None)")
        from skewerjax_stats.reference_data import mean_flux_desi_dr1

        mf = mean_flux_desi_dr1(float(z))
        spec = {"HI-LyA": mf["lya"], "SiIII-1206": mf["siiii"]}
    elif not isinstance(spec, dict):
        spec = list(spec)
        if len(spec) != len(line_ids):
            raise ValueError(f"target_mean_flux: {len(spec)} targets for {len(line_ids)} lines")
        spec = dict(zip(line_ids, spec))
    out = tuple((lid, float(spec[lid])) for lid in line_ids if spec.get(lid) is not None)
    return out or None


@dataclass(frozen=True)
class StatsSettings:
    """The bins and options of ``run_statistics``, shared by every run of a sweep (``for_sweep``).

    k_edges : |k| bins [1/cMpc] (also the k_perp columns of the (k_par, k_perp) plane, and the |k| bins of the wedges of
    P unless ``k_mu_edges`` gives their own; each lattice cuts them at its own smallest Nyquist frequency, a prefix of
    the edges); r_edges, rperp_edges : |r| (and the wedges of xi) and r_perp bins [cMpc]; pk_mu_edges, xi_mu_edges : the
    mu wedges of P and xi; k_mu_edges : the |k| bins of the wedges of P (None: ``k_edges``); target_mean_flux : ((line id,
    F_bar), ...) the mean transmissions tau is rescaled to, line by line (``target_mean_flux``; a line not named keeps its
    tau; None: tau as computed, the simulation's normalisation); n_los_3d : the pixels of the
    3D lattice along the line of sight (the flux averaged over them); chunk :
    skewers per call of the 1D estimators (memory only)."""

    k_edges: tuple
    r_edges: tuple
    rperp_edges: tuple
    pk_mu_edges: tuple = _floats(np.linspace(0.0, 1.0, 9))
    xi_mu_edges: tuple = (0.0, 0.5, 0.8, 0.95, 1.0)
    k_mu_edges: tuple | None = None
    target_mean_flux: tuple | None = None
    n_los_3d: int = 256
    chunk: int = field(default=2048, compare=False)

    def __post_init__(self):
        for name in ("k_edges", "r_edges", "rperp_edges", "pk_mu_edges", "xi_mu_edges"):
            object.__setattr__(self, name, _floats(getattr(self, name)))
        if self.k_mu_edges is not None:
            object.__setattr__(self, "k_mu_edges", _floats(self.k_mu_edges))
        t = self.target_mean_flux
        if t is not None:
            t = tuple((str(k), float(v)) for k, v in (t.items() if isinstance(t, dict) else t))
            if not t or any(not 0.0 < v < 1.0 for _, v in t):
                raise ValueError(f"StatsSettings: target_mean_flux needs one or more lines, each F_bar in (0, 1): {t}")
            object.__setattr__(self, "target_mean_flux", t)

    @classmethod
    def for_sweep(
        cls,
        L: float,
        n_values,
        *,
        n_los_3d: int = 256,
        pk_mu_edges=CAMPAIGN_PK_MU_EDGES,
        dlogk_mu: float | None = CAMPAIGN_DLOGK_MU,
        **kw,
    ) -> StatsSettings:
        """The settings of a sweep of lattices ``n_values`` in a box L [cMpc]: |k| one bin per mode to 3.5 k_f, steps
        of 0.4 k_f to min(2, k_N), then 12 log bins to k_N (``set_k_edges``), k_N the smallest Nyquist frequency of the
        finest lattice (min(pi n / L, pi n_los_3d / L)); |r| and r_perp the bins of SkewerJAX-stats' notebook 04 on
        the coarsest lattice's spacing (one bin per separation to 2 and 3 spacings, then steps of the spacing to L /
        2), so that every lattice has the same bins. The wedges of P: ``pk_mu_edges`` (default 4, linear in mu) on |k|
        bins of ``dlogk_mu`` dex from k_f to k_N (``log_k_edges``; None: the |k| bins above), those of
        SkewerJAX-stats' notebook 04; ``pk_mu_edges=np.linspace(0, 1, 9), dlogk_mu=None`` gives the settings of the
        first statistics of the campaign (8 wedges on the |k| bins)."""
        from skewerjax_stats import set_k_edges, set_r_edges, set_rperp_edges

        L = float(L)
        n_values = sorted(int(n) for n in n_values)
        kf = 2 * np.pi / L
        knyq = min(np.pi * n_values[-1] / L, np.pi * int(n_los_3d) / L)
        k = set_k_edges(kf, k_1=3.5 * kf, k_2=min(2.0, knyq), k_max=knyq, dk_factor=0.4, n_log=12)
        d = L / n_values[0]
        r = set_r_edges(d, L / int(n_los_3d), L=L, r_1=2 * d, r_2=L / 2, r_max=L / 2, dr_factor=1.0, n_log=0, merge_empty=True)
        rq = set_rperp_edges(d, L=L, r_1=3 * d, r_2=L / 2, r_max=L / 2, dr_factor=1.0, n_log=0, merge_empty=True)
        km = None if dlogk_mu is None else log_k_edges(kf, knyq, dlogk_mu)
        return cls(
            k_edges=k,
            r_edges=r,
            rperp_edges=rq,
            pk_mu_edges=pk_mu_edges,
            k_mu_edges=km,
            n_los_3d=int(n_los_3d),
            **kw,
        )

    def key(self) -> str:
        """A short hash of everything that changes the results (``chunk`` does not; ``k_mu_edges`` and
        ``target_mean_flux`` None are left out, so such settings keep the key they had before those fields existed)."""
        d = asdict(self)
        d.pop("chunk")
        for name in ("k_mu_edges", "target_mean_flux"):
            if d[name] is None:
                d.pop(name)
        d["version"] = STATS_VERSION
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]

    def grid(self, n: int, L: float, log=None):
        """The ``lattice_grid`` of an n x n lattice with these bins (``n_los_3d`` pixels along the line of sight)."""
        from skewerjax_stats import lattice_grid

        return lattice_grid(
            n,
            n,
            self.n_los_3d,
            L,
            L / n,
            k_edges=np.asarray(self.k_edges),
            r_edges=np.asarray(self.r_edges),
            rperp_edges=np.asarray(self.rperp_edges),
            k_mu_edges=None if self.k_mu_edges is None else np.asarray(self.k_mu_edges),
            xi_mu_edges=np.asarray(self.xi_mu_edges),
            pk_mu_edges=np.asarray(self.pk_mu_edges),
            log=log,
        )


# --------------------------------------------------------------------------- reading a lattice file by file
def _lattice_plan(ds, n: int):
    """The batch files holding the n x n lattice of the dataset ``ds`` and, per file, (rows in the file, rows in the
    lattice), every skewer once (the store's index); the lattice's indices (n^2, 2), a-major."""
    from skewerjax_convergence.store import _keys, check_n, lattice_indices

    n = check_n(n, ds.n_ref)
    ind = lattice_indices(n, ds.n_ref)
    keys = _keys(ind, ds.n_ref).tolist()
    idx = ds.index(refresh=True)
    miss = sum(k not in idx for k in keys)
    if miss:
        raise ValueError(f"{ds.path}: the {n} x {n} lattice is not complete ({miss} of {n * n} skewers missing).")
    by_file = {}
    for i, k in enumerate(keys):
        f, r = idx[k]
        by_file.setdefault(f, []).append((r, i))
    plan = []
    for f in sorted(by_file):
        pairs = sorted(by_file[f])
        plan.append((f, np.array([r for r, _ in pairs]), np.array([i for _, i in pairs])))
    return plan, ind


def _read(f, rows, line_ids) -> np.ndarray:
    """tau (n_lines, len(rows), N_pix) float32 of the rows ``rows`` (increasing) of a batch file."""
    import h5py

    with h5py.File(f, "r") as h:
        out = []
        for lid in line_ids:
            d = h[f"tau/{lid}"]
            out.append(d[...][rows] if rows.size > d.shape[0] // 4 else d[rows])
    return np.stack(out)


# --------------------------------------------------------------------------- the mean flux: tau rescaled line by line
_TAU_LOG10 = (-12.0, 8.0, 50_000)  # the histogram of tau: log10 tau from, to, bins (relative width 9e-4)


def _tau_histogram(tau, acc=None) -> dict:
    """Add tau (n_lines, ...) to the per-line histogram ``acc`` in log10 |tau| (``_TAU_LOG10``), the positive and the
    negative tau apart (the noise of the computation leaves some tau of the weak lines slightly below 0; rescaled by a
    large factor they count, as in ``rescale_optical_depth``): per bin the count and the sums of tau and tau^2 (|tau|
    below the range in the first bin, above in the last; tau = 0 counted apart), the sum of exp(-tau) (the mean as
    computed) and the smallest tau. Returns ``acc``."""
    lo, hi, nb = _TAU_LOG10
    n_l = tau.shape[0]
    if acc is None:
        z = lambda: np.zeros((n_l, 2 * nb))  # noqa: E731
        acc = dict(n=z(), s1=z(), s2=z(), n0=np.zeros(n_l), sT=np.zeros(n_l), tmin=np.full(n_l, np.inf))
    for j in range(n_l):
        t = np.asarray(tau[j], dtype=np.float64).ravel()
        acc["sT"][j] += np.exp(-t).sum()
        acc["tmin"][j] = min(acc["tmin"][j], t.min())
        nz = t != 0
        acc["n0"][j] += t.size - np.count_nonzero(nz)
        t = t[nz]
        i = np.clip(((np.log10(np.abs(t)) - lo) * (nb / (hi - lo))).astype(np.int64), 0, nb - 1) + nb * (t < 0)
        acc["n"][j] += np.bincount(i, minlength=2 * nb)
        acc["s1"][j] += np.bincount(i, weights=t, minlength=2 * nb)
        acc["s2"][j] += np.bincount(i, weights=t * t, minlength=2 * nb)
    return acc


def _solve_tau_scale(acc, j: int, F: float, *, tol: float = 1e-13, max_iter: int = 100) -> float:
    """The factor A of line j with <exp(-A tau)> = F on the histogram of ``_tau_histogram``: in every bin exp(-A tau)
    expanded about the bin's mean tau to second order (its variance), the error of the bins' width ~1e-10 in F; Newton's
    method from A = 0 on ln <exp(-A tau)> (convex, decreasing: the iterates rise to the root), as SkewerJAX-stats'
    ``rescale_optical_depth``."""
    n, s1, s2, n0 = acc["n"][j], acc["s1"][j], acc["s2"][j], acc["n0"][j]
    N = n.sum() + n0
    k = n > 0
    n, m = n[k], s1[k] / n[k]
    v = np.maximum(s2[k] / n - m * m, 0.0)
    if not 0.0 < F < 1.0 or n.sum() == 0:
        raise ValueError(f"the mean flux of line {j}: target {F} outside (0, 1) or tau = 0 everywhere")
    A, lnF = 0.0, np.log(F)
    for _ in range(max_iter):
        e = np.exp(-A * m)
        g = e * (1.0 + 0.5 * A * A * v)  # <exp(-A tau)> in the bin
        dg = e * (A * v - m * (1.0 + 0.5 * A * A * v))  # its derivative in A
        mean = (n0 + (n * g).sum()) / N
        h = np.log(mean) - lnF
        if abs(h) < tol:
            return float(A)
        A -= h / ((n * dg).sum() / N / mean)
    raise ValueError(f"the mean flux of line {j}: no convergence in {max_iter} steps (|residual| {abs(h):.1e})")


# --------------------------------------------------------------------------- the statistics of one run
def _positive_lags(xi, n: int) -> np.ndarray:
    """xi1D on the centred lags of ``decompose_1d`` (..., n) at the lags 0 .. n // 2 (those of ``skewer_xi1d``): the
    lag -n / 2 of an even n is the lag +n / 2 of the periodic skewer."""
    x = np.asarray(xi)
    pos = x[..., n // 2 :]
    return np.concatenate([pos, x[..., :1]], axis=-1) if n % 2 == 0 else pos


def run_statistics(ds, n: int, settings: StatsSettings, *, log=None, measure_3d: bool = True, measure_1d: bool = True) -> dict:
    """The statistics of the n x n lattice of the dataset ``ds`` (``store.SkewerDataset``) (module docstring). Returns a dict (``save_statistics`` / ``load_statistics`` keep it):

    * ``meta``: sim, snap, axis, hash, n, n_ref, line_ids, fields (the lines and "total"), N_pix, dv [km/s], period
      [km/s], L [cMpc], u [km/s per cMpc], a, z, C, target_mean_flux, tau_scale {line: A_j} (1:
      tau as computed), mean_flux_sim {line: the mean before the rescaling} (None without targets), timings [s], checks;
    * ``mean_flux`` (F,): the mean transmission of every field;
    * ``axes``: ``p1d`` k (N_pix // 2 + 1,) [s/km], ``xi1d`` the lags (N_pix // 2 + 1,) [km/s], and the 3D bins of
      ``GridStatistics3D.axes`` (k_iso, k_mu, r_iso, r_mu, kpar, kperp, rpar, rperp, the edges and the counts);
    * for every statistic S ("p1d", "xi1d", and the ``GRID_KEYS`` of 3D: "P_iso", "P_map", "P_mu", "xi_iso", "xi_map",
      "xi_mu", "P_kperp0", "P_kpar0"): ``S`` {quantity: value}. The quantities: the
      fields (every line and "total"); the orders "order n" (1D: n = 0 .. 2 N_lines; 3D: n = 2 .. 2 N_lines, orders 0
      and 1 vanish at k != 0); the symmetric terms of two subset fields "A|B" (``pair_name``; 1D with the C terms).

    ``measure_3d=False`` skips the 3D statistics (the 1D ones of large lattices in minutes); ``measure_1d=False`` the
    second pass, P1D and xi1D (the 3D statistics alone: ``cached_run_statistics`` then takes the 1D ones of another cached
    file of the lattice, which no bin changes)."""
    from skewerjax_stats import decompose_1d, measure_lattice, skewer_p1d, skewer_xi1d

    say = log or (lambda *_: None)
    t_start = time.perf_counter()
    timings = {}
    cfg = ds.config
    line_ids = tuple(ds.line_ids)
    n_l = len(line_ids)
    fields = (*line_ids, "total")
    p = cfg["options"]["pixels"]
    snap = cfg["snapshot"]
    n_pix, dv, period = int(p["n_pix"]), float(p["dv_kms"]), float(p["period_kms"])
    L, u = float(snap["box_cMpc"]), float(snap["u_kms_per_cMpc"])
    plan, _ = _lattice_plan(ds, n)
    n_sk = n * n
    subs = subsets(n_l)  # the non-empty subsets of the lines
    names = [subset_name(m, line_ids) for m in subs]
    n3 = int(settings.n_los_3d)
    W = _rebin_matrix(n_pix, n3) if measure_3d else None
    checks = {}

    # ---- pass 0 (``settings.target_mean_flux``): the factors A_j of tau, <exp(-A_j tau_j)> = F_bar_j over the lattice
    targets = dict(settings.target_mean_flux or ())
    unknown = sorted(set(targets) - set(line_ids))
    if unknown:
        raise ValueError(f"target_mean_flux names lines not in the dataset: {unknown} (lines {list(line_ids)})")
    tau_scale = np.ones(n_l)
    mean_sim = None
    if targets:
        t0 = time.perf_counter()
        hist = None
        for f, rows, _dest in plan:
            hist = _tau_histogram(_read(f, rows, line_ids), hist)
        mean_sim = hist["sT"] / (n_sk * n_pix)
        for j, lid in enumerate(line_ids):
            if lid in targets:
                tau_scale[j] = _solve_tau_scale(hist, j, targets[lid])
        for j, lid in enumerate(line_ids):  # tau < 0 (noise) times A_j: T > 1 in those pixels
            checks[f"mean flux: {lid} fraction of tau < 0"] = float(hist["n"][j, _TAU_LOG10[2] :].sum() / (n_sk * n_pix))
            checks[f"mean flux: {lid} min of A tau"] = float(tau_scale[j] * hist["tmin"][j])
        del hist
        timings["pass 0 (mean flux)"] = time.perf_counter() - t0
        say(
            f"{ds.sim} {n}^2: pass 0 {timings['pass 0 (mean flux)']:.0f} s; tau x "
            + ", ".join(
                f"{lid} {tau_scale[j]:.5f} (<T> {mean_sim[j]:.5f} -> {targets[lid]:.5f})"
                for j, lid in enumerate(line_ids)
                if lid in targets
            )
        )
    scale32 = tau_scale.astype(np.float32)[:, None, None]

    def read_tau(f, rows):
        """tau (n_lines, m, N_pix) float32 of a file, each line times its factor A_j (pass 0; none without targets)."""
        tau = _read(f, rows, line_ids)
        if targets:
            tau *= scale32
        return tau

    # ---- pass 1: the means and the products of the transmissions averaged over the 3D pixels
    t0 = time.perf_counter()
    sumT = np.zeros(n_l + 1)
    R = np.empty((len(subs), n_sk, n3), np.float32) if measure_3d else None
    for f, rows, dest in plan:
        T = np.exp(-read_tau(f, rows).astype(np.float64))  # (n_l, m, N_pix)
        prods = []
        for m in subs:
            P = T[m[0]].copy()
            for j in m[1:]:
                P *= T[j]
            prods.append(P)
        sumT += [T[j].sum() for j in range(n_l)] + [prods[-1].sum()]  # the lines, the total
        if measure_3d:
            for s, P in enumerate(prods):
                R[s, dest] = (W.T @ P.T).T.astype(np.float32)
    Tbar = sumT / (n_sk * n_pix)  # (n_l + 1,): the lines, the total
    C = float(Tbar[-1] / np.prod(Tbar[:-1]) - 1.0)
    timings["pass 1 (means, 3D pixels)"] = time.perf_counter() - t0
    if targets:  # the means reached: the target to the precision of the histogram (and of tau in float32)
        checks["mean flux: max |T_bar / target - 1|"] = float(
            max(abs(Tbar[j] / targets[lid] - 1.0) for j, lid in enumerate(line_ids) if lid in targets)
        )
    say(
        f"{ds.sim} {n}^2: pass 1 {timings['pass 1 (means, 3D pixels)']:.0f} s; mean flux "
        + ", ".join(f"{f} {t:.5f}" for f, t in zip(fields, Tbar))
        + f"; C = {C:.3e}"
    )

    # ---- pass 2: P1D and xi1D of the fields and of the decomposition, summed over the skewers (``measure_1d``)
    out = {}
    if measure_1d:
        t0 = time.perf_counter()
        acc = {}  # name -> the sum over the skewers
        mt = np.repeat(Tbar[:, None], n_pix, axis=1)  # (n_l + 1, N_pix): the means of decompose_1d (one row per line, the total)
        lab_keys = None

        def add(name, value, m):
            acc[name] = acc.get(name, 0.0) + m * np.asarray(value, dtype=np.float64)

        def flush(tau):
            nonlocal lab_keys
            m = tau.shape[1]
            T = np.exp(-tau.astype(np.float64))
            D = np.concatenate([T / Tbar[:-1, None, None], (T.prod(axis=0) / Tbar[-1])[None]]) - 1.0  # (F, m, N_pix)
            k, P = skewer_p1d(D, dv)
            lags, X = skewer_xi1d(D, dv)
            for j, fname in enumerate(fields):
                add(f"p1d/{fname}", P[j], m)
                add(f"xi1d/{fname}", X[j], m)
            s = decompose_1d(tau, dv, mt, mean="global")
            if lab_keys is None:
                lab_keys = s["pairs"]
            add("p1d_order", s["P_order"], m)
            add("xi1d_order", _positive_lags(s["xi_order"], n_pix), m)
            add("p1d_terms", s["P_terms"], m)
            add("xi1d_terms", _positive_lags(s["xi_terms"], n_pix), m)
            add("p1d_dec_total", s["P_total"], m)

        buf, nbuf = [], 0
        ch = max(1, int(settings.chunk))
        for f, rows, _dest in plan:
            tau = read_tau(f, rows)
            buf.append(tau)
            nbuf += tau.shape[1]
            while nbuf >= ch:
                cat = np.concatenate(buf, axis=1)
                flush(cat[:, :ch])
                buf, nbuf = [cat[:, ch:]], cat.shape[1] - ch
        if nbuf:
            flush(np.concatenate(buf, axis=1))
        del buf
        timings["pass 2 (P1D, xi1D)"] = time.perf_counter() - t0
        say(f"{ds.sim} {n}^2: pass 2 {timings['pass 2 (P1D, xi1D)']:.0f} s")

        out = {"p1d": {}, "xi1d": {}}
        for fname in fields:
            for st in ("p1d", "xi1d"):
                out[st][fname] = acc[f"{st}/{fname}"] / n_sk
        # the ordered pairs (A, B) of decompose_1d's labels "1", "2", "12", 𝒞
        keys1d = [tuple(x) for x in np.asarray(lab_keys).tolist()]
        lab_name = {ZERO: ZERO, **{"".join(str(i + 1) for i in m): nm for m, nm in zip(subs, names)}}
        for st in ("p1d", "xi1d"):
            v = acc[f"{st}_order"] / n_sk
            for o in range(v.shape[0]):
                out[st][f"order {o}"] = v[o]
            v = acc[f"{st}_terms"] / n_sk
            order = [ZERO, *names]
            for ia, a in enumerate(order):
                for b_ in order[ia:]:
                    i1 = keys1d.index(next(k for k in keys1d if lab_name[k[0]] == a and lab_name[k[1]] == b_))
                    if a == b_:
                        x = v[i1]
                    else:
                        i2 = keys1d.index(next(k for k in keys1d if lab_name[k[0]] == b_ and lab_name[k[1]] == a))
                        x = v[i1] + v[i2]
                    out[st][pair_name(a, b_)] = x
        dec_tot = acc["p1d_dec_total"] / n_sk
        checks["p1d: decompose_1d total vs skewer_p1d"] = float(
            np.max(np.abs(dec_tot - out["p1d"]["total"])) / np.max(np.abs(out["p1d"]["total"]))
        )
    k1 = 2 * np.pi * np.fft.rfftfreq(n_pix, dv)
    axes = {"p1d": k1, "xi1d": dv * np.arange(n_pix // 2 + 1)}

    # ---- 3D: the subset fields on the coarse lattice, one measure per subset and per pair of subsets
    if measure_3d:
        t0 = time.perf_counter()
        grid = settings.grid(n, L)
        timings["3D grid"] = time.perf_counter() - t0
        say(f"{ds.sim} {n}^2: 3D grid {grid.shape} in {timings['3D grid']:.0f} s")
        t0 = time.perf_counter()
        Tj = Tbar[:-1]
        Fs = []
        for m in subs:  # delta_A on the coarse pixels: sum over B in A of (-1)^{|A| - |B|} <prod_B T> / prod_B T_bar
            d = np.full((n_sk, n3), (-1.0) ** len(m), np.float64)
            for r_ in range(1, len(m) + 1):
                for sub in combinations(m, r_):
                    d += (-1.0) ** (len(m) - r_) * R[subs.index(sub)] / np.prod(Tj[list(sub)])
            Fs.append((d / (1.0 + C)).astype(np.float32))
        total = (R[-1].astype(np.float64) / Tbar[-1] - 1.0).astype(np.float32)
        del R
        timings["3D fields"] = time.perf_counter() - t0
        t0 = time.perf_counter()

        unit = [1.0 / max(float(np.std(x, dtype=np.float64)), 1e-30) for x in Fs]  # 1 / rms of every subset field
        G = [x * np.float32(sc) for x, sc in zip(Fs, unit)]  # each field at unit rms: a balanced polarisation
        auto = [measure_lattice(g, grid) for g in G]
        terms = {}
        for i, a in enumerate(names):
            terms[pair_name(a, a)] = {k_: v_ / unit[i] ** 2 for k_, v_ in auto[i].items()}
            for jj in range(i + 1, len(names)):
                both = measure_lattice(G[i] + G[jj], grid)
                terms[pair_name(a, names[jj])] = {
                    k_: (both[k_] - auto[i][k_] - auto[jj][k_]) / (unit[i] * unit[jj]) for k_ in both
                }
        del G, auto
        tot3 = measure_lattice(total, grid)
        timings["3D measures"] = time.perf_counter() - t0
        orders = {}
        for i, a in enumerate(subs):
            for jj in range(i, len(subs)):
                orders.setdefault(len(a) + len(subs[jj]), []).append(pair_name(names[i], names[jj]))
        for k_ in tot3:
            o_ = out[k_] = {q: np.asarray(terms[q][k_], float) for q in terms}
            for o, qs in sorted(orders.items()):
                o_[f"order {o}"] = sum(o_[q] for q in qs)
            s_full = sum(o_[q] for q in terms)
            o_["total"] = np.asarray(tot3[k_], float)
            top = np.nanmax(np.abs(tot3[k_])) if np.any(np.isfinite(tot3[k_])) else 0.0
            checks[f"{k_}: sum of the terms vs the total"] = float(np.nanmax(np.abs(s_full - tot3[k_])) / top) if top > 0 else 0.0
            for j, lid in enumerate(line_ids):  # delta_j = (1 + C) F_j
                o_[lid] = (1 + C) ** 2 * o_[pair_name(names[j], names[j])]
        axes.update({k_: np.asarray(v_) for k_, v_ in grid.axes().items()})
        say(f"{ds.sim} {n}^2: 3D {timings['3D measures']:.0f} s ({len(names) * (len(names) + 1) // 2 + 1} measures)")
        del grid, Fs, total

    timings["total"] = time.perf_counter() - t_start
    out["mean_flux"] = Tbar
    out["axes"] = axes
    out["meta"] = dict(
        sim=ds.sim,
        snap=int(ds.snap),
        axis=int(ds.axis),
        hash=ds.hash,
        n=int(n),
        n_ref=int(ds.n_ref),
        line_ids=list(line_ids),
        fields=list(fields),
        subsets=names,
        n_pix=n_pix,
        dv=dv,
        period=period,
        L=L,
        u=u,
        a=float(snap["a"]),
        z=float(snap["redshift"]),
        C=C,
        target_mean_flux=dict(targets) or None,
        tau_scale={lid: float(tau_scale[j]) for j, lid in enumerate(line_ids)},
        mean_flux_sim=None if mean_sim is None else {lid: float(mean_sim[j]) for j, lid in enumerate(line_ids)},
        measure_3d=bool(measure_3d),
        measure_1d=bool(measure_1d),
        stats_version=STATS_VERSION,
        settings=asdict(settings),
        settings_key=settings.key(),
        timings=timings,
        checks=checks,
    )
    return out


# --------------------------------------------------------------------------- the cache
def save_statistics(path, stats: dict) -> Path:
    """Write ``run_statistics``' dict to an .npz (arrays under "<statistic>/<quantity>" keys, the meta as JSON),
    atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"mean_flux": stats["mean_flux"]}
    for k, v in stats["axes"].items():
        arrays[f"axes/{k}"] = np.asarray(v)
    for st, d in stats.items():
        if st in ("meta", "axes", "mean_flux"):
            continue
        for q, v in d.items():
            arrays[f"{st}/{q}"] = np.asarray(v)
    arrays["meta"] = np.array(json.dumps(stats["meta"], default=float))
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return path


def load_statistics(path) -> dict:
    """The dict of ``save_statistics``."""
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            if k == "meta":
                out["meta"] = json.loads(str(z[k]))
            elif "/" in k:
                st, q = k.split("/", 1)
                out.setdefault(st, {})[q] = z[k]
            else:
                out[k] = z[k]
    return out


def statistics_path(cache_dir, rec_or_ds, n: int, settings: StatsSettings) -> Path:
    """Where the statistics of a lattice are cached: <cache_dir>/<sim>/snap_<snap>/axis_<axis>/<hash>/n<NNNN>_<settings>.npz."""
    d = (
        rec_or_ds["dataset"]
        if isinstance(rec_or_ds, dict)
        else dict(sim=rec_or_ds.sim, snap=rec_or_ds.snap, axis=rec_or_ds.axis, hash=rec_or_ds.hash)
    )
    return (
        Path(cache_dir)
        / d["sim"]
        / f"snap_{int(d['snap']):03d}"
        / f"axis_{int(d['axis'])}"
        / d["hash"]
        / f"n{int(n):04d}_{settings.key()}.npz"
    )


# the 1D statistics of ``run_statistics``: no bin changes them (only the mean flux, ``target_mean_flux``)
_STATS_1D = ("p1d", "xi1d")


def _same_targets(a, b) -> bool:
    """Whether two ``target_mean_flux`` (tuples, or the lists of a cached meta; None: none) are the same."""
    norm = lambda t: None if not t else tuple((str(k), float(v)) for k, v in t)  # noqa: E731
    return norm(a) == norm(b)


def _donor_1d(path: Path, settings: StatsSettings):
    """Another cached file of the same dataset and lattice as ``path`` with the 1D statistics of ``settings`` (the same
    ``STATS_VERSION`` and ``target_mean_flux``, both passes computed): its path, or None."""
    for p in sorted(path.parent.glob(path.name.split("_", 1)[0] + "_*.npz")):
        if p == path or ".tmp" in p.name:
            continue
        try:
            with np.load(p, allow_pickle=False) as z:
                m = json.loads(str(z["meta"]))
        except (OSError, KeyError, ValueError):
            continue
        if (
            m.get("stats_version", 1) == STATS_VERSION
            and m.get("measure_1d", True)
            and m.get("n") == int(path.name[1:5])
            and _same_targets(m.get("settings", {}).get("target_mean_flux"), settings.target_mean_flux)
        ):
            return p
    return None


def cached_run_statistics(
    rec: dict,
    settings: StatsSettings,
    cache_dir,
    *,
    n: int | None = None,
    recompute: bool = False,
    reuse_1d: bool = True,
    log=None,
) -> dict:
    """``run_statistics`` of a run (``campaign_run``; its lattice, or the coarser ``n``), read from the cache
    ``cache_dir`` if there, else computed and written there. Runs of the same dataset and lattice share one file.

    When it has to compute and ``reuse_1d`` (default; not with ``recompute``), the 1D statistics (P1D, xi1D, the half of
    the time of a large lattice) are taken from another cached file of the lattice with other bins (``_donor_1d``: e.g.
    other wedges of P), and only the means and the 3D statistics are computed; the means are checked against the donor's
    (the same skewers: identical) and ``meta["reused_1d"]`` names it."""
    n = int(rec["dataset"]["n_per_axis"] if n is None else n)
    path = statistics_path(cache_dir, rec, n, settings)
    if path.exists() and not recompute:
        st = load_statistics(path)
        st["meta"]["cache"] = str(path)
        return st
    donor = _donor_1d(path, settings) if reuse_1d and not recompute else None
    st = run_statistics(run_dataset(rec), n, settings, log=log, measure_1d=donor is None)
    if donor is not None:
        d = load_statistics(donor)
        same_scale = all(
            np.isclose(st["meta"]["tau_scale"][k], v, rtol=0, atol=0) for k, v in d["meta"].get("tau_scale", {}).items()
        )
        if not same_scale or not np.allclose(st["mean_flux"], d["mean_flux"], rtol=1e-12, atol=0.0):
            raise ValueError(f"{donor}: its mean flux (or factors of tau) differ from those computed now: not the same lattice.")
        for k in _STATS_1D:
            st[k] = d[k]
        st["axes"].update(p1d=d["axes"]["p1d"], xi1d=d["axes"]["xi1d"])
        m, dm = st["meta"], d["meta"]
        m["checks"] = {**{k: v for k, v in dm["checks"].items() if k.startswith(("p1d", "xi1d"))}, **m["checks"]}
        m["timings"]["pass 2 (P1D, xi1D)"] = dm["timings"].get("pass 2 (P1D, xi1D)", np.nan)
        m["measure_1d"], m["reused_1d"] = True, donor.name
        if log:
            log(f"{rec['dataset']['sim']} {n}^2: P1D and xi1D from {donor.name}")
    save_statistics(path, st)
    st["meta"]["cache"] = str(path)
    return st


# --------------------------------------------------------------------------- the linear P of the cosmology, in the cells
def linear_power_path(cache_dir, rec: dict, n: int, settings: StatsSettings, z: float, cosmology: dict) -> Path:
    """Where ``linear_power_cells`` caches P_lin binned on a lattice: next to its statistics,
    plin_n<NNNN>_<settings>_<z and cosmology>.npz."""
    tag = hashlib.sha1(json.dumps(dict(z=float(z), cosmology=cosmology), sort_keys=True).encode()).hexdigest()[:8]
    s = statistics_path(cache_dir, rec, n, settings)
    return s.with_name(f"plin_{s.stem}_{tag}.npz")


def linear_power_cells(
    rec: dict,
    settings: StatsSettings,
    cache_dir,
    *,
    n: int | None = None,
    z: float | None = None,
    cosmology: dict | None = None,
    keys=("P_iso", "P_mu"),
    recompute: bool = False,
    log=None,
) -> dict:
    """The linear matter power spectrum of CLASS binned over the modes of every bin of a run's lattice exactly like its
    statistics (SkewerJAX-stats' ``linear_power_on_grid`` on ``settings.grid``): the divisor of P(k, mu) / P_lin cell by
    cell (``ratio_to_linear``; SkewerJAX-stats' notebook 04's ``ratio_to``). z : default the snapshot's redshift;
    cosmology : default the run's (``rec["cosmology"]``, TNG's with the header's h and Omega_m). Cached next to the
    statistics (``linear_power_path``); building the grid of a 1024^2 lattice takes about a minute. Needs CLASS
    (``classy``). Returns dict(the binned P_lin [cMpc^3] of ``keys``, k, P (CLASS's table),
    z, sigma8)."""
    n = int(rec["dataset"]["n_per_axis"] if n is None else n)
    z = float(rec["snapshot"]["redshift"] if z is None else z)
    cosmo = {k: float(v) for k, v in (rec["cosmology"] if cosmology is None else cosmology).items()}
    path = linear_power_path(cache_dir, rec, n, settings, z, cosmo)
    if path.exists() and not recompute:
        with np.load(path, allow_pickle=False) as f:
            out = {k: f[k] for k in f.files}
        if all(k in out for k in keys):
            return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}
    from skewerjax_stats import linear_power_on_grid

    t0 = time.perf_counter()
    grid = settings.grid(n, float(rec["snapshot"]["box_cMpc"]))
    lin = linear_power_on_grid(grid, z, cosmo, keys=tuple(keys))
    out = {k: np.asarray(lin[k]) for k in (*keys, "k", "P")}
    out.update(z=z, sigma8=float(lin["sigma8"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(path)
    if log:
        log(f"{rec['dataset']['sim']} {n}^2: P_lin of CLASS on the cells in {time.perf_counter() - t0:.0f} s ({path.name})")
    return out


# --------------------------------------------------------------------------- comparisons
def _bin_modes(k, p, edges):
    """P1D on its modes (..., n_k) averaged over the modes of each bin of ``edges`` (empty bins dropped): (k, p)."""
    from skewerjax_stats.binning import bin_index

    j = bin_index(k, np.asarray(edges, dtype=float))
    nb = len(edges) - 1
    ok = j >= 0
    cnt = np.bincount(j[ok], minlength=nb).astype(float)
    keep = cnt > 0

    def b(x):
        x = np.asarray(x, dtype=float)[..., ok]
        flat = x.reshape(-1, x.shape[-1])
        res = np.stack([np.bincount(j[ok], weights=r, minlength=nb) for r in flat]) / np.maximum(cnt, 1)
        return res.reshape(x.shape[:-1] + (nb,))[..., keep]

    return b(k), b(p)


def normalised_difference(run, ref, *, half_width: int = 2, sign_changing=None):
    """The difference of a run from the reference, normalised for display, panel by panel (the last axis: the bins of a
    panel, leading axes: the panels, e.g. the mu wedges): (run - ref) / D.

    For a quantity that keeps its sign, D = |ref| (the relative difference). For one that changes sign (``sign_changing``;
    default: the finite reference has both signs anywhere, e.g. the Lya x Si III cross, which oscillates with the
    separation of the lines), D is the local envelope of the reference in every bin: the running maximum of |ref| over
    the 2 ``half_width`` + 1 neighbouring bins, the local amplitude of the oscillation (near each zero of the reference a
    relative difference diverges). Bins without a value (NaN) stay NaN and do not enter the envelope.

    Returns (diff, envelope (bool: the bins normalised by the envelope), sign_changing)."""
    from scipy.ndimage import maximum_filter1d

    run, ref = (np.asarray(x, dtype=float) for x in (run, ref))
    fin = np.isfinite(ref)
    if sign_changing is None:
        sign_changing = bool(np.any(ref[fin] > 0) and np.any(ref[fin] < 0))
    a = np.where(fin, np.abs(ref), 0.0)
    if sign_changing:
        D = maximum_filter1d(a, size=2 * int(half_width) + 1, axis=-1, mode="nearest")
        use_env = fin.copy()
    else:
        use_env = np.zeros(ref.shape, bool)
        D = a
    with np.errstate(divide="ignore", invalid="ignore"):
        D = np.where(fin & (D > 0), D, np.nan)
        return (run - ref) / D, use_env, sign_changing


STAT_X = {  # the axis of every statistic in ``axes`` (3D: the reference's bin centres)
    "p1d": "p1d",
    "xi1d": "xi1d",
    "P_iso": "k_iso",
    "P_mu": "k_mu",
    "P_map": "kperp_map",
    "P_kperp0": "kpar_kperp0",
    "P_kpar0": "kperp_kpar0",
    "xi_iso": "r_iso",
    "xi_mu": "r_mu",
    "xi_map": "rperp_map",
}


def compare_entry(x, run, ref, *, sign_changing=None) -> dict:
    """One quantity of one statistic of a run against the reference, on the same bins: dict(x, run, ref, rel = run / ref
    - 1, diff, envelope, sign_changing (``normalised_difference``))."""
    run, ref = (np.asarray(v, dtype=float) for v in (run, ref))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = run / ref - 1.0
    diff, env, sc = normalised_difference(run, ref, sign_changing=sign_changing)
    return dict(x=np.asarray(x, dtype=float), run=run, ref=ref, rel=rel, diff=diff, envelope=env, sign_changing=sc)


def _match_1d(st: str, run: dict, ref: dict, a, how: str):
    """The 1D statistic ``a`` of ``run`` (on its own modes or lags) on the reference's: ``how`` "k", linear
    interpolation at the reference's k [s/km] (lags [km/s]), NaN beyond the run's range; "mode", mode (lag) m of the run
    at mode m of the reference (the same comoving wavenumber 2 pi m / L when both periods span one box)."""
    x_run, x_ref = np.asarray(run["axes"][st], float), np.asarray(ref["axes"][st], float)
    a = np.asarray(a, dtype=float)
    if how == "mode":
        return _pad(a, x_ref.size)
    if how == "k":
        return np.interp(x_ref, x_run, a, left=np.nan, right=np.nan)
    raise ValueError(f"p1d_match must be None, 'k' or 'mode', got {how!r}.")


def compare_runs(run: dict, ref: dict, *, statistics=None, k_edges_1d=None, p1d_match=None) -> dict:
    """A run against the reference of its sweep (``run_statistics`` of both): the mean transmission and every quantity of
    every statistic both have, on the reference's bins.

    1D on the native modes k > 0 (lags >= 0) the two share (the same period), or for P1D averaged in the bins
    ``k_edges_1d`` [s/km] (display). 3D on the reference's bins: a run of fewer skewers
    covers fewer |k| (and k_perp) bins, NaN beyond. ``statistics``: the statistics compared (default every one both
    have).

    ``p1d_match``: for runs on other pixels (another period or N_pix, e.g. fake_spectra's snapshot frame against
    SkewerJAX's exact frame: notebook 04), how their 1D statistics meet: None (default) refuses them; "k" interpolates the
    run's P1D (xi1D) at the reference's k (lags), the same velocity scale; "mode" compares mode m with mode m, the same
    comoving scale. With ``k_edges_1d`` each run's P1D is averaged over its own modes in the bins.

    Returns dict(fields, mean_flux (``compare_entry`` of the fields, x their index), and per statistic {quantity:
    ``compare_entry``}), meta (the run's and the reference's)."""
    same = abs(run["meta"]["period"] / ref["meta"]["period"] - 1) <= 1e-6 and run["meta"]["n_pix"] == ref["meta"]["n_pix"]
    if not same and p1d_match is None:
        raise ValueError("the runs have different pixels: their P1D modes differ (p1d_match='k' or 'mode' compares them).")
    fields = ref["meta"]["fields"]
    out = dict(fields=fields, meta=dict(run=run["meta"], ref=ref["meta"]))
    out["mean_flux"] = compare_entry(np.arange(len(fields)), run["mean_flux"], ref["mean_flux"])
    stats = [s for s in STAT_X if s in run and s in ref] if statistics is None else list(statistics)
    for st in stats:
        out[st] = {}
        for q in ref[st]:
            if q not in run[st]:
                continue
            a, b = run[st][q], ref[st][q]
            if st in ("p1d", "xi1d"):
                s = slice(1, None) if st == "p1d" else slice(0, None)
                if st == "p1d" and k_edges_1d is not None:
                    x_run = run["axes"][st][s] if not same else ref["axes"][st][s]
                    x, b = _bin_modes(ref["axes"][st][s], b[s], k_edges_1d)
                    x_r, a = _bin_modes(x_run, a[s], k_edges_1d)
                    if x_r.shape != x.shape:  # a bin empty in one of the two: on the reference's bins, NaN where the run has none
                        a = np.interp(x, x_r, a, left=np.nan, right=np.nan)
                else:
                    if not same:
                        a = _match_1d(st, run, ref, a, p1d_match)
                    x, a, b = ref["axes"][st][s], a[s], b[s]
            else:
                a = _pad(a, b.shape[-1])
                x = ref["axes"][STAT_X[st]]
            out[st][q] = compare_entry(x, a, b)
    return out


def divide_entry(entry: dict, d_run, d_ref) -> dict:
    """A ``compare_entry`` with the run divided by ``d_run`` and the reference by ``d_ref`` bin by bin (e.g. P_lin binned
    over the modes of each lattice, ``linear_power_cells``): rel = (run / d_run) / (ref / d_ref) - 1, the normalised
    difference recomputed (``normalised_difference``, the same ``sign_changing``). NaN where a divisor is not positive
    (an empty cell)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        dr = np.asarray(d_run, dtype=float)
        df = np.asarray(d_ref, dtype=float)
        dr, df = np.where(dr > 0, dr, np.nan), np.where(df > 0, df, np.nan)
        run, ref = entry["run"] / dr, entry["ref"] / df
        rel = run / ref - 1.0
    diff, env, sc = normalised_difference(run, ref, sign_changing=entry["sign_changing"])
    return dict(entry, run=run, ref=ref, rel=rel, diff=diff, envelope=env, sign_changing=sc)


def ratio_to_linear(comparisons: dict, linear: dict, ref: str, *, statistic: str = "P_mu") -> dict:
    """The comparisons of a sweep (``compare_runs``) with P of ``statistic`` ("P_mu" or "P_iso") divided by the linear P
    of CLASS binned over the modes of each lattice, cell by cell, as ``ratio_to`` of SkewerJAX-stats' notebook 04:
    every run by its own (a lattice of fewer skewers holds other modes in a cell), the reference by the reference's
    (``divide_entry``). linear : {run: ``linear_power_cells``}, the reference's included. Returns a copy of
    ``comparisons`` with the new statistic ``statistic + "_lin"`` (e.g. "P_mu_lin": P(k, mu) / P_lin(k)) beside the
    others."""
    d_ref = np.asarray(linear[ref][statistic], dtype=float)
    out = {}
    for name, c in comparisons.items():
        d_run = _pad(linear[name][statistic], d_ref.shape[-1])
        out[name] = {**c, statistic + "_lin": {q: divide_entry(e, d_run, d_ref) for q, e in c[statistic].items()}}
    return out


def format_terms_table(comparisons: dict, quantities, statistic: str = "p1d", *, k_max=None, names=None) -> str:
    """Every run against the reference as text: one line per run and quantity of ``statistic``, over the bins up to
    ``k_max`` (None: every bin the run covers): the median and the largest |diff| [%] (``normalised_difference``).
    names : {quantity: label}."""
    lines = [f"{'run':<14} {'quantity':<34} {'median |d| [%]':>14} {'max |d| [%]':>12}"]
    for run, c in comparisons.items():
        for q in quantities:
            t = c.get(statistic, {}).get(q)
            if t is None:
                continue
            k = np.broadcast_to(np.asarray(t["x"], dtype=float), np.shape(t["diff"]))
            d = 100 * np.asarray(t["diff"], dtype=float)
            m = np.isfinite(d) & np.isfinite(k) & ((k <= k_max) if k_max is not None else True)
            if not m.any():
                continue
            ad = np.abs(d[m])
            lines.append(f"{run:<14} {(names or {}).get(q, q):<34} {np.median(ad):>14.3g} {ad.max():>12.3g}")
    return "\n".join(lines)


def k_max_converged(k, rel, tol: float) -> float:
    """The largest k up to which every bin has |rel| < tol (the bins ordered by k; a bin with no modes in the reference,
    NaN k, is not a bin; a bin the run does not cover, NaN rel, ends the range): the k of the last such bin, 0 if the
    first fails, +inf if every bin passes (the range is then the run's whole coverage)."""
    k, r = np.asarray(k, dtype=float), np.asarray(rel, dtype=float)
    ok = np.isfinite(k)
    k, r = k[ok], r[ok]
    if not k.size:
        return np.nan
    order = np.argsort(k)
    k, r = k[order], r[order]
    bad = ~(np.abs(r) < tol)  # NaN fails too
    if not bad.any():
        return np.inf
    i = int(np.argmax(bad))
    return float(k[i - 1]) if i else 0.0


def k_max_table(comparisons: dict, tols=(0.001, 0.005, 0.01), *, p1d_fields=None, field_3d: str = "total") -> list:
    """The largest k of every statistic converged to each tolerance (``k_max_converged``), per run: rows dict(run,
    statistic ("P1D <field>" [s/km] and "P(k, mu) <field> mu <lo>-<hi>" [1/cMpc]), unit, k_max {tol: k},
    k_first, k_last (the first and last bins the run covers)). comparisons : {run name: ``compare_runs`` without ``k_edges_1d``};
    p1d_fields : the P1D fields (default every field)."""

    def row(name, stat, unit, k, rel):
        cov = np.isfinite(rel) & np.isfinite(k)
        return dict(
            run=name,
            statistic=stat,
            unit=unit,
            k_max={t: k_max_converged(k, rel, t) for t in tols},
            k_first=float(k[cov].min()) if cov.any() else np.nan,
            k_last=float(k[cov].max()) if cov.any() else np.nan,
        )

    rows = []
    for name, c in comparisons.items():
        for f in p1d_fields or c["fields"]:
            e = c["p1d"][f]
            rows.append(row(name, f"P1D {f}", "s/km", e["x"], e["rel"]))
        if field_3d in c.get("P_mu", {}):
            e = c["P_mu"][field_3d]
            edges = c["meta"]["ref"]["settings"]["pk_mu_edges"]
            for w in range(e["rel"].shape[0]):
                rows.append(
                    row(
                        name,
                        f"P(k, mu) {field_3d} mu {edges[w]:.2f}-{edges[w + 1]:.2f}",
                        "1/cMpc",
                        e["x"][w],
                        e["rel"][w],
                    )
                )
    return rows


def format_k_max_table(rows, tols=(0.001, 0.005, 0.01)) -> str:
    """The rows of ``k_max_table`` as text: one line per run and statistic, k_max at each tolerance (">= k_last" when
    every bin up to the run's last one passes) and the last bin."""
    head = f"{'run':<14} {'statistic':<32} " + " ".join(f"{'k_max(' + format(100 * t, 'g') + '%)':>14}" for t in tols)
    head += f" {'last bin':>9}  unit"
    lines = [head]
    for r in rows:
        cells = []
        for t in tols:
            v = r["k_max"][t]
            txt = (
                "-" if not np.isfinite(r["k_last"]) else (">= " + format(r["k_last"], ".3g")) if np.isinf(v) else format(v, ".3g")
            )
            cells.append(f"{txt:>14}")
        lines.append(f"{r['run']:<14} {r['statistic']:<32} " + " ".join(cells) + f" {r['k_last']:>9.3g}  {r['unit']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- command line
def main(argv=None) -> int:
    """Compute (and cache) the statistics of the runs of the sweeps of the campaign (``--sweep``, every run done, or
    ``--runs``), with the settings of notebooks 02 and 04 by default (the bins of ``CAMPAIGN_N_VALUES``)."""
    from skewerjax_convergence.paths import CAMPAIGN_DIR

    ap = argparse.ArgumentParser(prog="python -m skewerjax_convergence.convergence", description=main.__doc__)
    ap.add_argument("--out", default=str(CAMPAIGN_DIR), help="the campaign's folder (run folders <out>/<sweep>/<run>)")
    ap.add_argument("--sweep", required=True, nargs="+", help="one or more sweeps")
    ap.add_argument("--runs", nargs="*", help="run names (default every run of the sweep that is done)")
    ap.add_argument("--cache", help="the statistics' cache (default <out>/_statistics)")
    ap.add_argument(
        "--n-values",
        type=int,
        nargs="*",
        default=list(CAMPAIGN_N_VALUES),
        help="the lattices that set the bins (default %(default)s)",
    )
    ap.add_argument("--n-los-3d", type=int, default=256)
    ap.add_argument(
        "--pk-mu-edges",
        type=float,
        nargs="+",
        default=list(CAMPAIGN_PK_MU_EDGES),
        help="the mu wedges of P (default %(default)s, SkewerJAX-stats' notebook 04's)",
    )
    ap.add_argument(
        "--dlogk-mu",
        type=float,
        default=CAMPAIGN_DLOGK_MU,
        help="the step [dex] of the |k| bins of the wedges of P (default %(default)s; 0: the |k| bins of P(k))",
    )
    ap.add_argument(
        "--mean-flux",
        default=MEAN_FLUX_DESI_DR1,
        help="the mean flux tau is rescaled to, line by line (default %(default)r, notebooks 02 and 04; 'none': tau as computed, notebook 03)",
    )
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--no-reuse-1d", action="store_true", help="compute P1D and xi1D even if another cached file has them")
    ap.add_argument("--linear", action="store_true", help="also cache P_lin of CLASS on the cells of every lattice")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser()
    cache = Path(a.cache) if a.cache else out / "_statistics"
    status = 0
    for sweep in a.sweep:
        names = a.runs or sorted(p.parent.name for p in (out / sweep).glob("*/run.json"))
        recs = {}
        for nm in names:
            try:
                recs[nm] = campaign_run(out, sweep, nm)
            except ValueError as e:
                print(f"skipped: {e}", flush=True)
        if not recs:
            print(f"{sweep}: no finished run", flush=True)
            status = 1
            continue
        rec0 = next(iter(recs.values()))
        L = float(rec0["snapshot"]["box_cMpc"])
        spec = None if a.mean_flux.strip().lower() == "none" else a.mean_flux
        targets = target_mean_flux(spec, rec0["snapshot"]["redshift"], rec0["dataset"]["line_ids"])
        settings = StatsSettings.for_sweep(
            L,
            a.n_values,
            n_los_3d=a.n_los_3d,
            pk_mu_edges=a.pk_mu_edges,
            dlogk_mu=a.dlogk_mu or None,
            target_mean_flux=targets,
        )
        print(
            f"{sweep}: settings {settings.key()}: {len(settings.k_edges) - 1} |k| bins to {settings.k_edges[-1]:.3f} 1/cMpc, "
            f"{len(settings.r_edges) - 1} |r| bins, {settings.n_los_3d} pixels in 3D; mean flux {targets or 'as computed'}; cache {cache}",
            flush=True,
        )
        for nm, rec in recs.items():
            t0 = time.perf_counter()
            say = lambda m: print("  " + m, flush=True)  # noqa: E731
            st = cached_run_statistics(rec, settings, cache, recompute=a.recompute, reuse_1d=not a.no_reuse_1d, log=say)
            print(f"{sweep}/{nm}: {st['meta']['cache']} ({time.perf_counter() - t0:.0f} s)", flush=True)
            if a.linear:
                linear_power_cells(rec, settings, cache, log=say)
    return status


if __name__ == "__main__":
    sys.exit(main())
