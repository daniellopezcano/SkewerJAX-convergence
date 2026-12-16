"""The figures of notebooks 02 to 04: every run of a sweep against its reference, in the style of
SkewerJAX-core (``skewerjax.utils.plotting``) and with the conventions of SkewerJAX-stats' figures
(``skewerjax_stats.plotting``: the wedge grid, the colours of the mu wedges and of the lines, the names of the fields, the
shading outside the coverage of a lattice). The runs of a sweep share each panel, and a residual row below gives every
run's difference from the reference [%] (``convergence.compare_runs``) on a linear axis, with grey bands at +-5, +-3 and
+-1 % (``RES_BANDS``).

* ``run_styles``: one colour and marker per run, coarse light to fine dark, the same in every notebook;
* ``plot_runs_p1d``: one quantity of P1D (the total, an order, a term), one figure: k P1D / pi in the format of
  SkewerJAX-stats' notebook 04 (D4, E: a linear k axis up to the range of DESI DR1's figure, the native modes, the
  comoving top axis), optionally the DESI DR1 P1D (Chaves-Montero et al.) at every redshift and the imprints of the line
  pairs; ``runs_ylim`` gives several such figures one log y range;
* ``plot_runs_wedges``: one quantity of P(k, mu) or of P(k, mu) / P_lin(k) (``convergence.ratio_to_linear``) in every mu
  wedge, the runs above, the residuals below, with ForestFlow's ratio as in SkewerJAX-stats' notebook 04;
* ``save_figure``: a figure as ``<folder>/<name>.png`` (``figure_name``: the file name of a statistic
  of a quantity, the same in every notebook);
* ``plot_dag``: the architecture of this repository (``dag.CONVERGENCE_DAG``).

The theme's colours (``FG``, ``BG``, ``DIM``) follow ``use_style``."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from skewerjax.utils import plotting as _style
from skewerjax.utils.plotting import (  # noqa: F401
    CMAPS,
    FIGSIZES,
    FONT_MIN,
    LABELS,
    MODE_STYLES,
    PALETTE,
    _check_option,
    _legend,
    _register_tol_cmaps,
)
from skewerjax_stats.plotting import (  # noqa: F401
    _LINEAR_PK_STYLE,
    _MARKER_CYCLE,
    LINEAR_PK_LABEL,
    RATIO_PK_LABEL,
    _imprint_lines,
    _pair_inputs,
    _ratio_reference,
    _ratio_ylim,
    _shade_outside,
    _wedge_grid,
    _wedge_labels,
    _wedge_tag,
    comoving_axis,
    field_names,
    line_pairs,
    mu_colors,
    scale_style,
    velocity_axis,
)

from skewerjax_convergence.convergence import ZERO

# The theme's colours (FG, BG, DIM, THEME) are rebound by ``use_style``: it updates this module too.
BG = DIM = FG = None
_style.register_themed(__name__)


# --------------------------------------------------------------------------- the runs of a sweep: styles and names
RUN_CMAP = "tol_YlOrBr"  # the runs of a sweep, coarse (yellow) to fine (dark brown)
RUN_LEVELS = 5  # the resolution levels of a sweep (coarse to fine): one colour each, the same in every sweep


def run_styles(order, fiducial=None) -> dict:
    """{run: dict(color, marker, lw)} of the runs of a sweep, the same in every figure and in both notebooks: the runs
    by their rank in ``order`` (coarse to fine; None skips a level) at ``RUN_LEVELS`` - 1 fixed levels (the
    coarsest light, the finest dark), each with its marker (never colour alone); the ``fiducial`` run in ``FG``,
    thicker. The levels are those of Tol's YlOrBr from yellow to dark brown (adjacent levels apart in hue and in
    lightness, every one apart from ``FG`` and from the grey of the bands), counted over the runs other than the
    fiducial."""
    order = list(order)
    _register_tol_cmaps()
    cmap = plt.get_cmap(RUN_CMAP)
    others = [n for n in order if n != fiducial]
    x = np.linspace(0.35, 0.95, max(RUN_LEVELS - 1, len(others)))
    out = {}
    for i, name in enumerate(others):
        if name is not None:
            out[name] = dict(color=mpl.colors.to_hex(cmap(x[i])), marker=_MARKER_CYCLE[1 + i % (len(_MARKER_CYCLE) - 1)], lw=1.8)
    if fiducial is not None:
        out[fiducial] = dict(color=FG, marker="o", lw=3.0)
    return out


def _subset_label(name: str, names: dict) -> str:
    return r"$\mathcal{C}$" if name == ZERO else " ".join(names.get(p, p) for p in name.split("+"))


def term_label(q: str, line_ids) -> str:
    """The label of a quantity of ``convergence.run_statistics``: a field (its line name, or "total"), "order n"
    (O(n)), or a symmetric term "A|B" of two subset fields: "Lyα auto", "Lyα × Si III cross", "Lyα × (Lyα Si III)",
    "𝒞 × Lyα"."""
    names = field_names(list(line_ids), list(line_ids))
    if q == "total" or q in names:
        return names.get(q, q)
    if q.startswith("order "):
        n = q.split()[1]
        return rf"order {n}, $\mathcal{{O}}({n})$"
    a, b = q.split("|")
    if a == b:
        return f"{_subset_label(a, names)} auto"
    sa, sb = _subset_label(a, names), _subset_label(b, names)
    single = "+" not in a and "+" not in b and ZERO not in (a, b)
    return f"{sa} × {sb} cross" if single else f"{sa} × ({sb})"


def order2_terms(line_ids) -> tuple:
    """The order-2 terms of single lines: every auto, then every cross ("A|B" names of ``convergence``)."""
    ids = list(line_ids)
    return tuple(f"{a}|{a}" for a in ids) + tuple(f"{a}|{b}" for i, a in enumerate(ids) for b in ids[i + 1 :])


# --------------------------------------------------------------------------- the residual rows
RES_BANDS = (5.0, 3.0, 1.0)  # [%]: the grey bands of the residual rows, nested (the inner darker)
RES_FLOOR, RES_MAX = 6.0, 25.0  # [%]: the residual axis spans at least +-RES_FLOOR and at most +-RES_MAX by default
_BAND_ALPHA = 0.2  # the opacity of one band: the inner bands stack
_BAND_COLOUR = "0.45"  # the grey of the bands


def _residual_limit(values, res_max: float | None = RES_MAX, res_lim: float | None = None) -> float:
    """The half range of a residual row [%]: ``res_lim`` when given (fixed); else 1.15 times the largest |residual|, at
    least ``RES_FLOOR`` (the bands in view), at most ``res_max`` (None: no cap). A run off by more leaves the row."""
    if res_lim is not None:
        if not float(res_lim) > 0:
            raise ValueError(f"res_lim must be positive, got {res_lim}")
        return float(res_lim)
    v = np.concatenate([np.ravel(np.abs(np.asarray(x, dtype=float))) for x in values] + [np.zeros(1)])
    v = v[np.isfinite(v)]
    lim = max(1.15 * float(v.max()) if v.size else 0.0, RES_FLOOR)
    return lim if res_max is None else min(lim, max(float(res_max), RES_FLOOR))


def _residual_axis(ax, lim: float, bands=RES_BANDS) -> None:
    """A residual row [%]: linear, limits +-``lim``, a zero line, the grey bands +-``bands`` nested."""
    ax.set_ylim(-lim, lim)
    for b in sorted(bands, reverse=True):
        ax.axhspan(-b, b, color=_BAND_COLOUR, alpha=_BAND_ALPHA, lw=0, zorder=0)
    ax.axhline(0.0, color=FG, lw=1.0, zorder=2)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5, symmetric=True, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda y, _: f"{y:+g}" if y else "0"))


def _residual_label(envelope: bool) -> str:
    """The y label of a residual row: relative to |ref|, or to its local envelope (a quantity that changes sign)."""
    return r"$\Delta/{\rm env}|{\rm ref}|$ [%]" if envelope else r"$\Delta/|{\rm ref}|$ [%]"


def _band_handles(bands=RES_BANDS) -> list:
    """The legend entries of the bands, each in the grey of its area (the bands stack)."""
    bs = sorted(bands)
    return [
        mpl.patches.Patch(color=_BAND_COLOUR, alpha=min(1.0, _BAND_ALPHA * (len(bs) - i)), lw=0, label=rf"$\pm{b:g}\%$")
        for i, b in enumerate(bs)
    ]


def _plain_log_ticks(axis) -> None:
    """A log axis labelled in plain numbers at 1, 2 and 5 times the decades."""
    axis.set_major_locator(mpl.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=(3.0, 4.0, 6.0, 7.0, 8.0, 9.0)))
    axis.set_minor_formatter(mpl.ticker.NullFormatter())


def _runs_quantity(main, res, entries, styles, ref, *, weight=None, ms=4.5, w=None, x_range=None):
    """One panel of a sweep and its residual row: the reference (thick and light underneath), every run (its style; the
    bins it covers), and below, 100 diff [%] of every run (filled markers: relative to |ref|; open: to the local
    envelope, ``convergence.normalised_difference``).
    entries : [(run, ``compare_entry``)]; weight : y = weight(x) value (k / pi for P1D); w : the wedge (None: no wedge
    axis); x_range : (lo, hi), the bins drawn (None: all). Returns (the residuals, the main values (the reference's
    first))."""

    def sl(a):
        a = np.asarray(a, dtype=float)
        return a if w is None else a[w]

    def inx(x):
        ok_ = np.isfinite(x)
        return ok_ if x_range is None else ok_ & (x >= x_range[0]) & (x <= x_range[1])

    def wt(x, y):
        return y if weight is None else weight(x) * y

    full = max(entries, key=lambda e: int(np.sum(np.isfinite(sl(e[1]["diff"])))))[1]
    x = sl(full["x"])
    st = styles[ref]
    R = wt(x, sl(full["ref"]))
    ok = np.isfinite(R) & inx(x)
    main.plot(x[ok], R[ok], color=st["color"], lw=MODE_STYLES["reference"]["lw"], alpha=0.45, zorder=2, solid_capstyle="round")
    mains, resid = [R[ok]], []
    for name, c in entries:
        s_ = styles[name]
        xe = sl(c["x"])
        y = wt(xe, sl(c["run"]))
        m = np.isfinite(y) & inx(xe)
        main.plot(xe[m], y[m], color=s_["color"], marker=s_["marker"], ms=ms, lw=min(s_["lw"], 2.2), zorder=4)
        mains.append(y[m])
        d = 100 * sl(c["diff"])
        env = sl(c["envelope"]).astype(bool)
        md = np.isfinite(d) & inx(xe)
        res.plot(xe[md], d[md], color=s_["color"], lw=min(s_["lw"], 2.0), zorder=4)
        for sel, fc in ((md & ~env, s_["color"]), (md & env, "none")):
            res.plot(xe[sel], d[sel], ls="none", marker=s_["marker"], ms=ms, color=s_["color"], mfc=fc, zorder=5)
        resid.append(d[md])
    return resid, mains


def _main_scale(ax, values, y_scale=None) -> None:
    """The y axis of a main panel: ``y_scale`` if given, else log for a positive quantity and linear otherwise."""
    if y_scale is None:
        v = np.concatenate([np.ravel(np.asarray(x, dtype=float)) for x in values] + [np.zeros(0)])
        v = v[np.isfinite(v)]
        y_scale = "log" if v.size and np.all(v > 0) else "linear"
    ax.set_yscale(y_scale)


def _runs_legend(fig, styles, names, ref, labels, *, envelope=False, extra=()):
    """The legend of a sweep figure, below its panels: every run (the reference thick and light), what the open markers
    mean, the residual bands, and ``extra`` handles."""
    hs = []
    for n in names:
        st = styles[n]
        lab = (labels or {}).get(n, n)
        if n == ref:
            hs.append(
                mpl.lines.Line2D(
                    [], [], color=st["color"], lw=MODE_STYLES["reference"]["lw"], alpha=0.45, label=f"{lab} (reference)"
                )
            )
        else:
            hs.append(mpl.lines.Line2D([], [], color=st["color"], marker=st["marker"], lw=min(st["lw"], 2.2), ms=7, label=lab))
    if envelope:
        hs.append(
            mpl.lines.Line2D(
                [],
                [],
                color=DIM,
                marker="o",
                mfc="none",
                ls="none",
                ms=7,
                label=r"open: $\Delta$ / local envelope of $|{\rm ref}|$",
            )
        )
    hs += _band_handles() + list(extra)
    return _legend(fig, handles=hs, loc="outside lower center", ncol=min(len(hs), 4), fontsize=FONT_MIN["legend"] + 1)


# --------------------------------------------------------------------------- P1D: one quantity per figure
P1D_LIMIT_LABELS = (r"$k_{\min} = 2\pi/v_{\rm per}$", r"$k_{\max} = \pi/dv$")  # the line of sight's range
_REF_SINGLE = dict(color=PALETTE["grey"], fmt="s", ms=5, lw=1.0, capsize=2, zorder=3)  # one measurement: grey squares


def _kp(k):
    return k / np.pi


def _reference_by_z(reference) -> bool:
    """A reference P1D of several redshifts, {z: measurement} (``reference_data.P1D_DESI_DR1``)."""
    return "x" not in reference and "k" not in reference


def _z_colours(by_z):
    """The colours of the redshifts of a reference (SkewerJAX-stats' notebook 04, ``_draw_p1d_reference``):
    ``CMAPS["line"]`` in bins centred on every z. Returns (cmap, norm, the redshifts)."""
    _register_tol_cmaps()
    z_all = np.array(sorted(by_z), dtype=float)
    cmap = plt.get_cmap(CMAPS["line"])
    mid = 0.5 * (z_all[1:] + z_all[:-1]) if z_all.size > 1 else np.zeros(0)
    lo = 2 * z_all[0] - mid[0] if mid.size else z_all[0] - 0.5
    hi = 2 * z_all[-1] - mid[-1] if mid.size else z_all[0] + 0.5
    return cmap, mpl.colors.BoundaryNorm(np.concatenate([[lo], mid, [hi]]), cmap.N), z_all


def _reference_values(p, x_range=None) -> list:
    """[(z or None, k, k P / pi)] of a P1D reference (``reference_data``: one measurement, k and kP_pi, or every
    redshift {z: measurement}), the points inside ``x_range``."""
    items = sorted(p.items()) if _reference_by_z(p) else [(None, p)]
    out = []
    for zz, rf in items:
        x, y = np.asarray(rf["k"], dtype=float), np.asarray(rf["kP_pi"], dtype=float)
        m = np.ones(x.shape, bool) if x_range is None else (x >= x_range[0]) & (x <= x_range[1])
        out.append((zz, x[m], y[m], None if rf.get("kP_pi_err") is None else np.asarray(rf["kP_pi_err"], dtype=float)[m]))
    return out


def _draw_reference(ax, p, x_range=None):
    """A P1D reference behind the runs: one measurement (``reference_data.nearest_reference``) as grey squares with error
    bars; every redshift ({z: measurement}, ``reference_data.P1D_DESI_DR1``) as in SkewerJAX-stats' notebook 04 (D4),
    small squares joined by a thin line in the colour of its z (``_z_colours``). Returns the values drawn (for the y
    range)."""
    vals = []
    cmap, norm, _ = _z_colours(p) if _reference_by_z(p) else (None, None, None)
    for zz, x, y, e in _reference_values(p, x_range):
        if zz is None:
            ax.errorbar(x, y, e, **_REF_SINGLE)
        else:
            ax.plot(x, y, "s-", ms=3.2, mew=0, lw=0.7, color=cmap(norm(zz)), zorder=3)
        vals.append(y)
    return np.concatenate(vals) if vals else np.zeros(0)


def _pair_list(delta_v, line_ids, period: float) -> list:
    """The pairs of the lines ``line_ids`` with offsets ``delta_v`` [km/s] (``line_pairs`` of SkewerJAX-stats), their
    separations folded with the period of the line of sight [km/s]; those at a separation 0 dropped."""
    ids, offs = _pair_inputs(delta_v, line_ids)
    return [p for p in line_pairs(ids, offs, float(period)) if p["fold"] > 0]


def _pair_handles(prs) -> list:
    """The legend entries of the pairs' imprints: what the lines are, then every pair in its colour."""
    hs = [mpl.lines.Line2D([], [], label=r"pair imprint: $k_\parallel = 2\pi n/\Delta v_{ij}$", **scale_style("spot"))]
    return hs + [mpl.lines.Line2D([], [], color=p["color"], lw=3.0, label=p["text"]) for p in prs]


def runs_ylim(comparisons: dict, quantities, *, x_max=None, reference=None, pad: float = 1.25) -> tuple:
    """One log y range [k P1D / pi] for the P1D figures of ``quantities`` (``plot_runs_p1d``), so that they compare at a
    glance: from the smallest to the largest positive value of the reference and of every run over k <= ``x_max``, and of
    ``reference`` (a P1D measurement) there, widened by ``pad``."""
    x_range = None if x_max is None else (0.0, float(x_max))
    v = []
    for c in comparisons.values():
        for q in quantities:
            e = c.get("p1d", {}).get(q)
            if e is None:
                continue
            x = np.asarray(e["x"], dtype=float)
            m = np.isfinite(x) if x_range is None else (x >= x_range[0]) & (x <= x_range[1])
            v += [_kp(x[m]) * np.asarray(e["run"], dtype=float)[m], _kp(x[m]) * np.asarray(e["ref"], dtype=float)[m]]
    if reference is not None:
        v += [y for _, _, y, _ in _reference_values(reference, x_range)]
    a = np.concatenate([np.ravel(x) for x in v] + [np.zeros(0)])
    a = a[np.isfinite(a) & (a > 0)]
    if not a.size:
        raise ValueError("runs_ylim: no positive value of the quantities in the range.")
    return float(a.min() / pad), float(a.max() * pad)


def plot_runs_p1d(
    comparisons: dict,
    styles: dict,
    ref: str,
    quantity: str,
    *,
    line_ids,
    labels=None,
    x_scale: str = "log",
    x_max=None,
    x_limits=None,
    x_limit_labels="default",
    y_scale=None,
    ylim=None,
    reference=None,
    kms_per_cMpc=None,
    delta_v=None,
    n_harmonics: int | None = 11,
    res_max: float | None = RES_MAX,
    res_lim: float | None = None,
    title=None,
    figsize=None,
):
    """One quantity of P1D (the total, an order or a term of ``convergence.run_statistics``) of every run of a sweep
    against its reference, one figure: above, k P1D / pi of the reference (thick and light underneath) and of every run
    (``run_styles``); below, 100 Delta / |ref| [%] of every run (``convergence.normalised_difference``: relative; for a
    quantity that changes sign, as the cross, relative to the local envelope of |ref|, open markers), linear, with the grey bands ``RES_BANDS``, at most +-``res_max`` [%] (a run off by more leaves the row), or fixed
    at +-``res_lim`` [%] when given.
    The two panels share the x axis.

    comparisons : {run: ``convergence.compare_runs`` against ``ref``}; x_scale : "log" or "linear"; x_max : the right
    end of the x axis (from 0 on a linear axis; the bins beyond are not drawn): SkewerJAX-stats' notebook 04's P1D,
    ``x_scale="linear"`` and ``x_max`` the k range of DESI DR1's figure, on the native modes (``compare_runs`` without
    ``k_edges_1d``); x_limits : (lo, hi) shaded outside (the line of sight's k range), named inside the bands
    (``x_limit_labels``; None: unnamed); y_scale : of the upper panel (default log for a positive quantity, else
    linear); ylim : its range (e.g. ``runs_ylim``, one for several figures); reference : a P1D measurement behind the
    runs (``skewerjax_stats.reference_data``: one, ``nearest_reference``, as grey squares with error bars, or every
    redshift, ``P1D_DESI_DR1``, coloured by z with a colour key, as SkewerJAX-stats' notebook 04); kms_per_cMpc : u,
    the comoving k_par on the top axis; delta_v : the offsets [km/s] of the lines ``line_ids``: the imprint of every
    pair at k = 2 pi n / Delta v_ij,fold, the first ``n_harmonics``, solid in its colour (SkewerJAX-stats' notebook
    04); title : the figure's (the panel's: the quantity).

    Returns (fig, the upper axis, the residual axis)."""
    _check_option("x_scale", x_scale, ("log", "linear"))
    entries = [(n, cm["p1d"][quantity]) for n, cm in comparisons.items() if quantity in cm.get("p1d", {})]
    if not entries:
        raise ValueError(f"plot_runs_p1d: no run has the quantity {quantity!r}.")
    fig = plt.figure(figsize=figsize or FIGSIZES["tall"], layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.25])
    main = fig.add_subplot(gs[0])
    res = fig.add_subplot(gs[1], sharex=main)
    x_range = None if x_max is None else (0.0, float(x_max))
    d, vals = _runs_quantity(main, res, entries, styles, ref, weight=_kp, x_range=x_range)
    extra = []
    if reference is not None:
        vals.append(_draw_reference(main, reference, x_range))
        if not _reference_by_z(reference):
            extra.append(
                mpl.lines.Line2D(
                    [], [], color=PALETTE["grey"], marker="s", ls="none", ms=7, label=reference.get("label", "reference data")
                )
            )
    main.set_xscale(x_scale)
    _main_scale(main, vals, y_scale)
    if ylim is not None:
        main.set_ylim(*ylim)
    main.tick_params(labelbottom=False)
    if x_limits is not None:
        lo, hi = (float(v) for v in x_limits)
        span = None
        if x_max is not None:
            span = (0.0 if x_scale == "linear" else lo / (min(hi, x_max) / lo) ** 0.04, float(x_max))
        names = P1D_LIMIT_LABELS if x_limit_labels == "default" else x_limit_labels
        for a in (main, res):
            _shade_outside(a, lo, hi, log=x_scale == "log", span=span, labels=names if a is main else None)
    elif x_max is not None:
        main.set_xlim(0.0 if x_scale == "linear" else None, float(x_max))
    _residual_axis(res, _residual_limit(d, res_max, res_lim))
    res.set_xlabel(LABELS["k"])
    main.set_ylabel(LABELS["kP"])
    res.set_ylabel(_residual_label(any(np.any(c["envelope"]) for _, c in entries)))
    if kms_per_cMpc is not None:
        comoving_axis(main, kms_per_cMpc, "k", label=r"$k_\parallel$ [cMpc$^{-1}$]")
    prs = []
    if delta_v is not None:  # the pairs, once the x limits are set
        period = float(next(iter(comparisons.values()))["meta"]["ref"]["period"])
        prs = _pair_list(delta_v, line_ids, period)
        _imprint_lines([main, res], prs, "p1d", n_harmonics=n_harmonics)
        extra += _pair_handles(prs) if prs else []
    any_env = any(np.any(c["envelope"]) for _, c in entries)
    leg = _runs_legend(fig, styles, list(dict.fromkeys([ref, *comparisons])), ref, labels, envelope=any_env, extra=extra)
    pair_names = {p_["text"]: p_["color"] for p_ in prs}
    for t in leg.get_texts():  # the names of the pairs in their colours
        if t.get_text() in pair_names:
            t.set_color(pair_names[t.get_text()])
    if reference is not None and _reference_by_z(reference):  # every redshift: one colour key
        cmap, norm, z_all = _z_colours(reference)
        name = reference[sorted(reference)[0]].get("label", "reference").rsplit(",", 1)[0]
        fig.colorbar(
            mpl.cm.ScalarMappable(norm, cmap),
            ax=[main, res],
            ticks=z_all,
            spacing="proportional",
            shrink=0.8,
            pad=0.01,
            aspect=45,
            label=f"$z$: {name}",
        )
    fig.suptitle(title or term_label(quantity, line_ids), fontsize=FONT_MIN["title"] + 2)
    return fig, main, res


# --------------------------------------------------------------------------- the mu wedges
_WEDGE_STAT = {  # statistic -> (y label, what, in the title)
    "P_mu": (r"$P(k, \mu)$ [cMpc$^3$]", r"$P(k, \mu)$"),
    "P_mu_lin": (RATIO_PK_LABEL, r"$P(k, \mu)/P_{\rm lin}(k)$"),
}


def plot_runs_wedges(
    comparisons: dict,
    styles: dict,
    ref: str,
    statistic: str,
    quantity: str,
    *,
    line_ids,
    labels=None,
    wedges=None,
    ncols: int = 4,
    x_scale: str = "log",
    y_scale=None,
    ratio_reference=None,
    xlim=None,
    ylim=None,
    kms_per_cMpc=None,
    res_max: float | None = RES_MAX,
    res_lim: float | None = None,
    title=None,
    figsize=None,
):
    """One quantity of P(k, mu) (``statistic`` "P_mu") or of P(k, mu) / P_lin(k) ("P_mu_lin",
    ``convergence.ratio_to_linear``) of every run of a sweep against its reference, in every mu wedge: the wedges in the
    grid of SkewerJAX-stats' ``plot_pk_mu_orders`` (``ncols`` columns, shared axes, each named by its mu range in its
    colour, ``mu_colors``), and in each wedge, above, the reference (thick and light) and every run, below, their
    residuals as ``plot_runs_p1d`` (linear, the grey bands ``RES_BANDS``, at most +-``res_max`` [%], or fixed at
    +-``res_lim``). A lattice of fewer
    skewers stops at its Nyquist frequency; an empty cell is not drawn. wedges : the indices drawn (default all);
    y_scale : of the panels above (default: linear for P / P_lin; for P log, linear for a quantity that changes sign);
    kms_per_cMpc : u, a velocity top axis on the first row (SkewerJAX-stats' notebook 04).

    As SkewerJAX-stats' notebook 04 (D3), for "P_mu_lin" the line 1 (the linear P divided by itself) and
    ``ratio_reference``, a reference ratio in its own wedges (``skewerjax_stats.reference_data.P3D_PLIN_FORESTFLOW``):
    in the panel of every wedge the reference wedge that holds its mid mu, open diamonds on a dotted line in the
    wedge's colour; the y range, linear, that of the values of the reference run and of the reference ratio (the line
    1 and its legend entry only when inside it). xlim, ylim : the ranges of the panels above in place of those of the
    data (e.g. those of ForestFlow's figure, ``P3D_PLIN_FORESTFLOW["xlim_figure"]``, ``["ylim_figure"]``).

    Returns (fig, main axes (n_wedges,), residual axes (n_wedges,))."""
    _check_option("statistic", statistic, tuple(_WEDGE_STAT))
    if ratio_reference is not None and statistic != "P_mu_lin":
        raise ValueError("ratio_reference is a ratio to the linear P: it needs statistic 'P_mu_lin'.")
    yl, what = _WEDGE_STAT[statistic]
    meta = next(iter(comparisons.values()))["meta"]["ref"]
    edges = np.asarray(meta["settings"]["pk_mu_edges"], dtype=float)
    nm = edges.size - 1
    ws = list(range(nm)) if wedges is None else [int(w) for w in wedges]
    fig, main, res, nc = _wedge_grid(len(ws), ncols, 1, True, figsize)
    main = main[0]
    cols, labs = mu_colors(nm), _wedge_labels(edges)
    entries = [(n, cm[statistic][quantity]) for n, cm in comparisons.items() if quantity in cm.get(statistic, {})]
    if not entries:
        raise ValueError(f"plot_runs_wedges: no run has the quantity {quantity!r} of {statistic!r}.")
    allres, allv, extra = [], [], []
    any_env = any(np.any(np.asarray(c["envelope"])[ws]) for _, c in entries)
    ref_v = []  # the reference run's values: the y range of a ratio (a run may leave it)
    for j, w in enumerate(ws):
        d, v = _runs_quantity(main[j], res[j], entries, styles, ref, ms=4.0, w=w)
        allres += d
        allv += v
        R = np.asarray(entries[0][1]["ref"], dtype=float)[w]
        ref_v.append(R[np.isfinite(R)])
        _wedge_tag(main[j], labs[w], cols[w])
    unity = None
    if statistic == "P_mu_lin":
        for ax in main:
            ax.axhline(1.0, **_LINEAR_PK_STYLE)
        unity = mpl.lines.Line2D([], [], label=LINEAR_PK_LABEL + r": $P_{\rm lin} / P_{\rm lin} = 1$", **_LINEAR_PK_STYLE)
        extra.append(unity)
        if ratio_reference is not None:
            hs, rv = _ratio_reference({w: main[j] for j, w in enumerate(ws)}, ratio_reference, edges, True)
            extra += hs
            ref_v += [np.asarray(x, dtype=float) for x in rv]
    for ax in list(main) + list(res):
        ax.set_xscale(x_scale)
        if getattr(ax, "_wedge_bottom", False):
            ax.set_xlabel(r"$|k|$ [cMpc$^{-1}$]")
    if x_scale == "log":
        _plain_log_ticks(res[-1].xaxis)
    if statistic == "P_mu_lin":
        main[0].set_yscale(y_scale or "linear")
        if (y_scale or "linear") == "linear":
            _ratio_ylim(main[0], ref_v, unity=False)
    else:
        _main_scale(main[0], allv, y_scale)
    if ylim is not None:
        main[0].set_ylim(*ylim)
    if xlim is not None:
        main[0].set_xlim(*xlim)
    if unity is not None and not min(main[0].get_ylim()) <= 1.0 <= max(main[0].get_ylim()):
        extra.remove(unity)  # the line 1 outside the range of the ratio: no legend entry
    lim = _residual_limit(allres, res_max, res_lim)
    for ax in res:
        _residual_axis(ax, lim)
    for j in range(len(ws)):
        if main[j].get_subplotspec().colspan.start == 0:
            main[j].set_ylabel(yl)
            res[j].set_ylabel(_residual_label(any_env), fontsize=FONT_MIN["label"] - 2)
        if kms_per_cMpc is not None and j < nc:
            sec = velocity_axis(main[j], kms_per_cMpc, "k")
            if x_scale == "log":  # narrow panels: labels at the decades only
                sec.xaxis.set_major_locator(mpl.ticker.LogLocator(base=10, subs=(1.0,)))
                sec.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    _runs_legend(fig, styles, list(dict.fromkeys([ref, *comparisons])), ref, labels, envelope=any_env, extra=extra)
    fig.suptitle(
        title or f"{term_label(quantity, line_ids)}: {what} of every run against the reference", fontsize=FONT_MIN["title"] + 2
    )
    return fig, main, res


def figure_name(statistic: str, quantity: str) -> str:
    """The file name (no extension) of the figure of a ``statistic`` ("P1D", "P3D_kmu", "P3D_kmu_over_Plin") of a
    ``quantity`` (``term_label``), the lines by their short names: "P1D_total", "P1D_order2", "P1D_LyA_auto",
    "P1D_LyA_x_SiIII_cross"."""
    a, _, b = quantity.replace("HI-LyA", "LyA").replace("SiIII-1206", "SiIII").partition("|")
    name = a if not b else f"{a}_auto" if a == b else f"{a}_x_{b}_cross"
    return f"{statistic}_{name}".replace(" ", "").replace("/", "-")


def save_figure(fig, folder, name: str, *, dpi: int = 200):
    """Save ``fig`` as ``<folder>/<name>.png`` (the folder made if missing; tight bounding box) and return its path."""
    from pathlib import Path

    path = Path(folder) / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def plot_dag(highlight=(), **kw):
    """The dependency graph of this repository's ingredients on top of SkewerJAX-core's and SkewerJAX-stats'
    (``dag.CONVERGENCE_DAG``): ``skewerjax.utils.plotting.plot_dag`` with that specification."""
    from skewerjax.utils.plotting import plot_dag as _plot_dag

    from skewerjax_convergence.dag import CONVERGENCE_DAG

    return _plot_dag(highlight, spec=kw.pop("spec", CONVERGENCE_DAG), **kw)
