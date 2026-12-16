"""A toy skewer store for the checks: tau of Lya and Si III through SkewerJAX's toy box (``ToyBoxes``, 16^3 cells, 20 cMpc),
computed with ``core.compute_optical_depth`` and written by this package's extraction into a temporary dataset, so that the
store, the statistics and the figures run in seconds without simulation data.

    ds = store.SkewerDataset.create(root, toy_config())
    extract_toy(ds, [4, 8])          # the 4 x 4 and 8 x 8 lattices (nested)
"""

import types

import numpy as np
from skewerjax.config import get_precision
from skewerjax.core import LineBundle, SkewerBundle, compute_optical_depth
from skewerjax.simulations import ToyBoxes

from skewerjax_convergence import extraction as se
from skewerjax_convergence import store as ss

N_REF = 16  # the finest lattice of the toy dataset (= the toy grid: the skewers through its nodes)
TOY = ToyBoxes(box_cMpc=20.0, n_cells=16, n_real=1, bao_ratio=0.0, velocity="linear")
LINE_IDS = ("HI-LyA", "SiIII-1206")


def toy_config(axis: int = 2, spacing_kms: float = 8.0) -> dict:
    """The configuration of a toy dataset (``store.SkewerDataset.create``)."""
    a = 1.0 / (1.0 + TOY.z)
    H = types.SimpleNamespace(a=a, velfac_kms_per_cMpc=float(TOY.aH), box_cMpc=float(TOY.box_cMpc), cosmology=TOY.cosmology)
    opts = se.dataset_options(
        H, mode="default", spacing_kms=spacing_kms, line_ids=LINE_IDS, precision=get_precision(), n_ref=N_REF
    )
    snap = dict(redshift=TOY.z, a=a, h=0.7, box_cMpc=H.box_cMpc, u_kms_per_cMpc=H.velfac_kms_per_cMpc, n_gas=16**3, n_files=1)
    return dict(simulation=dict(name="toy", path="toy", snapshot=0, axis=axis), preset="default", options=opts, snapshot=snap)


class ToyCompute:
    """``extraction.extract``'s ``compute`` on the toy box: tau of the requested skewers, one batch per ``tile_size``
    skewers; counts the skewers it computed."""

    def __init__(self):
        self.skewers = 0
        self.cells = TOY.cells(0)

    def __call__(self, reader, cfg, idx, *, tile_size, devices, threads, on_batch, on_pass):
        o, s = cfg["options"], cfg["simulation"]
        L = cfg["snapshot"]["box_cMpc"]
        on_pass(dict(pass_s=0.0, n_cells_within_reach=0, store_GB=0.0, n_tiles=-(-len(idx) // tile_size)))
        cofm = ss.lattice_positions(idx, s["axis"], L, o["lattice"]["n_ref"])
        b = SkewerBundle.axis_aligned(cofm, s["axis"], L, L / 64, TOY.cosmology(), a_ref=cfg["snapshot"]["a"])
        lines = LineBundle(list(o["lines"]["line_ids"]), ref_line_id=o["lines"]["ref_line_id"])
        v = (np.arange(o["pixels"]["n_pix"]) + 0.5) * o["pixels"]["dv_kms"]
        t = o["tau"]
        tau = np.asarray(
            compute_optical_depth(
                b, v, lines, self.cells, line_frame=t["line_frame"], velocity_period=t["velocity_period"], voigt=t["voigt"]
            )
        )
        for a in range(0, len(idx), tile_size):
            on_batch(
                idx[a : a + tile_size],
                tau[:, a : a + tile_size],
                dict(resolution=None, geometry_s=0, contributions_s=0, tau_s={}),
            )
            self.skewers += len(idx[a : a + tile_size])
        return tau, dict(pass_s=0.0, tiles_s=0.0)


def extract_toy(ds, ns, compute=None, tile: int = 8):
    """Fill the toy dataset ``ds`` with the lattices ``ns`` (each extends the one before); returns the compute."""
    compute = compute or ToyCompute()
    se.extract(ds, None, ns, tile_size=tile, compute=compute, log=lambda *a: None, skewers_per_pass=10**6)
    return compute
