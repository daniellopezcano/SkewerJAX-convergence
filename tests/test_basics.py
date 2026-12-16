"""The basics, in about 15 s on a CPU, without simulation data: the dependencies import (SkewerJAX-core, SkewerJAX-stats
and what this package uses of them), the campaign's sweeps, the chain of the notebooks on a toy store (``toy.py``: nested
lattices written and read back, the statistics of a run, its mean flux rescaled, its comparison with a reference, the
figures), the pixels of fake_spectra, and the repository itself (the README's generated blocks, the notebooks)."""

import matplotlib

matplotlib.use("Agg")

import ast
import dataclasses
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from skewerjax_convergence import convergence as cv
from skewerjax_convergence import store as ss
from skewerjax_convergence import sweeps

from toy import extract_toy, toy_config

REPO = Path(__file__).resolve().parents[1]
N_FINE, N_COARSE = 8, 4


@pytest.mark.parametrize(
    "module, names",
    [
        ("skewerjax", ()),
        ("skewerjax.core", ("LineBundle", "SkewerBundle", "compute_optical_depth")),
        ("skewerjax.simulations", ("stream", "ToyBoxes")),
        ("skewerjax.utils.plotting", ("use_style", "add_panel_letters")),
        ("skewerjax_stats", ("skewer_p1d", "decompose_1d", "measure_lattice")),
        ("skewerjax_stats.reference_data", ("P1D_DESI_DR1", "P3D_PLIN_FORESTFLOW", "nearest_reference")),
        ("skewerjax_convergence.plotting", ("plot_runs_p1d", "plot_runs_wedges", "save_figure")),
        ("skewerjax_convergence.campaign", ("main",)),
    ],
)
def test_the_dependencies_import(module, names):
    mod = importlib.import_module(module)
    missing = [n for n in names if not hasattr(mod, n)]
    assert not missing, f"{module} lacks {missing}"


def test_the_campaign_sweeps():
    sk = sweeps.sweep_runs("gpu_skewers")
    sims = sweeps.sweep_runs("gpu_simulations_512")
    assert [r.n for r in sk] == [64, 128, 256, 512, 1024] and {r.sim for r in sk} == {"TNG50-2"}
    assert [r.sim for r in sims] == ["TNG50-4", "TNG50-3", "TNG50-2"] and {r.n for r in sims} == {512}
    assert [s for s, _ in sweeps.GPU_CAMPAIGN] == ["gpu_simulations_512", "gpu_skewers", "gpu_simulations_512"]


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """The toy dataset with its 4 x 4 and 8 x 8 lattices and the statistics of both."""
    ds = ss.SkewerDataset.create(tmp_path_factory.mktemp("store"), toy_config())
    compute = extract_toy(ds, [N_COARSE, N_FINE])
    st = ds.load(N_FINE)
    S = cv.StatsSettings.for_sweep(st.L, [N_COARSE, N_FINE], n_los_3d=st.v.size, dlogk_mu=None)
    stats = {n: cv.run_statistics(ds, n, S) for n in (N_COARSE, N_FINE)}
    return dict(ds=ds, compute=compute, st=st, stats=stats, settings=S)


def test_the_store(toy):
    ds, st = toy["ds"], toy["st"]
    assert toy["compute"].skewers == N_FINE**2  # doubling computed only the new skewers
    assert ds.complete(N_COARSE) and ds.complete(N_FINE) and ds.largest_complete() == N_FINE
    coarse = {tuple(i) for i in ss.lattice_indices(N_COARSE, 16)}
    assert coarse <= {tuple(i) for i in ss.lattice_indices(N_FINE, 16)}  # the lattices nest
    assert st.tau.shape[:2] == (2, N_FINE**2) and np.isfinite(st.tau).all()


def test_the_statistics_and_their_comparison(toy):
    fine, coarse = toy["stats"][N_FINE], toy["stats"][N_COARSE]
    T = np.exp(-toy["st"].tau.astype(np.float64))
    assert np.allclose(fine["mean_flux"][:2], T.mean(axis=(1, 2)), rtol=1e-6)
    assert np.any(np.isfinite(fine["P_mu"]["total"])) and np.all(np.isfinite(fine["p1d"]["total"][1:]))
    same = cv.compare_runs(fine, fine)
    assert np.nanmax(np.abs(same["p1d"]["total"]["rel"])) == 0
    c = cv.compare_runs(coarse, fine)
    assert np.any(np.isfinite(c["p1d"]["total"]["rel"])) and "P1D total" in cv.format_k_max_table(cv.k_max_table({"c": c}))


def test_the_mean_flux_is_rescaled(toy):
    lid = toy["stats"][N_FINE]["meta"]["line_ids"]
    target = tuple((str(x), F) for x, F in zip(lid, (0.7, 0.99)))
    st = cv.run_statistics(toy["ds"], N_FINE, dataclasses.replace(toy["settings"], target_mean_flux=target))
    assert np.allclose(st["mean_flux"][:2], (0.7, 0.99), rtol=1e-5)


def test_runs_on_other_pixels(toy):
    """fake_spectra's pixels (notebook 04): averaged and moved without losing tau; their P1D compared at the same k."""
    from skewerjax_convergence.fake_spectra import own_frame, shift_rebin_matrix

    x = np.random.default_rng(0).random((3, 12))
    assert np.allclose(x @ shift_rebin_matrix(12, 6), x.reshape(3, 6, 2).mean(-1))
    assert np.allclose((x @ shift_rebin_matrix(12, 5, 0.23)).mean(-1), x.mean(-1))
    assert np.allclose(own_frame(x, 2.0, 12.0), np.roll(x, 2, axis=-1))  # x_own(v) = x_ref(v - delta_v)
    ref = toy["stats"][N_FINE]
    run = dict(ref, meta=dict(ref["meta"], period=1.003 * ref["meta"]["period"]))  # the modes of a longer period
    run["axes"] = dict(ref["axes"], p1d=ref["axes"]["p1d"] / 1.003)
    with pytest.raises(ValueError, match="different pixels"):
        cv.compare_runs(run, ref)
    assert np.nanmax(np.abs(cv.compare_runs(run, ref, p1d_match="mode")["p1d"]["total"]["rel"])) < 0.01
    assert np.isfinite(cv.compare_runs(run, ref, p1d_match="k")["p1d"]["total"]["rel"][:5]).all()


def test_the_figures(toy, tmp_path):
    import matplotlib.pyplot as plt

    from skewerjax_convergence import plotting as cp

    fine, coarse = toy["stats"][N_FINE], toy["stats"][N_COARSE]
    lid = tuple(fine["meta"]["line_ids"])
    C = {"coarse": cv.compare_runs(coarse, fine)}
    st = cp.run_styles(["coarse", "fine"], fiducial="fine")
    f, main, res = cp.plot_runs_p1d(C, st, "fine", "total", line_ids=lid, res_lim=5.0)
    assert res.get_ylim() == pytest.approx((-5.0, 5.0))
    assert cp.save_figure(f, tmp_path, cp.figure_name("P1D", "total")).stat().st_size > 0
    names = [cp.figure_name("P1D", q) for q in ("order 2", "HI-LyA|HI-LyA", "HI-LyA|SiIII-1206")]
    assert names == ["P1D_order2", "P1D_LyA_auto", "P1D_LyA_x_SiIII_cross"]
    f2, main, res = cp.plot_runs_wedges(C, st, "fine", "P_mu", f"{lid[0]}|{lid[1]}", line_ids=lid, y_scale="linear")
    assert len(main) == fine["P_mu"]["total"].shape[0]
    plt.close("all")


def test_the_readme_blocks_are_up_to_date():
    """After a change of ``dag.py`` or of a module's docstring, paste ``dag.readme_blocks()`` into the README."""
    from skewerjax.utils.dag import readme_block

    from skewerjax_convergence import dag

    readme = (REPO / "README.md").read_text()
    for marker, text in dag.readme_blocks().items():
        assert readme_block(readme, marker) == text.strip(), f"README block {marker!r} is out of date (dag.readme_blocks())"


@pytest.mark.parametrize("path", sorted((REPO / "notebooks").glob("*.ipynb")), ids=lambda p: p.stem[:2])
def test_the_notebooks_are_clean(path):
    """Outputs cleared, this repository's kernel, and what they import from the three packages exists."""
    nb = json.loads(path.read_text())
    assert nb["metadata"]["kernelspec"]["name"] == "sjx-convergence"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in code), "clear the outputs (nbstripout)"
    for node in ast.walk(ast.parse("\n".join("".join(c["source"]) for c in code))):
        if isinstance(node, ast.ImportFrom) and node.module.startswith("skewerjax"):
            mod = importlib.import_module(node.module)
            assert not [a.name for a in node.names if not hasattr(mod, a.name)], node.module
