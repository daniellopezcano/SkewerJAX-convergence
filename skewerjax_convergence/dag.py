"""The pipeline of SkewerJAX-convergence as data: SkewerJAX-stats' specification (SkewerJAX-core's ingredients and the
statistics) extended with the production runs: the skewer store (nested lattices of tau on disk), the runs and sweeps
of the launcher, fake_spectra on the same skewers, and the convergence of the statistics between the runs of a sweep.
``plotting.plot_dag`` draws it; the README's diagram is ``readme_blocks()``."""

from __future__ import annotations

from pathlib import Path

from skewerjax.utils.dag import DagEdge, DagNode
from skewerjax.utils.dag import readme_blocks as _readme_blocks
from skewerjax_stats.dag import STATS_DAG

PACKAGE = Path(__file__).resolve().parent  # skewerjax_convergence/

N, E = DagNode, DagEdge
CONVERGENCE_DAG = STATS_DAG.extend(
    nodes={
        "store": N(
            "skewer store",
            "nested lattices of τ",
            "nested lattices of τ on disk (HDF5)",
            "skewerjax_convergence.store",
            "convergence",
            "SkewerDataset, load_run, load_skewers",
        ),
        "runs": N(
            "production runs",
            "runs, sweeps, launcher",
            "runs and sweeps of the launcher",
            "skewerjax_convergence.runs, skewerjax_convergence.sweeps",
            "convergence",
            "RunConfig, sweep_runs",
        ),
        "convergence": N(
            "convergence",
            "runs against a reference",
            "X_run / X_ref − 1 (1D and 3D, by order and term; cached)",
            "skewerjax_convergence.convergence",
            "convergence",
            "run_statistics, cached_run_statistics, compare_runs, k_max_table",
        ),
        "fake_spectra": N(
            "fake_spectra",
            "τ on the same skewers",
            "its τ on the target run's skewers",
            "skewerjax_convergence.fake_spectra",
            "convergence",
            "run, spectra_class",
        ),
    },
    edges=(
        E("tau", "store", "solid", None, ("skewerjax_convergence.extraction:extract",), "τ (N_lines, N_sk, N_pix)"),
        E("runs", "store", "solid", None, ("skewerjax_convergence.runs:execute",)),
        E("fake_spectra", "store", "solid", None, ("skewerjax_convergence.fake_spectra:run",)),
        E("store", "convergence", "solid", None, ("skewerjax_convergence.store:load_run",), "τ of a run"),
        E("stats_1d", "convergence", "solid", None, ("skewerjax_convergence.convergence:run_statistics",)),
        E("stats_3d", "convergence", "solid", None, ("skewerjax_convergence.convergence:run_statistics",)),
    ),
    notebooks={
        "store": "01, 02, 03, 04",
        "runs": "02, 03",
        "convergence": "02, 03, 04",
        "fake_spectra": "04",
        "stats_1d": "02, 03, 04",
        "stats_3d": "02, 03, 04",
        "normalisation": "01, 02, 03, 04",
    },
    realms={"convergence": ("skewerjax_convergence", "purple")},
    grid={"store": (5, 2), "runs": (4, 2), "fake_spectra": (5, 4), "convergence": (8, 1)},
    legend=((5, 6), -2),
)


def readme_blocks() -> dict:
    """The generated blocks of this README: the pipeline (Mermaid) and the module tree."""
    return _readme_blocks(CONVERGENCE_DAG, PACKAGE)
