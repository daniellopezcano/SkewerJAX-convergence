"""Where the production runs go, outside the repository: ``PRODUCTION_DIR``, ``$SKEWERJAX_PRODUCTION``, default
``~/skewerjax_production`` (one folder per sweep and run, and the campaign's skewer store ``<out>/store``; ``launcher``);
``CAMPAIGN_DIR``, ``$SKEWERJAX_CAMPAIGN``, default ``/home/STORAGE/SKEWERS_convergence``: the GPU campaign read by
the notebooks.
The snapshots are SkewerJAX-core's ``skewerjax.utils.paths.DATA_DIR`` (``$SKEWERJAX_DATA``)."""

from __future__ import annotations

import os
from pathlib import Path

PRODUCTION_DIR = Path(os.environ.get("SKEWERJAX_PRODUCTION", Path.home() / "skewerjax_production")).expanduser()

# The GPU campaign of 2026-12 (``launcher``; the stored skewers of the notebooks): its sweeps
# ``gpu_skewers`` (TNG50-2, 64^2 .. 1024^2) and ``gpu_simulations_512`` (TNG50-4, -3, -2 at 512^2), fake_spectra's runs
# ``fake_spectra_512`` (``fake_spectra``), its store
# ``<CAMPAIGN_DIR>/store`` and the cached statistics ``<CAMPAIGN_DIR>/_statistics`` (``convergence``).
CAMPAIGN_DIR = Path(os.environ.get("SKEWERJAX_CAMPAIGN", "/home/STORAGE/SKEWERS_convergence")).expanduser()
