"""SkewerJAX-convergence: how the summary statistics of skewers through TNG50 converge with the number of skewers and
with the resolution of the simulation, and how they differ from fake_spectra's on the same skewers, built on
SkewerJAX-core (tau) and SkewerJAX-stats (the statistics).

* ``store``: the skewer store, nested N x N lattices of tau on disk (datasets named by the hash of their options; atomic
  HDF5 batches; ``docs/store.md``); readable with NumPy and h5py alone;
* ``extraction``: the options of a dataset, written out in full, and the resumable computation of the skewers missing
  from it; ``extract``: its command line (``python -m skewerjax_convergence.extract``);
* ``sweeps``, ``campaign``, ``monitor``: the GPU campaign of stored skewers (``scripts/run_campaign.py``), with a monitor
  around every run; ``runs``, ``estimates``, ``launcher``: a run's configuration, folder and record, its cost before it
  starts, the launcher underneath (``scripts/run_production.py``; ``docs/production.md``);
* ``convergence``: the statistics of a run with SkewerJAX-stats (P1D and P(k, mu), by order and term), streamed from the
  store and cached, and the runs of a sweep against its reference (notebooks 02 to 04; ``python -m
  skewerjax_convergence.convergence`` fills the cache);
* ``fake_spectra``: fake_spectra on the skewers of the campaign's TNG50-2 512^2 run (``scripts/run_fake_spectra.py``;
  notebook 04);
* ``plotting``: the figures of notebooks 02 to 04; ``dag``: ``CONVERGENCE_DAG``; ``paths``: ``CAMPAIGN_DIR``,
  ``PRODUCTION_DIR``.
"""

__version__ = "0.2.0"
