#!/usr/bin/env python
"""Launch SkewerJAX production runs: one run, or a named sweep of runs, resumably (``docs/production.md``).

    python scripts/run_production.py --list                            # the sweeps and their runs
    python scripts/run_production.py --sweep smoke                     # a 1-minute test of the launcher on TNG50-4
    python scripts/run_production.py --sweep gpu_skewers --dry-run     # what would run: disk, time, memory
    python scripts/run_production.py --run my_run --sim TNG50-3 --n 128 --dv-kms 2   # one run
    python scripts/run_production.py --status --sweep gpu_skewers      # the state of every run

The GPU campaign of the convergence tests runs on this launcher through ``scripts/run_campaign.py`` (a monitor around
every run).

Output: ``--out`` (default ``$SKEWERJAX_PRODUCTION`` or ``~/skewerjax_production``), never inside the repository or a
simulation's folder; existing runs are resumed or reused, never overwritten. The logic is
``skewerjax_convergence.launcher`` (``python -m skewerjax_convergence.launcher`` is the same command).
"""

import sys

from skewerjax_convergence.launcher import main

if __name__ == "__main__":
    sys.exit(main())
