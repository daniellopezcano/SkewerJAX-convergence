#!/usr/bin/env python
"""The GPU campaign of stored skewers, with a monitor around every run (``skewerjax_convergence.campaign``).

python scripts/run_campaign.py plan | check [--tiny] | smoke --out DIR | run | status | pending
"""

import sys

from skewerjax_convergence.campaign import main

if __name__ == "__main__":
    sys.exit(main())
