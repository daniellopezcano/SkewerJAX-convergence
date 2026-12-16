#!/usr/bin/env python
"""fake_spectra (bee01c8) on the skewers of the GPU campaign's TNG50-2 512^2 run, stored like SkewerJAX's
(``skewerjax_convergence.fake_spectra``; notebook 04). Resumable: a second ``run`` computes only what is not stored.

python scripts/run_fake_spectra.py run [--dry-run] [--n 64] [--chunk 65536] [--out DIR] | status
"""

import sys

from skewerjax_convergence.fake_spectra import main

if __name__ == "__main__":
    sys.exit(main())
