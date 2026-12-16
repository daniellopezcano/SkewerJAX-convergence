"""The tests run JAX on the CPU (``JAX_PLATFORMS=cpu`` unless set) and draw without a display."""

import logging
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
logging.getLogger("jax._src.xla_bridge").setLevel(logging.CRITICAL)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
