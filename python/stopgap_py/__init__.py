# SPDX-License-Identifier: GPL-3.0-or-later
# STOPGAP-python — a derivative work of STOPGAP (W. Wan, wan-lab-vanderbilt),
# reimplemented in Python + GPU for research purposes. See LICENSE and NOTICE.
"""STOPGAP-python: faithful Python + GPU reimplementation of STOPGAP 0.7.5.

Parity-first (structural parity vs the MATLAB oracle), then GPU acceleration.
See ``STOPGAP/ROADMAP.md`` and ``STOPGAP/ALGORITHM_SPEC.md`` in the automation
project for the milestone ladder and the source-cited parity contract.
"""
from __future__ import annotations

__version__ = "0.0.0.dev0"  # M0 scaffold; tracks STOPGAP 0.7.5 upstream
__stopgap_upstream_version__ = "0.7.5"

from . import backend  # noqa: E402  (re-exported for convenience)

__all__ = ["backend", "__version__", "__stopgap_upstream_version__"]
