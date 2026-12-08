# SPDX-License-Identifier: Apache-2.0
"""Built-in commercially usable Tabular Foundation Model plugins for mlx-tabularfm.

To contribute a new model family, create ``mlx_tabularfm/models/<family>/`` and import it here
so its ``register_model(...)`` calls execute automatically when the registry initializes.
"""
from __future__ import annotations

from . import kumo, tabicl
from .base import TabularClassifierBackend, TabularRegressorBackend

__all__ = [
    "TabularClassifierBackend",
    "TabularRegressorBackend",
    "kumo",
    "tabicl",
]
