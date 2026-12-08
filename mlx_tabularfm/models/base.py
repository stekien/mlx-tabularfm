# SPDX-License-Identifier: Apache-2.0
"""Abstract plugin protocols for tabular foundation model backends in mlx-tabularfm.

Contributors adding a new commercially usable tabular foundation model only need to
implement a classifier and/or regressor matching these protocols and register a
:class:`~mlx_tabularfm.registry.ModelSpec` via :func:`~mlx_tabularfm.registry.register_model`.
"""
from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np


@runtime_checkable
class TabularRegressorBackend(Protocol):
    """Minimal contract for a regression model backend."""

    def fit(
        self,
        X: Any,
        y: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> "TabularRegressorBackend": ...

    def predict(self, X: Any, **kwargs: Any) -> np.ndarray: ...

    def fit_predict(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
        **kwargs: Any,
    ) -> np.ndarray: ...

    def score(self, X: Any, y: Any) -> float: ...

    def clear(self) -> None: ...


@runtime_checkable
class TabularClassifierBackend(Protocol):
    """Minimal contract for a classification model backend."""

    classes_: np.ndarray | None

    def fit(
        self,
        X: Any,
        y: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> "TabularClassifierBackend": ...

    def predict_proba(self, X: Any) -> np.ndarray: ...

    def predict(self, X: Any) -> np.ndarray: ...

    def fit_predict(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> np.ndarray: ...

    def score(self, X: Any, y: Any) -> float: ...

    def clear(self) -> None: ...
