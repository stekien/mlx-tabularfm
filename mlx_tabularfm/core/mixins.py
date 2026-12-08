# SPDX-License-Identifier: Apache-2.0
"""Optional scikit-learn estimator mixins (zero hard dependency on scikit-learn)."""
from __future__ import annotations

try:
    from sklearn.base import BaseEstimator as SklearnBase
    from sklearn.base import ClassifierMixin as SklearnClassifierMixin
    from sklearn.base import RegressorMixin as SklearnRegressorMixin
except ImportError:  # scikit-learn is optional; zero hard dependency

    class SklearnBase:  # type: ignore[no-redef]
        pass

    class SklearnClassifierMixin:  # type: ignore[no-redef]
        pass

    class SklearnRegressorMixin:  # type: ignore[no-redef]
        pass

__all__ = ["SklearnBase", "SklearnClassifierMixin", "SklearnRegressorMixin"]
