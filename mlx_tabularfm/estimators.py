# SPDX-License-Identifier: Apache-2.0
"""Unified scikit-learn compatible estimators backed by the mlx-tabularfm model registry."""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from .core.io import infer_task
from .core.mixins import SklearnBase, SklearnClassifierMixin, SklearnRegressorMixin
from .registry import ModelSpec, get_model_spec

DEFAULT_MODEL = "kumo-medium"

_OPTIONAL_STORAGE_KEYS = ("local_files_only", "force_download", "cache_dir")


def _build_backend(
    model_name: str,
    task: Literal["classification", "regression"],
    overrides: dict[str, Any],
) -> tuple[ModelSpec, Any]:
    spec = get_model_spec(model_name)
    if not spec.supports(task):
        raise ValueError(f"Model {spec.name!r} does not support task={task!r} (supported: {spec.tasks})")
    cls = spec.classifier_cls if task == "classification" else spec.regressor_cls
    assert cls is not None
    sig = inspect.signature(cls.__init__)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    kwargs = dict(spec.default_kwargs)
    if spec.mlx_hf_repo is not None and "hf_repo" not in kwargs and (accepts_var_kw or "hf_repo" in sig.parameters):
        kwargs["hf_repo"] = spec.mlx_hf_repo
    for k, v in overrides.items():
        if v is None:
            continue
        if k in _OPTIONAL_STORAGE_KEYS and not accepts_var_kw and k not in sig.parameters:
            continue
        kwargs[k] = v
    return spec, cls(**kwargs)


class TabularFMRegressor(SklearnRegressorMixin, SklearnBase):
    """Unified Apple Silicon MLX tabular foundation model regressor.

    Dispatches to any registered commercially usable backend (default: ``"kumo-medium"``).
    Fully compatible with ``scikit-learn`` pipelines, ``cross_val_score``, pandas, Polars, and NumPy.

    Example:
        >>> from mlx_tabularfm import TabularFMRegressor
        >>> reg = TabularFMRegressor("kumo-medium").fit(X_train, y_train)
        >>> y_pred = reg.predict(X_test)
        >>> lo, hi = reg.predict_interval(X_test, coverage=0.90)
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        n_estimators: int | None = None,
        dtype: Literal["float16", "bfloat16", "float32"] | None = None,
        quantize: Literal[None, "int8", "int4"] = None,
        weights: Any = None,
        hf_repo: str | None = None,
        local_files_only: bool = False,
        force_download: bool = False,
        cache_dir: str | Path | None = None,
        seed: int = 0,
        backend_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.n_estimators = n_estimators
        self.dtype = dtype
        self.quantize = quantize
        self.weights = weights
        self.hf_repo = hf_repo
        self.local_files_only = bool(local_files_only)
        self.force_download = bool(force_download)
        self.cache_dir = cache_dir
        self.seed = int(seed)
        self.backend_kwargs = backend_kwargs
        self.spec_: ModelSpec | None = None
        self.backend_: Any = None

    def _ensure_backend(self) -> Any:
        if self.backend_ is None:
            overrides: dict[str, Any] = dict(self.backend_kwargs or {})
            overrides.update(
                {
                    "n_estimators": self.n_estimators,
                    "dtype": self.dtype,
                    "quantize": self.quantize,
                    "weights": self.weights,
                    "hf_repo": self.hf_repo,
                    "local_files_only": self.local_files_only,
                    "force_download": self.force_download,
                    "cache_dir": self.cache_dir,
                    "seed": self.seed,
                }
            )
            self.spec_, self.backend_ = _build_backend(self.model, "regression", overrides)
        return self.backend_

    def fit(
        self,
        X: Any,
        y: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> "TabularFMRegressor":
        self._ensure_backend().fit(X, y, categorical_features=categorical_features)
        return self

    def predict(self, X: Any, **kwargs: Any) -> np.ndarray:
        if self.backend_ is None:
            raise RuntimeError("Call .fit(X, y) before predicting.")
        return self.backend_.predict(X, **kwargs)

    def predict_quantiles(self, X: Any, quantiles: Sequence[float] = (0.05, 0.5, 0.95)) -> np.ndarray:
        if self.backend_ is None:
            raise RuntimeError("Call .fit(X, y) before predicting.")
        if not hasattr(self.backend_, "predict_quantiles"):
            raise NotImplementedError(f"Model {self.model!r} does not implement quantile prediction.")
        return self.backend_.predict_quantiles(X, quantiles=quantiles)

    def predict_all_quantiles(self, X: Any) -> np.ndarray:
        if self.backend_ is None:
            raise RuntimeError("Call .fit(X, y) before predicting.")
        if not hasattr(self.backend_, "predict_all_quantiles"):
            raise NotImplementedError(f"Model {self.model!r} does not implement full-grid quantile prediction.")
        return self.backend_.predict_all_quantiles(X)

    def predict_interval(self, X: Any, coverage: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
        if self.backend_ is None:
            raise RuntimeError("Call .fit(X, y) before predicting.")
        if not hasattr(self.backend_, "predict_interval"):
            raise NotImplementedError(f"Model {self.model!r} does not implement prediction intervals.")
        return self.backend_.predict_interval(X, coverage=coverage)

    def fit_predict(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        return self._ensure_backend().fit_predict(
            X_train, y_train, X_test, categorical_features=categorical_features, **kwargs
        )

    def fit_predict_all_quantiles(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> np.ndarray:
        backend = self._ensure_backend()
        if hasattr(backend, "fit_predict_all_quantiles"):
            return backend.fit_predict_all_quantiles(
                X_train, y_train, X_test, categorical_features=categorical_features
            )
        return backend.fit(X_train, y_train, categorical_features=categorical_features).predict_all_quantiles(X_test)

    def score(self, X: Any, y: Any) -> float:
        if self.backend_ is None:
            raise RuntimeError("Call .fit(X, y) before calling score().")
        return float(self.backend_.score(X, y))

    def clear(self) -> None:
        if self.backend_ is not None:
            self.backend_.clear()

    def __sklearn_is_fitted__(self) -> bool:
        return self.backend_ is not None and bool(getattr(self.backend_, "__sklearn_is_fitted__", lambda: False)())

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {
            "model": self.model,
            "n_estimators": self.n_estimators,
            "dtype": self.dtype,
            "quantize": self.quantize,
            "weights": self.weights,
            "hf_repo": self.hf_repo,
            "local_files_only": self.local_files_only,
            "force_download": self.force_download,
            "cache_dir": self.cache_dir,
            "seed": self.seed,
            "backend_kwargs": self.backend_kwargs,
        }

    def set_params(self, **params: Any) -> "TabularFMRegressor":
        for k, v in params.items():
            if not hasattr(self, k):
                raise ValueError(f"Invalid parameter {k!r} for {self.__class__.__name__}")
            setattr(self, k, v)
        self.backend_ = None
        self.spec_ = None
        return self


class TabularFMClassifier(SklearnClassifierMixin, SklearnBase):
    """Unified Apple Silicon MLX tabular foundation model classifier.

    Dispatches to any registered commercially usable backend (default: ``"kumo-medium"``).
    Fully compatible with ``scikit-learn`` pipelines, ``cross_val_score``, pandas, Polars, and NumPy.

    Example:
        >>> from mlx_tabularfm import TabularFMClassifier
        >>> clf = TabularFMClassifier("kumo-medium").fit(X_train, y_train)
        >>> probs = clf.predict_proba(X_test)
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        n_estimators: int | None = None,
        dtype: Literal["float16", "bfloat16", "float32"] | None = None,
        quantize: Literal[None, "int8", "int4"] = None,
        weights: Any = None,
        hf_repo: str | None = None,
        local_files_only: bool = False,
        force_download: bool = False,
        cache_dir: str | Path | None = None,
        seed: int = 0,
        backend_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.n_estimators = n_estimators
        self.dtype = dtype
        self.quantize = quantize
        self.weights = weights
        self.hf_repo = hf_repo
        self.local_files_only = bool(local_files_only)
        self.force_download = bool(force_download)
        self.cache_dir = cache_dir
        self.seed = int(seed)
        self.backend_kwargs = backend_kwargs
        self.spec_: ModelSpec | None = None
        self.backend_: Any = None
        self.classes_: np.ndarray | None = None

    def _ensure_backend(self) -> Any:
        if self.backend_ is None:
            overrides: dict[str, Any] = dict(self.backend_kwargs or {})
            overrides.update(
                {
                    "n_estimators": self.n_estimators,
                    "dtype": self.dtype,
                    "quantize": self.quantize,
                    "weights": self.weights,
                    "hf_repo": self.hf_repo,
                    "local_files_only": self.local_files_only,
                    "force_download": self.force_download,
                    "cache_dir": self.cache_dir,
                    "seed": self.seed,
                }
            )
            self.spec_, self.backend_ = _build_backend(self.model, "classification", overrides)
        return self.backend_

    def fit(
        self,
        X: Any,
        y: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> "TabularFMClassifier":
        backend = self._ensure_backend()
        backend.fit(X, y, categorical_features=categorical_features)
        self.classes_ = backend.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        if self.backend_ is None:
            raise RuntimeError("Call .fit(X, y) before predicting.")
        return self.backend_.predict_proba(X)

    def predict(self, X: Any) -> np.ndarray:
        if self.backend_ is None:
            raise RuntimeError("Call .fit(X, y) before predicting.")
        return self.backend_.predict(X)

    def fit_predict_proba(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> np.ndarray:
        backend = self._ensure_backend()
        if hasattr(backend, "fit_predict_proba"):
            out = backend.fit_predict_proba(X_train, y_train, X_test, categorical_features=categorical_features)
        else:
            out = backend.fit(X_train, y_train, categorical_features=categorical_features).predict_proba(X_test)
        self.classes_ = backend.classes_
        return out

    def fit_predict(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> np.ndarray:
        backend = self._ensure_backend()
        out = backend.fit_predict(X_train, y_train, X_test, categorical_features=categorical_features)
        self.classes_ = backend.classes_
        return out

    def score(self, X: Any, y: Any) -> float:
        if self.backend_ is None:
            raise RuntimeError("Call .fit(X, y) before calling score().")
        return float(self.backend_.score(X, y))

    def clear(self) -> None:
        if self.backend_ is not None:
            self.backend_.clear()

    def __sklearn_is_fitted__(self) -> bool:
        return self.backend_ is not None and bool(getattr(self.backend_, "__sklearn_is_fitted__", lambda: False)())

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {
            "model": self.model,
            "n_estimators": self.n_estimators,
            "dtype": self.dtype,
            "quantize": self.quantize,
            "weights": self.weights,
            "hf_repo": self.hf_repo,
            "local_files_only": self.local_files_only,
            "force_download": self.force_download,
            "cache_dir": self.cache_dir,
            "seed": self.seed,
            "backend_kwargs": self.backend_kwargs,
        }

    def set_params(self, **params: Any) -> "TabularFMClassifier":
        for k, v in params.items():
            if not hasattr(self, k):
                raise ValueError(f"Invalid parameter {k!r} for {self.__class__.__name__}")
            setattr(self, k, v)
        self.backend_ = None
        self.spec_ = None
        self.classes_ = None
        return self


class TabularFM(SklearnBase):
    """Auto-task facade for any registered tabular foundation model on Apple Silicon MLX.

    Automatically detects regression vs classification from ``y`` when ``task="auto"`` (default).

    Example:
        >>> from mlx_tabularfm import TabularFM
        >>> fm = TabularFM("kumo-medium")
        >>> y_pred = fm.fit_predict(X_train, y_train, X_test)
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        task: Literal["auto", "regression", "classification"] = "auto",
        n_estimators: int | None = None,
        dtype: Literal["float16", "bfloat16", "float32"] | None = None,
        quantize: Literal[None, "int8", "int4"] = None,
        weights: Any = None,
        hf_repo: str | None = None,
        local_files_only: bool = False,
        force_download: bool = False,
        cache_dir: str | Path | None = None,
        seed: int = 0,
        backend_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.task = task
        self.n_estimators = n_estimators
        self.dtype = dtype
        self.quantize = quantize
        self.weights = weights
        self.hf_repo = hf_repo
        self.local_files_only = bool(local_files_only)
        self.force_download = bool(force_download)
        self.cache_dir = cache_dir
        self.seed = int(seed)
        self.backend_kwargs = backend_kwargs
        self._reg: TabularFMRegressor | None = None
        self._clf: TabularFMClassifier | None = None
        self.active_task_: Literal["regression", "classification"] | None = None

    def _get_estimator(self, resolved_task: Literal["regression", "classification"]) -> Any:
        common = dict(
            model=self.model,
            n_estimators=self.n_estimators,
            dtype=self.dtype,
            quantize=self.quantize,
            weights=self.weights,
            hf_repo=self.hf_repo,
            local_files_only=self.local_files_only,
            force_download=self.force_download,
            cache_dir=self.cache_dir,
            seed=self.seed,
            backend_kwargs=self.backend_kwargs,
        )
        if resolved_task == "regression":
            if self._reg is None:
                self._reg = TabularFMRegressor(**common)
            return self._reg
        if self._clf is None:
            self._clf = TabularFMClassifier(**common)
        return self._clf

    @property
    def classes_(self) -> np.ndarray | None:
        return self._clf.classes_ if self._clf is not None else None

    def fit(
        self,
        X: Any,
        y: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> "TabularFM":
        resolved: Literal["regression", "classification"] = infer_task(y) if self.task == "auto" else self.task
        self.active_task_ = resolved
        self._get_estimator(resolved).fit(X, y, categorical_features=categorical_features)
        return self

    def predict(self, X: Any, **kwargs: Any) -> np.ndarray:
        if self.active_task_ is None:
            raise RuntimeError("Call .fit(X, y) before predicting.")
        return self._get_estimator(self.active_task_).predict(X, **kwargs)

    def fit_predict(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        resolved: Literal["regression", "classification"] = infer_task(y_train) if self.task == "auto" else self.task
        self.active_task_ = resolved
        return self._get_estimator(resolved).fit_predict(
            X_train, y_train, X_test, categorical_features=categorical_features, **kwargs
        )

    def fit_predict_proba(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> np.ndarray:
        if self.task == "regression":
            raise RuntimeError("fit_predict_proba() is only available for classification tasks.")
        self.active_task_ = "classification"
        return self._get_estimator("classification").fit_predict_proba(
            X_train, y_train, X_test, categorical_features=categorical_features
        )

    def fit_predict_all_quantiles(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> np.ndarray:
        if self.task == "classification":
            raise RuntimeError("fit_predict_all_quantiles() is only available for regression tasks.")
        self.active_task_ = "regression"
        return self._get_estimator("regression").fit_predict_all_quantiles(
            X_train, y_train, X_test, categorical_features=categorical_features
        )

    def predict_proba(self, X: Any) -> np.ndarray:
        if self.active_task_ != "classification" or self._clf is None:
            raise RuntimeError("predict_proba() requires fitting on a classification task.")
        return self._clf.predict_proba(X)

    def predict_quantiles(self, X: Any, quantiles: Sequence[float] = (0.05, 0.5, 0.95)) -> np.ndarray:
        if self.active_task_ != "regression" or self._reg is None:
            raise RuntimeError("predict_quantiles() requires fitting on a regression task.")
        return self._reg.predict_quantiles(X, quantiles=quantiles)

    def predict_all_quantiles(self, X: Any) -> np.ndarray:
        if self.active_task_ != "regression" or self._reg is None:
            raise RuntimeError("predict_all_quantiles() requires fitting on a regression task.")
        return self._reg.predict_all_quantiles(X)

    def predict_interval(self, X: Any, coverage: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
        if self.active_task_ != "regression" or self._reg is None:
            raise RuntimeError("predict_interval() requires fitting on a regression task.")
        return self._reg.predict_interval(X, coverage=coverage)

    def score(self, X: Any, y: Any) -> float:
        if self.active_task_ is None:
            raise RuntimeError("Call .fit(X, y) before calling score().")
        return self._get_estimator(self.active_task_).score(X, y)

    def __sklearn_is_fitted__(self) -> bool:
        return self.active_task_ is not None

    def clear(self) -> None:
        if self._reg is not None:
            self._reg.clear()
        if self._clf is not None:
            self._clf.clear()
        self.active_task_ = None

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {
            "model": self.model,
            "task": self.task,
            "n_estimators": self.n_estimators,
            "dtype": self.dtype,
            "quantize": self.quantize,
            "weights": self.weights,
            "hf_repo": self.hf_repo,
            "local_files_only": self.local_files_only,
            "force_download": self.force_download,
            "cache_dir": self.cache_dir,
            "seed": self.seed,
            "backend_kwargs": self.backend_kwargs,
        }

    def set_params(self, **params: Any) -> "TabularFM":
        for k, v in params.items():
            if not hasattr(self, k):
                raise ValueError(f"Invalid parameter {k!r} for {self.__class__.__name__}")
            setattr(self, k, v)
        self._reg = None
        self._clf = None
        self.active_task_ = None
        return self

    def __repr__(self) -> str:
        return (
            f"TabularFM(model={self.model!r}, task={self.task!r}, "
            f"n_estimators={self.n_estimators}, dtype={self.dtype!r})"
        )
