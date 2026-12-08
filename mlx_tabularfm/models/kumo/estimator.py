# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""User-friendly scikit-learn & NVIDIA-style MLX estimators for Kumo-Tabular."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import numpy as np

from ...core.cache import MLXCache
from ...core.dtypes import compute_auto_batch_slices, resolve_dtype
from ...core.ecoc import ECOCMLX
from ...core.mixins import SklearnBase, SklearnClassifierMixin, SklearnRegressorMixin
from .model import KumoTabularMLX
from .recipe import KumoRecipe, infer_task
from .weights import load_kumo_model

# Kumo-Tabular predicts 999 quantiles q001..q999 corresponding to p = 0.001 .. 0.999
QUANTILE_GRID = np.linspace(0.001, 0.999, 999, dtype=np.float64)

DEFAULT_ESTIMATORS: dict[str, int] = {"small": 8, "medium": 8, "large": 16}


class _BaseKumoEstimator(SklearnBase):
    """Shared scikit-learn compatible configuration, batched KV caching, and parameter introspection."""

    def __init__(
        self,
        size: Literal["small", "medium", "large"] = "medium",
        n_estimators: int | None = None,
        dtype: Literal["float16", "bfloat16", "float32"] = "float16",
        quantize: Literal[None, "int8", "int4"] = None,
        estimator_batch_size: int | Literal["auto"] | None = "auto",
        query_batch_size: int = 2048,
        weights: str | Path | dict[str, mx.array] | None = None,
        hf_repo: str | None = None,
        source: Literal["auto", "hf_mlx", "nvidia", "epicl"] = "auto",
        local_files_only: bool = False,
        force_download: bool = False,
        cache_dir: str | Path | None = None,
        seed: int = 0,
    ) -> None:
        self.size = size
        self.n_estimators = n_estimators
        self.dtype = dtype
        self.quantize = quantize
        self.estimator_batch_size = estimator_batch_size
        self.query_batch_size = int(query_batch_size)
        self.weights = weights
        self.hf_repo = hf_repo
        self.source = source
        self.local_files_only = bool(local_files_only)
        self.force_download = bool(force_download)
        self.cache_dir = cache_dir
        self.seed = int(seed)

        self.model_: KumoTabularMLX | None = None
        self.recipe_: KumoRecipe | None = None
        self._batch_slices: list[slice] = []
        self._caches: list[MLXCache] = []
        self._cat_masks: list[mx.array] = []

    @property
    def _effective_estimators(self) -> int:
        return DEFAULT_ESTIMATORS[self.size] if self.n_estimators is None else int(self.n_estimators)

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        del deep
        return {
            "size": self.size,
            "n_estimators": self.n_estimators,
            "dtype": self.dtype,
            "quantize": self.quantize,
            "estimator_batch_size": self.estimator_batch_size,
            "query_batch_size": self.query_batch_size,
            "weights": self.weights,
            "hf_repo": self.hf_repo,
            "source": self.source,
            "local_files_only": self.local_files_only,
            "force_download": self.force_download,
            "cache_dir": self.cache_dir,
            "seed": self.seed,
        }

    def set_params(self, **params: Any) -> "_BaseKumoEstimator":
        for k, v in params.items():
            if not hasattr(self, k):
                raise ValueError(f"Invalid parameter {k!r} for {self.__class__.__name__}")
            setattr(self, k, v)
        if any(k in params for k in ("size", "dtype", "quantize", "weights", "hf_repo", "source", "local_files_only", "force_download", "cache_dir")):
            self.model_ = None
        self.clear()
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return bool(self._caches)

    def clear(self) -> None:
        """Release cached KV context states from unified memory."""
        self._batch_slices = []
        self._caches = []
        self._cat_masks = []
        self.recipe_ = None

    def _compute_batch_slices(
        self,
        n_members: int,
        n_cells: int = 0,
        n_rows: int = 0,
        n_cols: int = 0,
    ) -> list[slice]:
        if self.estimator_batch_size == "auto":
            if n_rows == 0 and n_cells > 0:
                n_rows, n_cols = n_cells, 1
            return compute_auto_batch_slices(n_members, n_rows=n_rows, n_cols=n_cols)
        if self.estimator_batch_size is None:
            bs = n_members
        else:
            bs = max(1, int(self.estimator_batch_size))
        return [slice(s, min(s + bs, n_members)) for s in range(0, n_members, bs)]

    def __repr__(self) -> str:
        q_str = f", quantize={self.quantize!r}" if self.quantize else ""
        return (
            f"{self.__class__.__name__}(size={self.size!r}, n_estimators={self.n_estimators}, "
            f"dtype={self.dtype!r}{q_str})"
        )


def _sort_unflipped_quantiles_gpu(raw_q: mx.array, neg_mask: mx.array) -> mx.array:
    """Unflip negative-sign members and sort 999 standardized quantiles on Metal GPU (``[B, N, 999]`` fp32)."""
    q = raw_q.astype(mx.float32)
    q = mx.where(neg_mask, -q[..., ::-1], q)
    return mx.sort(q, axis=-1)


def _trimmed_mean_and_reduce_gpu(
    sorted_q: mx.array,
    reduce: Literal[None, "mean", "median"] = None,
) -> mx.array:
    """Compute 20% trimmed mean across ensemble members (and optional mean/median) on Metal GPU."""
    E = sorted_q.shape[0]
    cut = int(0.2 * E)
    if cut > 0 and E - 2 * cut > 0:
        sorted_q = mx.sort(sorted_q, axis=0)[cut : E - cut]
    avg_q = mx.mean(sorted_q, axis=0)  # [N, 999] fp32
    if reduce == "mean":
        return mx.mean(avg_q, axis=-1)  # [N] fp32
    if reduce == "median":
        return avg_q[:, 499]  # [N] fp32
    return avg_q


class KumoMLXRegressor(SklearnRegressorMixin, _BaseKumoEstimator):
    """Apple Silicon MLX regressor wrapping NVIDIA Kumo-Tabular (999-quantile prediction).

    Defaults to ``dtype="float16"`` (matching NVIDIA's FP16 autocast and running natively on M1–M5)
    with memory-adaptive batched ensemble execution. Supports pandas DataFrames, Polars DataFrames,
    NumPy arrays, missing values, and mixed numerical/categorical/datetime columns.
    """

    def _ensure_model(self) -> KumoTabularMLX:
        if self.model_ is None:
            self.model_ = load_kumo_model(
                task="regression",
                size=self.size,
                dtype=self.dtype,
                quantize=self.quantize,
                weights=self.weights,
                hf_repo=self.hf_repo,
                source=self.source,
                local_files_only=self.local_files_only,
                force_download=self.force_download,
                cache_dir=self.cache_dir,
            )
        return self.model_

    def _record_slice(
        self,
        model: KumoTabularMLX,
        X_views: np.ndarray,
        y_views: np.ndarray,
        cat_masks: np.ndarray,
        sl: slice,
        mx_dtype: mx.Dtype,
        has_cats: bool,
        async_eval: bool = False,
    ) -> tuple[MLXCache, mx.array]:
        cache = MLXCache()
        x_arr = mx.array(X_views[sl], dtype=mx_dtype)
        y_arr = mx.array(y_views[sl], dtype=mx_dtype)
        m_arr = mx.array(cat_masks[sl], dtype=mx.bool_)
        _ = model(x_arr, y_arr, categorical_mask=m_arr, cache=cache, has_categoricals=has_cats)
        cache.freeze()
        if async_eval:
            mx.async_eval(cache.arrays())
        else:
            mx.eval(cache.arrays())
        return cache, m_arr

    def fit(
        self,
        X: Any,
        y: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> "KumoMLXRegressor":
        """Fit preprocessing views and record batched Kumo-Tabular KV caches on the training context."""
        model = self._ensure_model()
        self.recipe_ = KumoRecipe(task="regression", n_estimators=self._effective_estimators, seed=self.seed)
        X_views, y_views, cat_masks = self.recipe_.fit_transform(X, y, categorical_features=categorical_features)
        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None

        n_rows, n_cols = int(X_views.shape[1]), int(X_views.shape[2])
        self._batch_slices = self._compute_batch_slices(X_views.shape[0], n_rows=n_rows, n_cols=n_cols)
        self._caches = []
        self._cat_masks = []
        has_cats = self.recipe_.has_categoricals

        for sl in self._batch_slices:
            cache, m_arr = self._record_slice(
                model, X_views, y_views, cat_masks, sl, mx_dtype, has_cats, async_eval=False
            )
            self._caches.append(cache)
            self._cat_masks.append(m_arr)
        return self

    def _predict_from_views(
        self,
        Xq_views: np.ndarray,
        reduce: Literal[None, "mean", "median"] = None,
    ) -> np.ndarray:
        assert self.model_ is not None and self.recipe_ is not None and self._caches
        _, n_q, _ = Xq_views.shape
        if n_q == 0:
            return np.empty((0,) if reduce is not None else (0, 999), dtype=np.float64)

        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None
        has_cats = self.recipe_.has_categoricals
        neg_masks = [
            mx.array([s < 0.0 for s in self.recipe_.y_signs[sl]], dtype=mx.bool_)[:, None, None]
            for sl in self._batch_slices
        ]
        y_empties = [mx.zeros((m_arr.shape[0], 0), dtype=mx_dtype) for m_arr in self._cat_masks]
        out_std = np.empty((n_q,) if reduce is not None else (n_q, 999), dtype=np.float64)

        # Outer loop over query chunks with 1-step mx.async_eval double-buffering so chunk k+1
        # submits to Metal GPU before draining chunk k to NumPy (zero GPU pipeline bubbles).
        pending: tuple[int, int, mx.array] | None = None
        for start in range(0, n_q, self.query_batch_size):
            end = min(n_q, start + self.query_batch_size)
            if len(self._batch_slices) == 1:
                sl = self._batch_slices[0]
                xq_arr = mx.array(Xq_views[sl, start:end, :], dtype=mx_dtype)
                raw = self.model_(
                    xq_arr, y_empties[0], categorical_mask=self._cat_masks[0], cache=self._caches[0], has_categoricals=has_cats
                )
                sorted_q = _sort_unflipped_quantiles_gpu(raw, neg_masks[0])
            else:
                parts: list[mx.array] = []
                for sl, cache, m_arr, neg_m, y_empty in zip(
                    self._batch_slices, self._caches, self._cat_masks, neg_masks, y_empties
                ):
                    xq_arr = mx.array(Xq_views[sl, start:end, :], dtype=mx_dtype)
                    raw = self.model_(xq_arr, y_empty, categorical_mask=m_arr, cache=cache, has_categoricals=has_cats)
                    parts.append(_sort_unflipped_quantiles_gpu(raw, neg_m))
                sorted_q = mx.concatenate(parts, axis=0)
            reduced = _trimmed_mean_and_reduce_gpu(sorted_q, reduce=reduce)
            mx.async_eval(reduced)
            if pending is not None:
                p_s, p_e, p_arr = pending
                mx.eval(p_arr)
                out_std[p_s:p_e] = np.asarray(p_arr, dtype=np.float64)
            pending = (start, end, reduced)

        if pending is not None:
            p_s, p_e, p_arr = pending
            mx.eval(p_arr)
            out_std[p_s:p_e] = np.asarray(p_arr, dtype=np.float64)

        return out_std * self.recipe_.y_std + self.recipe_.y_mean

    def predict_all_quantiles(self, X: Any) -> np.ndarray:
        """Predict all 999 sorted quantiles ``(N_query, 999)`` at levels ``0.001 .. 0.999``."""
        if self.model_ is None or self.recipe_ is None or not self._caches:
            raise RuntimeError("Call .fit(X, y) before predicting.")
        Xq_views = self.recipe_.transform_features(X)
        return self._predict_from_views(Xq_views, reduce=None)

    def predict_quantiles(self, X: Any, quantiles: Sequence[float] = (0.05, 0.5, 0.95)) -> np.ndarray:
        """Predict requested quantile levels ``(N_query, len(quantiles))`` by interpolating the 999-quantile grid."""
        q_req = np.asarray(quantiles, dtype=np.float64)
        if np.any((q_req <= 0.0) | (q_req >= 1.0)):
            raise ValueError("Requested quantiles must lie strictly in (0, 1).")
        all_q = self.predict_all_quantiles(X)
        pos = np.clip(q_req * 1000.0 - 1.0, 0.0, 998.0)
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, 998)
        w = (pos - lo)[None, :]
        return (1.0 - w) * all_q[:, lo] + w * all_q[:, hi]

    def predict_interval(self, X: Any, coverage: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
        """Predict central ``coverage`` prediction interval ``(lower, upper)`` for new observations."""
        if not (0.0 < coverage < 1.0):
            raise ValueError(f"coverage must be strictly in (0, 1), got {coverage}")
        alpha = 0.5 * (1.0 - coverage)
        q = self.predict_quantiles(X, (alpha, 1.0 - alpha))
        return q[:, 0], q[:, 1]

    def predict(self, X: Any, output: Literal["mean", "median"] = "mean") -> np.ndarray:
        """Predict point estimates ``(N_query,)`` using the mean (default) or median of the 999 quantiles."""
        if self.model_ is None or self.recipe_ is None or not self._caches:
            raise RuntimeError("Call .fit(X, y) before predicting.")
        if output not in ("mean", "median"):
            raise ValueError(f"Unknown output={output!r}; expected 'mean' or 'median'")
        Xq_views = self.recipe_.transform_features(X)
        return self._predict_from_views(Xq_views, reduce=output)

    def fit_predict_all_quantiles(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> np.ndarray:
        """Memory-efficient one-shot fit+predict streaming one estimator batch at a time (ideal for >10K rows)."""
        return self._fit_predict_streaming(X_train, y_train, X_test, categorical_features=categorical_features, reduce=None)

    def _fit_predict_streaming(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
        reduce: Literal[None, "mean", "median"] = None,
    ) -> np.ndarray:
        model = self._ensure_model()
        recipe = KumoRecipe(task="regression", n_estimators=self._effective_estimators, seed=self.seed)
        X_views, y_views, cat_masks = recipe.fit_transform(X_train, y_train, categorical_features=categorical_features)
        if hasattr(X_test, "__len__") and len(X_test) == 0:
            return np.empty((0,) if reduce is not None else (0, 999), dtype=np.float64)

        E = int(X_views.shape[0])
        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None
        has_cats = recipe.has_categoricals
        n_rows, n_cols = int(X_views.shape[1]), int(X_views.shape[2])
        slices = self._compute_batch_slices(E, n_rows=n_rows, n_cols=n_cols)

        # Pipeline t₄ (CPU transform_features) in parallel with t₂+t₃ (Metal GPU KV cache build for slice 0).
        first_cache, first_m = self._record_slice(
            model, X_views, y_views, cat_masks, slices[0], mx_dtype, has_cats, async_eval=True
        )
        Xq_views = recipe.transform_features(X_test)
        n_q = int(Xq_views.shape[1])
        if n_q == 0:
            mx.eval(first_cache.arrays())
            return np.empty((0,) if reduce is not None else (0, 999), dtype=np.float64)

        if len(slices) == 1:
            sl = slices[0]
            neg_m = mx.array([s < 0.0 for s in recipe.y_signs[sl]], dtype=mx.bool_)[:, None, None]
            y_empty = mx.zeros((first_m.shape[0], 0), dtype=mx_dtype)
            out_std = np.empty((n_q,) if reduce is not None else (n_q, 999), dtype=np.float64)
            pending_s: tuple[int, int, mx.array] | None = None
            for start in range(0, n_q, self.query_batch_size):
                end = min(n_q, start + self.query_batch_size)
                xq_arr = mx.array(Xq_views[sl, start:end, :], dtype=mx_dtype)
                raw = model(xq_arr, y_empty, categorical_mask=first_m, cache=first_cache, has_categoricals=has_cats)
                sorted_q = _sort_unflipped_quantiles_gpu(raw, neg_m)
                reduced = _trimmed_mean_and_reduce_gpu(sorted_q, reduce=reduce)
                mx.async_eval(reduced)
                if pending_s is not None:
                    p_s, p_e, p_arr = pending_s
                    mx.eval(p_arr)
                    out_std[p_s:p_e] = np.asarray(p_arr, dtype=np.float64)
                pending_s = (start, end, reduced)
            if pending_s is not None:
                p_s, p_e, p_arr = pending_s
                mx.eval(p_arr)
                out_std[p_s:p_e] = np.asarray(p_arr, dtype=np.float64)
            del first_cache, first_m
            return out_std * recipe.y_std + recipe.y_mean

        # Multi-slice streaming: sort & unflip on Metal GPU per slice, store compact fp32 [E, N_q, 999]
        # (or accumulate directly when no trimming is needed), then run trimmed mean on Metal GPU in chunks.
        cut = int(0.2 * E)
        use_trim = cut > 0 and E - 2 * cut > 0
        member_sorted = np.empty((E, n_q, 999), dtype=np.float32) if use_trim else None
        acc_std = None if use_trim else np.zeros((n_q, 999), dtype=np.float64)

        for idx, sl in enumerate(slices):
            if idx == 0:
                cache, m_arr = first_cache, first_m
                mx.eval(cache.arrays())
            else:
                cache, m_arr = self._record_slice(
                    model, X_views, y_views, cat_masks, sl, mx_dtype, has_cats, async_eval=False
                )
            neg_m = mx.array([s < 0.0 for s in recipe.y_signs[sl]], dtype=mx.bool_)[:, None, None]
            y_empty = mx.zeros((m_arr.shape[0], 0), dtype=mx_dtype)
            for start in range(0, n_q, self.query_batch_size):
                end = min(n_q, start + self.query_batch_size)
                xq_arr = mx.array(Xq_views[sl, start:end, :], dtype=mx_dtype)
                raw = model(xq_arr, y_empty, categorical_mask=m_arr, cache=cache, has_categoricals=has_cats)
                sorted_q = _sort_unflipped_quantiles_gpu(raw, neg_m)
                if use_trim:
                    mx.eval(sorted_q)
                    assert member_sorted is not None
                    member_sorted[sl, start:end, :] = np.asarray(sorted_q)
                else:
                    summed = mx.sum(sorted_q, axis=0)
                    mx.eval(summed)
                    assert acc_std is not None
                    acc_std[start:end, :] += np.asarray(summed, dtype=np.float64)
            del cache, m_arr
            mx.clear_cache()

        if not use_trim:
            assert acc_std is not None
            avg_std = acc_std / float(E)
            if reduce == "mean":
                return np.mean(avg_std, axis=-1) * recipe.y_std + recipe.y_mean
            if reduce == "median":
                return avg_std[:, 499] * recipe.y_std + recipe.y_mean
            return avg_std * recipe.y_std + recipe.y_mean

        assert member_sorted is not None
        out_std = np.empty((n_q,) if reduce is not None else (n_q, 999), dtype=np.float64)
        for start in range(0, n_q, self.query_batch_size):
            end = min(n_q, start + self.query_batch_size)
            chunk_mx = mx.array(member_sorted[:, start:end, :], dtype=mx.float32)
            reduced = _trimmed_mean_and_reduce_gpu(chunk_mx, reduce=reduce)
            mx.eval(reduced)
            out_std[start:end] = np.asarray(reduced, dtype=np.float64)
        return out_std * recipe.y_std + recipe.y_mean

    def fit_predict(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
        output: Literal["mean", "median"] = "mean",
    ) -> np.ndarray:
        """One-shot fit on ``(X_train, y_train)`` and predict on ``X_test`` (overlaps CPU test prep with GPU KV build)."""
        if output not in ("mean", "median"):
            raise ValueError(f"Unknown output={output!r}; expected 'mean' or 'median'")
        model = self._ensure_model()
        self.recipe_ = KumoRecipe(task="regression", n_estimators=self._effective_estimators, seed=self.seed)
        X_views, y_views, cat_masks = self.recipe_.fit_transform(X_train, y_train, categorical_features=categorical_features)
        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None

        n_rows, n_cols = int(X_views.shape[1]), int(X_views.shape[2])
        self._batch_slices = self._compute_batch_slices(X_views.shape[0], n_rows=n_rows, n_cols=n_cols)
        self._caches = []
        self._cat_masks = []
        has_cats = self.recipe_.has_categoricals

        # Submit slice 0 asynchronously so CPU runs transform_features(X_test) while Metal GPU builds KV cache.
        first_cache, first_m = self._record_slice(
            model, X_views, y_views, cat_masks, self._batch_slices[0], mx_dtype, has_cats, async_eval=True
        )
        self._caches.append(first_cache)
        self._cat_masks.append(first_m)

        Xq_views = self.recipe_.transform_features(X_test)
        mx.eval(first_cache.arrays())

        for sl in self._batch_slices[1:]:
            cache, m_arr = self._record_slice(
                model, X_views, y_views, cat_masks, sl, mx_dtype, has_cats, async_eval=False
            )
            self._caches.append(cache)
            self._cat_masks.append(m_arr)

        return self._predict_from_views(Xq_views, reduce=output)

    def score(self, X: Any, y: Any) -> float:
        """Return coefficient of determination R² on ``(X, y)`` (scikit-learn compatible)."""
        y_true = np.asarray(y, dtype=np.float64).reshape(-1)
        y_pred = self.predict(X)
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


class KumoMLXClassifier(SklearnClassifierMixin, _BaseKumoEstimator):
    """Apple Silicon MLX classifier wrapping NVIDIA Kumo-Tabular (with ECOC for >10 classes)."""

    def __init__(
        self,
        size: Literal["small", "medium", "large"] = "medium",
        n_estimators: int | None = None,
        dtype: Literal["float16", "bfloat16", "float32"] = "float16",
        quantize: Literal[None, "int8", "int4"] = None,
        estimator_batch_size: int | Literal["auto"] | None = "auto",
        query_batch_size: int = 2048,
        weights: str | Path | dict[str, mx.array] | None = None,
        hf_repo: str | None = None,
        source: Literal["auto", "hf_mlx", "nvidia", "epicl"] = "auto",
        local_files_only: bool = False,
        force_download: bool = False,
        cache_dir: str | Path | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__(
            size=size,
            n_estimators=n_estimators,
            dtype=dtype,
            quantize=quantize,
            estimator_batch_size=estimator_batch_size,
            query_batch_size=query_batch_size,
            weights=weights,
            hf_repo=hf_repo,
            source=source,
            local_files_only=local_files_only,
            force_download=force_download,
            cache_dir=cache_dir,
            seed=seed,
        )
        self.classes_: np.ndarray | None = None
        self._ecoc = ECOCMLX(max_classes=10)

    def _ensure_model(self) -> KumoTabularMLX:
        if self.model_ is None:
            self.model_ = load_kumo_model(
                task="classification",
                size=self.size,
                dtype=self.dtype,
                quantize=self.quantize,
                weights=self.weights,
                hf_repo=self.hf_repo,
                source=self.source,
                local_files_only=self.local_files_only,
                force_download=self.force_download,
                cache_dir=self.cache_dir,
            )
        return self.model_

    def _record_slice(
        self,
        model: KumoTabularMLX,
        X_views: np.ndarray,
        y_views: np.ndarray,
        cat_masks: np.ndarray,
        sl: slice,
        n_classes: int,
        mx_dtype: mx.Dtype,
        has_cats: bool,
        async_eval: bool = False,
    ) -> tuple[MLXCache, mx.array]:
        cache = MLXCache()
        x_arr = mx.array(X_views[sl], dtype=mx_dtype)
        y_arr = mx.array(y_views[sl], dtype=mx.int32)
        m_arr = mx.array(cat_masks[sl], dtype=mx.bool_)
        b_e = x_arr.shape[0]
        _ = self._ecoc(
            lambda x, y, categorical_mask=None, cache=None: model(
                x, y, categorical_mask=categorical_mask, cache=cache, has_categoricals=has_cats
            ),
            x_arr,
            y_arr,
            num_classes=n_classes,
            num_members=b_e,
            categorical_mask=m_arr,
            cache=cache,
            seed=self.seed,
            seed_offset=sl.start,
        )
        cache.freeze()
        arrs = cache.arrays()
        if arrs:
            if async_eval:
                mx.async_eval(arrs)
            else:
                mx.eval(arrs)
        return cache, m_arr

    def fit(
        self,
        X: Any,
        y: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> "KumoMLXClassifier":
        """Fit preprocessing views and record batched Kumo-Tabular (+ ECOC if >10 classes) KV caches."""
        model = self._ensure_model()
        self.recipe_ = KumoRecipe(task="classification", n_estimators=self._effective_estimators, seed=self.seed)
        X_views, y_views, cat_masks = self.recipe_.fit_transform(X, y, categorical_features=categorical_features)
        assert self.recipe_.classes_ is not None
        self.classes_ = self.recipe_.classes_
        n_classes = len(self.classes_)
        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None

        n_rows, n_cols = int(X_views.shape[1]), int(X_views.shape[2])
        self._batch_slices = self._compute_batch_slices(X_views.shape[0], n_rows=n_rows, n_cols=n_cols)
        self._caches = []
        self._cat_masks = []
        has_cats = self.recipe_.has_categoricals

        for sl in self._batch_slices:
            cache, m_arr = self._record_slice(
                model, X_views, y_views, cat_masks, sl, n_classes, mx_dtype, has_cats, async_eval=False
            )
            self._caches.append(cache)
            self._cat_masks.append(m_arr)
        return self

    def _predict_proba_from_views(self, Xq_views: np.ndarray) -> np.ndarray:
        assert self.model_ is not None and self.recipe_ is not None and self.classes_ is not None and self._caches
        n_classes = len(self.classes_)
        E, n_q, _ = Xq_views.shape
        if n_q == 0:
            return np.empty((0, n_classes), dtype=np.float64)

        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None
        has_cats = self.recipe_.has_categoricals
        member_scores = np.empty((E, n_q, n_classes), dtype=np.float64)

        for sl, cache, m_arr in zip(self._batch_slices, self._caches, self._cat_masks):
            b_e = m_arr.shape[0]
            y_empty = mx.zeros((b_e, 0), dtype=mx.int32)
            pending_c: tuple[int, int, mx.array] | None = None
            for start in range(0, n_q, self.query_batch_size):
                end = min(n_q, start + self.query_batch_size)
                xq_arr = mx.array(Xq_views[sl, start:end, :], dtype=mx_dtype)
                scores = self._ecoc(
                    lambda x, y, categorical_mask=None, cache=None: self.model_(  # type: ignore[misc]
                        x, y, categorical_mask=categorical_mask, cache=cache, has_categoricals=has_cats
                    ),
                    xq_arr,
                    y_empty,
                    num_classes=n_classes,
                    num_members=b_e,
                    categorical_mask=m_arr,
                    cache=cache,
                )
                scores_f32 = scores.astype(mx.float32)
                mx.async_eval(scores_f32)
                if pending_c is not None:
                    p_s, p_e, p_arr = pending_c
                    mx.eval(p_arr)
                    member_scores[sl, p_s:p_e, :] = np.asarray(p_arr, dtype=np.float64)
                pending_c = (start, end, scores_f32)
            if pending_c is not None:
                p_s, p_e, p_arr = pending_c
                mx.eval(p_arr)
                member_scores[sl, p_s:p_e, :] = np.asarray(p_arr, dtype=np.float64)

        return self.recipe_.inverse_transform_classification(member_scores)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities ``(N_query, n_classes)``."""
        if self.model_ is None or self.recipe_ is None or self.classes_ is None or not self._caches:
            raise RuntimeError("Call .fit(X, y) before predicting.")
        Xq_views = self.recipe_.transform_features(X)
        return self._predict_proba_from_views(Xq_views)

    def predict(self, X: Any) -> np.ndarray:
        """Predict most likely class labels ``(N_query,)``."""
        assert self.classes_ is not None
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=-1)]

    def fit_predict_proba(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> np.ndarray:
        """Memory-efficient one-shot fit+predict_proba streaming one estimator batch at a time (ideal for >10K rows)."""
        model = self._ensure_model()
        recipe = KumoRecipe(task="classification", n_estimators=self._effective_estimators, seed=self.seed)
        X_views, y_views, cat_masks = recipe.fit_transform(X_train, y_train, categorical_features=categorical_features)
        assert recipe.classes_ is not None
        self.classes_ = recipe.classes_
        n_classes = len(self.classes_)
        if hasattr(X_test, "__len__") and len(X_test) == 0:
            return np.empty((0, n_classes), dtype=np.float64)

        E = int(X_views.shape[0])
        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None
        has_cats = recipe.has_categoricals
        n_rows, n_cols = int(X_views.shape[1]), int(X_views.shape[2])
        slices = self._compute_batch_slices(E, n_rows=n_rows, n_cols=n_cols)

        # Pipeline t₄ (CPU transform_features) in parallel with t₂+t₃ (Metal GPU KV cache build for slice 0).
        first_cache, first_m = self._record_slice(
            model, X_views, y_views, cat_masks, slices[0], n_classes, mx_dtype, has_cats, async_eval=True
        )
        Xq_views = recipe.transform_features(X_test)
        n_q = int(Xq_views.shape[1])
        if n_q == 0:
            arrs = first_cache.arrays()
            if arrs:
                mx.eval(arrs)
            return np.empty((0, n_classes), dtype=np.float64)

        member_scores = np.empty((E, n_q, n_classes), dtype=np.float64)

        for idx, sl in enumerate(slices):
            if idx == 0:
                cache, m_arr = first_cache, first_m
                arrs = cache.arrays()
                if arrs:
                    mx.eval(arrs)
            else:
                cache, m_arr = self._record_slice(
                    model, X_views, y_views, cat_masks, sl, n_classes, mx_dtype, has_cats, async_eval=False
                )

            b_e = m_arr.shape[0]
            y_empty = mx.zeros((b_e, 0), dtype=mx.int32)
            for start in range(0, n_q, self.query_batch_size):
                end = min(n_q, start + self.query_batch_size)
                xq_arr = mx.array(Xq_views[sl, start:end, :], dtype=mx_dtype)
                scores = self._ecoc(
                    lambda x, y, categorical_mask=None, cache=None: model(
                        x, y, categorical_mask=categorical_mask, cache=cache, has_categoricals=has_cats
                    ),
                    xq_arr,
                    y_empty,
                    num_classes=n_classes,
                    num_members=b_e,
                    categorical_mask=m_arr,
                    cache=cache,
                )
                scores_f32 = scores.astype(mx.float32)
                mx.eval(scores_f32)
                member_scores[sl, start:end, :] = np.asarray(scores_f32, dtype=np.float64)

            del cache, m_arr
            if len(slices) > 1:
                mx.clear_cache()

        return recipe.inverse_transform_classification(member_scores)

    def fit_predict(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> np.ndarray:
        """One-shot fit on ``(X_train, y_train)`` and predict class labels on ``X_test`` (overlaps CPU prep with GPU KV)."""
        model = self._ensure_model()
        self.recipe_ = KumoRecipe(task="classification", n_estimators=self._effective_estimators, seed=self.seed)
        X_views, y_views, cat_masks = self.recipe_.fit_transform(X_train, y_train, categorical_features=categorical_features)
        assert self.recipe_.classes_ is not None
        self.classes_ = self.recipe_.classes_
        n_classes = len(self.classes_)
        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None

        n_rows, n_cols = int(X_views.shape[1]), int(X_views.shape[2])
        self._batch_slices = self._compute_batch_slices(X_views.shape[0], n_rows=n_rows, n_cols=n_cols)
        self._caches = []
        self._cat_masks = []
        has_cats = self.recipe_.has_categoricals

        first_cache, first_m = self._record_slice(
            model, X_views, y_views, cat_masks, self._batch_slices[0], n_classes, mx_dtype, has_cats, async_eval=True
        )
        self._caches.append(first_cache)
        self._cat_masks.append(first_m)

        Xq_views = self.recipe_.transform_features(X_test)
        arrs = first_cache.arrays()
        if arrs:
            mx.eval(arrs)

        for sl in self._batch_slices[1:]:
            cache, m_arr = self._record_slice(
                model, X_views, y_views, cat_masks, sl, n_classes, mx_dtype, has_cats, async_eval=False
            )
            self._caches.append(cache)
            self._cat_masks.append(m_arr)

        probs = self._predict_proba_from_views(Xq_views)
        return self.classes_[np.argmax(probs, axis=-1)]

    def score(self, X: Any, y: Any) -> float:
        """Return classification accuracy on ``(X, y)`` (scikit-learn compatible)."""
        y_true = np.asarray(y).reshape(-1)
        return float(np.mean(self.predict(X) == y_true))


class KumoTabular(SklearnBase):
    """Unified NVIDIA-style facade for Kumo-Tabular on Apple Silicon MLX.

    Automatically detects regression vs classification from ``y`` when ``task="auto"`` (default),
    or accepts explicit ``task="regression"`` / ``task="classification"``.
    """

    def __init__(
        self,
        size: Literal["small", "medium", "large"] = "medium",
        task: Literal["auto", "regression", "classification"] = "auto",
        n_estimators: int | None = None,
        dtype: Literal["float16", "bfloat16", "float32"] = "float16",
        quantize: Literal[None, "int8", "int4"] = None,
        estimator_batch_size: int | Literal["auto"] | None = "auto",
        query_batch_size: int = 2048,
        weights: str | Path | dict[str, mx.array] | None = None,
        hf_repo: str | None = None,
        source: Literal["auto", "hf_mlx", "nvidia", "epicl"] = "auto",
        local_files_only: bool = False,
        force_download: bool = False,
        cache_dir: str | Path | None = None,
        seed: int = 0,
    ) -> None:
        self.task = task
        self._kwargs: dict[str, Any] = {
            "size": size,
            "n_estimators": n_estimators,
            "dtype": dtype,
            "quantize": quantize,
            "estimator_batch_size": estimator_batch_size,
            "query_batch_size": query_batch_size,
            "weights": weights,
            "hf_repo": hf_repo,
            "source": source,
            "local_files_only": local_files_only,
            "force_download": force_download,
            "cache_dir": cache_dir,
            "seed": seed,
        }
        self._reg: KumoMLXRegressor | None = None
        self._clf: KumoMLXClassifier | None = None
        self.active_task_: Literal["regression", "classification"] | None = None

    def _get_estimator(self, resolved_task: Literal["regression", "classification"]):
        if resolved_task == "regression":
            if self._reg is None:
                self._reg = KumoMLXRegressor(**self._kwargs)
            return self._reg
        if self._clf is None:
            self._clf = KumoMLXClassifier(**self._kwargs)
        return self._clf

    def fit(
        self,
        X: Any,
        y: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> "KumoTabular":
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

    def __repr__(self) -> str:
        return (
            f"KumoTabular(size={self._kwargs['size']!r}, task={self.task!r}, "
            f"n_estimators={self._kwargs['n_estimators']}, dtype={self._kwargs['dtype']!r})"
        )


KumoTabularRegressor = KumoMLXRegressor
KumoTabularClassifier = KumoMLXClassifier
