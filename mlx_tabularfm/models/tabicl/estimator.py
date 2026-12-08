# SPDX-FileCopyrightText: Copyright (c) 2025, Soda team @ Inria.
# SPDX-License-Identifier: BSD-3-Clause
"""User-friendly scikit-learn compatible MLX estimators for TabICLv2."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence

import mlx.core as mx
import numpy as np

from ...core.cache import MLXCache
from ...core.dtypes import compute_auto_batch_slices, resolve_dtype
from ...core.io import infer_task
from ...core.mixins import SklearnBase, SklearnClassifierMixin, SklearnRegressorMixin
from .model import TabICLMLX
from .recipe import TabICLRecipe
from .weights import load_tabicl_model

TABICL_QUANTILE_GRID = np.linspace(0.001, 0.999, 999, dtype=np.float64)


class _BaseTabICLEstimator(SklearnBase):
    """Shared scikit-learn configuration, memory-adaptive batching, and KV cache management."""

    def __init__(
        self,
        n_estimators: int = 8,
        dtype: Literal["float16", "bfloat16", "float32"] = "float16",
        quantize: Literal[None, "int8", "int4"] = None,
        norm_methods: Sequence[str] | None = None,
        feat_shuffle_method: str = "latin",
        outlier_threshold: float = 4.0,
        estimator_batch_size: int | Literal["auto"] | None = "auto",
        query_batch_size: int = 2048,
        weights: str | Path | dict[str, mx.array] | None = None,
        hf_repo: str | None = None,
        local_files_only: bool = False,
        force_download: bool = False,
        cache_dir: str | Path | None = None,
        seed: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.dtype = dtype
        self.quantize = quantize
        self.norm_methods = list(norm_methods) if norm_methods is not None else None
        self.feat_shuffle_method = feat_shuffle_method
        self.outlier_threshold = float(outlier_threshold)
        self.estimator_batch_size = estimator_batch_size
        self.query_batch_size = int(query_batch_size)
        self.weights = weights
        self.hf_repo = hf_repo
        self.local_files_only = bool(local_files_only)
        self.force_download = bool(force_download)
        self.cache_dir = cache_dir
        self.seed = int(seed)

        self.model_: TabICLMLX | None = None
        self.recipe_: TabICLRecipe | None = None
        self._batch_slices: list[slice] = []
        self._caches: list[MLXCache] = []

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

    def clear(self) -> None:
        """Release cached KV context states from unified memory."""
        self._batch_slices = []
        self._caches = []
        self.recipe_ = None

    def __sklearn_is_fitted__(self) -> bool:
        return self.recipe_ is not None and (bool(self._caches) or getattr(self, "_R_train_many", None) is not None)


class TabICLMLXRegressor(SklearnRegressorMixin, _BaseTabICLEstimator):
    """Apple Silicon MLX regressor wrapping Inria TabICLv2 (999-quantile prediction)."""

    def _ensure_model(self) -> TabICLMLX:
        if self.model_ is None:
            self.model_ = load_tabicl_model(
                task="regression",
                dtype=self.dtype,
                quantize=self.quantize,
                weights=self.weights,
                hf_repo=self.hf_repo,
                local_files_only=self.local_files_only,
                force_download=self.force_download,
                cache_dir=self.cache_dir,
            )
        return self.model_

    def _record_slice(
        self,
        model: TabICLMLX,
        X_views: np.ndarray,
        y_views: np.ndarray,
        sl: slice,
        mx_dtype: mx.Dtype,
        async_eval: bool = False,
    ) -> MLXCache:
        cache = MLXCache()
        x_arr = mx.array(X_views[sl], dtype=mx_dtype)
        y_arr = mx.array(y_views[sl], dtype=mx_dtype)
        _ = model(x_arr, y_arr, cache=cache)
        cache.freeze()
        if async_eval:
            mx.async_eval(cache.arrays())
        else:
            mx.eval(cache.arrays())
        return cache

    def fit(
        self,
        X: Any,
        y: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> "TabICLMLXRegressor":
        """Fit preprocessing views and record TabICLv2 Stage-1 & Stage-3 KV caches."""
        model = self._ensure_model()
        self.recipe_ = TabICLRecipe(
            task="regression",
            n_estimators=self.n_estimators,
            norm_methods=self.norm_methods,
            feat_shuffle_method=self.feat_shuffle_method,
            outlier_threshold=self.outlier_threshold,
            seed=self.seed,
        )
        X_views, y_views = self.recipe_.fit_transform(X, y, categorical_features=categorical_features)
        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None

        E, n_tr, n_feat = X_views.shape
        self._batch_slices = self._compute_batch_slices(E, n_cells=n_tr * n_feat)
        self._caches = [
            self._record_slice(model, X_views, y_views, sl, mx_dtype, async_eval=False)
            for sl in self._batch_slices
        ]
        return self

    def _predict_from_views(
        self,
        Xq_views: np.ndarray,
        reduce: Literal[None, "mean", "median"] = None,
    ) -> np.ndarray:
        assert self.model_ is not None and self.recipe_ is not None and self._caches
        E, n_q, _ = Xq_views.shape
        if n_q == 0:
            return np.empty((0,) if reduce is not None else (0, 999), dtype=np.float64)

        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None
        single_slice = len(self._batch_slices) == 1
        # When single_slice or reduce=="mean", we only ever transfer [bs] (or [bs, 999]) from GPU — never [E, N_q, 999].
        acc_shape = (n_q,) if (reduce == "mean" or (reduce == "median" and single_slice)) else (n_q, 999)
        acc_std = np.zeros(acc_shape, dtype=np.float64)

        for sl, cache in zip(self._batch_slices, self._caches):
            pending_t: tuple[int, int, mx.array] | None = None
            for start in range(0, n_q, self.query_batch_size):
                end = min(n_q, start + self.query_batch_size)
                xq_arr = mx.array(Xq_views[sl, start:end, :], dtype=mx_dtype)
                sorted_q = mx.sort(self.model_(xq_arr, cache=cache).astype(mx.float32), axis=-1)
                if reduce == "mean":
                    chunk = mx.sum(mx.mean(sorted_q, axis=-1), axis=0)
                elif reduce == "median" and single_slice:
                    chunk = mx.sum(sorted_q[:, :, 499], axis=0)
                else:
                    chunk = mx.sum(sorted_q, axis=0)
                mx.async_eval(chunk)
                if pending_t is not None:
                    p_s, p_e, p_arr = pending_t
                    mx.eval(p_arr)
                    acc_std[p_s:p_e] += np.asarray(p_arr, dtype=np.float64)
                pending_t = (start, end, chunk)
            if pending_t is not None:
                p_s, p_e, p_arr = pending_t
                mx.eval(p_arr)
                acc_std[p_s:p_e] += np.asarray(p_arr, dtype=np.float64)

        avg_std = acc_std / float(E)
        if reduce == "median" and not single_slice:
            avg_std = avg_std[:, 499]
        return avg_std * self.recipe_.y_std_ + self.recipe_.y_mean_

    def predict_all_quantiles(self, X: Any) -> np.ndarray:
        """Predict all 999 sorted quantiles ``(N_query, 999)`` at levels ``0.001 .. 0.999``."""
        if self.model_ is None or self.recipe_ is None or not self._caches:
            raise RuntimeError("Call .fit(X, y) before predicting.")
        Xq_views = self.recipe_.transform_features(X)
        return self._predict_from_views(Xq_views, reduce=None)

    def predict_quantiles(self, X: Any, quantiles: Sequence[float] = (0.05, 0.5, 0.95)) -> np.ndarray:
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
        if not (0.0 < coverage < 1.0):
            raise ValueError(f"coverage must be strictly in (0, 1), got {coverage}")
        alpha = 0.5 * (1.0 - coverage)
        q = self.predict_quantiles(X, (alpha, 1.0 - alpha))
        return q[:, 0], q[:, 1]

    def predict(self, X: Any, output: Literal["mean", "median"] = "mean") -> np.ndarray:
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
        """Memory-efficient one-shot streaming fit+predict (frees each estimator cache immediately)."""
        model = self._ensure_model()
        recipe = TabICLRecipe(
            task="regression",
            n_estimators=self.n_estimators,
            norm_methods=self.norm_methods,
            feat_shuffle_method=self.feat_shuffle_method,
            outlier_threshold=self.outlier_threshold,
            seed=self.seed,
        )
        X_views, y_views = recipe.fit_transform(X_train, y_train, categorical_features=categorical_features)
        if hasattr(X_test, "__len__") and len(X_test) == 0:
            return np.empty((0, 999), dtype=np.float64)

        E = int(X_views.shape[0])
        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None
        slices = self._compute_batch_slices(E, n_cells=X_views.shape[1] * X_views.shape[2])

        # Pipeline CPU transform_features(X_test) in parallel with Metal GPU KV build for slice 0.
        first_cache = self._record_slice(model, X_views, y_views, slices[0], mx_dtype, async_eval=True)
        Xq_views = recipe.transform_features(X_test)
        n_q = int(Xq_views.shape[1])
        if n_q == 0:
            mx.eval(first_cache.arrays())
            return np.empty((0, 999), dtype=np.float64)

        acc_std = np.zeros((n_q, 999), dtype=np.float64)
        for idx, sl in enumerate(slices):
            if idx == 0:
                cache = first_cache
                mx.eval(cache.arrays())
            else:
                cache = self._record_slice(model, X_views, y_views, sl, mx_dtype, async_eval=False)
            for start in range(0, n_q, self.query_batch_size):
                end = min(n_q, start + self.query_batch_size)
                xq_arr = mx.array(Xq_views[sl, start:end, :], dtype=mx_dtype)
                sorted_q = mx.sort(model(xq_arr, cache=cache).astype(mx.float32), axis=-1)
                summed = mx.sum(sorted_q, axis=0)
                mx.eval(summed)
                acc_std[start:end] += np.asarray(summed, dtype=np.float64)
            del cache
            if len(slices) > 1:
                mx.clear_cache()

        return (acc_std / float(E)) * recipe.y_std_ + recipe.y_mean_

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
        self.recipe_ = TabICLRecipe(
            task="regression",
            n_estimators=self.n_estimators,
            norm_methods=self.norm_methods,
            feat_shuffle_method=self.feat_shuffle_method,
            outlier_threshold=self.outlier_threshold,
            seed=self.seed,
        )
        X_views, y_views = self.recipe_.fit_transform(X_train, y_train, categorical_features=categorical_features)
        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None

        E, n_tr, n_feat = X_views.shape
        self._batch_slices = self._compute_batch_slices(E, n_cells=n_tr * n_feat)
        first_cache = self._record_slice(model, X_views, y_views, self._batch_slices[0], mx_dtype, async_eval=True)
        self._caches = [first_cache]

        Xq_views = self.recipe_.transform_features(X_test)
        mx.eval(first_cache.arrays())
        for sl in self._batch_slices[1:]:
            self._caches.append(self._record_slice(model, X_views, y_views, sl, mx_dtype, async_eval=False))

        return self._predict_from_views(Xq_views, reduce=output)

    def score(self, X: Any, y: Any) -> float:
        y_true = np.asarray(y, dtype=np.float64).reshape(-1)
        y_pred = self.predict(X)
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


class TabICLMLXClassifier(SklearnClassifierMixin, _BaseTabICLEstimator):
    """Apple Silicon MLX classifier wrapping Inria TabICLv2 (with mixed-radix + hierarchical >10 classes)."""

    def __init__(
        self,
        n_estimators: int = 8,
        dtype: Literal["float16", "bfloat16", "float32"] = "float16",
        quantize: Literal[None, "int8", "int4"] = None,
        norm_methods: Sequence[str] | None = None,
        feat_shuffle_method: str = "latin",
        class_shuffle_method: str = "shift",
        outlier_threshold: float = 4.0,
        softmax_temperature: float = 0.9,
        average_logits: bool = True,
        estimator_batch_size: int | Literal["auto"] | None = "auto",
        query_batch_size: int = 2048,
        weights: str | Path | dict[str, mx.array] | None = None,
        hf_repo: str | None = None,
        local_files_only: bool = False,
        force_download: bool = False,
        cache_dir: str | Path | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            dtype=dtype,
            quantize=quantize,
            norm_methods=norm_methods,
            feat_shuffle_method=feat_shuffle_method,
            outlier_threshold=outlier_threshold,
            estimator_batch_size=estimator_batch_size,
            query_batch_size=query_batch_size,
            weights=weights,
            hf_repo=hf_repo,
            local_files_only=local_files_only,
            force_download=force_download,
            cache_dir=cache_dir,
            seed=seed,
        )
        self.class_shuffle_method = class_shuffle_method
        self.softmax_temperature = float(softmax_temperature)
        self.average_logits = bool(average_logits)
        self.classes_: np.ndarray | None = None
        # For >10 classes (hierarchical classification), cache col KV + train row representations
        self._many_class_mode = False
        self._col_caches_many: list[MLXCache] = []
        self._R_train_many: list[mx.array] = []
        self._y_train_many: np.ndarray | None = None

    def clear(self) -> None:
        super().clear()
        self._many_class_mode = False
        self._col_caches_many = []
        self._R_train_many = []
        self._y_train_many = None

    def _ensure_model(self) -> TabICLMLX:
        if self.model_ is None:
            self.model_ = load_tabicl_model(
                task="classification",
                dtype=self.dtype,
                quantize=self.quantize,
                weights=self.weights,
                hf_repo=self.hf_repo,
                local_files_only=self.local_files_only,
                force_download=self.force_download,
                cache_dir=self.cache_dir,
            )
        return self.model_

    def fit(
        self,
        X: Any,
        y: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> "TabICLMLXClassifier":
        """Fit preprocessing views and record TabICLv2 KV caches (or hierarchical repr caches for >10 classes)."""
        model = self._ensure_model()
        self.recipe_ = TabICLRecipe(
            task="classification",
            n_estimators=self.n_estimators,
            norm_methods=self.norm_methods,
            feat_shuffle_method=self.feat_shuffle_method,
            class_shuffle_method=self.class_shuffle_method,
            outlier_threshold=self.outlier_threshold,
            softmax_temperature=self.softmax_temperature,
            seed=self.seed,
        )
        X_views, y_views = self.recipe_.fit_transform(X, y, categorical_features=categorical_features)
        assert self.recipe_.classes_ is not None
        self.classes_ = self.recipe_.classes_
        n_classes = len(self.classes_)
        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None

        E, n_tr, n_feat = X_views.shape
        self._batch_slices = self._compute_batch_slices(E, n_cells=n_tr * n_feat)
        self._caches = []
        self._col_caches_many = []
        self._R_train_many = []
        self._many_class_mode = n_classes > model.max_classes

        if not self._many_class_mode:
            for sl in self._batch_slices:
                cache = MLXCache()
                x_arr = mx.array(X_views[sl], dtype=mx_dtype)
                y_arr = mx.array(y_views[sl], dtype=mx.int32)
                _ = model(x_arr, y_arr, num_classes=n_classes, cache=cache)
                cache.freeze()
                mx.eval(cache.arrays())
                self._caches.append(cache)
        else:
            self._y_train_many = y_views
            for sl in self._batch_slices:
                cache = MLXCache()
                x_arr = mx.array(X_views[sl], dtype=mx_dtype)
                y_arr = mx.array(y_views[sl], dtype=mx.int32)
                R_tr = model.encode_rows(x_arr, y_arr, num_classes=n_classes, cache=cache)
                cache.freeze()
                mx.eval([R_tr, *cache.arrays()])
                self._col_caches_many.append(cache)
                self._R_train_many.append(R_tr)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        if self.model_ is None or self.recipe_ is None or self.classes_ is None:
            raise RuntimeError("Call .fit(X, y) before predicting.")

        n_classes = len(self.classes_)
        Xq_views = self.recipe_.transform_features(X)
        E, n_q, _ = Xq_views.shape
        if n_q == 0:
            return np.empty((0, n_classes), dtype=np.float64)

        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None
        member_out = np.empty((E, n_q, n_classes), dtype=np.float64)

        if not self._many_class_mode:
            if not self._caches:
                raise RuntimeError("Call .fit(X, y) before predicting.")
            for sl, cache in zip(self._batch_slices, self._caches):
                for start in range(0, n_q, self.query_batch_size):
                    end = min(n_q, start + self.query_batch_size)
                    xq_arr = mx.array(Xq_views[sl, start:end, :], dtype=mx_dtype)
                    logits = self.model_(xq_arr, num_classes=n_classes, cache=cache)
                    out_arr = logits.astype(mx.float32) if self.average_logits else mx.softmax(
                        logits.astype(mx.float32) / self.softmax_temperature, axis=-1
                    )
                    mx.eval(out_arr)
                    member_out[sl, start:end, :] = np.asarray(out_arr, dtype=np.float64)
            return self.recipe_.inverse_transform_classification(member_out, average_logits=self.average_logits)

        # >10 classes: replay mixed-radix ColEmbedding + RowInteraction, then hierarchical ICL
        assert self._y_train_many is not None
        for sl, col_cache, R_tr_batch in zip(self._batch_slices, self._col_caches_many, self._R_train_many):
            xq_arr = mx.array(Xq_views[sl], dtype=mx_dtype)
            R_te_batch = self.model_.encode_rows(xq_arr, num_classes=n_classes, cache=col_cache)
            mx.eval(R_te_batch)
            for local_i, global_i in enumerate(range(sl.start, sl.stop)):
                probs_i = self.model_.icl_predictor.predict_hierarchical(
                    R_tr_batch[local_i],
                    self._y_train_many[global_i],
                    R_te_batch[local_i],
                    num_classes=n_classes,
                    softmax_temperature=self.softmax_temperature,
                )
                if self.average_logits:
                    member_out[global_i] = self.softmax_temperature * np.log(probs_i + 1e-6)
                else:
                    member_out[global_i] = probs_i
        return self.recipe_.inverse_transform_classification(member_out, average_logits=self.average_logits)

    def predict(self, X: Any) -> np.ndarray:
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
        """Memory-efficient one-shot streaming fit+predict_proba."""
        model = self._ensure_model()
        recipe = TabICLRecipe(
            task="classification",
            n_estimators=self.n_estimators,
            norm_methods=self.norm_methods,
            feat_shuffle_method=self.feat_shuffle_method,
            class_shuffle_method=self.class_shuffle_method,
            outlier_threshold=self.outlier_threshold,
            softmax_temperature=self.softmax_temperature,
            seed=self.seed,
        )
        X_views, y_views = recipe.fit_transform(X_train, y_train, categorical_features=categorical_features)
        assert recipe.classes_ is not None
        self.classes_ = recipe.classes_
        n_classes = len(self.classes_)
        if n_classes > model.max_classes:
            return self.fit(X_train, y_train, categorical_features=categorical_features).predict_proba(X_test)
        if hasattr(X_test, "__len__") and len(X_test) == 0:
            return np.empty((0, n_classes), dtype=np.float64)

        E = int(X_views.shape[0])
        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None
        slices = self._compute_batch_slices(E, n_cells=X_views.shape[1] * X_views.shape[2])

        # Pipeline CPU transform_features(X_test) in parallel with Metal GPU KV build for slice 0.
        first_sl = slices[0]
        first_cache = MLXCache()
        _ = model(
            mx.array(X_views[first_sl], dtype=mx_dtype),
            mx.array(y_views[first_sl], dtype=mx.int32),
            num_classes=n_classes,
            cache=first_cache,
        )
        first_cache.freeze()
        mx.async_eval(first_cache.arrays())

        Xq_views = recipe.transform_features(X_test)
        n_q = int(Xq_views.shape[1])
        if n_q == 0:
            mx.eval(first_cache.arrays())
            return np.empty((0, n_classes), dtype=np.float64)

        member_out = np.empty((E, n_q, n_classes), dtype=np.float64)

        for idx, sl in enumerate(slices):
            if idx == 0:
                cache = first_cache
                mx.eval(cache.arrays())
            else:
                cache = MLXCache()
                x_arr = mx.array(X_views[sl], dtype=mx_dtype)
                y_arr = mx.array(y_views[sl], dtype=mx.int32)
                _ = model(x_arr, y_arr, num_classes=n_classes, cache=cache)
                cache.freeze()
                mx.eval(cache.arrays())
                del x_arr, y_arr
            for start in range(0, n_q, self.query_batch_size):
                end = min(n_q, start + self.query_batch_size)
                xq_arr = mx.array(Xq_views[sl, start:end, :], dtype=mx_dtype)
                logits = model(xq_arr, num_classes=n_classes, cache=cache)
                out_arr = logits.astype(mx.float32) if self.average_logits else mx.softmax(
                    logits.astype(mx.float32) / self.softmax_temperature, axis=-1
                )
                mx.eval(out_arr)
                member_out[sl, start:end, :] = np.asarray(out_arr, dtype=np.float64)
            del cache
            if len(slices) > 1:
                mx.clear_cache()

        return recipe.inverse_transform_classification(member_out, average_logits=self.average_logits)

    def fit_predict(
        self,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> np.ndarray:
        """One-shot fit on ``(X_train, y_train)`` and predict class labels on ``X_test`` (overlaps CPU prep with GPU KV)."""
        model = self._ensure_model()
        self.recipe_ = TabICLRecipe(
            task="classification",
            n_estimators=self.n_estimators,
            norm_methods=self.norm_methods,
            feat_shuffle_method=self.feat_shuffle_method,
            class_shuffle_method=self.class_shuffle_method,
            outlier_threshold=self.outlier_threshold,
            softmax_temperature=self.softmax_temperature,
            seed=self.seed,
        )
        X_views, y_views = self.recipe_.fit_transform(X_train, y_train, categorical_features=categorical_features)
        assert self.recipe_.classes_ is not None
        self.classes_ = self.recipe_.classes_
        n_classes = len(self.classes_)
        if n_classes > model.max_classes:
            return self.fit(X_train, y_train, categorical_features=categorical_features).predict(X_test)

        mx_dtype = resolve_dtype(self.dtype)
        assert mx_dtype is not None
        E, n_tr, n_feat = X_views.shape
        self._batch_slices = self._compute_batch_slices(E, n_cells=n_tr * n_feat)
        self._caches = []
        self._col_caches_many = []
        self._R_train_many = []
        self._many_class_mode = False

        first_sl = self._batch_slices[0]
        first_cache = MLXCache()
        _ = model(
            mx.array(X_views[first_sl], dtype=mx_dtype),
            mx.array(y_views[first_sl], dtype=mx.int32),
            num_classes=n_classes,
            cache=first_cache,
        )
        first_cache.freeze()
        mx.async_eval(first_cache.arrays())
        self._caches.append(first_cache)

        Xq_views = self.recipe_.transform_features(X_test)
        mx.eval(first_cache.arrays())

        for sl in self._batch_slices[1:]:
            cache = MLXCache()
            _ = model(
                mx.array(X_views[sl], dtype=mx_dtype),
                mx.array(y_views[sl], dtype=mx.int32),
                num_classes=n_classes,
                cache=cache,
            )
            cache.freeze()
            mx.eval(cache.arrays())
            self._caches.append(cache)

        n_q = int(Xq_views.shape[1])
        if n_q == 0:
            return np.empty((0,), dtype=self.classes_.dtype)
        member_out = np.empty((E, n_q, n_classes), dtype=np.float64)
        for sl, cache in zip(self._batch_slices, self._caches):
            for start in range(0, n_q, self.query_batch_size):
                end = min(n_q, start + self.query_batch_size)
                xq_arr = mx.array(Xq_views[sl, start:end, :], dtype=mx_dtype)
                logits = model(xq_arr, num_classes=n_classes, cache=cache)
                out_arr = logits.astype(mx.float32) if self.average_logits else mx.softmax(
                    logits.astype(mx.float32) / self.softmax_temperature, axis=-1
                )
                mx.eval(out_arr)
                member_out[sl, start:end, :] = np.asarray(out_arr, dtype=np.float64)
        probs = self.recipe_.inverse_transform_classification(member_out, average_logits=self.average_logits)
        return self.classes_[np.argmax(probs, axis=-1)]

    def score(self, X: Any, y: Any) -> float:
        y_true = np.asarray(y).reshape(-1)
        return float(np.mean(self.predict(X) == y_true))


class TabICLTabular(SklearnBase):
    """Auto-task facade for TabICLv2 on Apple Silicon MLX."""

    def __init__(
        self,
        task: Literal["auto", "regression", "classification"] = "auto",
        **kwargs: Any,
    ) -> None:
        self.task = task
        self._kwargs = dict(kwargs)
        self._reg: TabICLMLXRegressor | None = None
        self._clf: TabICLMLXClassifier | None = None
        self.active_task_: Literal["regression", "classification"] | None = None

    def _get(self, t: Literal["regression", "classification"]):
        if t == "regression":
            if self._reg is None:
                self._reg = TabICLMLXRegressor(**self._kwargs)
            return self._reg
        if self._clf is None:
            self._clf = TabICLMLXClassifier(**self._kwargs)
        return self._clf

    def fit(self, X: Any, y: Any, categorical_features: Sequence[int | str] | None = None) -> "TabICLTabular":
        resolved: Literal["regression", "classification"] = infer_task(y) if self.task == "auto" else self.task
        self.active_task_ = resolved
        self._get(resolved).fit(X, y, categorical_features=categorical_features)
        return self

    def predict(self, X: Any, **kwargs: Any) -> np.ndarray:
        if self.active_task_ is None:
            raise RuntimeError("Call .fit(X, y) before predicting.")
        return self._get(self.active_task_).predict(X, **kwargs)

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
        return self._get(resolved).fit_predict(
            X_train, y_train, X_test, categorical_features=categorical_features, **kwargs
        )

    def predict_proba(self, X: Any) -> np.ndarray:
        if self.active_task_ != "classification" or self._clf is None:
            raise RuntimeError("predict_proba() requires fitting on a classification task.")
        return self._clf.predict_proba(X)

    def predict_interval(self, X: Any, coverage: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
        if self.active_task_ != "regression" or self._reg is None:
            raise RuntimeError("predict_interval() requires fitting on a regression task.")
        return self._reg.predict_interval(X, coverage=coverage)

    def score(self, X: Any, y: Any) -> float:
        if self.active_task_ is None:
            raise RuntimeError("Call .fit(X, y) before calling score().")
        return self._get(self.active_task_).score(X, y)

    def __sklearn_is_fitted__(self) -> bool:
        return self.active_task_ is not None

    def clear(self) -> None:
        if self._reg is not None:
            self._reg.clear()
        if self._clf is not None:
            self._clf.clear()
        self.active_task_ = None
