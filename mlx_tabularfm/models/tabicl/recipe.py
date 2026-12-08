# SPDX-FileCopyrightText: Copyright (c) 2025, Soda team @ Inria.
# SPDX-License-Identifier: BSD-3-Clause
# Pure NumPy/SciPy port of TabICLv2 preprocessing & ensemble generation (zero PyTorch/sklearn required).
"""Pure NumPy/SciPy preprocessing and ensemble view generator for TabICLv2."""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from ...core.io import coerce_target, fit_yeojohnson, is_missing_scalar, yeojohnson_transform


def _extract_columns(X: Any) -> tuple[list[np.ndarray], list[str], list[bool]]:
    """Extract per-column arrays, names, and auto-detected categorical flags from DataFrame/ndarray/list."""
    # Polars DataFrame
    if hasattr(X, "columns") and hasattr(X, "dtypes") and hasattr(X, "get_column"):
        cols, names, is_cat = [], [], []
        for col_name in X.columns:
            s = X.get_column(col_name)
            dt = str(s.dtype).lower()
            cat = any(tok in dt for tok in ("utf8", "string", "categorical", "enum", "bool"))
            names.append(str(col_name))
            is_cat.append(cat)
            cols.append(s.to_numpy())
        return cols, names, is_cat

    # pandas DataFrame
    if hasattr(X, "columns") and hasattr(X, "dtypes") and hasattr(X, "iloc"):
        cols, names, is_cat = [], [], []
        for idx, col_name in enumerate(X.columns):
            ser = X.iloc[:, idx]
            dt = str(ser.dtype).lower()
            cat = dt in ("category", "boolean", "bool", "str", "object") or "string" in dt or dt.startswith("str[")
            names.append(str(col_name))
            is_cat.append(cat)
            if "datetime" in dt or "timedelta" in dt:
                raw = ser.to_numpy()
                ns = raw.astype("datetime64[ns]").astype(np.int64)
                arr = ns.astype(np.float64)
                arr[ns == np.iinfo(np.int64).min] = np.nan
                cols.append(arr)
            else:
                cols.append(ser.to_numpy())
        return cols, names, is_cat

    arr = np.asarray(X)
    if arr.ndim == 1:
        raise ValueError("Input X must be 2-dimensional, got 1-D array.")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D input X, got shape {arr.shape}")
    cols, names, is_cat = [], [], []
    for j in range(arr.shape[1]):
        col = arr[:, j]
        if col.dtype == object or col.dtype.kind in ("U", "S", "b"):
            # Try numeric cast for object arrays holding numbers + None/NaN
            try:
                f = np.array([np.nan if is_missing_scalar(v) else float(v) for v in col], dtype=np.float64)
                cols.append(f)
                is_cat.append(False)
            except (TypeError, ValueError):
                cols.append(col)
                is_cat.append(True)
        else:
            cols.append(col.astype(np.float64, copy=False))
            is_cat.append(False)
        names.append(str(j))
    return cols, names, is_cat


@dataclass
class _NormPipelineState:
    method: str
    std_mean: np.ndarray
    std_scale: np.ndarray
    x_min: np.ndarray
    x_max: np.ndarray
    yj_lambda: np.ndarray | None
    yj_mean: np.ndarray | None
    yj_scale: np.ndarray | None
    robust_med: np.ndarray | None
    robust_scale: np.ndarray | None
    out_lo: np.ndarray
    out_hi: np.ndarray
    X_train_transformed: np.ndarray


def _fit_outlier_bounds(X: np.ndarray, threshold: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    ddof = 1 if X.shape[0] > 1 else 0
    mean1 = np.nanmean(X, axis=0)
    std1 = np.maximum(np.nanstd(X, axis=0, ddof=ddof), 1e-6)
    lo1 = mean1 - threshold * std1
    hi1 = mean1 + threshold * std1

    Xc = X.copy()
    mask = (X < lo1[None, :]) | (X > hi1[None, :])
    Xc[mask] = np.nan

    all_nan = np.all(np.isnan(Xc), axis=0)
    mean2 = np.where(all_nan, mean1, np.nanmean(np.where(all_nan[None, :], 0.0, Xc), axis=0))
    std2_raw = np.where(all_nan, std1, np.nanstd(np.where(all_nan[None, :], 0.0, Xc), axis=0, ddof=ddof))
    std2 = np.maximum(std2_raw, 1e-6)
    return mean2 - threshold * std2, mean2 + threshold * std2


def _apply_outlier_bounds(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    x = np.maximum(-np.log1p(np.abs(X)) + lo[None, :], X)
    x = np.minimum(np.log1p(np.abs(x)) + hi[None, :], x)
    return x


def _latin_squares(n: int, rng: random.Random) -> list[list[int]]:
    symbols = list(range(n))
    first_row = []
    while len(symbols) > 1:
        sym = rng.choice(symbols)
        symbols.remove(sym)
        first_row.append(sym)
    first_arr = np.array(first_row + symbols)
    row_order = list(range(n))
    rng.shuffle(row_order)
    col_order = list(range(n))
    rng.shuffle(col_order)
    shifts = (np.array(col_order)[:, None] - np.array(row_order)[None, :]) % n
    return first_arr[shifts].tolist()


def _generate_shuffles(n_elements: int, n_estimators: int, method: str, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    indices = list(range(n_elements))
    eff_method = "random" if (n_elements > 4000 and method == "latin") else method
    if eff_method == "none" or n_estimators == 1:
        return [indices]
    if eff_method == "shift":
        return [indices[-i:] + indices[:-i] for i in range(n_elements)]
    if eff_method == "random":
        if n_elements <= 5:
            all_perms = [list(p) for p in itertools.permutations(indices)]
            return rng.sample(all_perms, min(n_estimators, len(all_perms)))
        return [rng.sample(indices, n_elements) for _ in range(n_estimators)]
    if eff_method == "latin":
        return _latin_squares(n_elements, rng)
    raise ValueError(f"Unknown shuffle method={method!r}")


class TabICLRecipe:
    """Pure NumPy/SciPy preprocessing & ensemble view generator matching official TabICLv2."""

    def __init__(
        self,
        task: Literal["classification", "regression"] = "classification",
        n_estimators: int = 8,
        norm_methods: Sequence[str] | None = None,
        feat_shuffle_method: str = "latin",
        class_shuffle_method: str = "shift",
        outlier_threshold: float = 4.0,
        softmax_temperature: float = 0.9,
        seed: int = 42,
    ) -> None:
        self.task = task
        self.n_estimators = int(n_estimators)
        self.norm_methods = list(norm_methods) if norm_methods is not None else ["none", "power"]
        self.feat_shuffle_method = feat_shuffle_method
        self.class_shuffle_method = class_shuffle_method
        self.outlier_threshold = float(outlier_threshold)
        self.softmax_temperature = float(softmax_temperature)
        self.seed = int(seed)

        # Fitted state
        self._col_is_cat: list[bool] = []
        self._cat_maps: list[dict[Any, int] | None] = []
        self._num_means: list[float] = []
        self._keep_mask: np.ndarray | None = None
        self._norm_states: dict[str, _NormPipelineState] = {}
        self.ensemble_specs_: list[tuple[str, list[int], list[int] | None]] = []
        self.classes_: np.ndarray | None = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0

    def _fit_encode_X(self, X: Any, categorical_features: Sequence[int | str] | None = None) -> np.ndarray:
        cols, names, auto_cat = _extract_columns(X)
        explicit_cat: set[int] = set()
        if categorical_features is not None:
            name_to_idx = {n: i for i, n in enumerate(names)}
            for cf in categorical_features:
                if isinstance(cf, int):
                    explicit_cat.add(cf)
                elif cf in name_to_idx:
                    explicit_cat.add(name_to_idx[cf])

        n_rows = len(cols[0]) if cols else 0
        out = np.empty((n_rows, len(cols)), dtype=np.float64)
        self._col_is_cat = []
        self._cat_maps = []
        self._num_means = []

        for j, col in enumerate(cols):
            is_cat = auto_cat[j] or (j in explicit_cat)
            self._col_is_cat.append(is_cat)
            if is_cat:
                valid_vals = [v for v in col if not is_missing_scalar(v)]
                # Sort categories deterministically (handling mixed types gracefully)
                try:
                    uniq = sorted(set(valid_vals))
                except TypeError:
                    uniq = sorted(set(str(v) for v in valid_vals))
                    col = np.array([None if is_missing_scalar(v) else str(v) for v in col], dtype=object)
                cmap = {v: i for i, v in enumerate(uniq)}
                self._cat_maps.append(cmap)
                self._num_means.append(0.0)
                out[:, j] = [float(cmap.get(v, -1)) if not is_missing_scalar(v) else -1.0 for v in col]
            else:
                arr = np.asarray(col, dtype=np.float64)
                arr = np.where(np.isfinite(arr), arr, np.nan)
                valid = arr[~np.isnan(arr)]
                mean_v = float(np.mean(valid)) if valid.size > 0 else 0.0
                self._cat_maps.append(None)
                self._num_means.append(mean_v)
                out[:, j] = np.where(np.isnan(arr), mean_v, arr)
        return out

    def _transform_encode_X(self, X: Any) -> np.ndarray:
        cols, _, _ = _extract_columns(X)
        if len(cols) != len(self._col_is_cat):
            raise ValueError(f"Expected {len(self._col_is_cat)} features, got {len(cols)}")
        n_rows = len(cols[0]) if cols else 0
        out = np.empty((n_rows, len(cols)), dtype=np.float64)
        for j, col in enumerate(cols):
            if self._col_is_cat[j]:
                cmap = self._cat_maps[j]
                assert cmap is not None
                out[:, j] = [
                    float(cmap.get(v, cmap.get(str(v), -1))) if not is_missing_scalar(v) else -1.0
                    for v in col
                ]
            else:
                arr = np.array([np.nan if is_missing_scalar(v) else float(v) for v in col], dtype=np.float64)
                arr = np.where(np.isfinite(arr), arr, np.nan)
                out[:, j] = np.where(np.isnan(arr), self._num_means[j], arr)
        return out

    def _fit_norm_pipeline(self, X: np.ndarray, method: str) -> _NormPipelineState:
        std_mean = np.mean(X, axis=0)
        std_scale = np.std(X, axis=0) + 1e-6
        X_scaled = np.clip((X - std_mean[None, :]) / std_scale[None, :], -100.0, 100.0)
        x_min = np.min(X_scaled, axis=0, keepdims=True)
        x_max = np.max(X_scaled, axis=0, keepdims=True)

        yj_lam = yj_mean = yj_scale = rob_med = rob_scale = None
        if method == "none":
            X_norm = X_scaled
        elif method == "power":
            yj_lam, yj_mean, yj_scale = fit_yeojohnson(X_scaled)
            t = yeojohnson_transform(X_scaled, yj_lam)
            X_norm = (t - yj_mean) / yj_scale
            X_norm = np.where(np.isfinite(X_norm), X_norm, 0.0)
        elif method == "robust":
            q25, q50, q75 = np.nanpercentile(X_scaled, [25.0, 50.0, 75.0], axis=0)
            iqr = (q75 - q25) / 1.3489795003921634  # unit_variance=True
            rob_med = q50
            rob_scale = np.where(iqr <= 1e-12, 1.0, iqr)
            X_norm = (X_scaled - rob_med[None, :]) / rob_scale[None, :]
        else:
            raise ValueError(f"Unsupported norm_method={method!r}; supported: 'none', 'power', 'robust'")

        lo, hi = _fit_outlier_bounds(X_norm, threshold=self.outlier_threshold)
        X_out = _apply_outlier_bounds(X_norm, lo, hi).astype(np.float32)
        return _NormPipelineState(
            method=method,
            std_mean=std_mean,
            std_scale=std_scale,
            x_min=x_min,
            x_max=x_max,
            yj_lambda=yj_lam,
            yj_mean=yj_mean,
            yj_scale=yj_scale,
            robust_med=rob_med,
            robust_scale=rob_scale,
            out_lo=lo,
            out_hi=hi,
            X_train_transformed=X_out,
        )

    def _transform_norm_pipeline(self, X: np.ndarray, st: _NormPipelineState) -> np.ndarray:
        X_scaled = np.clip((X - st.std_mean[None, :]) / st.std_scale[None, :], -100.0, 100.0)
        if st.method == "none":
            X_norm = X_scaled
        elif st.method == "power":
            assert st.yj_lambda is not None and st.yj_mean is not None and st.yj_scale is not None
            X_cl = np.clip(X_scaled, st.x_min, st.x_max)
            t = yeojohnson_transform(X_cl, st.yj_lambda)
            X_norm = (t - st.yj_mean) / st.yj_scale
            X_norm = np.where(np.isfinite(X_norm), X_norm, 0.0)
        elif st.method == "robust":
            assert st.robust_med is not None and st.robust_scale is not None
            X_norm = (X_scaled - st.robust_med[None, :]) / st.robust_scale[None, :]
        else:
            raise ValueError(f"Unsupported norm_method={st.method!r}")
        return _apply_outlier_bounds(X_norm, st.out_lo, st.out_hi).astype(np.float32)

    def fit_transform(
        self,
        X: Any,
        y: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit TabICLv2 preprocessing and return ``(X_views[E, N_tr, C], y_views[E, N_tr])``."""
        X_num = self._fit_encode_X(X, categorical_features=categorical_features)

        # UniqueFeatureFilter: drop constant columns (keep col 0 if all constant)
        if X_num.shape[0] <= 1:
            keep = np.ones(X_num.shape[1], dtype=bool)
        else:
            keep = np.array([len(np.unique(X_num[:, j])) > 1 for j in range(X_num.shape[1])], dtype=bool)
            if not keep.any():
                keep[0] = True
        self._keep_mask = keep
        X_filt = X_num[:, keep]
        n_feat = X_filt.shape[1]

        y_raw = coerce_target(y)
        if self.task == "classification":
            classes, y_enc = np.unique(y_raw, return_inverse=True)
            self.classes_ = classes
            y_base = y_enc.astype(np.int32)
            n_classes = len(classes)
            y_patterns: list[list[int] | None] = _generate_shuffles(
                n_classes, self.n_estimators, self.class_shuffle_method, self.seed
            )
        else:
            y_f = y_raw.astype(np.float64)
            self.y_mean_ = float(np.mean(y_f))
            y_std = float(np.std(y_f))
            self.y_std_ = y_std if y_std > 1e-12 else 1.0
            y_base = ((y_f - self.y_mean_) / self.y_std_).astype(np.float32)
            y_patterns = [None]

        feat_shuffles = _generate_shuffles(n_feat, self.n_estimators, self.feat_shuffle_method, self.seed)
        combos = list(itertools.product(feat_shuffles, y_patterns))
        random.Random(self.seed).shuffle(combos)
        all_specs = [(norm_m, fs, yp) for (fs, yp), norm_m in itertools.product(combos, self.norm_methods)]
        self.ensemble_specs_ = all_specs[: self.n_estimators]

        # Fit each unique normalization method once
        self._norm_states = {}
        for norm_m in dict.fromkeys(m for m, _, _ in self.ensemble_specs_):
            self._norm_states[norm_m] = self._fit_norm_pipeline(X_filt, norm_m)

        X_views = []
        y_views = []
        for norm_m, fs, yp in self.ensemble_specs_:
            X_pp = self._norm_states[norm_m].X_train_transformed
            X_views.append(X_pp[:, fs])
            if self.task == "classification":
                assert yp is not None
                y_views.append(np.asarray(yp, dtype=np.int32)[y_base])
            else:
                y_views.append(y_base)

        return np.stack(X_views, axis=0), np.stack(y_views, axis=0)

    def transform_features(self, X: Any) -> np.ndarray:
        """Transform query features into ``X_views[E, N_q, C]``."""
        assert self._keep_mask is not None
        X_num = self._transform_encode_X(X)
        X_filt = X_num[:, self._keep_mask]
        transformed_by_method = {
            norm_m: self._transform_norm_pipeline(X_filt, st)
            for norm_m, st in self._norm_states.items()
        }
        return np.stack([transformed_by_method[m][:, fs] for m, fs, _ in self.ensemble_specs_], axis=0)

    def inverse_transform_classification(self, member_logits: np.ndarray, average_logits: bool = True) -> np.ndarray:
        """Unshuffle per-member class permutations, average, and apply temperature softmax."""
        # member_logits: [E, N_q, K]
        E, n_q, K = member_logits.shape
        acc = np.zeros((n_q, K), dtype=np.float64)
        for i, (_, _, yp) in enumerate(self.ensemble_specs_):
            assert yp is not None
            acc += member_logits[i][..., yp]
        avg = acc / float(E)
        if average_logits:
            scaled = avg / self.softmax_temperature
            scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
            ex = np.exp(scaled)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            return probs
        return avg / np.maximum(np.sum(avg, axis=-1, keepdims=True), 1e-12)

    def inverse_transform_regression(self, member_quantiles: np.ndarray) -> np.ndarray:
        """Enforce quantile monotonicity, inverse-scale, and average across ensemble members."""
        # member_quantiles: [E, N_q, 999]
        sorted_q = np.sort(member_quantiles, axis=-1)
        unscaled = sorted_q * self.y_std_ + self.y_mean_
        return np.mean(unscaled, axis=0)
