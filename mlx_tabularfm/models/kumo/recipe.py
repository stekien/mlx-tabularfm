# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Pure NumPy/SciPy port of NVIDIA Kumo-Tabular's default_recipe().
"""Pure NumPy/SciPy preprocessing & postprocessing recipe for NVIDIA Kumo-Tabular (zero PyTorch dependency).

Supports NumPy arrays, pandas DataFrames/Series, Polars DataFrames/Series, and Python lists, with
automatic detection of numerical, categorical, boolean, and datetime columns.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np
from scipy.special import ndtri

from ...core.io import (
    coerce_target as _coerce_target,
    fit_yeojohnson as _fit_yeojohnson,
    infer_task,
    is_missing_scalar as _is_missing_scalar,
    yeojohnson_transform as _yeojohnson_transform,
)


def _clip_soft(x: np.ndarray, bound: float = 3.0) -> np.ndarray:
    unit = np.abs(x) / bound
    root = np.sqrt(1.0 + unit * unit)
    scaled = np.where(np.isfinite(root), unit / root, 1.0) * bound * np.sign(x)
    return np.where(np.isnan(x), np.nan, scaled)


@dataclass
class _RankGaussianState:
    knots_x: list[np.ndarray]
    knots_q: list[np.ndarray]

    @classmethod
    def fit(cls, x: np.ndarray, max_knots: int = 8192) -> "_RankGaussianState":
        knots_x: list[np.ndarray] = []
        knots_q: list[np.ndarray] = []
        eps = 1e-6
        for j in range(x.shape[1]):
            col = x[:, j]
            vals = col[np.isfinite(col)]
            if vals.size == 0:
                knots_x.append(np.array([0.0], dtype=np.float64))
                knots_q.append(np.array([0.0], dtype=np.float64))
                continue
            vals = np.sort(vals)
            if vals.size > max_knots:
                idx = np.linspace(0, vals.size - 1, max_knots)
                vals = np.interp(idx, np.arange(vals.size), vals)
            uniq, inv, counts = np.unique(vals, return_inverse=True, return_counts=True)
            n = vals.size
            ranks = (np.arange(n, dtype=np.float64) + 0.5) / n
            q_sum = np.bincount(inv, weights=ranks)
            q_avg = np.clip(q_sum / counts, eps, 1.0 - eps)
            knots_x.append(uniq)
            knots_q.append(ndtri(q_avg))
        return cls(knots_x=knots_x, knots_q=knots_q)

    def transform(self, x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x, dtype=np.float64)
        for j in range(x.shape[1]):
            col = x[:, j]
            nan_mask = np.isnan(col)
            kx = self.knots_x[j]
            kq = self.knots_q[j]
            res = np.zeros_like(col, dtype=np.float64) if kx.size <= 1 else np.interp(col, kx, kq)
            out[:, j] = np.where(nan_mask, np.nan, res)
        return out


@dataclass
class _MemberFeatureState:
    keep_cols: np.ndarray
    std_mean: np.ndarray
    std_scale: np.ndarray
    variant: int  # 0=identity, 1=yeojohnson, 2=robust+clipsoft, 3=rank_gaussian
    yj_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    robust_params: tuple[np.ndarray, np.ndarray] | None
    rank_gauss: _RankGaussianState | None
    sigma_lo: np.ndarray
    sigma_hi: np.ndarray
    col_signs: np.ndarray
    col_perm: np.ndarray
    categorical_mask: np.ndarray


@dataclass
class _CatEncoder:
    categories: list[dict[Any, int]]
    counts: list[dict[int, float] | None]


def _col_to_float64(series_or_arr: np.ndarray) -> np.ndarray:
    """Convert numerical or datetime column to float64 with NaN for missing."""
    if np.issubdtype(series_or_arr.dtype, np.datetime64):
        raw = series_or_arr.astype("datetime64[ns]").astype(np.int64)
        nat = np.iinfo(np.int64).min
        return np.where(raw == nat, np.nan, raw.astype(np.float64) * 1e-9)
    if series_or_arr.dtype == object:
        return np.array([np.nan if _is_missing_scalar(v) else float(v) for v in series_or_arr], dtype=np.float64)
    return series_or_arr.astype(np.float64)


def _coerce_input(
    X: Any,
    categorical_features: Sequence[int | str] | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Convert pandas DataFrame, Polars DataFrame, NumPy ndarray, or list into numerical + categorical blocks."""
    # Duck-type Polars DataFrame cleanly without importing polars
    if type(X).__module__.startswith("polars") and hasattr(X, "columns"):
        cols = list(X.columns)
        n_rows = X.height
        cat_set: set[int] = set()
        if categorical_features is not None:
            for c in categorical_features:
                cat_set.add(cols.index(c) if isinstance(c, str) else int(c))
        else:
            for i, c in enumerate(cols):
                dt_name = str(X[c].dtype).lower()
                if any(tok in dt_name for tok in ("utf8", "string", "categorical", "enum", "bool", "object")):
                    cat_set.add(i)
        num_cols = [_col_to_float64(X[cols[i]].to_numpy()) for i in range(len(cols)) if i not in cat_set]
        cat_idx = sorted(cat_set)
        X_num = np.column_stack(num_cols) if num_cols else np.empty((n_rows, 0), dtype=np.float64)
        X_cat = [np.asarray(X[cols[i]].to_list(), dtype=object) for i in cat_idx]
        return X_num, X_cat, np.array(cat_idx, dtype=np.int64)

    # Duck-type pandas DataFrame
    if hasattr(X, "iloc") and hasattr(X, "columns"):
        cols = list(X.columns)
        cat_set = set()
        if categorical_features is not None:
            for c in categorical_features:
                cat_set.add(cols.index(c) if isinstance(c, str) else int(c))
        else:
            for i, col in enumerate(cols):
                dt = X[col].dtype
                dt_str = str(dt).lower()
                if (
                    dt == object
                    or dt == bool
                    or dt_str in ("category", "boolean", "str", "object")
                    or "string" in dt_str
                    or dt_str.startswith("str[")
                ):
                    cat_set.add(i)
        num_idx = [i for i in range(len(cols)) if i not in cat_set]
        cat_idx = sorted(cat_set)
        num_cols = [_col_to_float64(X.iloc[:, i].to_numpy()) for i in num_idx]
        X_num = np.column_stack(num_cols) if num_cols else np.empty((len(X), 0), dtype=np.float64)
        X_cat = [X.iloc[:, i].to_numpy(dtype=object) for i in cat_idx]
        return X_num, X_cat, np.array(cat_idx, dtype=np.int64)

    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D tabular input, got shape {arr.shape}")
    if categorical_features is not None:
        cat_set = {int(c) for c in categorical_features}
    elif arr.dtype == object:
        # Auto-detect string/non-numeric columns in object ndarrays
        cat_set = set()
        for j in range(arr.shape[1]):
            col = arr[:, j]
            for v in col:
                if _is_missing_scalar(v):
                    continue
                if isinstance(v, (str, bytes, bool)):
                    cat_set.add(j)
                break
    else:
        cat_set = set()

    num_idx = [i for i in range(arr.shape[1]) if i not in cat_set]
    cat_idx = sorted(cat_set)
    num_cols = [_col_to_float64(arr[:, i]) for i in num_idx]
    X_num = np.column_stack(num_cols) if num_cols else np.empty((arr.shape[0], 0), dtype=np.float64)
    X_cat = [arr[:, i].astype(object) for i in cat_idx]
    return X_num, X_cat, np.array(cat_idx, dtype=np.int64)


class KumoRecipe:
    """Pure NumPy/SciPy implementation of NVIDIA Kumo-Tabular's ``default_recipe()`` (Section 5 of arXiv:2611.23001)."""

    def __init__(
        self,
        task: Literal["regression", "classification"] = "regression",
        n_estimators: int = 8,
        max_columns: int = 500,
        max_rows: int = 200_000,
        seed: int = 0,
    ) -> None:
        self.task = task
        self.n_estimators = max(1, int(n_estimators))
        self.max_columns = int(max_columns)
        self.max_rows = int(max_rows)
        self.seed = int(seed)

        self._cat_encoder: _CatEncoder | None = None
        self._categorical_features: Sequence[int | str] | None = None
        self._cat_flags: np.ndarray = np.empty((0,), dtype=bool)
        self._members: list[_MemberFeatureState] = []
        self.has_categoricals: bool = False

        # Target state
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.y_signs: list[float] = []
        self.classes_: np.ndarray | None = None
        self.class_shifts: list[int] = []

    def _fit_categoricals(self, X_cat: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if not X_cat:
            return np.empty((0, 0), dtype=np.float64), np.empty((0,), dtype=bool)
        n_rows = len(X_cat[0])
        cats_list: list[dict[Any, int]] = []
        counts_list: list[dict[int, float] | None] = []
        cols_out: list[np.ndarray] = []
        is_cat_flags: list[bool] = []

        for col in X_cat:
            valid = [v for v in col if not _is_missing_scalar(v)]
            uniq = sorted(set(valid), key=str)
            mapping = {v: i for i, v in enumerate(uniq)}
            cats_list.append(mapping)
            codes = np.array([np.nan if _is_missing_scalar(v) else mapping.get(v, np.nan) for v in col], dtype=np.float64)
            cols_out.append(codes)
            is_cat_flags.append(True)

            if len(uniq) >= 50:
                cnt_map: dict[int, float] = {}
                for v in valid:
                    c = mapping[v]
                    cnt_map[c] = cnt_map.get(c, 0.0) + 1.0
                counts_list.append(cnt_map)
                cnt_col = np.array(
                    [np.nan if _is_missing_scalar(v) else cnt_map.get(mapping.get(v, -1), np.nan) for v in col],
                    dtype=np.float64,
                )
                cols_out.append(cnt_col)
                is_cat_flags.append(False)
            else:
                counts_list.append(None)

        self._cat_encoder = _CatEncoder(categories=cats_list, counts=counts_list)
        mat = np.column_stack(cols_out) if cols_out else np.empty((n_rows, 0), dtype=np.float64)
        return mat, np.array(is_cat_flags, dtype=bool)

    def _transform_categoricals(self, X_cat: list[np.ndarray]) -> np.ndarray:
        if not X_cat:
            return np.empty((0, 0), dtype=np.float64)
        assert self._cat_encoder is not None
        cols_out: list[np.ndarray] = []
        for col, mapping, cnt_map in zip(X_cat, self._cat_encoder.categories, self._cat_encoder.counts):
            codes = np.array([np.nan if _is_missing_scalar(v) else mapping.get(v, np.nan) for v in col], dtype=np.float64)
            cols_out.append(codes)
            if cnt_map is not None:
                cnt_col = np.array(
                    [np.nan if _is_missing_scalar(v) else cnt_map.get(mapping.get(v, -1), np.nan) for v in col],
                    dtype=np.float64,
                )
                cols_out.append(cnt_col)
        return np.column_stack(cols_out)

    @staticmethod
    def _assemble_features(
        X_num: np.ndarray,
        X_cat_num: np.ndarray,
        cat_flags: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_rows = X_num.shape[0]
        parts = []
        masks = []
        if X_num.shape[1] > 0:
            parts.append(X_num)
            masks.append(np.zeros(X_num.shape[1], dtype=bool))
        if X_cat_num.size > 0:
            parts.append(X_cat_num)
            masks.append(cat_flags)
        if not parts:
            return np.zeros((n_rows, 1), dtype=np.float64), np.zeros(1, dtype=bool)
        return np.hstack(parts), np.concatenate(masks)

    def _fit_member(
        self,
        X_full: np.ndarray,
        cat_mask_full: np.ndarray,
        member_idx: int,
        rng: np.random.Generator,
        latin_base: np.ndarray,
        latin_rows: np.ndarray,
    ) -> tuple[_MemberFeatureState, np.ndarray]:
        finite = np.isfinite(X_full)
        xf = np.where(finite, X_full, np.nan)
        cnt = np.sum(finite, axis=0)
        non_empty = cnt > 0
        cmin = np.zeros(X_full.shape[1], dtype=np.float64)
        cmax = np.zeros(X_full.shape[1], dtype=np.float64)
        if np.any(non_empty):
            cmin[non_empty] = np.nanmin(xf[:, non_empty], axis=0)
            cmax[non_empty] = np.nanmax(xf[:, non_empty], axis=0)
        keep = np.where(non_empty & (cmax > cmin))[0]
        if keep.size == 0:
            keep = np.arange(X_full.shape[1])

        X = xf[:, keep]
        cat_mask = cat_mask_full[keep]

        count = np.maximum(np.sum(np.isfinite(X), axis=0, keepdims=True), 1.0)
        mean = np.nansum(X, axis=0, keepdims=True) / count
        var = np.nansum((X - mean) ** 2, axis=0, keepdims=True) / count
        scale = np.sqrt(var) + 1e-6
        X = np.clip((X - mean) / scale, -100.0, 100.0)

        variant = 0 if self.n_estimators == 1 else (member_idx % 4)
        yj_params = None
        robust_params = None
        rank_gauss = None
        if variant == 1:
            yj_params = _fit_yeojohnson(X)
            lam, yj_m, yj_s = yj_params
            X = np.clip((_yeojohnson_transform(X, lam) - yj_m) / yj_s, -1e6, 1e6)
        elif variant == 2:
            q25, q50, q75 = np.nanpercentile(X, [25.0, 50.0, 75.0], axis=0, keepdims=True)
            r_scale = np.where((q75 - q25) <= 1e-12, 1.0, q75 - q25)
            robust_params = (q50, r_scale)
            X = _clip_soft((X - q50) / r_scale, 3.0)
        elif variant == 3:
            rank_gauss = _RankGaussianState.fit(X, max_knots=8192)
            X = rank_gauss.transform(X)

        c2 = np.maximum(np.sum(np.isfinite(X), axis=0, keepdims=True), 1.0)
        m2 = np.nansum(X, axis=0, keepdims=True) / c2
        s2 = np.sqrt(np.nansum((X - m2) ** 2, axis=0, keepdims=True) / c2)
        s2 = np.where(s2 <= 1e-12, 1.0, s2)
        sigma_lo = m2 - 4.0 * s2
        sigma_hi = m2 + 4.0 * s2
        X = np.clip(X, sigma_lo, sigma_hi)

        n_feat = X.shape[1]
        if self.n_estimators == 1 or n_feat <= 1:
            col_signs = np.ones((1, n_feat), dtype=np.float64)
            col_perm = np.arange(min(n_feat, self.max_columns), dtype=np.int64)
        else:
            signs = rng.choice(np.array([-1.0, 1.0]), size=n_feat)
            signs = np.where(cat_mask, 1.0, signs)
            col_signs = signs[None, :]
            X = X * col_signs
            # Coupled Latin-square column permutation matching NVIDIA ShuffleColumns(method="latin")
            base = latin_base[latin_base < n_feat]
            rows = latin_rows[latin_rows < n_feat]
            pattern = member_idx % n_feat
            col_perm = base[(pattern - rows) % n_feat][: self.max_columns]

        X_out = X[:, col_perm].astype(np.float32)
        mask_out = cat_mask[col_perm]
        state = _MemberFeatureState(
            keep_cols=keep,
            std_mean=mean,
            std_scale=scale,
            variant=variant,
            yj_params=yj_params,
            robust_params=robust_params,
            rank_gauss=rank_gauss,
            sigma_lo=sigma_lo,
            sigma_hi=sigma_hi,
            col_signs=col_signs,
            col_perm=col_perm,
            categorical_mask=mask_out,
        )
        return state, X_out

    def _transform_member(self, X_full: np.ndarray, st: _MemberFeatureState) -> np.ndarray:
        X = np.where(np.isfinite(X_full[:, st.keep_cols]), X_full[:, st.keep_cols], np.nan)
        X = np.clip((X - st.std_mean) / st.std_scale, -100.0, 100.0)
        if st.variant == 1 and st.yj_params is not None:
            lam, yj_m, yj_s = st.yj_params
            X = np.clip((_yeojohnson_transform(X, lam) - yj_m) / yj_s, -1e6, 1e6)
        elif st.variant == 2 and st.robust_params is not None:
            q50, r_scale = st.robust_params
            X = _clip_soft((X - q50) / r_scale, 3.0)
        elif st.variant == 3 and st.rank_gauss is not None:
            X = st.rank_gauss.transform(X)
        X = np.clip(X, st.sigma_lo, st.sigma_hi)
        X = X * st.col_signs
        return X[:, st.col_perm].astype(np.float32)

    def fit_transform(
        self,
        X: Any,
        y: Any,
        categorical_features: Sequence[int | str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit per-member transforms and return stacked arrays ``(X_views[E, R, C], y_views[E, R], masks[E, C])``."""
        self._categorical_features = categorical_features
        X_num, X_cat, _ = _coerce_input(X, categorical_features)
        X_cat_num, cat_flags = self._fit_categoricals(X_cat)
        self._cat_flags = cat_flags
        X_full, cat_mask_full = self._assemble_features(X_num, X_cat_num, cat_flags)
        self.has_categoricals = bool(np.any(cat_mask_full))

        rng = np.random.default_rng(self.seed)
        y_arr = _coerce_target(y)
        n_rows = X_full.shape[0]
        # Paper Section 5: on datasets > 200K rows, each estimator subsamples to 200K rows
        sub_indices: list[np.ndarray | None] = [
            rng.choice(n_rows, size=self.max_rows, replace=False) if n_rows > self.max_rows else None
            for _ in range(self.n_estimators)
        ]
        latin_base = rng.permutation(X_full.shape[1])
        latin_rows = rng.permutation(X_full.shape[1])

        self._members = []
        self._shared_subsampling = n_rows <= self.max_rows
        X_views: list[np.ndarray] = []
        cat_masks: list[np.ndarray] = []

        # When n_rows <= max_rows, all members share the exact same rows so keep/std/variants(0..3) are identical!
        shared_base: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        shared_variants: dict[int, tuple[np.ndarray, Any, Any, Any, np.ndarray, np.ndarray]] = {}

        for m in range(self.n_estimators):
            idx_m = sub_indices[m]
            if idx_m is not None:
                st, X_m = self._fit_member(X_full[idx_m], cat_mask_full, m, rng, latin_base, latin_rows)
            else:
                if shared_base is None:
                    finite = np.isfinite(X_full)
                    xf = np.where(finite, X_full, np.nan)
                    cnt = np.sum(finite, axis=0)
                    non_empty = cnt > 0
                    cmin = np.zeros(X_full.shape[1], dtype=np.float64)
                    cmax = np.zeros(X_full.shape[1], dtype=np.float64)
                    if np.any(non_empty):
                        cmin[non_empty] = np.nanmin(xf[:, non_empty], axis=0)
                        cmax[non_empty] = np.nanmax(xf[:, non_empty], axis=0)
                    keep = np.where(non_empty & (cmax > cmin))[0]
                    if keep.size == 0:
                        keep = np.arange(X_full.shape[1])
                    X_k = xf[:, keep]
                    cat_mask = cat_mask_full[keep]
                    count = np.maximum(np.sum(np.isfinite(X_k), axis=0, keepdims=True), 1.0)
                    mean = np.nansum(X_k, axis=0, keepdims=True) / count
                    var = np.nansum((X_k - mean) ** 2, axis=0, keepdims=True) / count
                    scale = np.sqrt(var) + 1e-6
                    X_std = np.clip((X_k - mean) / scale, -100.0, 100.0)
                    shared_base = (keep, cat_mask, mean, scale, X_std)
                keep, cat_mask, mean, scale, X_std = shared_base
                variant = 0 if self.n_estimators == 1 else (m % 4)
                if variant not in shared_variants:
                    Xv = X_std
                    yj_params = None
                    robust_params = None
                    rank_gauss = None
                    if variant == 1:
                        yj_params = _fit_yeojohnson(Xv)
                        lam, yj_m, yj_s = yj_params
                        Xv = np.clip((_yeojohnson_transform(Xv, lam) - yj_m) / yj_s, -1e6, 1e6)
                    elif variant == 2:
                        q25, q50, q75 = np.nanpercentile(Xv, [25.0, 50.0, 75.0], axis=0, keepdims=True)
                        r_scale = np.where((q75 - q25) <= 1e-12, 1.0, q75 - q25)
                        robust_params = (q50, r_scale)
                        Xv = _clip_soft((Xv - q50) / r_scale, 3.0)
                    elif variant == 3:
                        rank_gauss = _RankGaussianState.fit(Xv, max_knots=8192)
                        Xv = rank_gauss.transform(Xv)
                    c2 = np.maximum(np.sum(np.isfinite(Xv), axis=0, keepdims=True), 1.0)
                    m2 = np.nansum(Xv, axis=0, keepdims=True) / c2
                    s2 = np.sqrt(np.nansum((Xv - m2) ** 2, axis=0, keepdims=True) / c2)
                    s2 = np.where(s2 <= 1e-12, 1.0, s2)
                    sigma_lo = m2 - 4.0 * s2
                    sigma_hi = m2 + 4.0 * s2
                    Xv = np.clip(Xv, sigma_lo, sigma_hi)
                    shared_variants[variant] = (Xv, yj_params, robust_params, rank_gauss, sigma_lo, sigma_hi)

                Xv, yj_params, robust_params, rank_gauss, sigma_lo, sigma_hi = shared_variants[variant]
                n_feat = Xv.shape[1]
                if self.n_estimators == 1 or n_feat <= 1:
                    col_signs = np.ones((1, n_feat), dtype=np.float64)
                    col_perm = np.arange(min(n_feat, self.max_columns), dtype=np.int64)
                    X_m = Xv[:, col_perm].astype(np.float32)
                else:
                    signs = rng.choice(np.array([-1.0, 1.0]), size=n_feat)
                    signs = np.where(cat_mask, 1.0, signs)
                    col_signs = signs[None, :]
                    base = latin_base[latin_base < n_feat]
                    rows = latin_rows[latin_rows < n_feat]
                    pattern = m % n_feat
                    col_perm = base[(pattern - rows) % n_feat][: self.max_columns]
                    X_m = (Xv[:, col_perm] * col_signs[:, col_perm]).astype(np.float32)
                mask_out = cat_mask[col_perm]
                st = _MemberFeatureState(
                    keep_cols=keep,
                    std_mean=mean,
                    std_scale=scale,
                    variant=variant,
                    yj_params=yj_params,
                    robust_params=robust_params,
                    rank_gauss=rank_gauss,
                    sigma_lo=sigma_lo,
                    sigma_hi=sigma_hi,
                    col_signs=col_signs,
                    col_perm=col_perm,
                    categorical_mask=mask_out,
                )
            self._members.append(st)
            X_views.append(X_m)
            cat_masks.append(st.categorical_mask)

        y_views: list[np.ndarray] = []
        if self.task == "regression":
            yf = y_arr.astype(np.float64)
            self.y_mean = float(np.mean(yf))
            sd = float(np.std(yf))
            self.y_std = sd if sd > 1e-8 else 1.0
            y_std = (yf - self.y_mean) / self.y_std
            self.y_signs = (
                [1.0] if self.n_estimators == 1 else [float(rng.choice([-1.0, 1.0])) for _ in range(self.n_estimators)]
            )
            for s, idx_m in zip(self.y_signs, sub_indices):
                ym = y_std[idx_m] if idx_m is not None else y_std
                y_views.append((ym * s).astype(np.float32))
        else:
            classes, codes = np.unique(y_arr, return_inverse=True)
            self.classes_ = classes
            K = len(classes)
            self.class_shifts = [0] if self.n_estimators == 1 else [int(m % K) for m in range(self.n_estimators)]
            for shift, idx_m in zip(self.class_shifts, sub_indices):
                cm = codes[idx_m] if idx_m is not None else codes
                y_views.append(((cm + shift) % K).astype(np.int32))

        return np.stack(X_views, axis=0), np.stack(y_views, axis=0), np.stack(cat_masks, axis=0)

    def transform_features(self, X: Any) -> np.ndarray:
        """Transform query rows through all fitted ensemble members -> ``[E, R_query, C]`` float32."""
        X_num, X_cat, _ = _coerce_input(X, self._categorical_features)
        X_cat_num = self._transform_categoricals(X_cat)
        X_full, _ = self._assemble_features(X_num, X_cat_num, self._cat_flags)
        if not getattr(self, "_shared_subsampling", False) or len(self._members) <= 4:
            return np.stack([self._transform_member(X_full, st) for st in self._members], axis=0)

        st0 = self._members[0]
        X_std = np.where(np.isfinite(X_full[:, st0.keep_cols]), X_full[:, st0.keep_cols], np.nan)
        X_std = np.clip((X_std - st0.std_mean) / st0.std_scale, -100.0, 100.0)
        variant_cache: dict[int, np.ndarray] = {}
        views: list[np.ndarray] = []
        for st in self._members:
            v = st.variant
            if v not in variant_cache:
                Xv = X_std
                if v == 1 and st.yj_params is not None:
                    lam, yj_m, yj_s = st.yj_params
                    Xv = np.clip((_yeojohnson_transform(Xv, lam) - yj_m) / yj_s, -1e6, 1e6)
                elif v == 2 and st.robust_params is not None:
                    q50, r_scale = st.robust_params
                    Xv = _clip_soft((Xv - q50) / r_scale, 3.0)
                elif v == 3 and st.rank_gauss is not None:
                    Xv = st.rank_gauss.transform(Xv)
                variant_cache[v] = np.clip(Xv, st.sigma_lo, st.sigma_hi)
            Xv = variant_cache[v]
            views.append((Xv[:, st.col_perm] * st.col_signs[:, st.col_perm]).astype(np.float32))
        return np.stack(views, axis=0)

    def inverse_transform_regression(self, member_quantiles: np.ndarray) -> np.ndarray:
        """Undo FlipSign + Standardize on ``[E, N, 999]``, sort quantiles, and apply 20% trimmed mean."""
        restored: list[np.ndarray] = []
        for m_idx, s in enumerate(self.y_signs):
            q = np.asarray(member_quantiles[m_idx], dtype=np.float64)
            if s < 0:
                q = -q[..., ::-1]
            q = np.sort(q * self.y_std + self.y_mean, axis=-1)
            restored.append(q)
        stack = np.stack(restored, axis=0)  # [E, N, 999]
        E = stack.shape[0]
        cut = int(0.2 * E)
        if cut > 0 and E - 2 * cut > 0:
            stack = np.sort(stack, axis=0)[cut : E - cut]
        return np.mean(stack, axis=0)

    def inverse_transform_classification(self, member_scores: np.ndarray) -> np.ndarray:
        """Undo cyclic class shifts on ``[E, N, K]``, average across members, and return class probabilities."""
        assert self.classes_ is not None
        K = len(self.classes_)
        restored: list[np.ndarray] = []
        for m_idx, shift in enumerate(self.class_shifts):
            sc = np.asarray(member_scores[m_idx], dtype=np.float64)
            if shift != 0:
                idx = (np.arange(K) + shift) % K
                sc = sc[..., idx]
            restored.append(sc)
        avg = np.mean(np.stack(restored, axis=0), axis=0)  # [N, K]
        avg = avg - np.max(avg, axis=-1, keepdims=True)
        exp = np.exp(avg)
        return exp / np.sum(exp, axis=-1, keepdims=True)
