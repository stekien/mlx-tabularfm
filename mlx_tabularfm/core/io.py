# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic tabular input helpers and fast NumPy/SciPy numerical transforms."""
from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np


def coerce_target(y: Any) -> np.ndarray:
    """Convert pandas/Polars Series, lists, or arrays into a flat 1-D NumPy array."""
    if hasattr(y, "to_numpy"):
        return np.asarray(y.to_numpy()).reshape(-1)
    return np.asarray(y).reshape(-1)


def infer_task(y: Any) -> Literal["regression", "classification"]:
    """Auto-detect ``"classification"`` vs ``"regression"`` from target values ``y``."""
    arr = coerce_target(y)
    if arr.dtype == object or arr.dtype.kind in ("U", "S", "b"):
        return "classification"
    if np.issubdtype(arr.dtype, np.integer):
        uniq = np.unique(arr)
        if len(uniq) <= 20 or len(uniq) <= max(2, int(0.05 * len(arr))):
            return "classification"
    return "regression"


def is_missing_scalar(v: Any) -> bool:
    """Check whether a scalar value is missing (None, NaN, NaT, pandas.NA) without importing pandas."""
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if type(v).__name__ in ("NAType", "NaTType"):
        return True
    try:
        return bool(np.isnan(v))
    except (TypeError, ValueError):
        return False


def yeojohnson_transform(x: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    """Apply vectorized Yeo-Johnson power transform column-wise in float64."""
    eps = np.finfo(np.float64).eps
    two_minus = 2.0 - lambdas
    mag_log = np.log1p(np.abs(x))
    pos = x >= 0.0
    exp = np.where(pos, lambdas, two_minus)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        out = np.expm1(exp * mag_log) / exp
    zero_exp = np.where(pos, np.abs(lambdas) < eps, np.abs(two_minus) < eps)
    out = np.where(zero_exp, mag_log, out)
    out = np.copysign(out, x)
    return np.where(np.isnan(x), np.nan, out)


def _yeojohnson_bounds(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    missing = np.isnan(x)
    max_abs = np.max(np.where(missing, 0.0, np.abs(x)), axis=0, keepdims=True)
    log1p_max = np.where(max_abs == 0.0, 1.0, np.log1p(20.0 * max_abs))
    finfo = np.finfo(np.float64)
    log_eps = math.log(finfo.eps)
    log_tiny = (math.log(finfo.tiny) - log_eps) / 2.0
    log_max = (math.log(finfo.max) + log_eps) / 2.0

    pos_lo = log_tiny / log1p_max
    pos_hi = log_max / log1p_max

    neg = x < 0.0
    all_neg = np.all(neg | missing, axis=0, keepdims=True)
    any_neg = np.any(neg, axis=0, keepdims=True)

    mix_lo = np.maximum(2.0 - pos_hi, pos_lo)
    mix_hi = np.minimum(2.0 - mix_lo, pos_hi)
    lo = np.where(any_neg, mix_lo, pos_lo)
    hi = np.where(any_neg, mix_hi, pos_hi)

    lo = np.where(all_neg, 2.0 - pos_hi, lo)
    hi = np.where(all_neg, 2.0 - pos_lo, hi)

    zero = max_abs == 0.0
    return np.where(zero, 1.0, lo), np.where(zero, 1.0, hi)


def fit_yeojohnson(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit column-wise Yeo-Johnson MLE lambdas + standardized mean/scale via hoisted golden-section search."""
    finite = np.isfinite(x)
    xf = np.where(finite, x, np.nan)
    count = np.maximum(np.sum(finite, axis=0, keepdims=True), 1.0)
    mean0 = np.nansum(xf, axis=0, keepdims=True) / count
    var0 = np.nansum((xf - mean0) ** 2, axis=0, keepdims=True) / count
    const = var0 <= 1e-12

    left, right = _yeojohnson_bounds(xf)
    left = np.where(const, 1.0, left)
    right = np.where(const, 1.0, right)

    nan_mask = ~finite
    pos = xf >= 0.0
    mag_log = np.log1p(np.abs(xf))
    sign_x = np.sign(xf)
    log_jac = np.nansum(np.copysign(mag_log, xf), axis=0, keepdims=True)
    eps = np.finfo(np.float64).eps
    tiny = np.finfo(np.float64).tiny

    def _transform_fast(lam: np.ndarray) -> np.ndarray:
        two_minus = 2.0 - lam
        exp = np.where(pos, lam, two_minus)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            out = np.expm1(exp * mag_log) / exp
        zero_exp = np.where(pos, np.abs(lam) < eps, np.abs(two_minus) < eps)
        out = np.where(zero_exp, mag_log, out)
        out = np.copysign(out, sign_x)
        return np.where(nan_mask, np.nan, out)

    def _ll(lam: np.ndarray) -> np.ndarray:
        t = _transform_fast(lam)
        m = np.nansum(t, axis=0, keepdims=True) / count
        v = np.nansum((t - m) ** 2, axis=0, keepdims=True) / count
        valid = np.isfinite(v) & (v >= tiny)
        with np.errstate(divide="ignore", invalid="ignore"):
            ll = (-count / 2.0) * np.log(np.where(valid, v, 1.0)) + (lam - 1.0) * log_jac
        return np.where(valid, ll, -np.inf)

    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    span = (right - left) * invphi
    c = right - span
    d = left + span
    fc = _ll(c)
    fd = _ll(d)
    for _ in range(44):
        choose_right = fc < fd
        left = np.where(choose_right, c, left)
        right = np.where(choose_right, right, d)
        span = (right - left) * invphi
        c_next = np.where(choose_right, d, right - span)
        d_next = np.where(choose_right, left + span, c)
        new_pt = np.where(choose_right, d_next, c_next)
        new_score = _ll(new_pt)
        fc, fd = (
            np.where(choose_right, fd, new_score),
            np.where(choose_right, new_score, fc),
        )
        c, d = c_next, d_next

    lambdas = np.where(const, 1.0, 0.5 * (left + right))
    t = _transform_fast(lambdas)
    mean = np.nansum(t, axis=0, keepdims=True) / count
    var = np.nansum((t - mean) ** 2, axis=0, keepdims=True) / count
    scale = np.where(var <= 1e-12, 1.0, np.sqrt(var))
    return lambdas, mean, scale


__all__ = [
    "coerce_target",
    "fit_yeojohnson",
    "infer_task",
    "is_missing_scalar",
    "yeojohnson_transform",
]
