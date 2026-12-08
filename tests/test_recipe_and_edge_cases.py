"""Extensive preprocessing recipe, edge-case data, and output-invariant tests for kumo_mlx."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pandas as pd
import pytest

from mlx_tabularfm import (
    KUMO_CONFIGS,
    KumoMLXClassifier,
    KumoMLXRegressor,
    KumoRecipe,
    KumoTabular,
    KumoTabularMLX,
    infer_task,
)


def _tiny_model(task: str) -> KumoTabularMLX:
    orig = KUMO_CONFIGS["small"]
    KUMO_CONFIGS["small"] = dict(orig, num_embedding_layers=1, num_icl_layers=2, num_inducing_points=8)
    try:
        m = KumoTabularMLX(task=task, size="small")
    finally:
        KUMO_CONFIGS["small"] = orig
    mx.eval(m.parameters())
    return m


def test_recipe_numerical_pathologies() -> None:
    """Recipe handles constant cols, all-NaN cols, +-inf, huge 1e12 outliers, zero IQR, and ties across all 4 variants."""
    rng = np.random.default_rng(0)
    n_tr, n_te = 80, 20

    # Construct columns hitting every pathological regime
    X_tr = np.column_stack([
        np.full(n_tr, 7.0),                              # constant -> dropped
        np.full(n_tr, np.nan),                           # all-NaN -> dropped
        np.exp(rng.normal(0.0, 2.0, n_tr)),              # strictly positive heavy-tailed
        -np.exp(rng.normal(0.0, 2.0, n_tr)),             # strictly negative heavy-tailed
        rng.normal(0.0, 1.0, n_tr),                      # mixed-sign standard
        np.where(np.arange(n_tr) < 70, 0.0, 10.0),       # zero IQR (70 identical values!)
        np.round(rng.uniform(-2, 2, n_tr)),              # heavy ties for RankGaussian
    ])
    X_tr[0, 2] = 1e12    # extreme outlier (would blow up fp32 standardization if not fp64!)
    X_tr[1, 3] = -1e12
    X_tr[2, 4] = np.inf
    X_tr[3, 4] = -np.inf
    X_tr[4, 4] = np.nan

    X_te = np.column_stack([
        np.full(n_te, 99.0),
        np.full(n_te, 1.0),
        np.exp(rng.normal(0.0, 2.0, n_te)),
        -np.exp(rng.normal(0.0, 2.0, n_te)),
        rng.normal(0.0, 1.0, n_te),
        np.full(n_te, 5.0),
        rng.uniform(-10, 10, n_te),                      # out-of-range extrapolation for RankGaussian
    ])
    X_te[0, 4] = np.nan
    X_te[1, 2] = np.inf

    y_tr = rng.normal(0.0, 1.0, n_tr)
    rec = KumoRecipe(task="regression", n_estimators=8, seed=0)
    Xv, yv, masks = rec.fit_transform(X_tr, y_tr)
    Xqv = rec.transform_features(X_te)

    # 2 constant/all-NaN cols dropped -> 5 surviving columns
    assert Xv.shape == (8, n_tr, 5)
    assert Xqv.shape == (8, n_te, 5)
    assert yv.shape == (8, n_tr)
    assert masks.shape == (8, 5)
    # Non-NaN entries must all be finite and within ClipSigma(4) bounds
    valid_tr = ~np.isnan(Xv)
    valid_te = ~np.isnan(Xqv)
    assert np.all(np.isfinite(Xv[valid_tr]))
    assert np.all(np.isfinite(Xqv[valid_te]))
    assert float(np.max(np.abs(Xv[valid_tr]))) < 20.0
    assert float(np.max(np.abs(Xqv[valid_te]))) < 20.0


def test_all_constant_table_and_constant_target() -> None:
    """All-constant features and constant regression targets must not crash or produce NaN."""
    X_tr = np.ones((20, 3), dtype=np.float64)
    y_tr = np.full(20, 42.0, dtype=np.float64)
    X_te = np.ones((5, 3), dtype=np.float64)

    reg = KumoMLXRegressor(size="small", n_estimators=4, dtype="float32", seed=0)
    reg.model_ = _tiny_model("regression")
    preds = reg.fit_predict(X_tr, y_tr, X_te)
    assert preds.shape == (5,)
    assert np.all(np.isfinite(preds))


def test_high_cardinality_and_pure_categorical_and_pandas_types() -> None:
    """Tests >=50-category AddCategoryCounts, unseen categories, pure-categorical tables, datetimes, NaT, pd.NA, lists."""
    rng = np.random.default_rng(7)
    n_tr, n_te = 120, 25

    # High-cardinality categorical (>= 60 unique categories, non-uniform counts) triggers AddCategoryCounts!
    hi_cat_tr = [f"user_{i % 60}" if i < 90 else "user_0" for i in range(n_tr)]
    hi_cat_te = [f"user_{i % 60}" if i < 20 else f"unseen_{i}" for i in range(n_te)]
    lo_cat_tr = rng.choice(["north", "south", "east", "west", None], size=n_tr)
    lo_cat_te = rng.choice(["north", "unknown_region", None], size=n_te)

    # 1. Pure categorical table (0 numerical features)
    df_cat_tr = pd.DataFrame({"hi": hi_cat_tr, "lo": lo_cat_tr})
    df_cat_te = pd.DataFrame({"hi": hi_cat_te, "lo": lo_cat_te})
    rec = KumoRecipe(task="regression", n_estimators=4, seed=0)
    Xv, _, masks = rec.fit_transform(df_cat_tr, rng.normal(size=n_tr))
    Xqv = rec.transform_features(df_cat_te)
    # 2 categorical cols + 1 added frequency-count numerical col = 3 columns
    assert Xv.shape == (4, n_tr, 3)
    assert Xqv.shape == (4, n_te, 3)
    assert int(masks[0].sum()) == 2  # 2 categorical + 1 numerical count column

    # 2. Mixed pandas DataFrame with datetime + NaT + category + pandas string + bool + pd.NA
    dates_tr = pd.date_range("2024-01-01", periods=n_tr, freq="D").to_series().reset_index(drop=True)
    dates_tr.iloc[3] = pd.NaT
    dates_te = pd.date_range("2024-06-01", periods=n_te, freq="D").to_series().reset_index(drop=True)
    dates_te.iloc[0] = pd.NaT

    df_mix_tr = pd.DataFrame({
        "f32": rng.normal(size=n_tr).astype(np.float32),
        "i64": rng.integers(0, 100, size=n_tr),
        "flag": pd.Series(rng.choice([True, False], size=n_tr), dtype="boolean"),
        "cat_dtype": pd.Categorical(rng.choice(["x", "y", "z"], size=n_tr)),
        "str_col": pd.Series(lo_cat_tr, dtype="string"),
        "dt": dates_tr,
    })
    df_mix_tr.loc[5, "flag"] = pd.NA
    df_mix_te = pd.DataFrame({
        "f32": rng.normal(size=n_te).astype(np.float32),
        "i64": rng.integers(0, 100, size=n_te),
        "flag": pd.Series(rng.choice([True, False], size=n_te), dtype="boolean"),
        "cat_dtype": pd.Categorical(rng.choice(["x", "y", "z"], size=n_te)),
        "str_col": pd.Series(lo_cat_te, dtype="string"),
        "dt": dates_te,
    })

    reg = KumoMLXRegressor(size="small", n_estimators=4, dtype="bfloat16", seed=0)
    reg.model_ = _tiny_model("regression").cast_weights(mx.bfloat16)
    preds = reg.fit_predict(df_mix_tr, rng.normal(size=n_tr), df_mix_te)
    assert preds.shape == (n_te,)
    assert np.all(np.isfinite(preds))

    # 3. Pure Python nested lists
    X_list_tr = [[float(i), float(i * 2)] for i in range(15)]
    y_list_tr = [float(i * 3) for i in range(15)]
    X_list_te = [[1.5, 3.0], [2.5, 5.0]]
    p_list = reg.fit_predict(X_list_tr, y_list_tr, X_list_te)
    assert p_list.shape == (2,) and np.all(np.isfinite(p_list))


def test_wide_table_column_selection_500_and_tiny_context() -> None:
    """Tables with >500 columns select 500 columns per member; tiny N_train=2 works cleanly."""
    rng = np.random.default_rng(13)
    X_wide_tr = rng.normal(size=(24, 600))
    X_wide_te = rng.normal(size=(6, 600))
    y_wide = rng.normal(size=24)

    rec = KumoRecipe(task="regression", n_estimators=4, max_columns=500, seed=0)
    Xv, _, masks = rec.fit_transform(X_wide_tr, y_wide)
    Xqv = rec.transform_features(X_wide_te)
    assert Xv.shape == (4, 24, 500)
    assert Xqv.shape == (4, 6, 500)
    assert masks.shape == (4, 500)

    # Tiny context N_train = 2
    reg = KumoMLXRegressor(size="small", n_estimators=2, dtype="float32", seed=0)
    reg.model_ = _tiny_model("regression")
    p_tiny = reg.fit_predict(rng.normal(size=(2, 4)), np.array([1.0, 2.0]), rng.normal(size=(3, 4)))
    assert p_tiny.shape == (3,) and np.all(np.isfinite(p_tiny))


@pytest.mark.parametrize("n_classes", [2, 5, 10, 11, 25])
def test_classification_class_counts_and_label_types(n_classes: int) -> None:
    """Verify binary (2), multiclass (5), boundary (10), and ECOC (11, 25) with string & non-contiguous int labels."""
    rng = np.random.default_rng(100 + n_classes)
    n_tr = max(24, n_classes * 2)
    n_te = 8
    X_tr = rng.normal(size=(n_tr, 5))
    X_te = rng.normal(size=(n_te, 5))

    # Non-contiguous integer labels (e.g., -10, 0, 10, ...)
    raw_labels = np.array([(i % n_classes) * 10 - 10 for i in range(n_tr)])

    clf = KumoMLXClassifier(size="small", n_estimators=2, dtype="float32", seed=0)
    clf.model_ = _tiny_model("classification")
    clf.fit(X_tr, raw_labels)
    probs = clf.predict_proba(X_te)
    preds = clf.predict(X_te)

    assert probs.shape == (n_te, n_classes)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-6)
    assert set(preds).issubset(set(raw_labels))
    assert np.array_equal(preds, clf.classes_[np.argmax(probs, axis=-1)])

    # String labels with KumoTabular(task="auto")
    str_labels = np.array([f"lbl_{i % n_classes}" for i in range(n_tr)])
    assert infer_task(str_labels) == "classification"
    kt = KumoTabular(size="small", task="auto", n_estimators=2, dtype="float32", seed=0)
    kt._clf = KumoMLXClassifier(size="small", n_estimators=2, dtype="float32", seed=0)
    kt._clf.model_ = _tiny_model("classification")
    spreds = kt.fit_predict(X_tr, str_labels, X_te)
    assert kt.active_task_ == "classification"
    assert set(spreds).issubset(set(str_labels))


def test_regression_quantile_monotonicity_and_affine_equivariance() -> None:
    """All 999 quantiles must be sorted, intervals nested, and scaling/shifting y scales/shifts outputs identically."""
    rng = np.random.default_rng(77)
    X_tr = rng.normal(size=(40, 4))
    y_tr = rng.normal(size=40)
    X_te = rng.normal(size=(12, 4))

    model = _tiny_model("regression")
    reg1 = KumoMLXRegressor(size="small", n_estimators=4, dtype="float32", seed=0)
    reg1.model_ = model
    reg1.fit(X_tr, y_tr)

    q_all = reg1.predict_all_quantiles(X_te)
    assert q_all.shape == (12, 999)
    assert np.all(np.diff(q_all, axis=-1) >= -1e-12), "Quantiles must be monotonically non-decreasing"

    med = reg1.predict(X_te, output="median")
    q50 = reg1.predict_quantiles(X_te, (0.5,))[:, 0]
    assert np.allclose(med, q50, atol=1e-10)

    lo50, hi50 = reg1.predict_interval(X_te, coverage=0.50)
    lo90, hi90 = reg1.predict_interval(X_te, coverage=0.90)
    lo99, hi99 = reg1.predict_interval(X_te, coverage=0.99)
    assert np.all(lo99 <= lo90 + 1e-10) and np.all(lo90 <= lo50 + 1e-10)
    assert np.all(hi50 <= hi90 + 1e-10) and np.all(hi90 <= hi99 + 1e-10)

    # Target affine equivariance: y' = 1000 * y + 50000
    a, b = 1000.0, 50000.0
    reg2 = KumoMLXRegressor(size="small", n_estimators=4, dtype="float32", seed=0)
    reg2.model_ = model
    reg2.fit(X_tr, a * y_tr + b)
    q_all_scaled = reg2.predict_all_quantiles(X_te)
    assert np.allclose(q_all_scaled, a * q_all + b, rtol=1e-5, atol=1e-2)


def test_yeojohnson_matches_scipy_mle() -> None:
    """Golden-section Yeo-Johnson MLE must match scipy.stats.yeojohnson across skewed/mixed/negative columns."""
    from scipy.stats import yeojohnson
    from mlx_tabularfm.models.kumo.recipe import _fit_yeojohnson, _yeojohnson_transform

    rng = np.random.default_rng(123)
    X = np.column_stack([
        rng.exponential(scale=2.0, size=400),        # strictly positive, right-skewed
        -rng.exponential(scale=1.5, size=400) - 0.1, # strictly negative, left-skewed
        rng.standard_normal(size=400) * 3.0 + 0.5,   # mixed sign Gaussian
        rng.lognormal(mean=0.0, sigma=0.8, size=400) - 1.5,  # mixed sign skewed
    ])
    lambdas, mean, scale = _fit_yeojohnson(X)
    t_ours = (_yeojohnson_transform(X, lambdas) - mean) / scale

    for j in range(X.shape[1]):
        t_ref, lam_ref = yeojohnson(X[:, j])
        t_ref = (t_ref - t_ref.mean()) / t_ref.std()
        assert abs(float(lambdas[0, j]) - float(lam_ref)) < 1e-3, (
            f"col {j}: lambda={lambdas[0, j]:.6f} vs scipy={lam_ref:.6f}"
        )
        assert np.max(np.abs(t_ours[:, j] - t_ref)) < 1e-2

