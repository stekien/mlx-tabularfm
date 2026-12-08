"""Real pretrained NVIDIA Kumo-Tabular quality gates, exact PyTorch parity, and scikit-learn integration tests."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.datasets import load_diabetes, make_friedman1, make_friedman2, make_friedman3
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mlx_tabularfm import (
    KumoTabular,
    KumoTabularClassifier,
    KumoTabularRegressor,
    download_kumo_weights,
    load_kumo_model,
)


def test_real_pretrained_kumo_small_exact_pytorch_parity_on_diabetes() -> None:
    """Load real pretrained NVIDIA kumo-small.safetensors into BOTH PyTorch & MLX and verify exact parity on diabetes."""
    from safetensors.torch import load_file
    from epicl._sdm.models.kumo.tabular.model import MODEL_KWARGS, _KumoTabular

    wpath = download_kumo_weights(task="regression", size="small", source="epicl")
    X, y = load_diabetes(return_X_y=True)
    # Standardize context + query cleanly for raw trunk comparison
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=40, random_state=0)
    mu_x, sd_x = X_tr.mean(0, keepdims=True), X_tr.std(0, keepdims=True) + 1e-6
    mu_y, sd_y = float(y_tr.mean()), float(y_tr.std())
    x_all = np.concatenate([(X_tr - mu_x) / sd_x, (X_te - mu_x) / sd_x], axis=0)[None, :, :].astype(np.float32)
    y_ctx = ((y_tr - mu_y) / sd_y)[None, :].astype(np.float32)
    mask = np.zeros((1, X.shape[1]), dtype=bool)

    pt_net = _KumoTabular(num_classes=0, num_quantiles=999, **MODEL_KWARGS["small"]).eval()
    pt_sd = load_file(str(wpath), device="cpu")
    pt_net.load_state_dict({k: v.float() for k, v in pt_sd.items()}, strict=True)

    mlx_net = load_kumo_model(task="regression", size="small", dtype="float32", weights=wpath)

    with torch.no_grad():
        q_pt = pt_net(torch.from_numpy(x_all), torch.from_numpy(y_ctx), torch.from_numpy(mask)).numpy()

    q_mlx = mlx_net(mx.array(x_all), mx.array(y_ctx), mx.array(mask))
    mx.eval(q_mlx)
    q_mlx_np = np.asarray(q_mlx)

    assert q_mlx_np.shape == (1, 40, 999)
    max_abs = float(np.max(np.abs(q_mlx_np - q_pt)))
    mean_abs = float(np.mean(np.abs(q_mlx_np - q_pt)))
    assert max_abs < 5e-4, f"Real pretrained Kumo-Small PyTorch vs MLX drift: max={max_abs:.6e}, mean={mean_abs:.6e}"


def test_real_diabetes_quality_and_dtype_quantization_agreement() -> None:
    """Verify strong R², calibrated 90% intervals, and tight agreement across fp32/bf16/fp16/int8/int4 on diabetes."""
    X, y = load_diabetes(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)

    preds: dict[str, np.ndarray] = {}
    for name, dt, q in [
        ("fp32", "float32", None),
        ("bf16", "bfloat16", None),
        ("fp16", "float16", None),
        ("bf16_int8", "bfloat16", "int8"),
        ("bf16_int4", "bfloat16", "int4"),
    ]:
        reg = KumoTabularRegressor(size="small", n_estimators=8, dtype=dt, quantize=q, seed=0).fit(X_tr, y_tr)
        y_hat = reg.predict(X_te)
        preds[name] = y_hat
        r2 = reg.score(X_te, y_te)
        assert r2 > 0.40, f"{name} R² on diabetes unexpectedly low: {r2:.4f}"

        if name == "bf16":
            lo, hi = reg.predict_interval(X_te, coverage=0.90)
            cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
            assert 0.78 <= cov <= 0.99, f"90% coverage out of reasonable range on diabetes: {cov:.3f}"

    # Verify numerical agreement against fp32 baseline
    for name, min_corr in [("bf16", 0.999), ("fp16", 0.9995), ("bf16_int8", 0.995), ("bf16_int4", 0.96)]:
        corr = float(np.corrcoef(preds["fp32"], preds[name])[0, 1])
        assert corr > min_corr, f"{name} correlation with fp32 too low: {corr:.5f}"


@pytest.mark.parametrize(
    "maker,min_r2",
    [
        (lambda: make_friedman1(n_samples=260, n_features=10, noise=0.5, random_state=0), 0.90),
        (lambda: make_friedman2(n_samples=260, noise=10.0, random_state=0), 0.95),
        (lambda: make_friedman3(n_samples=260, noise=0.05, random_state=0), 0.85),
    ],
)
def test_friedman_nonlinear_regression_benchmarks(maker, min_r2: float) -> None:
    """Release quality gate on standard non-linear Friedman #1, #2, and #3 tabular benchmarks."""
    X, y = maker()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=60, random_state=0)

    model = KumoTabular(size="small", task="auto", n_estimators=4, dtype="bfloat16", seed=0).fit(X_tr, y_tr)
    assert model.active_task_ == "regression"
    r2 = model.score(X_te, y_te)
    assert r2 > min_r2, f"Expected R² > {min_r2}, got {r2:.4f}"


def test_corrupted_tabular_data_missing_outliers_and_categoricals() -> None:
    """Pretrained Kumo-Small stays accurate even with 15% missing values, extreme outliers, and string categories."""
    import pandas as pd

    rng = np.random.default_rng(7)
    n = 240
    x1 = rng.uniform(-2, 2, n)
    x2 = rng.uniform(-2, 2, n)
    cat = rng.choice(["low", "mid", "high"], size=n)
    cat_effect = np.where(cat == "low", -3.0, np.where(cat == "high", 4.0, 0.5))
    y = 2.0 * x1 ** 2 - 1.5 * x2 + cat_effect + rng.normal(0, 0.3, n)

    df = pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "noise": rng.normal(size=n)})
    # Inject 15% random NaNs and a few 1e8 outliers in training features
    mask_nan = rng.random(n) < 0.15
    df.loc[mask_nan, "x2"] = np.nan
    df.loc[[0, 1], "noise"] = [1e8, -1e8]

    reg = KumoTabularRegressor(size="small", n_estimators=4, dtype="bfloat16", seed=0).fit(df.iloc[:180], y[:180])
    r2 = reg.score(df.iloc[180:], y[180:])
    assert r2 > 0.80, f"Expected R² > 0.80 under corruption, got {r2:.4f}"


def test_scikit_learn_ecosystem_compatibility() -> None:
    """Verify clone(), get_params(), set_params(), Pipeline, and cross_val_score() work out of the box."""
    X, y = load_diabetes(return_X_y=True)
    X, y = X[:180], y[:180]

    reg = KumoTabularRegressor(size="small", n_estimators=2, dtype="bfloat16", seed=0)
    cloned = clone(reg)
    assert cloned.get_params() == reg.get_params()
    cloned.set_params(n_estimators=4)
    assert cloned.n_estimators == 4

    clf = KumoTabularClassifier(size="small", n_estimators=2, dtype="bfloat16", seed=0)
    assert clone(clf).get_params() == clf.get_params()

    pipe = Pipeline([("scaler", StandardScaler()), ("kumo", reg)])
    scores = cross_val_score(pipe, X, y, cv=3)
    assert scores.shape == (3,)
    assert float(np.mean(scores)) > 0.30
