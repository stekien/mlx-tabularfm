"""Architecture parity and mathematical invariant tests for KumoTabularMLX.

Covers:
- Exact fp32 parity vs NVIDIA PyTorch _KumoTabular across all 3 sizes (small, medium, large) and both tasks.
- Edge feature counts C=1, C=2 (< group_size=3) wrap-around parity.
- Strict query isolation (no cross-query leakage) and query permutation equivariance.
- Context row permutation invariance.
- KV-cache record/replay equivalence and immutability across multiple query calls (fp32, bf16, fp16, GQA, ECOC).
- Zero-query, single-query, query-chunking, and estimator-batching equivalence.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
import torch

from mlx_tabularfm import (
    ECOCMLX,
    KUMO_CONFIGS,
    KumoMLXClassifier,
    KumoMLXRegressor,
    KumoTabularMLX,
    MLXCache,
    load_remapped_weights,
)


def _make_paired_models(task: str, size: str, emb_layers: int = 2, icl_layers: int = 3, inducing: int = 16):
    from epicl._sdm.models.kumo.tabular.model import MODEL_KWARGS, _KumoTabular

    torch.manual_seed(123)
    cfg = dict(MODEL_KWARGS[size])
    cfg["num_embedding_layers"] = emb_layers
    cfg["num_icl_layers"] = icl_layers
    cfg["num_inducing_points"] = inducing

    pt_net = _KumoTabular(
        num_classes=10 if task == "classification" else 0,
        num_quantiles=999 if task == "regression" else 0,
        **cfg,
    ).eval()

    with torch.no_grad():
        for p in pt_net.parameters():
            if p.abs().max() == 0:
                p.normal_(0.0, 0.1)

    orig = KUMO_CONFIGS[size]
    KUMO_CONFIGS[size] = cfg
    try:
        mlx_net = KumoTabularMLX(task=task, size=size)
    finally:
        KUMO_CONFIGS[size] = orig

    sd = {k: mx.array(v.detach().cpu().float().numpy()) for k, v in pt_net.state_dict().items()}
    load_remapped_weights(mlx_net, sd)
    return pt_net, mlx_net


@pytest.mark.parametrize("size", ["small", "medium", "large"])
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_exact_pytorch_parity_all_sizes_and_tasks(size: str, task: str) -> None:
    """Exact fp32 parity against NVIDIA _KumoTabular for small (MHA), medium (GQA 8->2), and large (GQA 16->2, 1024d)."""
    rng = np.random.default_rng(42)
    pt_net, mlx_net = _make_paired_models(task, size)

    B, n_ctx, n_q, C = 2, 10, 4, 6
    x_np = rng.normal(0.0, 1.0, size=(B, n_ctx + n_q, C)).astype(np.float32)
    x_np[0, 1, 2] = np.nan
    x_np[1, n_ctx + 1, 5] = np.nan
    cat_mask = np.array([[False, True, False, True, False, False]] * B, dtype=bool)

    if task == "regression":
        y_np = rng.normal(0.0, 1.0, size=(B, n_ctx)).astype(np.float32)
        y_pt, y_mlx = torch.from_numpy(y_np), mx.array(y_np, dtype=mx.float32)
    else:
        y_np = rng.integers(0, 10, size=(B, n_ctx), dtype=np.int64)
        y_pt, y_mlx = torch.from_numpy(y_np), mx.array(y_np.astype(np.int32), dtype=mx.int32)

    with torch.no_grad():
        out_pt = pt_net(torch.from_numpy(x_np), y_pt, torch.from_numpy(cat_mask)).numpy()

    out_mlx = mlx_net(mx.array(x_np), y_mlx, mx.array(cat_mask))
    mx.eval(out_mlx)
    out_mlx_np = np.asarray(out_mlx)

    assert out_mlx_np.shape == out_pt.shape
    max_abs = float(np.max(np.abs(out_mlx_np - out_pt)))
    assert max_abs < 3e-4, f"{size}/{task} parity drift: max_abs={max_abs:.6e}"


@pytest.mark.parametrize("n_cols", [1, 2])
def test_narrow_table_column_wrap_parity(n_cols: int) -> None:
    """Tables with fewer columns than group_size=3 wrap modulo C identically to NVIDIA PyTorch."""
    rng = np.random.default_rng(17 + n_cols)
    pt_net, mlx_net = _make_paired_models("regression", "small", emb_layers=1, icl_layers=2, inducing=8)

    x_np = rng.normal(0.0, 1.0, size=(1, 12, n_cols)).astype(np.float32)
    y_np = rng.normal(0.0, 1.0, size=(1, 8)).astype(np.float32)
    cat_mask = np.array([[True] + [False] * (n_cols - 1)], dtype=bool)

    with torch.no_grad():
        out_pt = pt_net(torch.from_numpy(x_np), torch.from_numpy(y_np), torch.from_numpy(cat_mask)).numpy()

    out_mlx = mlx_net(mx.array(x_np), mx.array(y_np), mx.array(cat_mask))
    mx.eval(out_mlx)
    max_abs = float(np.max(np.abs(np.asarray(out_mlx) - out_pt)))
    assert max_abs < 2e-4, f"C={n_cols} wrap parity drift: {max_abs:.6e}"


@pytest.mark.parametrize("size", ["small", "large"])
def test_strict_query_isolation_and_permutation_equivariance(size: str) -> None:
    """Query rows must never leak into each other, and permuting queries permutes outputs identically."""
    rng = np.random.default_rng(99)
    _, model = _make_paired_models("regression", size, emb_layers=2, icl_layers=3, inducing=12)

    n_ctx, n_q, C = 12, 8, 5
    x_ctx = rng.normal(size=(1, n_ctx, C)).astype(np.float32)
    y_ctx = rng.normal(size=(1, n_ctx)).astype(np.float32)
    x_q = rng.normal(size=(1, n_q, C)).astype(np.float32)
    mask = mx.zeros((1, C), dtype=mx.bool_)

    # 1. Baseline output
    out_base = np.asarray(model(mx.array(np.concatenate([x_ctx, x_q], axis=1)), mx.array(y_ctx), mask))

    # 2. Mutate query row 0 dramatically (including NaN) -> rows 1..n_q-1 MUST be unaffected!
    x_q_mut = x_q.copy()
    x_q_mut[0, 0, :] = [99.0, -50.0, np.nan, 42.0, -10.0]
    out_mut = np.asarray(model(mx.array(np.concatenate([x_ctx, x_q_mut], axis=1)), mx.array(y_ctx), mask))
    leak = float(np.max(np.abs(out_base[:, 1:, :] - out_mut[:, 1:, :])))
    assert leak < 1e-5, f"Cross-query leakage detected ({size}): max_diff={leak:.6e}"

    # 3. Permute query rows -> outputs must permute identically
    perm = rng.permutation(n_q)
    out_perm = np.asarray(model(mx.array(np.concatenate([x_ctx, x_q[:, perm, :]], axis=1)), mx.array(y_ctx), mask))
    perm_diff = float(np.max(np.abs(out_perm - out_base[:, perm, :])))
    assert perm_diff < 1e-5, f"Query permutation equivariance violated ({size}): max_diff={perm_diff:.6e}"

    # 4. Permute context rows -> predictions on queries must remain invariant
    cperm = rng.permutation(n_ctx)
    out_cperm = np.asarray(
        model(mx.array(np.concatenate([x_ctx[:, cperm, :], x_q], axis=1)), mx.array(y_ctx[:, cperm]), mask)
    )
    ctx_diff = float(np.max(np.abs(out_cperm - out_base)))
    assert ctx_diff < 2e-4, f"Context permutation invariance violated ({size}): max_diff={ctx_diff:.6e}"


@pytest.mark.parametrize("dtype_str,tol", [("float32", 2e-4), ("bfloat16", 3e-2), ("float16", 5e-3)])
@pytest.mark.parametrize("size", ["small", "large"])
def test_kv_cache_multi_replay_immutability_across_dtypes(dtype_str: str, tol: float, size: str) -> None:
    """KV cache recorded once must match direct pass across repeated query replays in fp32, bf16, and fp16."""
    rng = np.random.default_rng(21)
    _, model = _make_paired_models("regression", size, emb_layers=2, icl_layers=3, inducing=12)
    dt = {"float32": mx.float32, "bfloat16": mx.bfloat16, "float16": mx.float16}[dtype_str]
    model.cast_weights(dt)

    E, n_ctx, n_q1, n_q2, C = 2, 16, 5, 7, 6
    x_ctx = mx.array(rng.normal(size=(E, n_ctx, C)).astype(np.float32), dtype=dt)
    y_ctx = mx.array(rng.normal(size=(E, n_ctx)).astype(np.float32), dtype=dt)
    x_q1 = mx.array(rng.normal(size=(E, n_q1, C)).astype(np.float32), dtype=dt)
    x_q2 = mx.array(rng.normal(size=(E, n_q2, C)).astype(np.float32), dtype=dt)
    y_empty = mx.zeros((E, 0), dtype=dt)
    mask = mx.array([[False, True, False, False, True, False]] * E, dtype=mx.bool_)

    cache = MLXCache()
    _ = model(x_ctx, y_ctx, categorical_mask=mask, cache=cache)
    cache.freeze()

    # Replay #1, Replay #2, then Replay #1 again (verifies cache immutability)
    r1a = model(x_q1, y_empty, categorical_mask=mask, cache=cache).astype(mx.float32)
    r2 = model(x_q2, y_empty, categorical_mask=mask, cache=cache).astype(mx.float32)
    r1b = model(x_q1, y_empty, categorical_mask=mask, cache=cache).astype(mx.float32)
    d1 = model(mx.concatenate([x_ctx, x_q1], axis=1), y_ctx, categorical_mask=mask).astype(mx.float32)
    d2 = model(mx.concatenate([x_ctx, x_q2], axis=1), y_ctx, categorical_mask=mask).astype(mx.float32)
    mx.eval(r1a, r1b, r2, d1, d2)

    assert float(np.max(np.abs(np.asarray(r1a) - np.asarray(r1b)))) == 0.0
    assert float(np.max(np.abs(np.asarray(r1a) - np.asarray(d1)))) < tol
    assert float(np.max(np.abs(np.asarray(r2) - np.asarray(d2)))) < tol


def test_zero_query_single_query_and_chunking_equivalence() -> None:
    """Verify N_q=0, N_q=1, query_batch_size chunking, estimator_batch_size, and clear() behavior."""
    rng = np.random.default_rng(33)
    _, dummy_reg = _make_paired_models("regression", "small", emb_layers=1, icl_layers=2, inducing=8)
    _, dummy_clf = _make_paired_models("classification", "small", emb_layers=1, icl_layers=2, inducing=8)

    X_tr = rng.normal(size=(30, 5))
    y_tr_reg = rng.normal(size=30)
    y_tr_clf = rng.integers(0, 14, size=30)  # >10 classes exercises ECOC
    X_te = rng.normal(size=(11, 5))

    # Regression: query_batch_size=3 vs 1024 and estimator_batch_size=2 vs None
    r_full = KumoMLXRegressor(size="small", n_estimators=4, dtype="float32", estimator_batch_size=None, query_batch_size=1024, seed=0)
    r_full.model_ = dummy_reg
    r_chunk = KumoMLXRegressor(size="small", n_estimators=4, dtype="float32", estimator_batch_size=2, query_batch_size=3, seed=0)
    r_chunk.model_ = dummy_reg

    r_full.fit(X_tr, y_tr_reg)
    r_chunk.fit(X_tr, y_tr_reg)

    p_full = r_full.predict_all_quantiles(X_te)
    p_chunk = r_chunk.predict_all_quantiles(X_te)
    assert np.max(np.abs(p_full - p_chunk)) < 1e-3

    # N_q = 0 and N_q = 1
    assert r_full.predict_all_quantiles(X_te[:0]).shape == (0, 999)
    assert r_full.predict(X_te[:1]).shape == (1,)
    assert np.allclose(r_full.predict(X_te[:1]), np.mean(p_full[:1], axis=-1), atol=1e-4)

    # clear() invalidates cache
    r_full.clear()
    with pytest.raises(RuntimeError):
        r_full.predict(X_te)

    # Classification (14 classes ECOC): query_batch_size=4 vs 1024, N_q=0, N_q=1
    c_full = KumoMLXClassifier(size="small", n_estimators=4, dtype="float32", estimator_batch_size=None, query_batch_size=1024, seed=0)
    c_full.model_ = dummy_clf
    c_chunk = KumoMLXClassifier(size="small", n_estimators=4, dtype="float32", estimator_batch_size=2, query_batch_size=4, seed=0)
    c_chunk.model_ = dummy_clf

    c_full.fit(X_tr, y_tr_clf)
    c_chunk.fit(X_tr, y_tr_clf)

    pr_full = c_full.predict_proba(X_te)
    pr_chunk = c_chunk.predict_proba(X_te)
    assert pr_full.shape == (11, 14)
    assert np.max(np.abs(pr_full - pr_chunk)) < 1e-3
    assert c_full.predict_proba(X_te[:0]).shape == (0, 14)
    assert c_full.predict_proba(X_te[:1]).shape == (1, 14)


def test_ecoc_large_class_count_25() -> None:
    """Verify ECOC handles K=25 classes cleanly with exact cache record/replay."""
    rng = np.random.default_rng(55)
    _, model = _make_paired_models("classification", "small", emb_layers=1, icl_layers=2, inducing=8)

    ecoc = ECOCMLX(max_classes=10)
    E, n_ctx, n_q, C, K = 2, 50, 6, 4, 25
    x_ctx = mx.array(rng.normal(size=(E, n_ctx, C)).astype(np.float32))
    x_q = mx.array(rng.normal(size=(E, n_q, C)).astype(np.float32))
    y_ctx = mx.array(np.tile(np.arange(n_ctx) % K, (E, 1)).astype(np.int32))
    y_empty = mx.zeros((E, 0), dtype=mx.int32)
    mask = mx.zeros((E, C), dtype=mx.bool_)

    direct = ecoc(model, mx.concatenate([x_ctx, x_q], axis=1), y_ctx, num_classes=K, num_members=E, categorical_mask=mask, seed=7)
    cache = MLXCache()
    _ = ecoc(model, x_ctx, y_ctx, num_classes=K, num_members=E, categorical_mask=mask, cache=cache, seed=7)
    cache.freeze()
    replayed = ecoc(model, x_q, y_empty, num_classes=K, num_members=E, categorical_mask=mask, cache=cache)

    mx.eval(direct, replayed)
    assert direct.shape == (E, n_q, K)
    assert np.all(np.isfinite(np.asarray(replayed)))
    assert float(np.max(np.abs(np.asarray(direct) - np.asarray(replayed)))) < 2e-4


def test_gpu_quantile_postprocessing_and_async_pipeline_equivalence() -> None:
    """Verify Metal GPU quantile post-processing matches CPU recipe and async one-shot matches two-step fit+predict."""
    from mlx_tabularfm.models.kumo.estimator import (
        _sort_unflipped_quantiles_gpu,
        _trimmed_mean_and_reduce_gpu,
    )
    from mlx_tabularfm.models.kumo.recipe import KumoRecipe

    rng = np.random.default_rng(77)
    # 1. Exact numerical parity of GPU sort + sign-unflip + 20% trimmed mean vs CPU reference (E=8 -> cut=1)
    rec = KumoRecipe(task="regression", n_estimators=8, seed=0)
    rec.y_mean = 1e7
    rec.y_std = 1e4
    rec.y_signs = [1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0]
    raw_np = rng.normal(size=(8, 17, 999)).astype(np.float32)

    ref_q = rec.inverse_transform_regression(raw_np.astype(np.float64))
    neg_mask = mx.array([s < 0.0 for s in rec.y_signs], dtype=mx.bool_)[:, None, None]
    sorted_gpu = _sort_unflipped_quantiles_gpu(mx.array(raw_np), neg_mask)
    gpu_q_std = _trimmed_mean_and_reduce_gpu(sorted_gpu, reduce=None)
    gpu_mean_std = _trimmed_mean_and_reduce_gpu(sorted_gpu, reduce="mean")
    gpu_med_std = _trimmed_mean_and_reduce_gpu(sorted_gpu, reduce="median")
    mx.eval(gpu_q_std, gpu_mean_std, gpu_med_std)

    gpu_q = np.asarray(gpu_q_std, dtype=np.float64) * rec.y_std + rec.y_mean
    gpu_mean = np.asarray(gpu_mean_std, dtype=np.float64) * rec.y_std + rec.y_mean
    gpu_med = np.asarray(gpu_med_std, dtype=np.float64) * rec.y_std + rec.y_mean
    assert np.allclose(gpu_q, ref_q, rtol=1e-6, atol=1e-2)
    assert np.allclose(gpu_mean, np.mean(ref_q, axis=-1), rtol=1e-6, atol=1e-2)
    assert np.allclose(gpu_med, ref_q[:, 499], rtol=1e-6, atol=1e-2)

    # 2. One-shot async pipelining (fit_predict / fit_predict_all_quantiles / fit_predict_proba) matches fit + predict
    _, dummy_reg = _make_paired_models("regression", "small", emb_layers=1, icl_layers=2, inducing=8)
    _, dummy_clf = _make_paired_models("classification", "small", emb_layers=1, icl_layers=2, inducing=8)
    X_tr = rng.normal(size=(24, 4))
    y_reg = rng.normal(size=24) * 50.0 + 200.0
    y_clf = rng.integers(0, 4, size=24)
    X_te = rng.normal(size=(9, 4))

    for ebs in (None, 3):
        r_ref = KumoMLXRegressor(size="small", n_estimators=6, dtype="float32", estimator_batch_size=ebs, query_batch_size=4, seed=0)
        r_ref.model_ = dummy_reg
        q_ref = r_ref.fit(X_tr, y_reg).predict_all_quantiles(X_te)
        m_ref = r_ref.predict(X_te, output="mean")
        med_ref = r_ref.predict(X_te, output="median")

        r_stream = KumoMLXRegressor(size="small", n_estimators=6, dtype="float32", estimator_batch_size=ebs, query_batch_size=4, seed=0)
        r_stream.model_ = dummy_reg
        q_stream = r_stream.fit_predict_all_quantiles(X_tr, y_reg, X_te)
        assert np.allclose(q_stream, q_ref, rtol=1e-5, atol=1e-4)

        r_one = KumoMLXRegressor(size="small", n_estimators=6, dtype="float32", estimator_batch_size=ebs, query_batch_size=4, seed=0)
        r_one.model_ = dummy_reg
        m_one = r_one.fit_predict(X_tr, y_reg, X_te, output="mean")
        assert np.allclose(m_one, m_ref, rtol=1e-5, atol=1e-4)
        assert np.allclose(r_one.predict(X_te, output="median"), med_ref, rtol=1e-5, atol=1e-4)
        assert np.isfinite(r_one.score(X_te, rng.normal(size=9)))

        c_ref = KumoMLXClassifier(size="small", n_estimators=6, dtype="float32", estimator_batch_size=ebs, query_batch_size=4, seed=0)
        c_ref.model_ = dummy_clf
        p_ref = c_ref.fit(X_tr, y_clf).predict_proba(X_te)

        c_stream = KumoMLXClassifier(size="small", n_estimators=6, dtype="float32", estimator_batch_size=ebs, query_batch_size=4, seed=0)
        c_stream.model_ = dummy_clf
        p_stream = c_stream.fit_predict_proba(X_tr, y_clf, X_te)
        assert np.allclose(p_stream, p_ref, rtol=1e-5, atol=1e-4)

        c_one = KumoMLXClassifier(size="small", n_estimators=6, dtype="float32", estimator_batch_size=ebs, query_batch_size=4, seed=0)
        c_one.model_ = dummy_clf
        y_one = c_one.fit_predict(X_tr, y_clf, X_te)
        assert np.array_equal(y_one, c_ref.predict(X_te))
        assert np.allclose(c_one.predict_proba(X_te), p_ref, rtol=1e-5, atol=1e-4)
