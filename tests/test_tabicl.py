"""Comprehensive numerical parity, KV-cache, many-class, quantization, and isolated runtime tests for TabICLv2 MLX."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pandas as pd
import pytest
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from sklearn.datasets import load_breast_cancer, make_friedman1
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from mlx_tabularfm import (
    TabICLMLX,
    TabICLMLXClassifier,
    TabICLMLXRegressor,
    TabularFM,
    TabularFMClassifier,
    TabularFMRegressor,
    convert_tabicl_ckpt_to_safetensors,
    download_tabicl_weights,
    get_model_spec,
    list_models,
    load_tabicl_model,
)
from mlx_tabularfm.core.cache import MLXCache
from mlx_tabularfm.models.tabicl.weights import TABICL_CKPT_FILES, TABICL_UPSTREAM_REPO

_PKG_ROOT = Path(__file__).resolve().parents[1]


def _load_official_pt_tabicl(task: str):
    from tabicl import InferenceConfig
    from tabicl._model.tabicl import TabICL

    ckpt_path = hf_hub_download(TABICL_UPSTREAM_REPO, TABICL_CKPT_FILES[task], local_files_only=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    pt_model = TabICL(**ckpt["config"]).eval()
    pt_model.load_state_dict(ckpt["state_dict"], strict=True)
    inf_cfg = InferenceConfig()
    inf_cfg.update_from_dict(
        {
            "COL_CONFIG": {"device": "cpu", "use_amp": False, "offload": False},
            "ROW_CONFIG": {"device": "cpu", "use_amp": False, "offload": False},
            "ICL_CONFIG": {"device": "cpu", "use_amp": False, "offload": False},
        }
    )
    return pt_model, ckpt_path, inf_cfg


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_tabiclv2_real_pretrained_exact_fp32_pytorch_parity(task: str) -> None:
    """Exact fp32 numerical parity against official pretrained TabICLv2 PyTorch checkpoints (27.5M & 28.5M)."""
    pt_model, ckpt_path, inf_cfg = _load_official_pt_tabicl(task)
    mlx_model = load_tabicl_model(task=task, dtype="float32", weights=ckpt_path)

    rng = np.random.default_rng(7)
    B, n_tr, n_te, H = 2, 24, 8, 7
    x_np = rng.normal(0.0, 1.0, size=(B, n_tr + n_te, H)).astype(np.float32)

    if task == "classification":
        y_np = rng.integers(0, 5, size=(B, n_tr), dtype=np.int64)
        # Ensure all 5 classes appear in every batch element
        for b in range(B):
            y_np[b, :5] = np.arange(5)
        y_pt = torch.from_numpy(y_np).float()
        y_mlx = mx.array(y_np.astype(np.int32))
        with torch.no_grad():
            out_pt = pt_model(torch.from_numpy(x_np), y_pt, return_logits=True, inference_config=inf_cfg).numpy()
        out_mlx = mlx_model(mx.array(x_np), y_mlx, num_classes=5)
    else:
        y_np = rng.normal(0.0, 1.0, size=(B, n_tr)).astype(np.float32)
        y_pt = torch.from_numpy(y_np)
        y_mlx = mx.array(y_np)
        with torch.no_grad():
            out_pt = pt_model(torch.from_numpy(x_np), y_pt, inference_config=inf_cfg).numpy()
        out_mlx = mlx_model(mx.array(x_np), y_mlx)

    mx.eval(out_mlx)
    out_mlx_np = np.asarray(out_mlx)
    assert out_mlx_np.shape == out_pt.shape
    max_abs = float(np.max(np.abs(out_mlx_np - out_pt)))
    mean_abs = float(np.mean(np.abs(out_mlx_np - out_pt)))
    assert max_abs < 5e-4, f"TabICLv2 {task} fp32 parity drift: max_abs={max_abs:.6e}, mean_abs={mean_abs:.6e}"


def _kv_cache_inputs(task: str, mx_dtype: mx.Dtype, seed: int = 11):
    rng = np.random.default_rng(seed)
    B, n_tr, n_te, H = 2, 20, 6, 5
    x_tr = mx.array(rng.normal(size=(B, n_tr, H)).astype(np.float32), dtype=mx_dtype)
    x_te = mx.array(rng.normal(size=(B, n_te, H)).astype(np.float32), dtype=mx_dtype)
    if task == "classification":
        return x_tr, x_te, mx.array(rng.integers(0, 4, size=(B, n_tr), dtype=np.int32)), {"num_classes": 4}
    return x_tr, x_te, mx.array(rng.normal(size=(B, n_tr)).astype(np.float32), dtype=mx_dtype), {}


def _full_and_replayed(model, x_tr: mx.array, x_te: mx.array, y: mx.array, kw: dict):
    """Return (uncached full pass, first replay, second replay) as float32 NumPy arrays."""
    full = model(mx.concatenate([x_tr, x_te], axis=1), y, **kw)
    cache = MLXCache()
    _ = model(x_tr, y, cache=cache, **kw)
    cache.freeze()
    rep1 = model(x_te, cache=cache, **kw)
    rep2 = model(x_te, cache=cache, **kw)
    mx.eval(full, rep1, rep2)
    return tuple(np.asarray(a.astype(mx.float32)) for a in (full, rep1, rep2))


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_tabiclv2_kv_cache_record_replay_equivalence(task: str, dtype: str) -> None:
    """KV-cached record/replay matches the uncached forward pass and stays immutable across replays.

    float32 must match the full pass directly. In float16/bfloat16 the two paths cannot be compared
    to each other with a fixed tolerance: MLX GEMM accumulation order depends on the row count
    (20 recorded train rows vs. 26 full rows), which flips last-bit roundings that then compound
    over ~20 transformer blocks. Instead, both paths are scored against a float32 full pass on the
    same (already low-precision-rounded) inputs, and the cached path must be about as accurate as
    the uncached one. A real cache bug shows up as error far beyond the uncached path's.
    """
    mx_dtype = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}[dtype]
    x_tr, x_te, y, kw = _kv_cache_inputs(task, mx_dtype)
    full, rep1, rep2 = _full_and_replayed(load_tabicl_model(task=task, dtype=dtype), x_tr, x_te, y, kw)

    assert np.all(np.isfinite(full)) and np.all(np.isfinite(rep1)), f"{task}/{dtype} produced non-finite output"
    assert np.array_equal(rep1, rep2), f"{task}/{dtype} replay is not deterministic"

    if dtype == "float32":
        diff = float(np.max(np.abs(full - rep1)))
        assert diff < 3e-4, f"{task}/{dtype} cache diff={diff:.6e}"
        return

    as_f32 = lambda a: a if a.dtype == mx.int32 else a.astype(mx.float32)  # noqa: E731
    model32 = load_tabicl_model(task=task, dtype="float32")
    ref32_arr = model32(mx.concatenate([as_f32(x_tr), as_f32(x_te)], axis=1), as_f32(y), **kw)
    mx.eval(ref32_arr)
    ref32 = np.asarray(ref32_arr.astype(mx.float32))
    full_err = float(np.max(np.abs(full - ref32)))
    cache_err = float(np.max(np.abs(rep1 - ref32)))
    assert full_err < 0.5, f"{task}/{dtype} uncached path diverged from float32 reference: full_err={full_err:.4e}"
    # Slack covers seeds where the uncached path happens to land very close to float32.
    slack = {"float16": 1e-2, "bfloat16": 5e-2}[dtype]
    assert cache_err <= 2.5 * full_err + slack, (
        f"{task}/{dtype} cached path is less accurate than the uncached one: "
        f"cache_err={cache_err:.4e}, full_err={full_err:.4e} (vs float32 reference)"
    )


def test_tabiclv2_many_class_mixed_radix_and_hierarchical_parity() -> None:
    """Verify >10-class mixed-radix ColEmbedding + hierarchical ICL matches official PyTorch TabICLv2."""
    pt_model, ckpt_path, inf_cfg = _load_official_pt_tabicl("classification")
    mlx_model = load_tabicl_model(task="classification", dtype="float32", weights=ckpt_path)

    rng = np.random.default_rng(19)
    n_classes = 15
    n_tr, n_te, H = 60, 12, 6
    x_np = rng.normal(size=(1, n_tr + n_te, H)).astype(np.float32)
    y_np = np.arange(n_tr, dtype=np.int64) % n_classes
    rng.shuffle(y_np)
    y_np = y_np[None, :]

    with torch.no_grad():
        probs_pt = pt_model(
            torch.from_numpy(x_np),
            torch.from_numpy(y_np).float(),
            return_logits=False,
            softmax_temperature=0.9,
            inference_config=inf_cfg,
        ).numpy()[0]

    cache = MLXCache()
    R_tr = mlx_model.encode_rows(mx.array(x_np[:, :n_tr, :]), mx.array(y_np.astype(np.int32)), num_classes=n_classes, cache=cache)
    cache.freeze()
    R_te = mlx_model.encode_rows(mx.array(x_np[:, n_tr:, :]), num_classes=n_classes, cache=cache)
    mx.eval(R_tr, R_te)
    probs_mlx = mlx_model.icl_predictor.predict_hierarchical(
        R_tr[0], y_np[0], R_te[0], num_classes=n_classes, softmax_temperature=0.9
    )

    assert probs_mlx.shape == probs_pt.shape == (n_te, n_classes)
    assert np.allclose(probs_mlx.sum(axis=-1), 1.0, atol=1e-5)
    max_abs = float(np.max(np.abs(probs_mlx - probs_pt)))
    assert max_abs < 5e-4, f"15-class hierarchical parity drift: max_abs={max_abs:.6e}"


def test_tabiclv2_end_to_end_quality_and_unified_api() -> None:
    """Verify TabularFM('tabicl-v2') quality on real breast_cancer, friedman1, quantization, and sklearn Pipeline."""
    assert "tabicl-v2" in list_models()
    spec = get_model_spec("tabicl-v2")
    assert spec.weight_license == "BSD-3-Clause" and spec.commercial_use is True

    # 1. Classification on real breast cancer dataset
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = X[:420], X[420:], y[:420], y[420:]
    clf = TabularFMClassifier("tabicl-v2", n_estimators=4, dtype="float16", seed=0).fit(X_tr, y_tr)
    acc = clf.score(X_te, y_te)
    probs = clf.predict_proba(X_te)
    assert probs.shape == (len(X_te), 2)
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-5)
    assert acc > 0.94, f"Unexpectedly low breast_cancer accuracy: {acc:.4f}"

    # 2. Regression on Friedman1 + intervals + int8 quantization + pandas mixed DataFrame
    Xr, yr = make_friedman1(n_samples=260, n_features=8, noise=0.5, random_state=0)
    df_r = pd.DataFrame(Xr, columns=[f"f{i}" for i in range(8)])
    df_r["cat"] = np.where(df_r["f0"] > 0.5, "high", "low")
    df_r.iloc[0, 1] = np.nan

    fm = TabularFM("tabicl-v2", n_estimators=4, dtype="float16", quantize="int8", seed=0)
    fm.fit(df_r.iloc[:200], yr[:200])
    assert fm.active_task_ == "regression"
    r2 = fm.score(df_r.iloc[200:], yr[200:])
    lo, hi = fm.predict_interval(df_r.iloc[200:], coverage=0.90)
    assert r2 > 0.85, f"Unexpectedly low Friedman1 R2: {r2:.4f}"
    assert np.all(lo <= hi)

    # 3. scikit-learn Pipeline
    pipe = make_pipeline(SimpleImputer(strategy="median"), TabularFMRegressor("tabicl-v2", n_estimators=2, dtype="float16"))
    pipe.fit(Xr[:120], yr[:120])
    preds = pipe.predict(Xr[120:140])
    assert preds.shape == (20,) and np.all(np.isfinite(preds))


def test_tabiclv2_conversion_and_zero_pytorch_isolation(tmp_path: Path) -> None:
    """Verify .ckpt -> .safetensors conversion metadata + zero-PyTorch isolated subprocess inference."""
    ckpt_path = hf_hub_download(TABICL_UPSTREAM_REPO, TABICL_CKPT_FILES["classification"], local_files_only=True)
    st_path = tmp_path / "tabiclv2_clf.safetensors"
    convert_tabicl_ckpt_to_safetensors(ckpt_path, st_path, dtype="bfloat16", remap_for_mlx=True)
    assert st_path.exists()

    with safe_open(str(st_path), framework="numpy") as f:
        meta = f.metadata()
        keys = list(f.keys())
    assert meta["format"] == "mlx"
    assert meta["license"] == "BSD-3-Clause"
    assert meta["source_repo"] == "jingang/TabICL"
    assert "config" in meta
    assert not any(k.endswith(".rope.freqs") for k in keys)
    assert not any(".in_proj_weight" in k for k in keys)
    assert any(".q_proj.weight" in k for k in keys)

    script = f"""
import sys
class _BlockTorch:
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in ('torch', 'tabicl', 'epicl'):
            raise ImportError(f'Blocked: {{fullname}}')
        return None
sys.meta_path.insert(0, _BlockTorch())
sys.path.insert(0, {str(_PKG_ROOT)!r})

import numpy as np
from mlx_tabularfm import TabularFMClassifier
rng = np.random.default_rng(0)
X = rng.normal(size=(80, 5))
y = (X[:, 0] + X[:, 1] > 0).astype(int)
clf = TabularFMClassifier('tabicl-v2', n_estimators=2, dtype='float16', weights={str(st_path)!r})
acc = clf.fit(X[:60], y[:60]).score(X[60:], y[60:])
assert 'torch' not in sys.modules and 'tabicl' not in sys.modules
assert acc > 0.75, f'acc={{acc}}'
print(f'TABICL_ISOLATED_OK acc={{acc:.3f}}')
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "TABICL_ISOLATED_OK" in proc.stdout


def test_tabiclv2_gpu_quantile_sort_and_async_pipeline_equivalence() -> None:
    """Verify TabICLv2 GPU quantile post-processing + async one-shot fit_predict match two-step fit+predict."""
    from mlx_tabularfm.models.tabicl.estimator import TabICLMLXClassifier, TabICLMLXRegressor

    rng = np.random.default_rng(19)
    X_tr = rng.normal(size=(40, 6))
    y_reg = 2.0 * X_tr[:, 0] - X_tr[:, 1] + 100.0
    y_clf = (X_tr[:, 0] + X_tr[:, 1] > 0).astype(int)
    X_te = rng.normal(size=(11, 6))

    for ebs in (None, 2):
        r_ref = TabICLMLXRegressor(n_estimators=4, dtype="float32", estimator_batch_size=ebs, query_batch_size=5, seed=0)
        q_ref = r_ref.fit(X_tr, y_reg).predict_all_quantiles(X_te)
        m_ref = r_ref.predict(X_te, output="mean")
        med_ref = r_ref.predict(X_te, output="median")

        r_stream = TabICLMLXRegressor(n_estimators=4, dtype="float32", estimator_batch_size=ebs, query_batch_size=5, seed=0)
        q_stream = r_stream.fit_predict_all_quantiles(X_tr, y_reg, X_te)
        assert np.allclose(q_stream, q_ref, rtol=1e-5, atol=1e-4)

        r_one = TabICLMLXRegressor(n_estimators=4, dtype="float32", estimator_batch_size=ebs, query_batch_size=5, seed=0)
        m_one = r_one.fit_predict(X_tr, y_reg, X_te, output="mean")
        assert np.allclose(m_one, m_ref, rtol=1e-5, atol=1e-4)
        assert np.allclose(r_one.predict(X_te, output="median"), med_ref, rtol=1e-5, atol=1e-4)

        c_ref = TabICLMLXClassifier(n_estimators=4, dtype="float32", estimator_batch_size=ebs, query_batch_size=5, seed=0)
        p_ref = c_ref.fit(X_tr, y_clf).predict_proba(X_te)

        c_stream = TabICLMLXClassifier(n_estimators=4, dtype="float32", estimator_batch_size=ebs, query_batch_size=5, seed=0)
        p_stream = c_stream.fit_predict_proba(X_tr, y_clf, X_te)
        assert np.allclose(p_stream, p_ref, rtol=1e-5, atol=1e-4)

        c_one = TabICLMLXClassifier(n_estimators=4, dtype="float32", estimator_batch_size=ebs, query_batch_size=5, seed=0)
        y_one = c_one.fit_predict(X_tr, y_clf, X_te)
        assert np.array_equal(y_one, c_ref.predict(X_te))
