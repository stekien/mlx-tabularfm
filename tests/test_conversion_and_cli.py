"""Checkpoint conversion, zero-PyTorch runtime isolation, and CLI end-to-end tests."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import torch
from safetensors import safe_open

from mlx_tabularfm import KumoTabularMLX, convert_pt_to_safetensors, download_kumo_weights, load_kumo_model

_PKG_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32", "keep"])
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_convert_pt_to_safetensors_all_dtypes_and_metadata(tmp_path: Path, dtype: str, task: str) -> None:
    """Verify .pt -> .safetensors preserves metadata, fp32 frequencies, split q_proj/kv_proj, and output parity."""
    from epicl._sdm.models.kumo.tabular.model import MODEL_KWARGS, _KumoTabular

    torch.manual_seed(0)
    pt_net = _KumoTabular(
        num_classes=10 if task == "classification" else 0,
        num_quantiles=999 if task == "regression" else 0,
        **MODEL_KWARGS["small"],
    ).eval()

    pt_path = tmp_path / f"{task}.pt"
    st_path = tmp_path / f"{task}_{dtype}.safetensors"
    torch.save(pt_net.state_dict(), pt_path)

    convert_pt_to_safetensors(pt_path, st_path, dtype=dtype, remap_for_mlx=True, metadata={"task": task})
    assert st_path.exists()

    with safe_open(str(st_path), framework="numpy") as f:
        meta = f.metadata()
        keys = list(f.keys())

    assert meta["format"] == "mlx"
    assert meta["license"] == "OpenMDW-1.1"
    assert meta["source_repo"] == "nvidia/Kumo-Tabular"
    assert meta["task"] == task
    assert not any(k.endswith(".inv_freq") for k in keys), "Constant RoPE inv_freq should be omitted"
    assert not any(".qkv_lin." in k for k in keys), "qkv_lin should be pre-split into q_proj and kv_proj"
    assert any(".q_proj.weight" in k for k in keys) and any(".kv_proj.weight" in k for k in keys)

    load_dt = "float32" if dtype in ("float32", "keep") else dtype
    mlx_net = load_kumo_model(task=task, size="small", dtype=load_dt, weights=st_path)
    assert mlx_net.row_embedding.cell_embedding.num_freq.dtype == mx.float32
    assert mlx_net.row_embedding.cell_embedding.cat_freq.dtype == mx.float32

    if dtype in ("float32", "keep"):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(1, 10, 4)).astype(np.float32)
        mask = np.zeros((1, 4), dtype=bool)
        if task == "regression":
            y = rng.normal(size=(1, 6)).astype(np.float32)
            y_pt, y_mlx = torch.from_numpy(y), mx.array(y)
        else:
            y = rng.integers(0, 10, size=(1, 6), dtype=np.int64)
            y_pt, y_mlx = torch.from_numpy(y), mx.array(y.astype(np.int32))
        with torch.no_grad():
            o_pt = pt_net(torch.from_numpy(x), y_pt, torch.from_numpy(mask)).numpy()
        o_mlx = mlx_net(mx.array(x), y_mlx, mx.array(mask))
        mx.eval(o_mlx)
        assert float(np.max(np.abs(np.asarray(o_mlx) - o_pt))) < 3e-4


def test_load_unconverted_upstream_key_safetensors(tmp_path: Path) -> None:
    """Verify load_kumo_model seamlessly loads raw upstream-key safetensors (keep_pt_keys=True)."""
    from epicl._sdm.models.kumo.tabular.model import MODEL_KWARGS, _KumoTabular

    pt_net = _KumoTabular(num_classes=0, num_quantiles=999, **MODEL_KWARGS["small"]).eval()
    pt_path = tmp_path / "raw.pt"
    st_path = tmp_path / "raw.safetensors"
    torch.save(pt_net.state_dict(), pt_path)

    convert_pt_to_safetensors(pt_path, st_path, dtype="float32", remap_for_mlx=False)
    mlx_net = load_kumo_model(task="regression", size="small", dtype="float32", weights=st_path)
    assert isinstance(mlx_net, KumoTabularMLX)


def test_zero_pytorch_and_zero_epicl_runtime_isolation() -> None:
    """Spawn a clean subprocess that blocks `torch` and `epicl` imports and runs real pretrained inference."""
    wpath = download_kumo_weights(task="regression", size="small", source="epicl")
    script = f"""
import sys

class _BlockImports:
    def find_spec(self, fullname, path, target=None):
        top = fullname.split('.')[0]
        if top in ('torch', 'epicl'):
            raise ImportError(f'Blocked import: {{fullname}}')
        return None

sys.meta_path.insert(0, _BlockImports())
sys.path.insert(0, {str(_PKG_ROOT)!r})

import numpy as np
from mlx_tabularfm import KumoTabular

rng = np.random.default_rng(0)
X = rng.normal(size=(150, 5))
y = 2.0 * X[:, 0] - X[:, 1] ** 2 + 0.5 * X[:, 2]
model = KumoTabular(size='small', n_estimators=4, dtype='bfloat16', weights={str(wpath)!r})
preds = model.fit_predict(X[:120], y[:120], X[120:])
r2 = model.score(X[120:], y[120:])
assert 'torch' not in sys.modules
assert 'epicl' not in sys.modules
assert preds.shape == (30,) and np.all(np.isfinite(preds)) and r2 > 0.85, f'r2={{r2}}'
print(f'ISOLATED_OK r2={{r2:.4f}}')
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Isolated runtime failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ISOLATED_OK" in proc.stdout


def test_cli_convert_and_predict_csv_end_to_end(tmp_path: Path) -> None:
    """Verify `python -m mlx_tabularfm convert` and `predict` on CSV files with mixed strings, NaNs, and auto-task."""
    from epicl._sdm.models.kumo.tabular.model import MODEL_KWARGS, _KumoTabular

    # 1. CLI convert
    pt_net = _KumoTabular(num_classes=10, num_quantiles=0, **MODEL_KWARGS["small"]).eval()
    pt_file = tmp_path / "clf.pt"
    st_file = tmp_path / "clf.safetensors"
    torch.save(pt_net.state_dict(), pt_file)

    env = {"PYTHONPATH": str(_PKG_ROOT), "PATH": ""}
    res_conv = subprocess.run(
        [sys.executable, "-m", "mlx_tabularfm", "convert", "--in-pt", str(pt_file), "--out-safetensors", str(st_file), "--dtype", "bfloat16"],
        capture_output=True,
        text=True,
        env={**dict(**__import__("os").environ), "PYTHONPATH": str(_PKG_ROOT)},
    )
    assert res_conv.returncode == 0, res_conv.stderr
    assert st_file.exists()

    # 2. CLI predict (regression with real pretrained weights + string column + missing value)
    wpath = download_kumo_weights(task="regression", size="small", source="epicl")
    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    out_csv = tmp_path / "preds.csv"

    rng = np.random.default_rng(0)
    with train_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x1", "cat", "y"])
        for i in range(40):
            x1 = float(rng.normal())
            cat = "A" if i % 2 == 0 else "B"
            y = 3.0 * x1 + (2.0 if cat == "A" else -2.0)
            w.writerow(["" if i == 0 else f"{x1:.4f}", cat, f"{y:.4f}"])

    with test_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x1", "cat"])
        for i in range(8):
            w.writerow([f"{float(rng.normal()):.4f}", "A" if i % 2 == 0 else "C"])

    res_pred = subprocess.run(
        [
            sys.executable, "-m", "mlx_tabularfm", "predict",
            "--model", "kumo-small",
            "--train", str(train_csv),
            "--test", str(test_csv),
            "--target", "y",
            "--estimators", "2",
            "--weights", str(wpath),
            "--out", str(out_csv),
        ],
        capture_output=True,
        text=True,
        env={**dict(**__import__("os").environ), "PYTHONPATH": str(_PKG_ROOT)},
    )
    assert res_pred.returncode == 0, res_pred.stderr
    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 8
    for r in rows:
        q05, q50, q95 = float(r["q05"]), float(r["q50"]), float(r["q95"])
        assert q05 <= q50 <= q95
