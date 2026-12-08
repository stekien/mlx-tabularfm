"""Apples-to-apples runtime, memory, and parity benchmark: kumo_mlx (Metal GPU) vs NVIDIA PyTorch CPU across S, M, and L.

Benchmarks end-to-end fit + predict wall-clock latency (including preprocessing/recipe and KV-cache
recording/replay), peak Metal memory, and prediction correlation across small, medium, wide, and
large tabular workloads for regression and classification.

Usage:
    .venv/bin/python -u mlx_tabularfm/scripts/benchmark_runtime_mlx_vs_cpu.py --sizes small medium large
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pandas as pd
import torch

_ROOT = Path(__file__).resolve().parents[1]
_REPO = _ROOT.parent
for p in (str(_ROOT), str(_REPO / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from epicl._sdm import Stype, TableTensor, Task, infer_stypes
from epicl._sdm.models import KumoTabular as SDM_Kumo
from mlx_tabularfm import KumoMLXClassifier, KumoMLXRegressor, load_kumo_model
from mlx_tabularfm.models.kumo.estimator import DEFAULT_ESTIMATORS


def _make_dataset(
    task: str,
    n_train: int,
    n_test: int,
    n_num: int,
    n_cat: int,
    n_classes: int = 2,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test
    data: dict[str, Any] = {}
    X_num = rng.standard_normal((n_total, n_num)).astype(np.float64)
    if n_num >= 4:
        mask = rng.random((n_total, 2)) < 0.03
        X_num[:, :2] = np.where(mask, np.nan, X_num[:, :2])
    for j in range(n_num):
        data[f"num_{j}"] = X_num[:, j]

    cat_signal = np.zeros(n_total, dtype=np.float64)
    for j in range(n_cat):
        card = 8 if j % 2 == 0 else 60
        codes = rng.integers(0, card, size=n_total)
        data[f"cat_{j}"] = pd.Categorical([f"c{j}_{c}" for c in codes])
        cat_signal += (codes % 5 - 2.0) * 0.25

    df = pd.DataFrame(data)
    w = rng.standard_normal(n_num) / max(1.0, np.sqrt(n_num))
    X_clean = np.nan_to_num(X_num, nan=0.0)
    latent = X_clean @ w + 0.4 * np.sin(X_clean[:, 0]) + cat_signal

    if task == "regression":
        y_vals = latent + 0.15 * rng.standard_normal(n_total)
        y = pd.Series(y_vals, name="target")
    else:
        if n_classes == 2:
            probs = 1.0 / (1.0 + np.exp(-2.0 * latent))
            y_vals = (rng.random(n_total) < probs).astype(np.int64)
        else:
            edges = np.quantile(latent, np.linspace(0, 1, n_classes + 1)[1:-1])
            y_vals = np.digitize(latent + 0.25 * rng.standard_normal(n_total), edges).astype(np.int64)
        y = pd.Series(pd.Categorical([f"cls_{v}" for v in y_vals]), name="target")

    return (
        df.iloc[:n_train].reset_index(drop=True),
        y.iloc[:n_train].reset_index(drop=True),
        df.iloc[n_train:].reset_index(drop=True),
        y.iloc[n_train:].reset_index(drop=True),
    )


def _bench_pytorch_cpu(
    sdm_model: SDM_Kumo,
    task: str,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_te: pd.DataFrame,
    n_estimators: int,
    seed: int = 0,
) -> tuple[float, float, np.ndarray]:
    gc.collect()
    st_x = infer_stypes(X_tr)
    st_y = infer_stypes(y_tr.to_frame())

    t0 = time.perf_counter()
    x_tr_t = TableTensor.from_pandas(X_tr, stypes=st_x)
    y_tr_t = TableTensor.from_pandas(y_tr.to_frame(), stypes=st_y)
    sdm_model.fit(
        x_tr_t,
        y_tr_t,
        num_estimators=n_estimators,
        estimator_batch_size=1,
        generator=torch.Generator().manual_seed(seed),
    )
    t_fit = time.perf_counter() - t0

    t1 = time.perf_counter()
    x_te_t = TableTensor.from_pandas(X_te, stypes=st_x)
    out = sdm_model.predict(x_te_t)
    arr = out.numerical.detach().cpu().numpy()
    t_pred = time.perf_counter() - t1

    sdm_model.clear()
    if task == "regression":
        return t_fit, t_pred, np.mean(arr, axis=-1)
    sdm_cols = [str(c) for c in out.columns[Stype.numerical]]
    sorted_cols = sorted(sdm_cols)
    perm = [sdm_cols.index(c) for c in sorted_cols]
    return t_fit, t_pred, arr[:, perm]


def _bench_mlx(
    mlx_model: Any,
    task: str,
    size: str,
    dtype: str,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_te: pd.DataFrame,
    n_estimators: int,
    quantize: str | None = None,
    seed: int = 0,
) -> tuple[float, float, float, np.ndarray]:
    mx.clear_cache()
    gc.collect()
    mx.reset_peak_memory()

    if task == "regression":
        est = KumoMLXRegressor(size=size, n_estimators=n_estimators, dtype=dtype, quantize=quantize, seed=seed)
        est.model_ = mlx_model
        t0 = time.perf_counter()
        est.fit(X_tr, y_tr)
        t_fit = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = est.predict(X_te)
        t_pred = time.perf_counter() - t1
    else:
        est = KumoMLXClassifier(size=size, n_estimators=n_estimators, dtype=dtype, quantize=quantize, seed=seed)
        est.model_ = mlx_model
        t0 = time.perf_counter()
        est.fit(X_tr, y_tr)
        t_fit = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = est.predict_proba(X_te)
        t_pred = time.perf_counter() - t1

    peak_mb = mx.get_peak_memory() / (1024.0 * 1024.0)
    est.clear()
    mx.clear_cache()
    return t_fit, t_pred, peak_mb, pred


def _hardware_info() -> dict[str, Any]:
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem_gb = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / (1024**3)
    return {
        "chip": chip,
        "memory_gb": round(mem_gb, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "mlx_device": str(mx.default_device()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", choices=["small", "medium", "large"], default=["small", "medium", "large"])
    p.add_argument("--out-stem", default="runtime_mlx_vs_cpu_all_sizes")
    args = p.parse_args()

    hw = _hardware_info()
    print("=== Hardware & Software ===")
    print(json.dumps(hw, indent=2))

    scenarios_by_size = {
        "small": [
            {"name": "small_reg_500x10", "task": "regression", "n_train": 500, "n_test": 250, "n_num": 8, "n_cat": 2, "n_classes": 0, "E": 8},
            {"name": "small_clf_500x10", "task": "classification", "n_train": 500, "n_test": 250, "n_num": 8, "n_cat": 2, "n_classes": 3, "E": 8},
            {"name": "med_reg_2000x30", "task": "regression", "n_train": 2000, "n_test": 1000, "n_num": 24, "n_cat": 6, "n_classes": 0, "E": 8},
            {"name": "med_clf_2000x30", "task": "classification", "n_train": 2000, "n_test": 1000, "n_num": 24, "n_cat": 6, "n_classes": 5, "E": 8},
            {"name": "wide_clf_2000x200", "task": "classification", "n_train": 2000, "n_test": 500, "n_num": 190, "n_cat": 10, "n_classes": 2, "E": 8},
            {"name": "large_reg_10000x20", "task": "regression", "n_train": 10000, "n_test": 2000, "n_num": 16, "n_cat": 4, "n_classes": 0, "E": 8},
            {"name": "large_clf_10000x20", "task": "classification", "n_train": 10000, "n_test": 2000, "n_num": 16, "n_cat": 4, "n_classes": 2, "E": 8},
        ],
        "medium": [
            {"name": "small_reg_500x10", "task": "regression", "n_train": 500, "n_test": 250, "n_num": 8, "n_cat": 2, "n_classes": 0, "E": 8},
            {"name": "small_clf_500x10", "task": "classification", "n_train": 500, "n_test": 250, "n_num": 8, "n_cat": 2, "n_classes": 3, "E": 8},
            {"name": "med_reg_2000x30", "task": "regression", "n_train": 2000, "n_test": 1000, "n_num": 24, "n_cat": 6, "n_classes": 0, "E": 8},
            {"name": "med_clf_2000x30", "task": "classification", "n_train": 2000, "n_test": 1000, "n_num": 24, "n_cat": 6, "n_classes": 5, "E": 8},
            {"name": "large_clf_10000x20", "task": "classification", "n_train": 10000, "n_test": 2000, "n_num": 16, "n_cat": 4, "n_classes": 2, "E": 8},
        ],
        "large": [
            {"name": "small_reg_500x10", "task": "regression", "n_train": 500, "n_test": 250, "n_num": 8, "n_cat": 2, "n_classes": 0, "E": 16},
            {"name": "small_clf_500x10", "task": "classification", "n_train": 500, "n_test": 250, "n_num": 8, "n_cat": 2, "n_classes": 3, "E": 16},
            {"name": "med_reg_2000x30_E8", "task": "regression", "n_train": 2000, "n_test": 1000, "n_num": 24, "n_cat": 6, "n_classes": 0, "E": 8},
            {"name": "med_clf_2000x30_E16", "task": "classification", "n_train": 2000, "n_test": 1000, "n_num": 24, "n_cat": 6, "n_classes": 5, "E": 16},
            {"name": "large_clf_10000x20_E8", "task": "classification", "n_train": 10000, "n_test": 2000, "n_num": 16, "n_cat": 4, "n_classes": 2, "E": 8},
        ],
    }

    mlx_configs = [
        ("float16", None),
        ("bfloat16", None),
        ("float32", None),
        ("float16", "int8"),
        ("float16", "int4"),
    ]

    rows: list[dict[str, Any]] = []
    out_dir = _ROOT / "tabarena_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    for size in args.sizes:
        print(f"\n==================== SIZE: {size.upper()} ====================")
        sdm_reg = SDM_Kumo(task=Task.regression, size=size, pretrained=True, device="cpu")
        sdm_clf = SDM_Kumo(task=Task.classification, size=size, pretrained=True, device="cpu")
        mlx_models = {}
        for task in ("regression", "classification"):
            for dtype, quant in mlx_configs:
                mlx_models[(task, dtype, quant)] = load_kumo_model(task=task, size=size, dtype=dtype, quantize=quant)

        # Warmup shaders & CPU threads once per size
        Xw_tr, yw_tr, Xw_te, _ = _make_dataset("regression", 64, 32, 6, 2, seed=99)
        _bench_mlx(mlx_models[("regression", "float16", None)], "regression", size, "float16", Xw_tr, yw_tr, Xw_te, 2)
        _bench_pytorch_cpu(sdm_reg, "regression", Xw_tr, yw_tr, Xw_te, 2)
        Xwc_tr, ywc_tr, Xwc_te, _ = _make_dataset("classification", 64, 32, 6, 2, n_classes=3, seed=99)
        _bench_mlx(mlx_models[("classification", "float16", None)], "classification", size, "float16", Xwc_tr, ywc_tr, Xwc_te, 2)
        _bench_pytorch_cpu(sdm_clf, "classification", Xwc_tr, ywc_tr, Xwc_te, 2)

        for sc in scenarios_by_size[size]:
            task = sc["task"]
            n_est = sc["E"]
            X_tr, y_tr, X_te, _ = _make_dataset(
                task=task,
                n_train=sc["n_train"],
                n_test=sc["n_test"],
                n_num=sc["n_num"],
                n_cat=sc["n_cat"],
                n_classes=max(2, sc["n_classes"]),
                seed=42,
            )
            sdm_m = sdm_reg if task == "regression" else sdm_clf
            print(f"--- {size.upper()} | {sc['name']} (train={sc['n_train']}, test={sc['n_test']}, p={sc['n_num']+sc['n_cat']}, E={n_est}) ---")
            cpu_fit, cpu_pred, pred_cpu = _bench_pytorch_cpu(sdm_m, task, X_tr, y_tr, X_te, n_est)
            cpu_total = cpu_fit + cpu_pred
            print(f"  NVIDIA PyTorch CPU (fp32) | fit={cpu_fit:7.3f}s | pred={cpu_pred:7.3f}s | total={cpu_total:7.3f}s")

            for dtype, quant in mlx_configs:
                label = f"mlx_{dtype}" if quant is None else f"mlx_{dtype}_{quant}"
                m_fit, m_pred, peak_mb, pred_mlx = _bench_mlx(
                    mlx_models[(task, dtype, quant)],
                    task,
                    size,
                    dtype,
                    X_tr,
                    y_tr,
                    X_te,
                    n_est,
                    quantize=quant,
                )
                m_total = m_fit + m_pred
                speedup = cpu_total / max(m_total, 1e-9)
                corr = float(np.corrcoef(pred_cpu.ravel(), pred_mlx.ravel())[0, 1])
                diff = float(np.mean(np.abs(pred_cpu - pred_mlx)))
                print(
                    f"  {label:25s} | fit={m_fit:7.3f}s | pred={m_pred:7.3f}s | total={m_total:7.3f}s | "
                    f"speedup={speedup:5.1f}x | peak={peak_mb:7.1f} MB | corr={corr:.5f}, mae={diff:.5f}"
                )
                rows.append(
                    {
                        "size": size,
                        "scenario": sc["name"],
                        "task": task,
                        "n_train": sc["n_train"],
                        "n_test": sc["n_test"],
                        "n_features": sc["n_num"] + sc["n_cat"],
                        "n_estimators": n_est,
                        "backend": label,
                        "cpu_fit_s": round(cpu_fit, 4),
                        "cpu_pred_s": round(cpu_pred, 4),
                        "cpu_total_s": round(cpu_total, 4),
                        "mlx_fit_s": round(m_fit, 4),
                        "mlx_pred_s": round(m_pred, 4),
                        "mlx_total_s": round(m_total, 4),
                        "speedup_fit": round(cpu_fit / max(m_fit, 1e-9), 2),
                        "speedup_pred": round(cpu_pred / max(m_pred, 1e-9), 2),
                        "speedup_total": round(speedup, 2),
                        "mlx_peak_mb": round(peak_mb, 1),
                        "corr_vs_cpu": round(corr, 6),
                        "mae_vs_cpu": round(diff, 6),
                    }
                )

        # Free all models before loading the next size
        del sdm_reg, sdm_clf, mlx_models
        mx.clear_cache()
        gc.collect()

        # Incremental checkpoint after every size
        pd.DataFrame(rows).to_csv(out_dir / f"{args.out_stem}.csv", index=False)
        (out_dir / f"{args.out_stem}.json").write_text(json.dumps({"hardware": hw, "results": rows}, indent=2))

    print(f"\nSaved complete S/M/L runtime benchmark -> {out_dir / f'{args.out_stem}.csv'}")


if __name__ == "__main__":
    main()
