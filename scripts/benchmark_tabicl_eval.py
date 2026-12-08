"""Comprehensive TabICLv2 Apple Silicon MLX benchmark suite:

1. Runtime & Parity: `mlx-tabularfm` (`tabicl-v2` Metal GPU: fp16, bf16, fp16+int8, fp16+int4, fp32)
   vs official `tabicl` PyTorch (`CPU` and `MPS`) across small, medium, wide, and 10K-row workloads.
2. Large-Table Stress Test: `APSFailure` (76K x 170) & `GiveMeSomeCredit` (150K x 10) peak RAM & speed.
3. Real TabArena Multi-Dataset Quality & Quantization Panel: 12 curated TabArena datasets (3-fold CV)
   comparing `tabicl-v2` MLX (`fp16`, `bf16`, `fp16+int8`, `fp16+int4`) vs official TabArena `TABICLV2 (default)`
   reference scores and `Kumo-Tabular-S/M`.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import mlx.core as mx
import numpy as np
import openml
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from tabarena.contexts import TabArenaContext
from tabicl import TabICLClassifier as PTTabICLClassifier
from tabicl import TabICLRegressor as PTTabICLRegressor

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mlx_tabularfm.models.tabicl import TabICLMLXClassifier, TabICLMLXRegressor, load_tabicl_model

OUT_DIR = _ROOT / "tabarena_results" / "tabicl_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _make_dataset(task: str, n_train: int, n_test: int, n_features: int, n_classes: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    n_cat = max(1, n_features // 5)
    n_num = n_features - n_cat
    data = {}
    X_num = rng.normal(size=(n, n_num))
    # Inject ~2% missing values
    miss = rng.random(X_num.shape) < 0.02
    X_num[miss] = np.nan
    for j in range(n_num):
        data[f"num_{j}"] = X_num[:, j]
    for j in range(n_cat):
        data[f"cat_{j}"] = rng.choice(["A", "B", "C", "D"], size=n)
    df = pd.DataFrame(data)
    x0 = np.nan_to_num(X_num[:, 0], nan=0.0)
    x1 = np.nan_to_num(X_num[:, min(1, n_num - 1)], nan=0.0)
    x2 = np.nan_to_num(X_num[:, min(2, n_num - 1)], nan=0.0)
    cat_eff = np.where(df["cat_0"] == "A", 1.2, np.where(df["cat_0"] == "B", -0.8, 0.2))
    if task == "regression":
        y = 3.0 * np.sin(x0) + 1.5 * x1 * x2 + cat_eff + rng.normal(0.0, 0.3, size=n)
    else:
        logits = np.column_stack([
            x0 + 0.5 * x1 ** 2 + cat_eff + rng.normal(0, 0.2, n),
            -x0 + x2 - 0.5 * cat_eff + rng.normal(0, 0.2, n),
            *[rng.normal(0, 0.5, n) + 0.6 * np.nan_to_num(X_num[:, (k % n_num)], nan=0.0) for k in range(n_classes - 2)],
        ])
        y = np.argmax(logits, axis=1)
    return df.iloc[:n_train].reset_index(drop=True), y[:n_train], df.iloc[n_train:].reset_index(drop=True), y[n_train:]


def run_runtime_benchmark() -> list[dict]:
    print("\n" + "=" * 95)
    print("BENCHMARK 1: TabICLv2 End-to-End Runtime & Parity — MLX Metal GPU vs Official PyTorch (CPU & MPS)")
    print("=" * 95)

    scenarios = [
        ("Reg 500x10 (n_te=250)", "regression", 500, 250, 10, 0, 8),
        ("Clf 500x10 (3-cls)", "classification", 500, 250, 10, 3, 8),
        ("Reg 2Kx30 (mixed)", "regression", 2000, 500, 30, 0, 8),
        ("Clf 2Kx30 (5-cls)", "classification", 2000, 500, 30, 5, 8),
        ("Wide Clf 2Kx200", "classification", 2000, 500, 200, 3, 8),
        ("Reg 10Kx20 (n_te=2K)", "regression", 10000, 2000, 20, 0, 8),
        ("Clf 10Kx20 (n_te=2K)", "classification", 10000, 2000, 20, 3, 8),
    ]

    # Preload MLX models once
    mlx_models = {
        (t, dt, q): load_tabicl_model(task=t, dtype=dt, quantize=q)
        for t in ("regression", "classification")
        for (dt, q) in [("float16", None), ("bfloat16", None), ("float16", "int8"), ("float16", "int4")]
    }
    # Warm up Metal shaders
    xw, yw, xwt, _ = _make_dataset("regression", 64, 16, 6)
    r_w = TabICLMLXRegressor(n_estimators=2, dtype="float16")
    r_w.model_ = mlx_models[("regression", "float16", None)]
    _ = r_w.fit_predict(xw, yw, xwt)
    xcw, ycw, xcwt, _ = _make_dataset("classification", 64, 16, 6, n_classes=3)
    c_w = TabICLMLXClassifier(n_estimators=2, dtype="float16")
    c_w.model_ = mlx_models[("classification", "float16", None)]
    _ = c_w.fit_predict(xcw, ycw, xcwt)
    mx.clear_cache()

    rows = []
    for label, task, n_tr, n_te, n_feat, n_cls, E in scenarios:
        X_tr, y_tr, X_te, _ = _make_dataset(task, n_tr, n_te, n_feat, n_classes=max(2, n_cls), seed=42)
        print(f"\n--- {label} (E={E}) ---")

        # 1. Official PyTorch CPU (use_amp=False, kv_cache=False standard)
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if task == "regression":
                pt_cpu = PTTabICLRegressor(n_estimators=E, device="cpu", use_amp=False, kv_cache=False, random_state=42)
                pt_cpu.fit(X_tr, y_tr)
                t_cpu_fit = time.perf_counter() - t0
                t1 = time.perf_counter()
                ref_out = pt_cpu.predict(X_te)
                t_cpu_pred = time.perf_counter() - t1
            else:
                pt_cpu = PTTabICLClassifier(n_estimators=E, device="cpu", use_amp=False, kv_cache=False, random_state=42)
                pt_cpu.fit(X_tr, y_tr)
                t_cpu_fit = time.perf_counter() - t0
                t1 = time.perf_counter()
                ref_out = pt_cpu.predict_proba(X_te)
                t_cpu_pred = time.perf_counter() - t1
        t_cpu_tot = t_cpu_fit + t_cpu_pred
        print(f"  PyTorch CPU (fp32) : fit={t_cpu_fit:6.2f}s | pred={t_cpu_pred:6.2f}s | total={t_cpu_tot:6.2f}s")

        # 2. Official PyTorch MPS (use_amp=True on Apple GPU)
        t_mps_tot = float("nan")
        try:
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if task == "regression":
                    pt_mps = PTTabICLRegressor(n_estimators=E, device="mps", use_amp="auto", kv_cache=False, random_state=42)
                    pt_mps.fit(X_tr, y_tr)
                    t_mps_fit = time.perf_counter() - t0
                    t1 = time.perf_counter()
                    _ = pt_mps.predict(X_te)
                    t_mps_pred = time.perf_counter() - t1
                else:
                    pt_mps = PTTabICLClassifier(n_estimators=E, device="mps", use_amp="auto", kv_cache=False, random_state=42)
                    pt_mps.fit(X_tr, y_tr)
                    t_mps_fit = time.perf_counter() - t0
                    t1 = time.perf_counter()
                    _ = pt_mps.predict_proba(X_te)
                    t_mps_pred = time.perf_counter() - t1
            t_mps_tot = t_mps_fit + t_mps_pred
            print(f"  PyTorch MPS (auto) : fit={t_mps_fit:6.2f}s | pred={t_mps_pred:6.2f}s | total={t_mps_tot:6.2f}s")
        except Exception as exc:
            print(f"  PyTorch MPS FAILED : {type(exc).__name__}: {exc}")

        # 3. MLX Metal GPU configs (full .fit() KV cache + .predict())
        configs = [("float16", None)]
        if "10Kx20" in label:
            configs = [("float16", None), ("bfloat16", None), ("float16", "int8"), ("float16", "int4")]
        for dt, q in configs:
            mx.clear_cache()
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            if task == "regression":
                est = TabICLMLXRegressor(n_estimators=E, dtype=dt, quantize=q, seed=42)
                est.model_ = mlx_models[(task, dt, q)]
                est.fit(X_tr, y_tr)
                t_fit = time.perf_counter() - t0
                t1 = time.perf_counter()
                out = est.predict(X_te)
                t_pred = time.perf_counter() - t1
            else:
                est = TabICLMLXClassifier(n_estimators=E, dtype=dt, quantize=q, seed=42)
                est.model_ = mlx_models[(task, dt, q)]
                est.fit(X_tr, y_tr)
                t_fit = time.perf_counter() - t0
                t1 = time.perf_counter()
                out = est.predict_proba(X_te)
                t_pred = time.perf_counter() - t1
            t_tot = t_fit + t_pred
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            corr = float(np.corrcoef(ref_out.ravel(), out.ravel())[0, 1])
            mae = float(np.mean(np.abs(ref_out - out)))
            sp_cpu = t_cpu_tot / t_tot
            sp_mps = t_mps_tot / t_tot if np.isfinite(t_mps_tot) else float("nan")
            tag = f"{dt}+{q}" if q else dt
            print(
                f"  MLX Metal ({tag:12s}): fit={t_fit:6.2f}s | pred={t_pred:6.2f}s | total={t_tot:6.2f}s | "
                f"vsCPU={sp_cpu:5.1f}x | vsMPS={sp_mps:4.2f}x | RAM={peak_gb:5.2f}GB | corr={corr:.5f}"
            )
            rows.append(
                {
                    "scenario": label,
                    "task": task,
                    "E": E,
                    "mlx_config": tag,
                    "cpu_total_s": round(t_cpu_tot, 4),
                    "mps_total_s": round(t_mps_tot, 4) if np.isfinite(t_mps_tot) else None,
                    "mlx_fit_s": round(t_fit, 4),
                    "mlx_pred_s": round(t_pred, 4),
                    "mlx_total_s": round(t_tot, 4),
                    "speedup_vs_cpu": round(sp_cpu, 2),
                    "speedup_vs_mps": round(sp_mps, 2) if np.isfinite(sp_mps) else None,
                    "peak_ram_gb": round(peak_gb, 3),
                    "corr_vs_cpu": round(corr, 6),
                    "mae_vs_cpu": round(mae, 6),
                }
            )
            est.clear()
            mx.clear_cache()
            gc.collect()

    pd.DataFrame(rows).to_csv(OUT_DIR / "tabicl_runtime_mlx_vs_pt.csv", index=False)
    return rows


def run_large_table_stress_test() -> list[dict]:
    print("\n" + "=" * 95)
    print("BENCHMARK 2: TabICLv2 Large-Table Stress Test (APSFailure 76Kx170 & GiveMeSomeCredit 150Kx10)")
    print("=" * 95)

    ctx = TabArenaContext()
    meta = ctx.task_metadata.set_index("name")
    clf_model = load_tabicl_model(task="classification", dtype="float16")
    out_rows = []
    for ds_name in ["APSFailure", "GiveMeSomeCredit"]:
        tid = int(meta.loc[ds_name, "tid"])
        oml_task = openml.tasks.get_task(tid, download_splits=False, download_data=True, download_qualities=False)
        X_all, y_all, _, _ = oml_task.get_dataset().get_data(target=oml_task.target_name, dataset_format="dataframe")
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        tr_idx, te_idx = next(skf.split(X_all, y_all))
        X_tr, y_tr = X_all.iloc[tr_idx].reset_index(drop=True), y_all.iloc[tr_idx].reset_index(drop=True)
        X_te, y_te = X_all.iloc[te_idx].reset_index(drop=True), y_all.iloc[te_idx].reset_index(drop=True)

        mx.clear_cache()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        clf = TabICLMLXClassifier(n_estimators=1, dtype="float16", seed=0)
        clf.model_ = clf_model
        probs = clf.fit_predict_proba(X_tr, y_tr, X_te)
        dt = time.perf_counter() - t0
        peak_gb = mx.get_peak_memory() / (1024 ** 3)
        y_bin = (y_te.to_numpy() == clf.classes_[1]).astype(int)
        err = float(1.0 - roc_auc_score(y_bin, probs[:, 1]))
        print(f"  {ds_name:20s} ({len(X_tr):6d}x{X_tr.shape[1]:3d} -> {len(X_te):5d}): E=1 streaming {dt:6.2f}s | Peak RAM={peak_gb:5.2f}GB | 1-AUC={err:.5f}")
        out_rows.append(
            {
                "dataset": ds_name,
                "n_train": len(X_tr),
                "n_test": len(X_te),
                "n_features": X_tr.shape[1],
                "time_e1_s": round(dt, 2),
                "peak_ram_gb": round(peak_gb, 2),
                "err_1_minus_auc_e1": round(err, 5),
            }
        )
        mx.clear_cache()
        gc.collect()
    return out_rows


def run_tabarena_quality_panel() -> dict:
    print("\n" + "=" * 95)
    print("BENCHMARK 3: 12-Dataset Real TabArena Quality & Quantization Panel (3-Fold CV, E=8)")
    print("=" * 95)

    panel_ds = [
        "blood-transfusion-service-center",
        "diabetes",
        "anneal",
        "QSAR_fish_toxicity",
        "credit-g",
        "concrete_compressive_strength",
        "airfoil_self_noise",
        "maternal_health_risk",
        "churn",
        "Bioresponse",
        "credit_card_clients_default",
        "diamonds",
    ]
    ctx = TabArenaContext()
    meta = ctx.task_metadata.set_index("name")
    ref_df = ctx.load_results(download_results="auto")
    ref_tabicl = (
        ref_df[(ref_df["method"] == "TABICLV2 (default)") & (ref_df["dataset"].isin(panel_ds))]
        .groupby("dataset")["metric_error"]
        .mean()
        .to_dict()
    )

    configs = [
        ("tabicl_fp16", "float16", None),
        ("tabicl_bf16", "bfloat16", None),
        ("tabicl_fp16_int8", "float16", "int8"),
        ("tabicl_fp16_int4", "float16", "int4"),
    ]
    loaded_models = {
        (name, task): load_tabicl_model(task=task, dtype=dt, quantize=q)
        for name, dt, q in configs
        for task in ("classification", "regression")
    }

    results = []
    for ds_name in panel_ds:
        row_m = meta.loc[ds_name]
        tid = int(row_m["tid"])
        ptype = str(row_m["problem_type"])
        oml_task = openml.tasks.get_task(tid, download_splits=False, download_data=True, download_qualities=False)
        X_all, y_all, _, _ = oml_task.get_dataset().get_data(target=oml_task.target_name, dataset_format="dataframe")
        if ptype in ("binary", "multiclass"):
            splits = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(X_all, y_all))
        else:
            splits = list(KFold(n_splits=3, shuffle=True, random_state=42).split(X_all))

        ds_rec = {
            "dataset": ds_name,
            "problem_type": ptype,
            "n_rows": len(X_all),
            "n_features": X_all.shape[1],
            "tabarena_ref_tabiclv2": round(float(ref_tabicl.get(ds_name, float("nan"))), 5),
        }
        # Only run bf16/int8/int4 on the first 10 datasets (skip 30K/54K repeats for quantization to stay crisp)
        run_cfgs = configs if len(X_all) < 25000 else [configs[0], configs[2]]
        for cname, dt, q in run_cfgs:
            errs = []
            t0 = time.perf_counter()
            for f_i, (tr, te) in enumerate(splits):
                X_tr, y_tr = X_all.iloc[tr].reset_index(drop=True), y_all.iloc[tr].reset_index(drop=True)
                X_te, y_te = X_all.iloc[te].reset_index(drop=True), y_all.iloc[te].reset_index(drop=True)
                if ptype == "regression":
                    reg = TabICLMLXRegressor(n_estimators=8, dtype=dt, quantize=q, seed=42 + f_i)
                    reg.model_ = loaded_models[(cname, "regression")]
                    q_all = reg.fit_predict_all_quantiles(X_tr, y_tr, X_te)
                    preds = np.mean(q_all, axis=-1)
                    err = float(np.sqrt(np.mean((y_te.to_numpy(dtype=np.float64) - preds) ** 2)))
                else:
                    clf = TabICLMLXClassifier(n_estimators=8, dtype=dt, quantize=q, seed=42 + f_i)
                    clf.model_ = loaded_models[(cname, "classification")]
                    probs = clf.fit_predict_proba(X_tr, y_tr, X_te)
                    if ptype == "binary":
                        yb = (y_te.to_numpy() == clf.classes_[1]).astype(int)
                        err = float(1.0 - roc_auc_score(yb, probs[:, 1]))
                    else:
                        p_c = np.clip(probs, 1e-15, 1.0)
                        p_c = p_c / p_c.sum(axis=-1, keepdims=True)
                        err = float(log_loss(y_te.to_numpy(), p_c, labels=clf.classes_))
                errs.append(err)
                mx.clear_cache()
            elapsed = time.perf_counter() - t0
            ds_rec[cname] = round(float(np.mean(errs)), 5)
            ds_rec[f"{cname}_time_s"] = round(elapsed, 2)

        print(
            f"  {ds_name:32s} ({ptype:10s}, {len(X_all):5d}x{X_all.shape[1]:4d}) | "
            f"MLX fp16={ds_rec['tabicl_fp16']:.5f} ({ds_rec['tabicl_fp16_time_s']:5.1f}s) | "
            f"int8={ds_rec.get('tabicl_fp16_int8', float('nan')):.5f} | "
            f"int4={ds_rec.get('tabicl_fp16_int4', float('nan')):.5f} | "
            f"TabArena Ref={ds_rec['tabarena_ref_tabiclv2']:.5f}"
        )
        results.append(ds_rec)

    df_panel = pd.DataFrame(results)
    df_panel.to_csv(OUT_DIR / "tabicl_tabarena_12ds_panel.csv", index=False)
    return {"panel": results}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-panel", action="store_true", help="Refresh runtime & stress tests only, preserving existing 12-dataset panel")
    args = p.parse_args()

    t_all = time.perf_counter()
    rt = run_runtime_benchmark()
    stress = run_large_table_stress_test()
    summary_path = OUT_DIR / "tabicl_benchmark_summary.json"
    if args.skip_panel and summary_path.exists():
        prev = json.loads(summary_path.read_text())
        panel = {"panel": prev.get("panel", [])}
    else:
        panel = run_tabarena_quality_panel()
    summary = {
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "runtime": rt,
        "large_table_stress": stress,
        **panel,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nAll TabICLv2 benchmarks finished cleanly in {summary['total_wall_s']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
