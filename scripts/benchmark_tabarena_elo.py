"""Reproduce the official NVIDIA Kumo-Tabular TabArena Elo benchmark on Apple Silicon (MLX).

Follows the exact TabArena v0.1 protocol from Section 6.1 & Table 3 of the paper
(arXiv:2611.23001, "NVIDIA Kumo Tabular: Pushing the Accuracy-Efficiency Frontier"):
- 51 curated OpenML datasets (38 classification, 13 regression; 816 outer splits total).
- 8-fold inner bagging per outer split (`--bag-folds 8`), FP16 precision (`--dtype float16`),
  E=8 estimators for small/medium and E=16 for large.
- Exact metrics: 1 - ROC AUC (binary), log-loss (multiclass), RMSE (regression).
- Official TabArena Elo + bootstrap 95% CI computed via `TabArenaContext.compare()` against
  all official TabArena reference models (RandomForest = 1000).
- Fully checkpointed & resumable after every single outer split!

Examples:
    # 1. Quick verification on the first 5 smallest TabArena datasets (lite: 1 split each)
    python mlx_tabularfm/scripts/benchmark_tabarena_elo.py --size small --lite --max-datasets 5

    # 2. Official TabArena-Lite (all 51 datasets, 1 split each)
    python mlx_tabularfm/scripts/benchmark_tabarena_elo.py --size small --lite

    # 3. Full official TabArena paper reproduction (all 51 datasets, all 816 splits x 8-fold bagging)
    python mlx_tabularfm/scripts/benchmark_tabarena_elo.py --size small --bag-folds 8

    # 4. Recompute Elo leaderboard from an existing checkpoint file without running more splits
    python mlx_tabularfm/scripts/benchmark_tabarena_elo.py --score-only --results-file tabarena_results/kumo_small_mlx.jsonl
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import openml
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, RepeatedKFold, RepeatedStratifiedKFold, StratifiedKFold
from tabarena.benchmark.task.openml import OpenMLTaskWrapper
from tabarena.contexts import TabArenaContext

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

DEFAULT_ESTIMATORS = {"small": 8, "medium": 8, "large": 16}


def _load_tabarena_dataset_splits(
    tid: int,
    problem_type: str,
    n_folds: int,
    n_repeats: int,
) -> tuple[pd.DataFrame, pd.Series, list[tuple[np.ndarray, np.ndarray]], str]:
    """Load exact TabArena OpenML dataset & splits, falling back to Repeated(Stratified)KFold if OpenML api_splits is down."""
    try:
        wrapper = OpenMLTaskWrapper.from_task_id(tid)
        # Probe split 0 to confirm OpenML datasplits.arff is valid
        r0, f0, s0 = wrapper.get_split_vals_from_split_idx(0)
        _ = wrapper.get_split_indices(fold=f0, repeat=r0, sample=s0)
        X_all, y_all = wrapper.X, wrapper.y
        total = n_folds * n_repeats
        splits = []
        for si in range(total):
            r, f, s = wrapper.get_split_vals_from_split_idx(si)
            splits.append(wrapper.get_split_indices(fold=f, repeat=r, sample=s))
        return X_all, y_all, splits, "openml"
    except Exception as exc:
        print(f"    [note] OpenML api_splits unavailable for tid={tid} ({type(exc).__name__}); using local {n_repeats}x{n_folds}-fold CV on exact OpenML dataset.")
        oml_task = openml.tasks.get_task(tid, download_splits=False, download_data=True, download_qualities=False)
        ds = oml_task.get_dataset()
        X_all, y_all, _, _ = ds.get_data(target=oml_task.target_name, dataset_format="dataframe")
        if problem_type in ("binary", "multiclass"):
            cv = RepeatedStratifiedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=42)
            splits = [(tr, te) for tr, te in cv.split(X_all, y_all)]
        else:
            cv = RepeatedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=42)
            splits = [(tr, te) for tr, te in cv.split(X_all)]
        return X_all, y_all, splits, "local_cv"


def _compute_metric_error(
    y_true: np.ndarray,
    preds: np.ndarray,
    problem_type: str,
    eval_metric: str,
    classes: np.ndarray | None = None,
) -> float:
    """Compute TabArena lower-is-better metric_error (1-AUC, log_loss, or RMSE)."""
    if problem_type == "regression":
        y_f = np.asarray(y_true, dtype=np.float64).reshape(-1)
        p_f = np.asarray(preds, dtype=np.float64).reshape(-1)
        return float(np.sqrt(np.mean((y_f - p_f) ** 2)))

    if problem_type == "binary":
        assert classes is not None and len(classes) == 2
        y_bin = (np.asarray(y_true) == classes[1]).astype(np.int32)
        p_pos = np.clip(np.asarray(preds[:, 1], dtype=np.float64), 1e-15, 1.0 - 1e-15)
        if eval_metric == "roc_auc":
            return float(1.0 - roc_auc_score(y_bin, p_pos))
        return float(log_loss(y_bin, p_pos, labels=[0, 1]))

    # multiclass
    assert classes is not None
    probs = np.clip(np.asarray(preds, dtype=np.float64), 1e-15, 1.0)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return float(log_loss(np.asarray(y_true), probs, labels=classes))


def _align_probs(
    probs: np.ndarray,
    model_classes: np.ndarray,
    all_classes: np.ndarray,
) -> np.ndarray:
    """Map fold model probabilities into canonical `all_classes` column order."""
    if len(model_classes) == len(all_classes) and np.array_equal(model_classes, all_classes):
        return probs
    out = np.zeros((probs.shape[0], len(all_classes)), dtype=np.float64)
    idx_map = {c: i for i, c in enumerate(all_classes)}
    for j, c in enumerate(model_classes):
        if c in idx_map:
            out[:, idx_map[c]] = probs[:, j]
    return out


def _evaluate_split(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    problem_type: str,
    eval_metric: str,
    reg_model: Any,
    clf_model: Any,
    family: str,
    size: str,
    n_estimators: int,
    dtype: str,
    bag_folds: int,
    seed: int,
) -> dict[str, Any]:
    """Run Kumo-Tabular or TabICLv2 MLX (with optional K-fold bagging) on one TabArena outer split."""
    from mlx_tabularfm import KumoMLXClassifier, KumoMLXRegressor, TabICLMLXClassifier, TabICLMLXRegressor

    def _make_clf(fold_seed: int) -> Any:
        if family == "tabicl":
            clf = TabICLMLXClassifier(n_estimators=n_estimators, dtype=dtype, seed=fold_seed)
        else:
            clf = KumoMLXClassifier(size=size, n_estimators=n_estimators, dtype=dtype, seed=fold_seed)
        clf.model_ = clf_model
        return clf

    def _make_reg(fold_seed: int) -> Any:
        if family == "tabicl":
            reg = TabICLMLXRegressor(n_estimators=n_estimators, dtype=dtype, seed=fold_seed)
        else:
            reg = KumoMLXRegressor(size=size, n_estimators=n_estimators, dtype=dtype, seed=fold_seed)
        reg.model_ = reg_model
        return reg

    y_tr_np = y_train.to_numpy()
    y_te_np = y_test.to_numpy()
    is_clf = problem_type in ("binary", "multiclass")
    all_classes = np.unique(np.concatenate([y_tr_np, y_te_np])) if is_clf else None

    if bag_folds <= 1:
        t0 = time.perf_counter()
        if is_clf:
            clf = _make_clf(seed)
            probs = clf.fit_predict_proba(X_train, y_train, X_test)
            assert clf.classes_ is not None and all_classes is not None
            probs = _align_probs(probs, clf.classes_, all_classes)
            clf.clear()
            t_total = time.perf_counter() - t0
            err = _compute_metric_error(y_te_np, probs, problem_type, eval_metric, classes=all_classes)
        else:
            reg = _make_reg(seed)
            q_all = reg.fit_predict_all_quantiles(X_train, y_train, X_test)
            reg.clear()
            preds = np.mean(q_all, axis=-1)
            t_total = time.perf_counter() - t0
            err = _compute_metric_error(y_te_np, preds, problem_type, eval_metric)
        return {
            "metric_error": err,
            "metric_error_val": float("nan"),
            "time_train_s": t_total * 0.75,
            "time_infer_s": t_total * 0.25,
        }

    # Exact TabArena 8-fold inner bagging protocol
    if is_clf:
        # Guard against rare classes with fewer than bag_folds samples
        _, counts = np.unique(y_tr_np, return_counts=True)
        n_splits = min(bag_folds, int(counts.min()))
        if n_splits < 2:
            splitter = KFold(n_splits=bag_folds, shuffle=True, random_state=seed)
            splits = list(splitter.split(X_train))
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            splits = list(splitter.split(X_train, y_tr_np))
    else:
        splitter = KFold(n_splits=bag_folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(X_train))

    t_train_total = 0.0
    t_infer_total = 0.0
    n_test = len(X_test)
    n_train = len(X_train)

    if is_clf:
        assert all_classes is not None
        K = len(all_classes)
        test_probs_sum = np.zeros((n_test, K), dtype=np.float64)
        oof_probs = np.zeros((n_train, K), dtype=np.float64)
        for fold_i, (tr_idx, val_idx) in enumerate(splits):
            X_f_tr, y_f_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
            X_f_val = X_train.iloc[val_idx]
            clf = _make_clf(seed + fold_i)
            # Fit + predict both val and test in a single streaming pass per estimator!
            X_eval = pd.concat([X_f_val, X_test], axis=0, ignore_index=True)
            t0 = time.perf_counter()
            probs_both = clf.fit_predict_proba(X_f_tr, y_f_tr, X_eval)
            dt = time.perf_counter() - t0
            if dt >= 5.0:
                print(f"      inner fold {fold_i + 1}/{len(splits)} done ({dt:.1f}s)", flush=True)
            t_train_total += dt * 0.75
            t_infer_total += dt * 0.25
            assert clf.classes_ is not None
            probs_both = _align_probs(probs_both, clf.classes_, all_classes)
            clf.clear()
            oof_probs[val_idx] = probs_both[: len(val_idx)]
            test_probs_sum += probs_both[len(val_idx) :]

        test_probs = test_probs_sum / len(splits)
        err_test = _compute_metric_error(y_te_np, test_probs, problem_type, eval_metric, classes=all_classes)
        err_val = _compute_metric_error(y_tr_np, oof_probs, problem_type, eval_metric, classes=all_classes)
    else:
        test_pred_sum = np.zeros(n_test, dtype=np.float64)
        oof_pred = np.zeros(n_train, dtype=np.float64)
        for fold_i, (tr_idx, val_idx) in enumerate(splits):
            X_f_tr, y_f_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
            X_f_val = X_train.iloc[val_idx]
            reg = _make_reg(seed + fold_i)
            X_eval = pd.concat([X_f_val, X_test], axis=0, ignore_index=True)
            t0 = time.perf_counter()
            q_both = reg.fit_predict_all_quantiles(X_f_tr, y_f_tr, X_eval)
            reg.clear()
            dt = time.perf_counter() - t0
            if dt >= 5.0:
                print(f"      inner fold {fold_i + 1}/{len(splits)} done ({dt:.1f}s)", flush=True)
            t_train_total += dt * 0.75
            t_infer_total += dt * 0.25
            p_both = np.mean(q_both, axis=-1)
            oof_pred[val_idx] = p_both[: len(val_idx)]
            test_pred_sum += p_both[len(val_idx) :]

        test_pred = test_pred_sum / len(splits)
        err_test = _compute_metric_error(y_te_np, test_pred, problem_type, eval_metric)
        err_val = _compute_metric_error(y_tr_np, oof_pred, problem_type, eval_metric)

    return {
        "metric_error": err_test,
        "metric_error_val": err_val,
        "time_train_s": t_train_total,
        "time_infer_s": t_infer_total / len(splits),  # refit-equivalent single-model prediction time
    }


def load_checkpoint(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_checkpoint(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def compute_and_report_elo(
    ctx: TabArenaContext,
    records: list[dict[str, Any]],
    method_name: str,
    out_dir: Path,
    verbose: bool = True,
) -> pd.DataFrame | None:
    """Compute official TabArena Elo ratings + 95% CIs on the completed splits using `TabArenaContext.compare()`."""
    if not records:
        return None

    df_raw = pd.DataFrame(records)
    split_sources = df_raw["split_source"].value_counts().to_dict() if "split_source" in df_raw.columns else {}

    # TabArena LeaderboardReporter keeps custom methods cleanly when method_type == "baseline"
    keep_cols = [
        "dataset", "fold", "method", "metric_error", "time_train_s", "time_infer_s",
        "metric", "problem_type", "metric_error_val", "imputed", "impute_method",
    ]
    df_new = df_raw[[c for c in keep_cols if c in df_raw.columns]].copy()
    df_new["method_type"] = "baseline"
    df_new["method_subtype"] = np.nan
    df_new["config_type"] = np.nan
    # Use the actual method name stored in the checkpoint (supports --score-only on any file)
    actual_method = str(df_new["method"].iloc[0]) if len(df_new) > 0 else method_name
    completed_tasks = list({(r["dataset"], int(r["fold"])) for r in records})

    out_dir.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lb = ctx.compare(
            output_dir=out_dir,
            new_results=df_new,
            tasks=completed_tasks,
            plot=False,
        )

    lb_path = out_dir / "tabarena_elo_leaderboard.csv"
    lb.to_csv(lb_path)

    if verbose:
        df_disp = lb.reset_index(drop=True)
        df_disp.insert(0, "pos", np.arange(1, len(df_disp) + 1))
        cols = [
            c for c in (
                "pos", "method", "elo", "elo+", "elo-", "rank", "winrate",
                "median_time_train_s_per_1K", "median_time_infer_s_per_1K",
            )
            if c in df_disp.columns
        ]
        top = df_disp[cols].head(15)
        our_row = df_disp[df_disp["method"] == actual_method][cols]
        src_str = f" | splits={split_sources}" if split_sources else ""
        print(f"\n=== Official TabArena Elo ({len(completed_tasks)} splits across {df_new['dataset'].nunique()} datasets{src_str}) ===")
        print(top.to_string(index=False))
        if not our_row.empty and actual_method not in set(top["method"]):
            print("...")
            print(our_row.to_string(index=False))
        if not our_row.empty:
            r0 = our_row.iloc[0]
            elo_v, ep, em = float(r0["elo"]), float(r0["elo+"]), float(r0["elo-"])
            print(
                f"\n>>> {actual_method}: Elo = {elo_v:.1f} [+{ep:.1f} / -{em:.1f}] "
                f"(pos {int(r0['pos'])}/{len(df_disp)}, avg_rank={float(r0['rank']):.2f}, winrate={100*float(r0['winrate']):.1f}%)"
            )
        # If local_cv splits were used across multi-fold runs, also report seed-averaged Elo (fold-index invariant)
        if split_sources.get("local_cv", 0) > 0 and len(completed_tasks) > df_new["dataset"].nunique():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lb_avg = ctx.compare(
                    output_dir=None,
                    new_results=df_new,
                    tasks=completed_tasks,
                    average_seeds=True,
                    plot=False,
                )
            avg_disp = lb_avg.reset_index(drop=True)
            avg_disp.insert(0, "pos", np.arange(1, len(avg_disp) + 1))
            our_avg = avg_disp[avg_disp["method"] == actual_method]
            if not our_avg.empty:
                ra = our_avg.iloc[0]
                print(
                    f">>> (dataset-averaged, fold-order invariant): Elo = {float(ra['elo']):.1f} "
                    f"[+{float(ra['elo+']):.1f} / -{float(ra['elo-']):.1f}] "
                    f"(pos {int(ra['pos'])}/{len(avg_disp)}, winrate={100*float(ra['winrate']):.1f}%)"
                )
        print(f"Saved full leaderboard -> {lb_path.resolve()}\n")
    return lb


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=["kumo", "tabicl"], default="kumo", help="Model family to evaluate")
    p.add_argument("--size", choices=["small", "medium", "large"], default="small", help="Kumo size (ignored for tabicl)")
    p.add_argument("--estimators", type=int, default=None, help="Default: 8 for S/M/TabICLv2, 16 for L")
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16", help="Paper uses FP16 autocast")
    p.add_argument("--bag-folds", type=int, default=8, help="Inner bagging folds (8 = exact TabArena paper protocol; 1 = no bagging)")
    p.add_argument("--lite", action="store_true", help="Run TabArena-Lite (1 split per dataset = 51 splits total)")
    p.add_argument(
        "--max-splits-per-dataset",
        type=int,
        default=None,
        help="Optional cap on splits per dataset (e.g. 3 = 1 full 3-fold CV pass = 153 splits across 51 datasets)",
    )
    p.add_argument("--max-datasets", type=int, default=None, help="Optional cap on number of datasets (sorted smallest first)")
    p.add_argument("--max-rows", type=int, default=None, help="Optional filter: skip datasets with more than max-rows instances")
    p.add_argument("--datasets", nargs="+", default=None, help="Optional explicit list of TabArena dataset names")
    p.add_argument("--hf-repo", default=None, help="Optional Hugging Face MLX weights repo")
    p.add_argument("--results-file", default=None, help="JSONL checkpoint file path (resumable)")
    p.add_argument("--out-dir", default="mlx_tabularfm/tabarena_results", help="Output directory for leaderboards")
    p.add_argument("--score-every", type=int, default=5, help="Recompute official TabArena Elo every N datasets")
    p.add_argument("--score-only", action="store_true", help="Only compute Elo from existing --results-file")
    p.add_argument(
        "--complete-only",
        action="store_true",
        help="With --score-only, restrict scoring to datasets that have all n_folds*n_repeats splits completed",
    )
    args = p.parse_args()

    n_est = (8 if args.family == "tabicl" else DEFAULT_ESTIMATORS[args.size]) if args.estimators is None else args.estimators
    bag_tag = f"bag{args.bag_folds}" if args.bag_folds > 1 else "nobag"
    if args.family == "tabicl":
        method_name = f"TabICLv2 (MLX, E={n_est}, {args.dtype}, {bag_tag})"
        default_file = f"tabiclv2_{args.dtype}_{bag_tag}.jsonl"
    else:
        method_name = f"KumoTabular-{args.size[0].upper()} (MLX, E={n_est}, {args.dtype}, {bag_tag})"
        default_file = f"kumo_{args.size}_{args.dtype}_{bag_tag}.jsonl"
    out_dir = Path(args.out_dir)
    results_file = Path(args.results_file) if args.results_file else (out_dir / default_file)

    ctx = TabArenaContext()
    records = load_checkpoint(results_file)
    done_keys = {(r["dataset"], int(r["fold"])) for r in records}

    if args.score_only:
        score_records = records
        if args.complete_only and records:
            req_map = {
                str(r["name"]): int(r["n_folds"] * r["n_repeats"])
                for _, r in ctx.task_metadata.iterrows()
            }
            by_ds: dict[str, set[int]] = {}
            for rec in records:
                by_ds.setdefault(str(rec["dataset"]), set()).add(int(rec["fold"]))
            complete_ds = {ds for ds, folds in by_ds.items() if len(folds) >= req_map.get(ds, 1)}
            score_records = [rec for rec in records if str(rec["dataset"]) in complete_ds]
            print(f"Filtered to {len(complete_ds)} complete datasets ({len(score_records)} splits).")
        compute_and_report_elo(ctx, score_records, method_name, out_dir)
        return

    import mlx.core as mx
    from mlx_tabularfm import load_kumo_model, load_tabicl_model

    df_meta = ctx.task_metadata.sort_values("num_instances").reset_index(drop=True)
    if args.datasets:
        df_meta = df_meta[df_meta["name"].isin(args.datasets)].reset_index(drop=True)
    if args.max_rows is not None:
        df_meta = df_meta[df_meta["num_instances"] <= args.max_rows].reset_index(drop=True)
    if args.max_datasets is not None:
        df_meta = df_meta.head(args.max_datasets).reset_index(drop=True)

    def _splits_for_row(r: pd.Series) -> int:
        full_n = int(r["n_folds"] * r["n_repeats"])
        if args.lite:
            return 1
        if args.max_splits_per_dataset is not None:
            return min(full_n, int(args.max_splits_per_dataset))
        return full_n

    total_splits = sum(_splits_for_row(r) for _, r in df_meta.iterrows())
    print(
        f"TabArena MLX Benchmark | Model: {method_name} | Device: {mx.default_device()}\n"
        f"Datasets: {len(df_meta)} | Target splits: {total_splits} | Already cached: {len(done_keys)} | "
        f"Checkpoint: {results_file}"
    )

    if args.family == "tabicl":
        print(f"Loading Inria TabICLv2 classifier & regressor weights ({args.dtype})...")
        clf_model = load_tabicl_model(task="classification", dtype=args.dtype, hf_repo=args.hf_repo)
        reg_model = load_tabicl_model(task="regression", dtype=args.dtype, hf_repo=args.hf_repo)
    else:
        print(f"Loading NVIDIA Kumo-Tabular-{args.size.upper()} classifier & regressor weights ({args.dtype})...")
        clf_model = load_kumo_model(task="classification", size=args.size, dtype=args.dtype, hf_repo=args.hf_repo)
        reg_model = load_kumo_model(task="regression", size=args.size, dtype=args.dtype, hf_repo=args.hf_repo)
    print("Weights ready on Apple Silicon Metal GPU!\n")

    t_start = time.perf_counter()
    splits_run_now = 0

    for ds_idx, meta_row in df_meta.iterrows():
        ds_name = str(meta_row["name"])
        tid = int(meta_row["tid"])
        problem_type = str(meta_row["problem_type"])
        eval_metric = str(meta_row["eval_metric"])
        n_splits_ds = _splits_for_row(meta_row)
        pending_folds = [f for f in range(n_splits_ds) if (ds_name, f) not in done_keys]

        if not pending_folds:
            print(f"[{ds_idx + 1:2d}/{len(df_meta)}] {ds_name:42s} (n={int(meta_row['num_instances']):6d}) -> all {n_splits_ds} splits cached")
            continue

        print(
            f"[{ds_idx + 1:2d}/{len(df_meta)}] {ds_name:42s} | {problem_type:10s} | n={int(meta_row['num_instances']):6d}, "
            f"p={int(meta_row['n_features']):4d} | running {len(pending_folds)}/{n_splits_ds} splits..."
        )
        X_all, y_all, split_indices_list, split_src = _load_tabarena_dataset_splits(
            tid=tid,
            problem_type=problem_type,
            n_folds=int(meta_row["n_folds"]),
            n_repeats=int(meta_row["n_repeats"]),
        )

        ds_errors: list[float] = []
        for split_idx in pending_folds:
            tr_idx, te_idx = split_indices_list[split_idx]
            X_tr = X_all.iloc[tr_idx].reset_index(drop=True)
            y_tr = y_all.iloc[tr_idx].reset_index(drop=True)
            X_te = X_all.iloc[te_idx].reset_index(drop=True)
            y_te = y_all.iloc[te_idx].reset_index(drop=True)

            res = _evaluate_split(
                X_train=X_tr,
                y_train=y_tr,
                X_test=X_te,
                y_test=y_te,
                problem_type=problem_type,
                eval_metric=eval_metric,
                reg_model=reg_model,
                clf_model=clf_model,
                family=args.family,
                size=args.size,
                n_estimators=n_est,
                dtype=args.dtype,
                bag_folds=args.bag_folds,
                seed=split_idx,
            )

            record = {
                "dataset": ds_name,
                "fold": int(split_idx),
                "method": method_name,
                "metric_error": float(res["metric_error"]),
                "time_train_s": float(res["time_train_s"]),
                "time_infer_s": float(res["time_infer_s"]),
                "metric": eval_metric,
                "problem_type": problem_type,
                "metric_error_val": None if math.isnan(res["metric_error_val"]) else float(res["metric_error_val"]),
                "imputed": False,
                "impute_method": None,
                "method_type": "baseline",
                "method_subtype": None,
                "config_type": None,
                "split_source": split_src,
            }
            append_checkpoint(results_file, record)
            records.append(record)
            done_keys.add((ds_name, int(split_idx)))
            ds_errors.append(record["metric_error"])
            splits_run_now += 1

            print(
                f"    split {split_idx:2d}/{n_splits_ds - 1:2d} | {eval_metric}_err={record['metric_error']:.5f} | "
                f"train={record['time_train_s']:.2f}s | infer={record['time_infer_s']:.2f}s"
            )
            mx.clear_cache()
            gc.collect()

        elapsed = time.perf_counter() - t_start
        print(
            f"  -> {ds_name} mean {eval_metric}_err={np.mean(ds_errors):.5f} | "
            f"total done: {len(done_keys)}/{total_splits} splits ({elapsed / 60:.1f} min elapsed)"
        )

        if (ds_idx + 1) % args.score_every == 0:
            compute_and_report_elo(ctx, records, method_name, out_dir, verbose=True)

    # Final full leaderboard computation
    compute_and_report_elo(ctx, records, method_name, out_dir, verbose=True)


if __name__ == "__main__":
    main()
