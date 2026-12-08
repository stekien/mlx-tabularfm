# SPDX-License-Identifier: Apache-2.0
"""Executable CLI for mlx-tabularfm (Apple Silicon MLX Tabular Foundation Models).

Examples:
    mlx-tabularfm list
    mlx-tabularfm local
    mlx-tabularfm download kumo-medium --update
    mlx-tabularfm demo --model kumo-medium --task regression --estimators 8
    mlx-tabularfm benchmark --model kumo-small --estimators 8
    mlx-tabularfm convert --family kumo --in-pt regressor.pt --out-safetensors regressor.safetensors --dtype float16
    mlx-tabularfm predict --model kumo-medium --train train.csv --test test.csv --target y --out preds.csv
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import __version__
from .core.storage import download_model, list_local_models
from .estimators import DEFAULT_MODEL, TabularFM, TabularFMClassifier, TabularFMRegressor
from .registry import describe_models, get_converter, get_model_spec


def _synthetic_regression(n_train: int, n_test: int, n_features: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n_train + n_test, n_features))
    y_clean = (
        10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
        + 20.0 * (X[:, 2] - 0.5) ** 2
        + 10.0 * X[:, 3]
        + 5.0 * X[:, 4]
    )
    y = y_clean + rng.normal(0.0, 0.5, size=len(X))
    return X[:n_train], y[:n_train], X[n_train:], y_clean[n_train:]


def _cmd_list(args: argparse.Namespace) -> None:
    specs = describe_models()
    if args.family:
        specs = [s for s in specs if s.family == args.family.lower()]
    local_entries = list_local_models(family=args.family, cache_dir=args.cache_dir)
    cached_by_model: dict[str, list[str]] = {}
    for entry in local_entries:
        if entry.available:
            short_t = "clf" if entry.task == "classification" else "reg"
            cached_by_model.setdefault(entry.model, []).append(short_t)

    print(
        f"{'Model':14s} | {'Family':8s} | {'Params':>7s} | {'Tasks':17s} | "
        f"{'Local':17s} | {'Code Lic':10s} | {'Weight Lic':11s} | Upstream"
    )
    print("-" * 118)
    for s in specs:
        p_str = f"{s.params_millions:.1f}M" if s.params_millions is not None else "—"
        t_str = ",".join(s.tasks)
        have = cached_by_model.get(s.name, [])
        loc_str = f"cached ({','.join(have)})" if have else "not downloaded"
        print(
            f"{s.name:14s} | {s.family:8s} | {p_str:>7s} | {t_str:17s} | "
            f"{loc_str:17s} | {s.code_license:10s} | {s.weight_license:11s} | {s.upstream_repo}"
        )


def _cmd_local(args: argparse.Namespace) -> None:
    entries = list_local_models(
        family=args.family,
        dtype=args.dtype,
        cache_dir=args.cache_dir,
        hf_repo=args.hf_repo,
        only_available=args.only_cached,
    )
    print(f"{'Model':14s} | {'Task':14s} | {'Status':14s} | {'Size':>9s} | {'Source':11s} | Path")
    print("-" * 108)
    total_mb = 0.0
    n_cached = 0
    for e in entries:
        if e.available:
            n_cached += 1
            size_str = f"{e.size_mb:.1f} MiB" if e.size_mb is not None else "—"
            total_mb += e.size_mb or 0.0
            print(
                f"{e.model:14s} | {e.task:14s} | {'cached':14s} | {size_str:>9s} | "
                f"{(e.source or '—'):11s} | {e.path}"
            )
        else:
            print(f"{e.model:14s} | {e.task:14s} | {'not downloaded':14s} | {'—':>9s} | {'—':11s} | —")
    print("-" * 108)
    print(f"Locally cached checkpoints: {n_cached}/{len(entries)} ({total_mb:.1f} MiB total)")


def _cmd_download(args: argparse.Namespace) -> None:
    action = "Updating from Hugging Face" if args.update else "Ensuring local weights"
    print(f"{action}: model={args.model}, task={args.task}, dtype={args.dtype}")
    paths = download_model(
        args.model,
        task=args.task,
        dtype=args.dtype,
        update=args.update,
        cache_dir=args.cache_dir,
        hf_repo=args.hf_repo,
    )
    for task_name, p in paths.items():
        mb = p.stat().st_size / (1024 ** 2)
        print(f"  [{task_name:14s}] {p} ({mb:.1f} MiB)")


def _cmd_demo(args: argparse.Namespace) -> None:
    spec = get_model_spec(args.model)
    print(
        f"Device: {mx.default_device()} | Model: {spec.name} | Task: {args.task} | "
        f"Estimators: {args.estimators} | Dtype: {args.dtype} | Quantize: {args.quantize}"
    )

    if args.task == "regression":
        X_tr, y_tr, X_te, y_te = _synthetic_regression(args.n_train, args.n_test, seed=args.seed)
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        reg = TabularFMRegressor(
            model=spec.name,
            n_estimators=args.estimators,
            dtype=args.dtype,
            quantize=args.quantize,
            weights=args.weights,
            hf_repo=args.hf_repo,
            local_files_only=args.local_only,
            seed=args.seed,
        ).fit(X_tr, y_tr)
        t_fit = time.perf_counter() - t0

        t1 = time.perf_counter()
        q = reg.predict_quantiles(X_te, (0.05, 0.50, 0.95))
        y_hat = reg.predict(X_te)
        t_pred = time.perf_counter() - t1

        rmse = float(np.sqrt(np.mean((y_hat - y_te) ** 2)))
        r2 = float(1.0 - np.sum((y_hat - y_te) ** 2) / np.sum((y_te - np.mean(y_te)) ** 2))
        cov90 = float(np.mean((y_te >= q[:, 0]) & (y_te <= q[:, 2])))
        peak_mb = mx.get_peak_memory() / (1024 ** 2)
        print(f"Fit (KV cache): {t_fit:.2f}s | Predict ({len(X_te)} rows): {t_pred:.3f}s | Peak MLX mem: {peak_mb:.1f} MiB")
        print(f"RMSE: {rmse:.4f} | R²: {r2:.4f} | 90% interval coverage: {100 * cov90:.1f}%")
    else:
        rng = np.random.default_rng(args.seed)
        X = rng.normal(0.0, 1.0, size=(args.n_train + args.n_test, 6))
        logits = np.column_stack(
            [
                X[:, 0] + X[:, 1] ** 2,
                -X[:, 0] + X[:, 2],
                X[:, 1] * X[:, 2] - X[:, 3],
                X[:, 4] - X[:, 5] ** 2,
            ]
        )
        y = np.argmax(logits, axis=1)
        X_tr, X_te = X[: args.n_train], X[args.n_train :]
        y_tr, y_te = y[: args.n_train], y[args.n_train :]

        mx.reset_peak_memory()
        t0 = time.perf_counter()
        clf = TabularFMClassifier(
            model=spec.name,
            n_estimators=args.estimators,
            dtype=args.dtype,
            quantize=args.quantize,
            weights=args.weights,
            hf_repo=args.hf_repo,
            local_files_only=args.local_only,
            seed=args.seed,
        ).fit(X_tr, y_tr)
        t_fit = time.perf_counter() - t0

        t1 = time.perf_counter()
        probs = clf.predict_proba(X_te)
        assert clf.classes_ is not None
        preds = clf.classes_[np.argmax(probs, axis=-1)]
        t_pred = time.perf_counter() - t1

        acc = float(np.mean(preds == y_te))
        nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(y_te)), y_te], 1e-12, 1.0))))
        peak_mb = mx.get_peak_memory() / (1024 ** 2)
        print(f"Fit (KV cache): {t_fit:.2f}s | Predict ({len(X_te)} rows): {t_pred:.3f}s | Peak MLX mem: {peak_mb:.1f} MiB")
        print(f"Accuracy: {100 * acc:.2f}% | Log-loss: {nll:.4f}")


def _cmd_benchmark(args: argparse.Namespace) -> None:
    spec = get_model_spec(args.model)
    X_tr, y_tr, X_te, y_te = _synthetic_regression(args.n_train, args.n_test, n_features=args.n_features, seed=0)
    print(
        f"Benchmarking {spec.name} on {mx.default_device()} | "
        f"n_train={args.n_train}, n_test={args.n_test}, features={args.n_features}, E={args.estimators}"
    )
    print(f"{'Configuration':32s} | {'Fit (s)':>8s} | {'Pred (s)':>8s} | {'Peak MiB':>9s} | {'R²':>7s} | {'RMSE':>7s}")
    print("-" * 86)

    configs = [
        ("fp32, sequential (bs=1)", "float32", None, 1),
        ("fp32, batched (bs=all)", "float32", None, None),
        ("fp16, batched (bs=all)", "float16", None, None),
        ("bf16, batched (bs=all)", "bfloat16", None, None),
        ("fp16 + int8, batched (bs=all)", "float16", "int8", None),
        ("fp16 + int4, batched (bs=all)", "float16", "int4", None),
    ]
    for label, dt, q, bs in configs:
        reg = TabularFMRegressor(
            model=spec.name,
            n_estimators=args.estimators,
            dtype=dt,
            quantize=q,
            weights=args.weights,
            hf_repo=args.hf_repo,
            seed=0,
            backend_kwargs={"estimator_batch_size": bs},
        )
        _ = reg.fit(X_tr, y_tr).predict(X_te)
        reg.clear()
        mx.clear_cache()
        mx.reset_peak_memory()

        t0 = time.perf_counter()
        reg.fit(X_tr, y_tr)
        t_fit = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_hat = reg.predict(X_te)
        t_pred = time.perf_counter() - t1

        peak_mb = mx.get_peak_memory() / (1024 ** 2)
        rmse = float(np.sqrt(np.mean((y_hat - y_te) ** 2)))
        r2 = float(1.0 - np.sum((y_hat - y_te) ** 2) / np.sum((y_te - np.mean(y_te)) ** 2))
        print(f"{label:32s} | {t_fit:8.3f} | {t_pred:8.3f} | {peak_mb:9.1f} | {r2:7.4f} | {rmse:7.4f}")


def _cmd_convert(args: argparse.Namespace) -> None:
    converter = get_converter(args.family)
    out = converter(
        args.in_pt,
        args.out_safetensors,
        dtype=args.dtype,
        remap_for_mlx=not args.keep_pt_keys,
    )
    size_mb = out.stat().st_size / (1024 ** 2)
    print(f"Converted [{args.family}] {args.in_pt} -> {out.resolve()} ({size_mb:.1f} MiB, dtype={args.dtype})")


def _load_csv_numeric_or_object(
    path: Path,
    target_col: str | None = None,
    feature_cols: list[str] | None = None,
):
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if not rows or reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {path}")
        if target_col is not None and target_col not in reader.fieldnames:
            raise ValueError(f"Target column {target_col!r} not found in {path}; available: {reader.fieldnames}")
        if feature_cols is not None:
            missing = [c for c in feature_cols if c not in reader.fieldnames]
            if missing:
                raise ValueError(f"Missing feature columns in {path}: {missing}")
            cols = list(feature_cols)
        else:
            cols = [c for c in reader.fieldnames if c != target_col]
    X_cols = []
    cat_idx = []
    for idx, c in enumerate(cols):
        vals = [r[c] for r in rows]
        try:
            X_cols.append([float(v) if v != "" else float("nan") for v in vals])
        except ValueError:
            X_cols.append(vals)
            cat_idx.append(idx)
    X = np.empty((len(rows), len(cols)), dtype=object)
    for j, col in enumerate(X_cols):
        X[:, j] = col
    y = None
    if target_col is not None:
        raw_y = [r[target_col] for r in rows]
        try:
            y = np.array([float(v) for v in raw_y], dtype=np.float64)
        except ValueError:
            y = np.array(raw_y, dtype=object)
    return X, y, cat_idx, cols


def _cmd_predict(args: argparse.Namespace) -> None:
    X_tr, y_tr, cat_idx, feature_cols = _load_csv_numeric_or_object(Path(args.train), target_col=args.target)
    X_te, _, _, _ = _load_csv_numeric_or_object(Path(args.test), target_col=None, feature_cols=feature_cols)
    assert y_tr is not None

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fm = TabularFM(
        model=args.model,
        task=args.task,
        n_estimators=args.estimators,
        dtype=args.dtype,
        quantize=args.quantize,
        weights=args.weights,
        hf_repo=args.hf_repo,
        local_files_only=args.local_only,
    ).fit(X_tr, y_tr, categorical_features=cat_idx)

    if fm.active_task_ == "regression":
        mean = fm.predict(X_te)
        q = fm.predict_quantiles(X_te, (0.05, 0.50, 0.95))
        with out_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pred_mean", "q05", "q50", "q95"])
            for i in range(len(mean)):
                w.writerow([f"{mean[i]:.6g}", f"{q[i, 0]:.6g}", f"{q[i, 1]:.6g}", f"{q[i, 2]:.6g}"])
    else:
        probs = fm.predict_proba(X_te)
        assert fm.classes_ is not None
        classes = fm.classes_
        preds = classes[np.argmax(probs, axis=-1)]
        with out_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pred_class", *[f"prob_{c}" for c in classes]])
            for i in range(len(preds)):
                w.writerow([preds[i], *[f"{p:.6g}" for p in probs[i]]])
    print(f"Saved {len(X_te)} predictions ({fm.active_task_}, model={args.model}) -> {out_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mlx-tabularfm",
        description="Apple Silicon MLX runtime for commercially usable Tabular Foundation Models",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List all registered commercially usable models and their local cache status")
    p_list.add_argument("--family", default=None, help="Optional model family filter (e.g. 'kumo', 'tabicl')")
    p_list.add_argument("--cache-dir", default=None, help="Optional custom local cache directory")
    p_list.set_defaults(func=_cmd_list)

    p_local = sub.add_parser("local", aliases=["cache"], help="Inspect locally cached model weights, sizes, and paths")
    p_local.add_argument("--family", default=None, help="Optional model family filter")
    p_local.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    p_local.add_argument("--hf-repo", default=None, help="Optional custom Hugging Face MLX repo")
    p_local.add_argument("--cache-dir", default=None, help="Optional custom local cache directory")
    p_local.add_argument("--only-cached", action="store_true", help="Show only models currently present on disk")
    p_local.set_defaults(func=_cmd_local)

    p_dl = sub.add_parser("download", help="Download a model locally or refresh it from Hugging Face (--update)")
    p_dl.add_argument("model", help="Registered model name (see `mlx-tabularfm list`)")
    p_dl.add_argument("--task", choices=["all", "regression", "classification"], default="all")
    p_dl.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    p_dl.add_argument("--update", action="store_true", help="Force re-download from Hugging Face even if cached locally")
    p_dl.add_argument("--hf-repo", default=None, help="Optional custom Hugging Face MLX repo")
    p_dl.add_argument("--cache-dir", default=None, help="Optional custom local cache directory")
    p_dl.set_defaults(func=_cmd_download)

    p_demo = sub.add_parser("demo", help="Run a quick synthetic tabular benchmark on Apple Silicon MLX")
    p_demo.add_argument("--model", default="kumo-small", help="Registered model name (see `mlx-tabularfm list`)")
    p_demo.add_argument("--task", choices=["regression", "classification"], default="regression")
    p_demo.add_argument("--estimators", type=int, default=8)
    p_demo.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    p_demo.add_argument("--quantize", choices=[None, "int8", "int4"], default=None)
    p_demo.add_argument("--n-train", type=int, default=200)
    p_demo.add_argument("--n-test", type=int, default=100)
    p_demo.add_argument("--weights", default=None)
    p_demo.add_argument("--hf-repo", default=None)
    p_demo.add_argument("--local-only", action="store_true", help="Use locally cached weights only (forbid network downloads)")
    p_demo.add_argument("--seed", type=int, default=0)
    p_demo.set_defaults(func=_cmd_demo)

    p_bench = sub.add_parser("benchmark", help="Benchmark MLX precisions & quantization (fp32/fp16/bf16/int8/int4)")
    p_bench.add_argument("--model", default="kumo-small")
    p_bench.add_argument("--estimators", type=int, default=8)
    p_bench.add_argument("--n-train", type=int, default=512)
    p_bench.add_argument("--n-test", type=int, default=256)
    p_bench.add_argument("--n-features", type=int, default=16)
    p_bench.add_argument("--weights", default=None)
    p_bench.add_argument("--hf-repo", default=None)
    p_bench.set_defaults(func=_cmd_benchmark)

    p_conv = sub.add_parser("convert", help="Convert an upstream .pt checkpoint to MLX .safetensors")
    p_conv.add_argument("--family", default="kumo", help="Model family converter (default: kumo)")
    p_conv.add_argument("--in-pt", required=True)
    p_conv.add_argument("--out-safetensors", required=True)
    p_conv.add_argument("--dtype", choices=["float16", "bfloat16", "float32", "keep"], default="float16")
    p_conv.add_argument("--keep-pt-keys", action="store_true", help="Keep original PyTorch key names instead of MLX keys")
    p_conv.set_defaults(func=_cmd_convert)

    p_pred = sub.add_parser("predict", help="Fit on a CSV training file and predict on a CSV test file")
    p_pred.add_argument("--model", default=DEFAULT_MODEL)
    p_pred.add_argument("--train", required=True)
    p_pred.add_argument("--test", required=True)
    p_pred.add_argument("--target", required=True)
    p_pred.add_argument("--task", choices=["auto", "regression", "classification"], default="auto")
    p_pred.add_argument("--estimators", type=int, default=8)
    p_pred.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    p_pred.add_argument("--quantize", choices=[None, "int8", "int4"], default=None)
    p_pred.add_argument("--weights", default=None)
    p_pred.add_argument("--hf-repo", default=None)
    p_pred.add_argument("--local-only", action="store_true", help="Use locally cached weights only (forbid network downloads)")
    p_pred.add_argument("--out", required=True)
    p_pred.set_defaults(func=_cmd_predict)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
