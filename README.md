# `mlx-tabularfm` — Tabular Foundation Models on Apple Silicon (MLX)

> Local development on a Mac remains part of the daily workflow for many statisticians, data scientists, and ML engineers. `mlx-tabularfm` brings commercially usable Tabular Foundation Models natively to Apple Silicon via MLX (with zero PyTorch required): because these models run fast on typical tabular dataset sizes, they serve as a practical tool for engineers and an easy-to-use statistical modeling option for anyone who wants one in their local workflow — with full predictive quantile distributions, prediction intervals, and a plugin architecture for adding new models.

## Supported Models

| Model ID | Family | Params (Reg / Clf) | Tasks | Code License | Weight License | MLX HF Weights |
|---|---|---:|---|---|---|---|
| **`kumo-small`** | NVIDIA Kumo-Tabular | 28.5M / 27.5M (~56 MB) | Clf + Reg | Apache-2.0 | OpenMDW-1.1 | [`stekien/Kumo-Tabular-mlx`](https://huggingface.co/stekien/Kumo-Tabular-mlx) |
| **`kumo-medium`** *(default)* | NVIDIA Kumo-Tabular | 62.5M / 61.5M (~125 MB) | Clf + Reg | Apache-2.0 | OpenMDW-1.1 | [`stekien/Kumo-Tabular-mlx`](https://huggingface.co/stekien/Kumo-Tabular-mlx) |
| **`kumo-large`** | NVIDIA Kumo-Tabular | 215.7M / 213.7M (~430 MB) | Clf + Reg | Apache-2.0 | OpenMDW-1.1 | [`stekien/Kumo-Tabular-mlx`](https://huggingface.co/stekien/Kumo-Tabular-mlx) |
| **`tabicl-v2`** | Inria Soda TabICLv2 | 28.5M / 27.5M (~56 MB) | Clf + Reg | BSD-3-Clause | BSD-3-Clause | [`stekien/TabICLv2-mlx`](https://huggingface.co/stekien/TabICLv2-mlx) |

*(Unofficial community Apple Silicon MLX ports of [nvidia/Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular) and [jingang/TabICL](https://huggingface.co/jingang/TabICL); not affiliated with or endorsed by NVIDIA Corporation, Kumo.ai, or Inria. Want to add Mitra, TabDPT, or another commercially usable TFM? See [CONTRIBUTING.md](CONTRIBUTING.md)!)*

---

## Why `mlx-tabularfm`?

- **Zero PyTorch at inference time:** Core dependencies are just `mlx`, `numpy`, `scipy`, `safetensors`, and `huggingface_hub`. (PyTorch is only needed if converting raw upstream `.pt` checkpoints.)
- **100% commercially usable registry:** Every registered model enforces commercial-friendly SPDX/open-weight licenses for both code and weights (`register_model()` rejects non-commercial models automatically).
- **Drop-in scikit-learn & DataFrame ergonomics:** Accepts **pandas DataFrames (2.x & 3.x)**, **Polars DataFrames**, **NumPy arrays**, and Python lists — handling missing values (`NaN`/`None`/`pd.NA`), strings, booleans, and datetimes automatically, and plugs directly into `sklearn.pipeline.Pipeline` and `cross_val_score`.
- **Deep Apple Silicon Metal optimizations:**
  - Algebraically factored `CellEmbedding` (1–2 coalesced Metal GEMMs) + row/column activation chunking (bounds peak RAM on `76K × 170` `APSFailure` from >90 GB swap stall to **11.98 GB** S / **18.29 GB** M / **18.37 GB** L).
  - Native Metal **GQA SDPA** without KV repetition (`4×`–`8×` less KV cache bandwidth on Medium/Large) + zero-transpose contiguous SDPA-native KV cache.
  - `mx.compile` fused `CellEmbedding`, Pre-RMSNorm + MLP + residual, and full ICL record/replay layers, `mx.fast.rms_norm`, and `mx.fast.rope`.
  - **Metal GPU quantile post-processing** (`mx.sort` + 20% trimmed mean + mean/median reduction directly on GPU — `16,000×` less host RAM and up to `2.1×` faster regression prediction), **`mx.async_eval` pipelining** (overlapping CPU query prep with GPU KV build in one-shot `fit_predict()` plus query-chunk double-buffering), and cache+RAM-aware auto batching.
  - Native **`float16`** (default, zero-cast loading, fastest across M1–M5), **`bfloat16`**, **`float32`** exact parity, plus **`int8`** (essentially lossless, up to `2.3×` less peak RAM on Large!) and **`int4`** weight quantization.

---

## Verified Benchmarks (Apple M5 Pro · 48 GB Unified Memory)

![mlx-tabularfm TabArena Elo vs. Inference and Training Speed Pareto Frontier](https://raw.githubusercontent.com/stekien/mlx-tabularfm/main/assets/tabarena_pareto.png)

### 1. Official TabArena Elo Reproduction (51 Curated Datasets × 8-Fold Bagging)

Scored on **December 7–14, 2026** against the official `tabarena==0.1.0` snapshot (`average_seeds=True`, `RF (default) = 1000`, zero NaNs, zero imputed splits) with all 84 reference methods (**88 methods total**):

| Pos | Method | Elo (95% CI) | Win Rate | `#1` Datasets | Train s / 1K | Infer s / 1K |
|---:|---|---:|---:|---:|---:|---:|
| **1** | **`KumoTabular-L (MLX, E=8, fp16, bag8)`** | **1978.0 (+212.0 / -142.0)** | **94.0%** | **21** | **5.60s** | **0.47s** |
| 2 | `TabFM+` | 1935.9 (+156.5 / -111.1) | 92.8% | 8 | 20.04s | 7.63s |
| 3 | `AutoGluon 1.6 (noncommercial, 4h)` | 1926.9 (+120.6 / -67.3) | 92.5% | 2 | 14.16s | 0.83s |
| **4** | **`KumoTabular-M (MLX, E=8, fp16, bag8)`** | **1920.1 (+169.7 / -121.0)** | **92.2%** | **2** | **3.75s** | **0.36s** |
| 5 | `TABFM (default)` | 1912.8 (+145.6 / -114.7) | 92.0% | 7 | 38.99s | 6.99s |
| 6 | `AutoGluon 1.6 (extreme, 4h)` | 1866.1 (+99.2 / -49.9) | 90.3% | 1 | 11.69s | 0.60s |
| 7 | `TA-EXAONE-TABULAR (default)` | 1851.4 (+78.0 / -64.7) | 89.7% | 3 | 5.47s | 0.62s |
| **8** | **`KumoTabular-S (MLX, E=8, fp16, bag8)`** | **1791.2 (+127.3 / -111.9)** | **87.0%** | **0** | **2.16s** | **0.19s** |
| 9 | `TA-TABPFN-3 (default)` | 1739.1 (+85.5 / -63.6) | 84.4% | 0 | 3.74s | 0.40s |
| 12 | `TABICLV2 (default)` *(cloud GPU ref)* | 1655.8 (+72.1 / -67.9) | 79.4% | 1 | 2.08s | 0.15s |
| **15** | **`TabICLv2 (MLX, E=8, fp16, bag8)`** | **1586.7 (+87.4 / -78.1)** | **74.5%** | **0** | **1.89s** | **0.16s** |

- **Joint 153-split (`51 × 3-fold CV`) comparison above:** `KumoTabular-L (MLX)` (`11.43h` on M5 Pro) takes **`#1 / 88` overall** (`#1 / 85` standalone at `Elo 1959.2`, `22 / 51` `#1` dataset finishes) and ranks **`#1` on Regression (`2604.7`), Multiclass (`2049.3`), Medium (`2144.3`), and Large `n ≥ 25K` (`2423.2`)** tables. Scaling `S → M → L` is cleanly monotonic (`1791.2 → 1920.1 → 1978.0`), with `Kumo-L` beating `Kumo-M` on **`43 / 51` datasets (`84.3%`, Wilcoxon $p = 1.06 \times 10^{-5}$)** and `Kumo-S` on **`48 / 51` (`94.1%`)**.
- **Full 816-split `KumoTabular-S (MLX)` reproduction (`11.43h` on M5 Pro):** Ranks **`#4 / 85` (`Elo 1927.1`, `92.6%` win rate)** ahead of `AutoGluon 1.6 (extreme, 4h)` (`1914.3`) and `EXAONE-Tabular` (`1905.5`).
- **Full 816-split `TabICLv2 (MLX)` reproduction (`13.26h` on M5 Pro, `0` NaNs / `0` imputed):** Ranks **`#11 / 85` (`Elo 1644.9 [+98.3 / -70.8]`, `79.7%` win rate)** — matching the official PyTorch GPU `TABICLV2 (default)` reference (`1678.8`, `81.2%`) well within its 95% CI (`+0.23%` median relative error across all 51 datasets) and beating `REALTABPFN-V2.5 (tuned)`, `RealMLP_GPU`, `AutoGluon 1.4 (4h)`, and all tuned GBDTs. *(Note: `nvidia/Kumo-Tabular` is not yet part of `tabarena==0.1.0`'s pre-packaged 84-method reference snapshot.)*

### 2. End-to-End Runtime & Parity: `mlx-tabularfm` (Metal GPU) vs Official PyTorch (CPU & MPS)

Full `fit` + `predict` (including preprocessing & KV caching) on mixed numerical + categorical + missing-value tables:

| Model | Workload | `E` | Official PyTorch CPU | Official PyTorch MPS | `mlx-tabularfm` (`fp16`) | **vs CPU** | **vs MPS** | Peak RAM | Corr vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`kumo-small`** | Reg `2K × 30` (mixed) | 8 | 7.01s | — *(MPS unsupported)* | **0.77s** | **9.1×** | — | 2.22 GB | `0.9971` |
| **`kumo-small`** | Clf `10K × 20` (`n_te=2K`) | 8 | 48.28s | — *(MPS unsupported)* | **2.85s** | **17.0×** | — | 4.32 GB | `0.9992` |
| **`kumo-medium`** | Reg `500 × 10` | 8 | 6.24s | — *(MPS unsupported)* | **0.19s** | **32.5×** | — | 2.40 GB | `0.9996` |
| **`kumo-medium`** | Clf `10K × 20` (`n_te=2K`) | 8 | 131.89s | — *(MPS unsupported)* | **5.76s** | **22.9×** | — | 8.11 GB | `0.9994` |
| **`kumo-large`** | Reg `500 × 10` | 16 | 19.57s | — *(MPS unsupported)* | **0.50s** | **38.8×** | — | 6.29 GB | `0.9998` |
| **`kumo-large`** | Clf `10K × 20` (`n_te=2K`) | 8 | 222.30s | — *(MPS unsupported)* | **8.54s** | **26.0×** | — | 16.10 GB *(7.2 GB `int8`)* | `0.9996` |
| **`tabicl-v2`** | Reg `500 × 10` (`n_te=250`) | 8 | 1.42s | 0.90s | **0.08s** | **17.7×** | **11.2×** | 1.36 GB | `0.99987` |
| **`tabicl-v2`** | Reg `2K × 30` (mixed) | 8 | 7.14s | 2.03s | **0.52s** | **13.7×** | **3.9×** | 2.01 GB | `0.99991` |
| **`tabicl-v2`** | Wide Clf `2K × 200` | 8 | 20.33s | 150.75s | **3.30s** | **6.2×** | **45.7×** | 3.66 GB | `0.99988` |
| **`tabicl-v2`** | Reg `10K × 20` (`n_te=2K`) | 8 | 39.41s | 8.05s | **2.32s** | **17.0×** | **3.5×** | 3.55 GB | `0.99939` |
| **`tabicl-v2`** | Clf `10K × 20` (`n_te=2K`) | 8 | 40.85s | 8.63s | **2.21s** | **18.4×** | **3.9×** | 3.48 GB | `0.99997` |

*(Full methodology, theoretical justifications, quantization experiments, large-table stress tests, and TabArena results are documented in [CONVERSION_AND_BENCHMARK_REPORT.md](CONVERSION_AND_BENCHMARK_REPORT.md). Contributors and AI coding agents porting new TFMs should read [CONVERSION_AND_BENCHMARK_REPORT_LLM_guide.md](CONVERSION_AND_BENCHMARK_REPORT_LLM_guide.md).)*

---

## Installation

```bash
pip install mlx-tabularfm

# Optional: only needed once if converting raw PyTorch .pt checkpoints yourself
pip install "mlx-tabularfm[convert]"
```

## Quickstart

### Unified Multi-Model API

```python
from mlx_tabularfm import TabularFM, TabularFMClassifier, TabularFMRegressor, list_models

print(list_models())
# ['kumo-small', 'kumo-medium', 'kumo-large', 'tabicl-v2']

# Auto-detects regression vs classification; works with pandas, Polars, or NumPy
model = TabularFM("kumo-medium")  # or "tabicl-v2", "kumo-small", "kumo-large"
y_pred = model.fit_predict(X_train, y_train, X_test)

# Regression quantiles & prediction intervals (from Kumo's 999 predicted quantiles)
reg = TabularFMRegressor("kumo-medium", quantize="int8").fit(X_train, y_train)
lo, hi = reg.predict_interval(X_test, coverage=0.90)

# Classification (supports arbitrary >10 classes automatically via pure MLX ECOC)
clf = TabularFMClassifier("kumo-large", dtype="float16").fit(X_train, y_train)
probs = clf.predict_proba(X_test)
```

### CLI & Hugging Face `Kumo-Tabular-mlx` Export

```bash
# List all registered commercially usable models & whether they are cached locally
mlx-tabularfm list

# Inspect locally stored weights, sizes, and exact paths on disk (zero network calls)
mlx-tabularfm local

# Pre-download a model locally, or refresh it from Hugging Face with --update
mlx-tabularfm download kumo-medium
mlx-tabularfm download kumo-medium --update

# Quick synthetic demo on Metal GPU (use --local-only to forbid any network download)
mlx-tabularfm demo --model kumo-medium --task regression --estimators 8 --local-only

# Benchmark fp32 / fp16 / bf16 / int8 / int4 on your Mac
mlx-tabularfm benchmark --model kumo-small --estimators 8

# CSV-to-CSV tabular inference (auto-detects task & categorical columns)
mlx-tabularfm predict --model kumo-medium --train train.csv --test test.csv --target y --out preds.csv

# Export all 6 official nvidia/Kumo-Tabular checkpoints into a verified HF folder (with SHA256SUMS.txt)
python scripts/export_hf_bundle.py --family kumo --out-dir /tmp/hf_kumo_bundle --dtype float16
hf upload stekien/Kumo-Tabular-mlx /tmp/hf_kumo_bundle . --repo-type model
```

By default, `mlx-tabularfm` pulls SHA-256-verified native `float16` `.safetensors` directly from `stekien/Kumo-Tabular-mlx` and `stekien/TabICLv2-mlx` with zero PyTorch installed. To override with your own mirror:

```bash
export MLX_TABULARFM_KUMO_REPO="stekien/Kumo-Tabular-mlx"
export MLX_TABULARFM_TABICL_REPO="stekien/TabICLv2-mlx"
```

## Contributing a New Model

We welcome PRs adding any commercially usable Tabular Foundation Model (Apache-2.0, MIT, BSD, OpenMDW-1.1, etc.) — see [CONTRIBUTING.md](CONTRIBUTING.md) for the plugin protocol and conformance test suite.

## Licenses & Attribution

- **`mlx-tabularfm` Code:** Apache License 2.0 ([LICENSE](LICENSE)) with full third-party notices in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) (NVIDIA `structured-data-models` Apache-2.0, TabICLv2 BSD 3-Clause, TabFM Apache-2.0, TabPFN Extensions Apache-2.0).
- **NVIDIA Kumo-Tabular Weights:** OpenMDW-1.1 License Agreement from [nvidia/Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular) (`v1.0.0`).
