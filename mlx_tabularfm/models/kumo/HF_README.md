---
base_model: nvidia/Kumo-Tabular
library_name: mlx
license: other
license_name: openmdw-1.1
license_link: LICENSE
tags:
  - mlx
  - apple-silicon
  - tabular
  - tabular-foundation-model
  - tabular-classification
  - tabular-regression
  - in-context-learning
  - kumo-tabular
  - safetensors
---

# Kumo-Tabular-mlx (Apple Silicon MLX Weights)

> **Unofficial community conversion.** Converted from [nvidia/Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular) (`v1.0.0`) to native MLX `.safetensors` for Apple Silicon via [`mlx-tabularfm`](https://pypi.org/project/mlx-tabularfm/). Not affiliated with or endorsed by NVIDIA Corporation or Kumo.ai.

## What's Inside

Pre-converted MLX `.safetensors` checkpoints for all three NVIDIA Kumo-Tabular sizes (regression and classification), stored in native `float16` (with learned Fourier cell frequencies preserved in `float32` for phase accuracy, fused `qkv_lin` split into `q_proj`/`kv_proj` for zero-slice execution & native MLX `int8`/`int4` quantization, and constant RoPE buffers omitted for `mx.fast.rope`):

| Size | Regression (`regressor.safetensors`) | Classification (`classifier.safetensors`) | Architecture | M5 Pro vs PyTorch CPU (`10K×20`) |
| :--- | :--- | :--- | :--- | ---: |
| **`small`** | 28.5M params (~57 MB) | 27.5M params (~55 MB) | 4-layer 128d row + 12-layer 512d ICL | **17.0× faster** (`2.85s`, 4.3 GB) |
| **`medium`** | 62.5M params (~125 MB) | 61.5M params (~123 MB) | 6-layer 256d row + 24-layer 512d ICL (GQA-2) | **22.9× faster** (`5.76s`, 8.1 GB) |
| **`large`** | 215.7M params (~431 MB) | 213.7M params (~427 MB) | 6-layer 256d row + 24-layer 1024d ICL (GQA-2) | **26.0× faster** (`8.54s`, 16.1 GB / 7.2 GB `int8`) |

### Verified Official TabArena Accuracy (Apple M5 Pro, 51 Curated Datasets × 8-Fold Bagging)

![mlx-tabularfm TabArena Elo vs. Speed Pareto Frontier](tabarena_pareto.png)

- **`kumo-large` (153 splits = 51 × 3-fold CV, `11.43h` on M5 Pro):** **Rank `#1 / 88` overall (`Elo 1978.0`, `94.0%` win rate; `#1 / 85` standalone at `1959.2`)** with **`21 / 51` `#1` dataset finishes** — ranking **`#1`** on **Regression (`2604.7`)**, **Multiclass (`2049.3`)**, **Medium (`2144.3`)**, and **Large `n ≥ 25K` (`2423.2`)** tables, beating `kumo-medium` on `43 / 51` (`84.3%`) and `kumo-small` on `48 / 51` (`94.1%`).
- **`kumo-medium` (153 splits = 51 × 3-fold CV):** **Rank `#4 / 88` jointly (`Elo 1920.1`, `92.2%` win rate; `#3 / 86` at `1934.9` without `kumo-large`)** ahead of `TABFM (default)` (`1912.8`), `AutoGluon 1.6 (extreme, 4h)` (`1866.1`), `EXAONE-Tabular` (`1851.4`), `TabPFN-3` (`1739.1`), and `TabICLv2` (`1655.8`).
- **`kumo-small` (all 816 / 816 splits, `11.43h` on M5 Pro):** **Rank `#4 / 85` overall (`Elo 1927.1`, `92.6%` win rate)** ahead of `AutoGluon 1.6 (extreme, 4h)` (`1914.3`).
- **`int8` quantization** is essentially lossless across all three sizes (`0.0001`–`0.0004` delta on real TabArena datasets, cutting `large` `10K×20` peak RAM from `16.1 GB` to `7.2 GB`); **`large` + `int4`** (~108 MB weights) fits comfortably on 8–16 GB MacBooks.

## Quickstart (Zero PyTorch Required)

```bash
pip install mlx-tabularfm
```

```python
from mlx_tabularfm import TabularFM

# Auto-detects regression vs classification; works with pandas, Polars, or NumPy
model = TabularFM("kumo-medium")  # pulls SHA-256-verified weights from stekien/Kumo-Tabular-mlx
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Regression intervals (from Kumo's 999 predicted quantiles)
lo, hi = model.predict_interval(X_test, coverage=0.90)
```

## License & Attribution

- **Model Weights:** Redistributed under the **OpenMDW-1.1 License Agreement** (see `LICENSE`), originally published by NVIDIA Corporation & Affiliates at [`nvidia/Kumo-Tabular`](https://huggingface.co/nvidia/Kumo-Tabular) (`v1.0.0`). Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
- **MLX Runtime (`mlx-tabularfm`):** Apache License 2.0 (derived from `NVIDIA/structured-data-models`).
