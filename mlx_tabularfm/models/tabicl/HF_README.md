---
base_model: jingang/TabICL
library_name: mlx
license: bsd-3-clause
tags:
  - mlx
  - apple-silicon
  - tabular
  - tabular-foundation-model
  - tabular-classification
  - tabular-regression
  - in-context-learning
  - tabicl
  - safetensors
---

# TabICLv2-mlx (Apple Silicon MLX Weights)

> **Unofficial community conversion.** Converted from [jingang/TabICL](https://huggingface.co/jingang/TabICL) (`tabicl-classifier-v2-20260212.ckpt` & `tabicl-regressor-v2-20260212.ckpt`, BSD 3-Clause) to native MLX `.safetensors` for Apple Silicon via [`mlx-tabularfm`](https://pypi.org/project/mlx-tabularfm/). Not affiliated with or endorsed by Inria / Soda team.

## What's Inside

Pre-converted MLX `.safetensors` checkpoints for **TabICLv2** (both classification and regression), with fused `in_proj_weight`/`in_proj_bias` split into `q_proj`/`kv_proj` for zero-slice Metal execution and native MLX `int8`/`int4` quantization, and static RoPE frequency buffers omitted for `mx.fast.rope`:

| File | Task | Parameters | Size (`fp16`) | M5 Pro vs PyTorch CPU / MPS (`10K×20`) |
| :--- | :--- | ---: | ---: | ---: |
| `classifier.safetensors` | Classification (`≤10` native + mixed-radix/hierarchical `>10`) | 27.55M | ~55 MB | **18.4× vs CPU / 3.9× vs MPS** (`2.21s`, `3.48 GB`, `corr=0.99997`) |
| `regressor.safetensors` | Regression (999 quantiles `q001..q999`) | 28.54M | ~57 MB | **17.0× vs CPU / 3.5× vs MPS** (`2.32s`, `3.55 GB`, `corr=0.99939`) |

- **Medium & wide tables (`E=8`):** `2K×30` runs in **`0.52s`** (`9.1×–13.7×` vs CPU, `3.6×–3.9×` vs MPS); wide `2K×200` runs in **`3.30s`** (`6.2×` vs CPU, **`45.7×` faster than PyTorch MPS `150.75s`**).
- **Large-table memory (`E=1` streaming):** `APSFailure` (`76K×170`) runs in **`13.19s`** at **`11.98 GB`** peak Metal RAM; `GiveMeSomeCredit` (`150K×10`) runs in **`18.44s`** at **`6.02 GB`** peak Metal RAM.
- **Full 51-Dataset TabArena Elo (`816 / 816` splits, `8-fold` bagging, `13.26h` on M5 Pro, `0` NaNs / `0` imputed):** Ranks **`#11 / 85` overall (`Elo 1644.9 [+98.3 / -70.8]`, `79.7%` win rate)** — matching the official PyTorch GPU `TABICLV2 (default)` reference (`1678.8`, `81.2%`) well within its 95% CI with only **`+0.23%` median relative error** across all 51 datasets (`+0.26%` binary, `-0.12%` multiclass, `+0.14%` regression), and outperforming `REALTABPFN-V2.5 (tuned)`, `RealMLP_GPU`, `AutoGluon 1.4 (4h)`, and all tuned GBDTs.
- **Exact parity & quantization:** `max_abs_diff < 5e-4` vs official PyTorch `float32` checkpoints (including 15-class mixed-radix + hierarchical ICL), and `int8` is virtually lossless (`corr = 0.99997` clf / `0.99939` reg).

## Quickstart (Zero PyTorch Required)

```bash
pip install mlx-tabularfm
```

```python
from mlx_tabularfm import TabularFM

model = TabularFM("tabicl-v2")  # pulls SHA-256-verified weights from stekien/TabICLv2-mlx
y_pred = model.fit_predict(X_train, y_train, X_test)
```

## License & Attribution

- **Model Weights & Code:** **BSD 3-Clause License** (see `LICENSE`), originally published by the Soda team @ Inria at [soda-inria/tabicl](https://github.com/soda-inria/tabicl) and [jingang/TabICL](https://huggingface.co/jingang/TabICL). Copyright (c) 2025, Soda team @ Inria.
