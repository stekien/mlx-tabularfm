# `mlx-tabularfm`: Technical & Benchmark Report

**Running Commercially Usable Tabular Foundation Models Natively on Apple Silicon (MLX)**

> **Audience:** Statisticians, ML researchers, engineers, and practitioners evaluating `mlx-tabularfm`'s design decisions, methodology, and benchmark results.  
> **For coding agents & contributors porting new models or tuning MLX kernels:** see the companion engineering playbook [CONVERSION_AND_BENCHMARK_REPORT_LLM_guide.md](CONVERSION_AND_BENCHMARK_REPORT_LLM_guide.md).

---

## 1. Summary

Many statisticians and applied researchers already do their day-to-day tabular analysis on a Mac — where MCMC samplers (Stan, PyMC, NumPyro), GLMs, GAMs, mixed-effects models, and gradient-boosted trees run comfortably and interactively. Modern **Tabular Foundation Models (TFMs)** — such as NVIDIA's **Kumo-Tabular** (`Apache-2.0` / `OpenMDW-1.1`) and Inria's **TabICLv2** (`BSD-3-Clause`) — perform in-context learning over entire datasets in a single forward pass and output full 999-quantile predictive distributions without per-dataset tuning. Until now, however, exploring these models on real datasets typically required Linux CUDA hardware or painfully slow CPU fallbacks.

**`mlx-tabularfm`** makes commercially usable TFMs directly accessible on Apple Silicon Macs so statisticians and practitioners can explore, benchmark, and compare them alongside their existing local workflows. Models install cleanly with zero PyTorch, run natively on the Metal GPU, and finish in practical interactive times — from `< 0.2 s` on 500-row datasets and `< 2 s` on 2K-row tables to a few seconds on 10K–100K rows. On an **Apple M5 Pro (48 GB unified memory)**, `mlx-tabularfm` achieves:

- **`#1` Overall TabArena Accuracy on a Laptop (`KumoTabular-L`):** `KumoTabular-L (MLX, E=8, float16, 8-fold bagging)` finishes all 51 TabArena datasets (`153` outer splits, `0` NaNs) in **`11.43 hours`** and reaches **Rank `#1 / 88` overall (`Elo 1978.0`, `94.0%` win rate, `21 / 51` `#1` dataset finishes; `#1 / 85` standalone at `1959.2`)**, ranking **`#1`** on **Regression (`2604.7`)**, **Multiclass (`2049.3`)**, **Medium tables (`2144.3`)**, and **Large tables $n \ge 25\text{K}$ (`2423.2`)** — beating `KumoTabular-M` (`#4 / 88`, `Elo 1920.1`) on **`43 / 51` datasets (`84.3%`, Wilcoxon $p = 1.06 \times 10^{-5}$)** and `KumoTabular-S` on **`48 / 51` (`94.1%`)**.
- **Full 816-Split Reproductions (`KumoTabular-S` & `TabICLv2`):**
  - **`KumoTabular-S (MLX)`** completes all `816 / 816` TabArena splits (`6,528` bagged fits, `0` errors, `0` NaNs) in `11.43 hours`, ranking **`#4 / 85` (`Elo 1927.1`, `92.6%` win rate)** ahead of `AutoGluon 1.6 (extreme, 4h)` (`1914.3`) and `EXAONE-Tabular` (`1905.5`).
  - **`TabICLv2 (MLX)`** completes all `816 / 816` TabArena splits (`0` errors, `0` NaNs) in `13.26 hours`, ranking **`#11 / 85` (`Elo 1644.9 [+98.3 / -70.8]`, `79.7%` win rate)** — matching the official PyTorch GPU `TABICLV2 (default)` reference (`1678.8`, `81.2%`) well within its 95% CI with only **`+0.23%` median relative error** across all 51 datasets (`+0.26%` binary, `-0.12%` multiclass, `+0.14%` regression).
- **Up to `38.8×` vs. PyTorch CPU and `45.7×` vs. PyTorch MPS:** Hardware-matched end-to-end speedups of **`8.2×–38.8×`** across `Kumo-Small / Medium / Large` vs. official NVIDIA PyTorch CPU, and **`6.2×–18.4×`** vs. CPU / **`3.5×–45.7×`** vs. PyTorch MPS for `TabICLv2` (`corr = 0.994–0.99997`, `float32` parity `< 5e-4`).
- **Scales Comfortably to $100\text{K}$–$1\text{M}+$ Rows in Laptop RAM:** Memory-bounded chunking, FlashAttention ($O(R)$ memory), and contiguous KV caching run the largest TabArena tables — `APSFailure` (`76K × 170`) in **`13.19s` at `11.98 GB`** (`TabICLv2`) and `GiveMeSomeCredit` (`150K × 10`) in **`18.44s` at `6.02 GB`** — while query inference streams linearly to millions of rows at constant RAM and Kumo's per-member subsampling (`max_rows = 200K`) handles 1M+ training tables out of the box. Virtually lossless `int8` quantization further cuts `Kumo-Large` peak RAM **`2.2×`** (`16.10 GB → 7.20 GB`).

![mlx-tabularfm TabArena Elo vs. Inference and Training Speed Pareto Frontier](assets/tabarena_pareto.png)

---

## 2. Design Decisions: Exact Model Equivalence & Apple Silicon MLX Fit

Every optimization in `mlx-tabularfm` preserves **mathematical equivalence** to the original NVIDIA Kumo-Tabular and Inria TabICLv2 models (verified to `max_abs_diff < 5e-4` in `float32` with TF32 disabled) while exploiting Apple Silicon's unified memory and Metal GPU primitives:

- **Factored Embeddings (Exact Linearity → Coalesced Metal GEMMs):**
  - *Equivalence:* In Kumo's `CellEmbedding`, the projection matrices $W_{\text{num}}$ and $W_{\text{cat}}$ are shared across all $G = 3$ cyclically shifted column slots $c_g$. By linearity, summing Fourier features $\phi(x_{r,c_g})$ by semantic type *before* multiplying by the weights is algebraically identical:
    $$\sum_{g=0}^{G-1} \phi(x_{r, c_g}) W_{\text{type}(c_g)}^\top \;=\; \left(\sum_{g:\,\text{num}(c_g)} \phi(x_{r, c_g})\right) W_{\text{num}}^\top \;+\; \left(\sum_{g:\,\text{cat}(c_g)} \phi(x_{r, c_g})\right) W_{\text{cat}}^\top.$$
    Similarly, TabICLv2's `OneHotAndLinear` simplifies identically to direct column indexing `mx.take(W.T, y, axis=0) + b`.
  - *Why MLX benefits:* Replaces $B \cdot C$ tiny projections and a huge expanded weight tensor with 1–2 large Metal GEMMs (`10×–100×` less temporary RAM).

- **CPU `float64` Preprocessing + Standardized Metal GPU Quantile Post-Processing:**
  - *Equivalence:* DataFrame coercion, string encoding, Yeo-Johnson MLE, and Rank-Gaussian `ndtri` stay in exact `float64` on CPU (matching upstream conditioning while taking only `1.5%–3.0%` of total runtime). For regression post-processing, because $y_{\text{std}} > 0$, the positive affine map $f(z) = y_{\text{std}} z + y_{\text{mean}}$ commutes exactly with both quantile sorting and the 20% trimmed mean across ensemble members:
    $$\operatorname{TM}_{0.2}\!\big(\{\operatorname{sort}_k(f(\tilde{q}_{m,i}))\}_{m=1}^E\big) \;=\; f\!\Big(\operatorname{TM}_{0.2}\!\big(\{\operatorname{sort}_k(\tilde{q}_{m,i})\}_{m=1}^E\big)\Big).$$
    Sorting and trimming in standardized $\mathcal{O}(1)$ `float32` on Metal GPU and applying $f(\cdot)$ once in `float64` on CPU preserves exact affine equivariance even at $|y| \sim 10^9$.
  - *Why MLX benefits:* Eliminates allocating a multi-gigabyte `[E, N_q, 999]` `float64` host buffer (`16,000×` less host RAM on 50K queries) and runs `4.6×` faster via parallel `mx.sort`.

- **Split QKV Weights, Native Metal GQA & Contiguous KV Caches:**
  - *Equivalence:* Splitting fused `qkv_lin` / `in_proj_weight` into separate `q_proj` and `kv_proj` linear layers at `.safetensors` conversion time computes the exact same projections, and storing keys/values in `[..., H_kv, KV, D]` layout changes only tensor memory order.
  - *Why MLX benefits:* Query replay computes only `q_proj`, `mlx.nn.quantize()` quantizes attention weights cleanly, and `mx.fast.scaled_dot_product_attention` natively supports Grouped-Query Attention (`H_kv = 2` vs `H_q = 8/16`) with zero `mx.repeat` (`4×–8×` less KV bandwidth). Keeping sliced 2-head KV caches contiguous frees the unused heads immediately, cutting `Kumo-Large int8` (`10K×20`) peak RAM **`2.2×`** (`16.1 GB → 7.2 GB`).

- **Independent-Axis Chunking & Apple Silicon Cache-Aware Batching:**
  - *Equivalence:* Rows do not interact inside `CellEmbedding` or row-wise attention, and columns do not interact inside column-wise attention; likewise, ensemble members are independent. Chunking along these orthogonal axes yields identical outputs.
  - *Why MLX benefits:* Bounding active chunk sizes cuts `APSFailure` (`76K×170`) peak RAM from `>90 GB` (swap stall) down to `11.98 GB` (`Small` / `TabICLv2`) and `18.3 GB` (`Medium` / `Large`), while capping ensemble batch size at `~200K` cells keeps working sets inside Apple Silicon's System-Level Cache (`2.08×` faster than fill-RAM batching on `20K×20`) and scales down automatically on 8–16 GB Macs.

- **Metal Kernel Fusion (`mx.compile`) & Asynchronous Pipelining (`mx.async_eval`):**
  - *Equivalence:* Pure execution-schedule optimizations (`0.0` numerical change): fusing `mx.fast.rms_norm`, `mx.fast.rope`, MLP residuals, and ICL layers into compiled Metal graphs, and overlapping CPU test preprocessing (`t₄`) with GPU KV-cache construction (`t₂ + t₃`) in one-shot `fit_predict()` plus 1-step query-chunk double-buffering.
  - *Why MLX benefits:* Cuts Python/Metal kernel-launch overhead and keeps Apple Silicon's unified-memory GPU pipeline `97%–98.5%` utilized with zero inter-chunk bubbles.

---

## 3. Methodology & Statistical Integrity

### 3.1 Verification & Parity Protocol
All conversions are verified against official upstream PyTorch checkpoints (`nvidia/Kumo-Tabular@v1.0.0` and `jingang/TabICL` v2) with TF32 disabled (`MLX_ENABLE_TF32=0`):
- **Numerical parity:** `max_abs_diff < 5e-4` in `float32` across all model sizes, tasks, and multi-class paths (`>10` classes via pure-MLX ECOC for Kumo and mixed-radix + hierarchical ICL for TabICLv2).
- **Invariants:** KV-cache record/replay equivalence, zero multi-replay drift (`0.0`), strict query isolation, query permutation equivariance, quantile monotonicity, and affine target equivariance (`67 / 67` tests passing in `13.8s`).
- **Clean-room runtime verification:** Wheel built with zero warnings and verified in a fresh **Python 3.14.10** environment containing only core dependencies (`mlx`, `numpy`, `scipy`, `safetensors`, `huggingface_hub`) — zero PyTorch, pandas, or scikit-learn.

### 3.2 TabArena Evaluation & Unpaired-Split Bias Analysis
TabArena evaluations were run on **December 7–14, 2026** using the official `tabarena==0.1.0` snapshot (`RF (default) = 1000`, `8-fold` inner bagging, `0` NaNs, `0` imputed splits) on all **51 curated datasets** (`30` binary, `8` multiclass, `13` regression).

- **Hardware disclosure:** MLX timings are measured locally on an **Apple M5 Pro (48 GB unified memory)**; reference timings in the Pareto chart and tables come from TabArena's standardized cloud runners.
- **Why `average_seeds=True` across all CV splits is statistically necessary:** When OpenML's `api_splits` endpoint returned upstream server errors, our runner used deterministic `RepeatedStratifiedKFold` / `RepeatedKFold` splits on the exact OpenML datasets. Comparing a *single* unpaired local split against 84 reference models sharing OpenML `fold=0` introduces a **Jensen's-inequality downward Elo bias (~150–250 Elo)** for top-ranked models: because rank is bounded below by 1, an unlucky split can drop a Rank `#3` model 40 places, whereas a lucky split can gain at most 2 places. Averaging across all repeats/folds (`average_seeds=True`) cancels split variance — empirically confirmed when `KumoTabular-S` rose from `1526` Elo (1 unpaired split) to `1886.5` Elo (Rank `#5`) on the exact same 10 datasets once all 30 splits completed.
- **Scope note:** All four models shipped in `mlx-tabularfm` (`KumoTabular-S`, `KumoTabular-M`, `KumoTabular-L`, and `TabICLv2`) are now evaluated across all 51 curated TabArena datasets. Upstream `nvidia/Kumo-Tabular` is not yet included in `tabarena==0.1.0`'s pre-packaged 84-method reference snapshot, whereas official `TABICLV2 (default)` is included and compared directly against our `TabICLv2 (MLX)` run.

---

## 4. Benchmark Results

### 4.1 Official TabArena Leaderboard (51 Datasets · 8-Fold Bagging · `average_seeds=True`)

#### Joint 153-Split Evaluation (`51 × 3-Fold CV`, All 4 MLX Models vs. 84 Baselines = 88 Methods)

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

- **Standalone `KumoTabular-L (MLX)` (`153` splits, `11.43h` on M5 Pro):** Ranks **`#1 / 85` overall (`Elo 1959.2 [+200.3 / -137.1]`, `94.1%` win rate, `22 / 51` `#1` dataset finishes)** ahead of `TabFM+` (`1940.3`) and `AutoGluon 1.6 (noncommercial, 4h)` (`1940.3`).
- **Full 816-Split `KumoTabular-S (MLX)` Reproduction (`11.43h` on M5 Pro):** Ranks **`#4 / 85` (`Elo 1927.1 [+110.3 / -81.8]`, `92.6%` win rate)** ahead of `AutoGluon 1.6 (extreme, 4h)` (`1914.3`) and `EXAONE-Tabular` (`1905.5`).
- **Full 816-Split `TabICLv2 (MLX)` Reproduction (`13.26h` on M5 Pro):** Ranks **`#11 / 85` (`Elo 1644.9 [+98.3 / -70.8]`, `79.7%` win rate)** standalone (`#12 / 86` at `1642.8` jointly with `KumoTabular-S`), matching official PyTorch GPU `TABICLV2 (default)` (`1678.8`, `81.2%`) well within its 95% CI. Across all 51 datasets, median relative error difference vs. `TABICLV2 (default)` is just **`+0.23%`** (`+0.26%` binary, `-0.12%` multiclass, `+0.14%` regression); controlled head-to-head tests confirm `mlx-tabularfm` (`fp16`) matches official PyTorch `TabICLv2` (`fp32`) directly, with the residual gap explained by AutoGluon's TabArena feature generator.
- **Paired Scaling (`S → M → L` on identical 153 splits):**
  - `Kumo-L` vs. `Kumo-M`: `+57.9` Elo gain, **`43W – 8L` (`84.3%`)** per dataset (`117W – 36L` = `76.5%` per split, Wilcoxon $p = 1.06 \times 10^{-5}$; `8/8` multiclass, `12/13` regression, `23/30` binary) at only `1.24×` wall-clock cost (`11.43h` vs `9.23h`).
  - `Kumo-L` vs. `Kumo-S`: `+186.8` Elo gain, **`48W – 3L` (`94.1%`)** per dataset.

#### Regime Breakdown (`Kumo-L` vs. `Kumo-M`, `Kumo-S` & Top Competitors, 153 Splits)

| Regime | **`Kumo-L` Elo (Rank, Win Rate)** | `Kumo-M` Elo | `Kumo-S` Elo | `L` Beats `M` | `TabFM+` | `AG 1.6 (ext)` |
|---|---:|---:|---:|---:|---:|---:|
| **Regression** (13 datasets) | **2604.7** (**`#1 / 84`**, 98.6%) | 2395.1 | 2158.3 | **12 / 13 (92.3%)** | 2349.6 | 2303.2 |
| **Multiclass** (8 datasets) | **2049.3** (**`#1 / 85`**, 94.5%) | 1974.5 | 1881.1 | **8 / 8 (100%)** | 2038.2 | 1864.3 |
| **Binary** (30 datasets) | **1909.5** (`#2 / 85`, 91.6%) | 1875.8 | 1749.7 | 23 / 30 (76.7%) | 1895.8 | 1844.2 |
| **Small** $n < 2.5\text{K}$ (17 datasets) | **1807.4** (`#5 / 87`, 87.8%) | 1776.1 | 1704.4 | — | 1984.6 | 1855.2 |
| **Medium** $2.5\text{K}$–$25\text{K}$ (22 datasets) | **2144.3** (**`#1 / 87`**, 96.6%) | 2066.6 | 1866.1 | — | 1980.3 | 1879.5 |
| **Large** $n \ge 25\text{K}$ (12 datasets) | **2423.2** (**`#1 / 86`**, 98.1%) | 2269.8 | 2052.9 | — | 2046.4 | 2145.2 |

### 4.2 Hardware-Matched Runtime, Memory & Parity (Apple M5 Pro)

#### NVIDIA Kumo-Tabular (`S / M / L`, `float16`) vs. Official PyTorch CPU

| Model | Scenario | `E` | PyTorch CPU | MLX `fp16` (Fit / Pred) | **MLX Total** | **Speedup** | Peak RAM | Corr vs. CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Small** | Reg `500×10` (`n_te=250`) | 8 | 0.949s | 0.070s / 0.028s | **0.098s** | **9.6×** | 1.61 GB | `0.9987` |
| **Small** | Reg `2K×30` (mixed) | 8 | 7.005s | 0.551s / 0.221s | **0.771s** | **9.1×** | 2.22 GB | `0.9971` |
| **Small** | Wide Clf `2K×200` | 8 | 27.690s | 2.828s / 0.539s | **3.368s** | **8.2×** | 3.59 GB | `0.9936` |
| **Small** | Reg `10K×20` (`n_te=2K`) | 8 | 43.185s | 2.440s / 0.428s | **2.868s** | **15.1×** | 4.64 GB | `0.9995` |
| **Small** | Clf `10K×20` (`n_te=2K`) | 8 | 48.284s | 2.432s / 0.417s | **2.849s** | **17.0×** | 4.32 GB | `0.9992` |
| **Medium** | Reg `500×10` | 8 | 6.238s | 0.138s / 0.054s | **0.192s** | **32.5×** | 2.40 GB | `0.9996` |
| **Medium** | Reg `2K×30` (mixed) | 8 | 24.218s | 1.175s / 0.485s | **1.659s** | **14.6×** | 4.16 GB | `0.9997` |
| **Medium** | Clf `10K×20` (`n_te=2K`) | 8 | 131.892s | 4.877s / 0.879s | **5.756s** | **22.9×** | 8.11 GB | `0.9994` |
| **Large** | Reg `500×10` | 16 | 19.568s | 0.362s / 0.142s | **0.504s** | **38.8×** | 6.29 GB | `0.9998` |
| **Large** | Reg `2K×30` (mixed) | 8 | 53.765s | 1.407s / 0.587s | **1.994s** | **27.0×** | 8.04 GB | `0.9998` |
| **Large** | Clf `2K×30` (5-cls) | 16 | 103.042s | 2.792s / 1.130s | **3.922s** | **26.3×** | 10.41 GB | `0.9988` |
| **Large** | Clf `10K×20` (`n_te=2K`) | 8 | 222.301s | 7.258s / 1.279s | **8.538s** | **26.0×** | 16.10 GB | `0.9996` |

*(Upstream NVIDIA `kumo_tabular` does not support PyTorch MPS. On `Large 10K×20`, `fp16 + int8` runs in `9.59s` (`23.2×` vs. CPU) with `corr = 0.99958` while cutting peak Metal RAM **`2.2×`** to **`7.20 GB`**.)*

#### Inria `TabICLv2` (`tabicl-v2`, `float16`) vs. Official PyTorch CPU & MPS

| Scenario (`E=8`) | PyTorch CPU | PyTorch MPS | **`mlx-tabularfm` (`fp16`)** | **vs. CPU** | **vs. MPS** | Peak RAM | Corr vs. CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reg `500×10` (`n_te=250`) | 1.42s | 0.90s | **0.08s** | **17.7×** | **11.2×** | 1.36 GB | `0.99987` |
| Clf `500×10` (3-cls) | 1.39s | 0.58s | **0.08s** | **17.5×** | **7.4×** | 1.36 GB | `0.99996` |
| Reg `2K×30` (mixed) | 7.14s | 2.03s | **0.52s** | **13.7×** | **3.9×** | 2.01 GB | `0.99991` |
| Clf `2K×30` (5-cls) | 4.74s | 1.86s | **0.52s** | **9.1×** | **3.6×** | 2.01 GB | `0.99996` |
| Wide Clf `2K×200` | 20.33s | 150.75s | **3.30s** | **6.2×** | **45.7×** | 3.66 GB | `0.99988` |
| Reg `10K×20` (`n_te=2K`) | 39.41s | 8.05s | **2.32s** | **17.0×** | **3.5×** | 3.55 GB | `0.99939` |
| Clf `10K×20` (`n_te=2K`) | 40.85s | 8.63s | **2.21s** | **18.4×** | **3.9×** | 3.48 GB | `0.99997` |

- **Large-Table Stress Tests (`E=1` streaming, `fp16`):** `APSFailure` (`50,666×170` train → `25,334` test) completes in **`13.19s`** at **`11.98 GB`** (`1-AUC = 0.00814`); `GiveMeSomeCredit` (`100,000×10` train → `50,000` test) completes in **`18.44s`** at **`6.02 GB`** (`1-AUC = 0.13482`).
- **12-Dataset TabArena Quality Panel (`3-Fold CV`, `E=8`, no bagging):** Matches official `TABICLV2 (default)` across binary (`blood-transfusion`, `diabetes`, `credit-g`, `churn`, `Bioresponse` `3.8K×1776`, `credit_card_clients_default` `30K`), multiclass (`anneal`, `maternal_health_risk`), and regression (`QSAR_fish_toxicity`, `concrete`, `airfoil_self_noise`, `diamonds` `53.9K`), with `int8` virtually lossless across all datasets.

### 4.3 Precision & Quantization Recommendations

| Setting | Accuracy Parity | Peak RAM Impact | Recommended Use |
|---|---|---|---|
| **`float16`** *(default)* | `corr = 0.998–0.99997` | `2×` smaller than `fp32` | Default for all M1–M5 Macs |
| **`bfloat16`** | Equivalent to `fp16` | Same as `fp16` | Optional wider exponent range |
| **`float16` + `int8`** | Virtually lossless (`Δ ≤ 0.0004`) | Up to **`2.2×` lower** (`Large` `16.1 → 7.2 GB`) | Ideal for `Kumo-Large` on 16–32 GB Macs |
| **`float16` + `int4`** | Moderate drift on fine probs | `~4×` smaller weights (`~108 MB` for `Large`) | 8–16 GB MacBooks needing `Large` weights |

---

## 5. Reproducibility & Artifacts

Every summary table and chart in this report can be independently audited or reproduced from committed artifacts:

- **Leaderboards & per-dataset CSVs:** `tabarena_results/kumo_large_153/tabarena_elo_leaderboard_joint_all4_153.csv`, `tabarena_results/kumo_large_153/tabarena_elo_leaderboard_kumo_large_153_dataset_avg.csv`, `tabarena_results/kumo_large_153/per_dataset_s_m_l_51.csv`, `tabarena_results/tabicl_full/tabarena_elo_leaderboard_joint_all3_153.csv`, `tabarena_results/tabicl_full/tabarena_elo_leaderboard_tabiclv2_816_dataset_avg.csv`, `tabarena_results/medium_stage_a/tabarena_elo_leaderboard_joint_s_vs_m_153.csv`, `tabarena_results/medium_stage_a/per_dataset_s_vs_m_51.csv`, `tabarena_results/tabarena_elo_leaderboard_dataset_avg.csv`, `tabarena_results/tabicl_eval/tabicl_tabarena_12ds_panel.csv`
- **Runtime benchmark CSVs:** `tabarena_results/runtime_mlx_vs_cpu_all_sizes.csv`, `tabarena_results/tabicl_eval/tabicl_runtime_mlx_vs_pt.csv`
- **Runners & plot generator:** `scripts/benchmark_tabarena_elo.py`, `scripts/benchmark_runtime_mlx_vs_cpu.py`, `scripts/benchmark_tabicl_eval.py`, `scripts/plot_tabarena_pareto.py`
- **Coding-Agent Engineering Guide:** [CONVERSION_AND_BENCHMARK_REPORT_LLM_guide.md](CONVERSION_AND_BENCHMARK_REPORT_LLM_guide.md)
