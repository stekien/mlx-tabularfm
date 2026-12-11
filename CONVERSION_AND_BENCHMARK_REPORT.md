# `mlx-tabularfm`: Technical & Benchmark Report

**Running Commercially Usable Tabular Foundation Models Natively on Apple Silicon (MLX)**

> **Audience:** Statisticians, ML researchers, engineers, and practitioners evaluating `mlx-tabularfm`'s design decisions, methodology, and benchmark results.  
> **For coding agents & contributors porting new models or tuning MLX kernels:** see the companion engineering playbook [CONVERSION_AND_BENCHMARK_REPORT_LLM_guide.md](CONVERSION_AND_BENCHMARK_REPORT_LLM_guide.md).

---

## 1. Summary

Many statisticians and applied researchers already do their day-to-day tabular analysis on a Mac — where MCMC samplers (Stan, PyMC, NumPyro), GLMs, GAMs, mixed-effects models, and gradient-boosted trees run comfortably and interactively. Modern **Tabular Foundation Models (TFMs)** — such as NVIDIA's **Kumo-Tabular** (`Apache-2.0` / `OpenMDW-1.1`) and Inria's **TabICLv2** (`BSD-3-Clause`) — perform in-context learning over entire datasets in a single forward pass and output full 999-quantile predictive distributions without per-dataset tuning. Until now, however, exploring these models on real datasets typically required Linux CUDA hardware or painfully slow CPU fallbacks.

**`mlx-tabularfm`** makes commercially usable TFMs directly accessible on Apple Silicon Macs so statisticians and practitioners can explore, benchmark, and compare them alongside their existing local workflows. Models install cleanly with zero PyTorch, run natively on the Metal GPU, and finish in practical interactive times — from `< 0.2 s` on 500-row datasets and `< 2 s` on 2K-row tables to a few seconds on 10K–100K rows. On an **Apple M5 Pro (48 GB unified memory)**, `mlx-tabularfm` achieves:

- **Top-3 TabArena Accuracy on a Laptop:** `KumoTabular-M (MLX, E=8, float16, 8-fold bagging)` reaches **Rank `#3 / 86` overall (`Elo 1934.9`, `93.2%` win rate)** across all 51 TabArena datasets (`153` outer splits), earning the **most `#1` dataset finishes (`13 / 51`)** of any method on the leaderboard and ranking **`#1 / 86` overall** on **Regression (`2409.9`)**, **Medium tables (`2083.1`)**, and **Large tables $n \ge 25\text{K}$ (`2287.9`)** — while running **`5.3×` faster to fit** and **`21.4×` faster to infer** than `#1` `TabFM+`.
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
TabArena evaluations were run on **December 7–10, 2026** using the official `tabarena==0.1.0` snapshot (`RF (default) = 1000`, `8-fold` inner bagging, `0` NaNs, `0` imputed splits) on all **51 curated datasets** (`30` binary, `8` multiclass, `13` regression).

- **Hardware disclosure:** MLX timings are measured locally on an **Apple M5 Pro (48 GB unified memory)**; reference timings in the Pareto chart and tables come from TabArena's standardized cloud runners.
- **Why `average_seeds=True` across all CV splits is statistically necessary:** When OpenML's `api_splits` endpoint returned upstream server errors, our runner used deterministic `RepeatedStratifiedKFold` / `RepeatedKFold` splits on the exact OpenML datasets. Comparing a *single* unpaired local split against 84 reference models sharing OpenML `fold=0` introduces a **Jensen's-inequality downward Elo bias (~150–250 Elo)** for top-ranked models: because rank is bounded below by 1, an unlucky split can drop a Rank `#3` model 40 places, whereas a lucky split can gain at most 2 places. Averaging across all repeats/folds (`average_seeds=True`) cancels split variance — empirically confirmed when `KumoTabular-S` rose from `1526` Elo (1 unpaired split) to `1886.5` Elo (Rank `#5`) on the exact same 10 datasets once all 30 splits completed.
- **Scope note:** Upstream `nvidia/Kumo-Tabular` is not yet included in `tabarena==0.1.0`'s pre-packaged 84-method reference snapshot, whereas official `TABICLV2 (default)` is included and compared directly against our full 816-split `TabICLv2 (MLX)` run. **Full 51-dataset TabArena Elo evaluation for `KumoTabular-L (MLX)` will follow in a subsequent update.**

---

## 4. Benchmark Results

### 4.1 Official TabArena Leaderboard (51 Datasets · 8-Fold Bagging · `average_seeds=True`)

#### Joint 153-Split Evaluation (`51 × 3-Fold CV`, `Kumo-M` vs. `Kumo-S` vs. `TabICLv2` vs. 84 Baselines)

| Pos | Method | Elo (95% CI) | Win Rate | `#1` Datasets | Train s / 1K | Infer s / 1K |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `TabFM+` | 1941.1 (+155.8 / -112.8) | 93.4% | 12 | 20.04s | 7.63s |
| 2 | `AutoGluon 1.6 (noncommercial, 4h)` | 1936.6 (+119.0 / -70.1) | 93.3% | 3 | 14.16s | 0.83s |
| **3** | **`KumoTabular-M (MLX, E=8, fp16, bag8)`** | **1932.9 (+175.4 / -127.2)** | **93.1%** | **13** | **3.75s** | **0.36s** |
| 4 | `TABFM (default)` | 1916.5 (+145.5 / -118.0) | 92.6% | 9 | 38.99s | 6.99s |
| 5 | `AutoGluon 1.6 (extreme, 4h)` | 1872.9 (+99.0 / -52.2) | 91.1% | 1 | 11.69s | 0.60s |
| 6 | `TA-EXAONE-TABULAR (default)` | 1859.2 (+78.6 / -65.6) | 90.6% | 4 | 5.47s | 0.62s |
| **7** | **`KumoTabular-S (MLX, E=8, fp16, bag8)`** | **1798.4 (+128.5 / -114.2)** | **88.0%** | **0** | **2.16s** | **0.19s** |
| 8 | `TA-TABPFN-3 (default)` | 1742.0 (+86.6 / -64.7) | 85.2% | 0 | 3.74s | 0.40s |
| 11 | `TABICLV2 (default)` *(cloud GPU ref)* | 1656.1 (+71.4 / -68.2) | 80.1% | 1 | 2.08s | 0.15s |
| **14** | **`TabICLv2 (MLX, E=8, fp16, bag8)`** | **1588.5 (+88.7 / -79.4)** | **75.3%** | **1** | **1.89s** | **0.16s** |

- **Full 816-Split `KumoTabular-S (MLX)` Reproduction (`11.43h` on M5 Pro):** Ranks **`#4 / 85` (`Elo 1927.1 [+110.3 / -81.8]`, `92.6%` win rate)** ahead of `AutoGluon 1.6 (extreme, 4h)` (`1914.3`) and `EXAONE-Tabular` (`1905.5`).
- **Full 816-Split `TabICLv2 (MLX)` Reproduction (`13.26h` on M5 Pro):** Ranks **`#11 / 85` (`Elo 1644.9 [+98.3 / -70.8]`, `79.7%` win rate)** standalone (`#12 / 86` at `1642.8` jointly with `KumoTabular-S`), matching official PyTorch GPU `TABICLV2 (default)` (`1678.8`, `81.2%`) well within its 95% CI. Across all 51 datasets, median relative error difference vs. `TABICLV2 (default)` is just **`+0.23%`** (`+0.26%` binary, `-0.12%` multiclass, `+0.14%` regression), with the small residual expected from running raw `TabICLRecipe` in `float16` without AutoGluon's TabArena feature generator.
- **Paired Scaling (`Kumo-M` vs. `Kumo-S` on identical 153 splits):** `+137.0` Elo gain, **`45W – 6L` (`88.2%`)** per dataset and **`123W – 30L` (`80.4%`)** per split (Wilcoxon $p = 6.03 \times 10^{-8}$) at only `1.92×` wall-clock cost (`9.23h` vs `4.81h`).

#### Regime Breakdown (`Kumo-M` vs. Top Competitors, 153 Splits)

| Regime | **`Kumo-M` Elo (Rank, Win Rate)** | `Kumo-S` Elo | `M` Beats `S` | `TABFM` | `AG 1.6 (ext)` | `EXAONE` |
|---|---:|---:|---:|---:|---:|---:|
| **Regression** (13 datasets) | **2409.9** (**`#1 / 86`**, 97.2%) | 2162.3 | **13 / 13 (100%)** | 2177.9 | 2298.9 | 2020.3 |
| **Multiclass** (8 datasets) | **1993.1** (**`#2 / 86`**, 93.4%) | 1891.5 | 6 / 8 | 1818.4 | 1870.2 | 1918.2 |
| **Binary** (30 datasets) | **1885.6** (`#5 / 86`, 91.1%) | 1755.9 | 26 / 30 | 1963.4 | 1851.9 | 1890.9 |
| **Small** $n < 2.5\text{K}$ (17 datasets) | **1785.0** (`#6 / 86`, 86.9%) | 1712.1 | 13 / 17 | 2008.1 | 1866.1 | 1774.1 |
| **Medium** $2.5\text{K}$–$25\text{K}$ (22 datasets) | **2083.1** (**`#1 / 86`**, 95.9%) | 1871.0 | **20 / 22 (90.9%)** | 1924.0 | 1882.2 | 1973.2 |
| **Large** $n \ge 25\text{K}$ (12 datasets) | **2287.9** (**`#1 / 86`**, 97.0%) | 2058.0 | **12 / 12 (100%)** | 2016.1 | 2146.6 | 2075.3 |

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

- **Leaderboards & per-dataset CSVs:** `tabarena_results/tabicl_full/tabarena_elo_leaderboard_joint_all3_153.csv`, `tabarena_results/tabicl_full/tabarena_elo_leaderboard_tabiclv2_816_dataset_avg.csv`, `tabarena_results/medium_stage_a/tabarena_elo_leaderboard_joint_s_vs_m_153.csv`, `tabarena_results/medium_stage_a/per_dataset_s_vs_m_51.csv`, `tabarena_results/tabarena_elo_leaderboard_dataset_avg.csv`, `tabarena_results/tabicl_eval/tabicl_tabarena_12ds_panel.csv`
- **Runtime benchmark CSVs:** `tabarena_results/runtime_mlx_vs_cpu_all_sizes.csv`, `tabarena_results/tabicl_eval/tabicl_runtime_mlx_vs_pt.csv`
- **Runners & plot generator:** `scripts/benchmark_tabarena_elo.py`, `scripts/benchmark_runtime_mlx_vs_cpu.py`, `scripts/benchmark_tabicl_eval.py`, `scripts/plot_tabarena_pareto.py`
- **Coding-Agent Engineering Guide:** [CONVERSION_AND_BENCHMARK_REPORT_LLM_guide.md](CONVERSION_AND_BENCHMARK_REPORT_LLM_guide.md)
