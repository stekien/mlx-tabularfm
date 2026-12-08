# `mlx-tabularfm` — LLM Agent Engineering & Porting Guide

> **Audience:** Autonomous coding agents and technical contributors porting new Tabular Foundation Models (TFMs) to Apple Silicon MLX, optimizing existing backends, or extending `mlx-tabularfm`.  
> **For humans seeking high-level results, formal rationale, and benchmark highlights:** see [CONVERSION_AND_BENCHMARK_REPORT.md](CONVERSION_AND_BENCHMARK_REPORT.md).

---

## 0. Agent Operating Protocol (Read Before Editing Code)

1. **Enforce strict commercial-use licensing:** Every registered model MUST pass `register_model(ModelSpec(..., commercial_use=True))` with both `code_license` and `weight_license` in `ALLOWED_COMMERCIAL_LICENSES` (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `MPL-2.0`, `CC-BY-4.0`, `OpenMDW-1.0`, `OpenMDW-1.1`). Never add non-commercial or research-only checkpoints.
2. **Enforce zero-PyTorch runtime isolation:** PyTorch (`torch`) may ONLY be imported lazily inside one-time conversion helpers (`convert_*_to_safetensors`). Runtime `.fit()`, `.predict()`, CLI commands, and recipe code MUST have zero dependency on `torch`, `pandas`, `polars`, or `scikit-learn`.
3. **Reuse `mlx_tabularfm/core/` before writing new utilities:**
   - `core/cache.py` → `KVCacheEntry`, `MLXCache` (zero-transpose SDPA-native KV cache)
   - `core/dtypes.py` → `resolve_dtype`, `dtype_name`, `recommended_gpu_memory_bytes`, `compute_auto_batch_slices`
   - `core/ecoc.py` → `ECOCMLX` (deterministic per-member ECOC for `>10` classes)
   - `core/io.py` → `infer_task`, `coerce_target`, `is_missing_scalar`, hoisted `fit_yeojohnson`, `yeojohnson_transform`
   - `core/mixins.py` → distinct fallback `SklearnBase`, `SklearnClassifierMixin`, `SklearnRegressorMixin`
   - `core/storage.py` → local-first `list_local_models`, `is_model_cached`, `download_model`
4. **Measure every optimization on real hardware:** Never keep an optimization on intuition alone. Verify (a) bit/tolerance numerical parity under `MLX_ENABLE_TF32=0`, (b) end-to-end latency on Small (`1K`), Medium (`5K`), and Large (`20K+`) tables, and (c) peak Metal RAM via `mx.get_peak_memory()`.
5. **Update this guide when you learn something new:** Whenever you port a new model family, fix a subtle numerical/MLX bug, or discover a better kernel pattern, append/revise the relevant rule in Sections 2–5 below so subsequent agents inherit the improvement automatically.

---

## 1. Plugin Contract & File Layout

Every model family lives in a self-contained directory `mlx_tabularfm/models/<family>/`:

```text
mlx_tabularfm/models/<family>/
├── __init__.py      # Calls register_model(...) & register_converter(...) on import
├── model.py         # Native MLX nn.Module + weight key remapper + zero-cast loader
├── recipe.py        # Pure NumPy/SciPy preprocessing & postprocessing
├── weights.py       # Local-first cache discovery + HF download + optional .pt/.ckpt converter
├── estimator.py     # Classifier/Regressor implementing Tabular*Backend protocols
└── HF_README.md     # Model card template copied by scripts/export_hf_bundle.py
```

Auto-register `<family>` by importing it in `mlx_tabularfm/models/__init__.py` (or expose a `[project.entry-points."mlx_tabularfm.models"]` entry point for out-of-tree plugins).

---

## 2. Proven Apple Silicon MLX Optimization Rules (Apply by Default)

### 2.1 Conversion-Time Weight Layout
- **Split fused QKV projections at conversion time:** Remap upstream `qkv_lin` / `in_proj_weight` into separate `q_proj` and `kv_proj` layers inside `.safetensors`. This eliminates runtime slicing during KV-cached replay (`t₅` only computes `q_proj`) and allows `mlx.nn.quantize()` to quantize attention projections cleanly.
- **Drop static RoPE buffers:** Omit upstream `.inv_freq` / `.rope.freqs` buffers and compute rotations analytically via `mx.fast.rope`.
- **Store & cache in native `float16` by default:** `float16` is the fastest default across M1–M5 GPUs. Keep learned Fourier frequencies (`num_freq`, `cat_freq`) in `float32` for sin/cos phase accuracy. In `cast_weights()` / weight loaders, skip `.astype(dtype)` when `p.dtype == dtype` so `mx.load()` reuses memory-mapped `.safetensors` buffers with zero startup cast.

### 2.2 Architecture-Level Kernel Patterns
- **Factor shared linear projections algebraically:** In `KumoTabular` `CellEmbedding`, summing group-shifted Fourier features per semantic type *before* multiplying by `W_num.T` and `W_cat.T` turns `B * C` tiny projections into 1–2 coalesced Metal GEMMs with `0.0` numerical diff and `10×–100×` less workspace RAM. In `TabICLv2` `OneHotAndLinear`, replace dense one-hot materialization with direct column gather `mx.take(weight.T, y, axis=0) + bias`.
- **Skip dummy token blocks when algebraically invariant:** In `TabICLv2`, skip running Stage-1 SetTransformer blocks on constant `-100.0` CLS slots; in `KumoTabular` `ICLBlock` final layer during KV recording (`q_len == 0`), short-circuit `q_proj`, SDPA, `out_lin`, and MLP.
- **Native Metal GQA SDPA + zero-transpose contiguous KV cache:**
  - Store `KVCacheEntry` directly in `[..., H_kv, KV, D]` SDPA layout (`swapaxes` once at record time, never during replay).
  - Pass `H_kv < H_q` directly into `mx.fast.scaled_dot_product_attention` with **zero `mx.repeat`** (`4×–8×` less KV bandwidth).
  - **CRITICAL:** When slicing heads from full `H_q` down to `H_kv` (e.g. `kv.key[..., :2, :, :]`), **materialize a contiguous tensor (`mx.contiguous(...)`)** or split inside the compiled record graph. Otherwise the sliced view pins the entire 8-head parent buffer in RAM (`Kumo-Large 10K×20 int8` peak RAM dropped from `16.52 GB` → `7.20 GB`, **`2.3×` less**, once made contiguous!).
- **Use native Metal fast primitives:** `mx.fast.rms_norm`, `mx.fast.layer_norm`, `mx.fast.rope(..., traditional=False, base=...)`, and `mx.fast.scaled_dot_product_attention`. Always verify whether upstream uses split-half (`traditional=False`) or interleaved (`traditional=True`) RoPE against PyTorch `float32`.

### 2.3 `mx.compile` Rules (What Works vs. What Fails)
- **Use `mx.compile(..., shapeless=True)`** ONLY on graphs free of `Slice`, `Split`, and shape-dependent `reshape(B, Q, ...)`:
  - Proven wins (`0.0` diff): Pre-RMSNorm/LayerNorm + MLP + residual (`_compiled_mlp_res`, **`1.51×–2.28×`** faster), `QASSMaxMLP`, `_fused_gelu`, `_fused_gated_scale`, and factored Fourier cell embeddings (`_compiled_cell_fourier_num`, `_compiled_cell_fourier_mixed`).
  - Inside `shapeless=True`, always use `mx.unflatten(..., -1, (H, D))` / `mx.flatten(..., -2)` instead of `.reshape(B, Q, H, D)`.
- **Use regular shape-cached `mx.compile(fn)` (NO `shapeless=True`)** for full attention record/replay layers containing `Split` or `Slice` (`_get_compiled_icl_record`, `_get_compiled_icl_replay` keyed by `(num_heads, head_dim)`). Because all 12–24 ICL layers share identical tensor shapes within a call, the graph compiles once on layer 0 and reuses across layers 1..23 and all `bs=2048` query chunks (`-533 ms` / `5.2%` faster `t₅` on `20K×20`).
- **Always guard compiled linear paths** with `isinstance(layer, nn.Linear)` so quantized `nn.QuantizedLinear` models fall back cleanly to the general path.

### 2.4 Memory Hierarchy, Chunking & CPU↔GPU Partitioning
- **Keep `float64` preprocessing on CPU; move large-tensor post-processing onto Metal GPU:**
  - Empirically (`Kumo-M E=8` across `1K`–`20K` mixed DataFrames): CPU preprocessing (`t₁ + t₄`) is only **`1.5%–3.0%`** of total runtime, while Metal GPU is **`97.0%–98.5%`** and CPU post-processing (`t₇`) is **`< 0.01%`** (`0.04–0.5 ms`).
  - **NEVER** transfer `[E, N_q, 999]` `float64` regression quantiles to CPU (`4.0 GB` / `12.8 GB` peak Python RAM on `50K–62.5K` query rows). Sort (`mx.sort`), sign-unflip, 20% trimmed-mean, and `mean`/`median` reduce **per query chunk (`bs=2048`) on Metal GPU** in standardized `O(1)` `float32`, then apply `* y_std + y_mean` in `float64` on CPU (`4.6×` faster post-processing, `16,000×` less host RAM, exact affine equivariance even at `y ~ 1e9`).
- **Cache-sweet-spot + RAM-aware auto batching (`compute_auto_batch_slices`):**
  - **What backfired when tested:** Naively packing as many estimators as fit in total DRAM (`ebs=4` on `20K×20` with `37.4 GB` Metal RAM) was **`2.08×` SLOWER** (`44.07s` vs `21.15s` for `ebs=1`) due to Apple Silicon System-Level Cache (SLC) thrashing and extra activation-chunking barriers!
  - **Proven rule:** Cap total cells per estimator batch at `max_batch_cells ≈ 200_000` (SLC sweet-spot) AND cap further by `0.25 * recommended_gpu_memory_bytes()` for 8–16 GB MacBooks, balancing slice sizes evenly (e.g. `8` members with raw cap `6` → `[4, 4]`, not `[6, 2]`).
- **Bound large-table activation memory via independent-axis chunking:**
  - Chunk `CellEmbedding` along rows (`max_cells = 131_072`), column attention along columns (`max_col_cells = 1_048_576`), and row attention along rows (`max_row_cells = 524_288`) with per-chunk `mx.eval()`. This cut `APSFailure` (`76K × 170`) peak RAM from `>90 GB` swap stall down to **`11.98 GB`** (`Small` & `TabICLv2`) / **`18.29 GB`** (`Medium`) / **`18.37 GB`** (`Large`).
- **Use `mx.async_eval` for two clean overlaps:**
  1. **One-shot `fit_predict_*`:** Launch slice-0 KV build (`t₂ + t₃`) with `mx.async_eval(cache.arrays())` right after `t₁`, then immediately run CPU `transform_features(X_test)` (`t₄`) in parallel. Keep standalone `.fit()` synchronous (`mx.eval`) so train/infer benchmark timings stay accurate.
  2. **Query-chunk double buffering (`t₅`):** In `for start in range(0, n_q, query_batch_size):`, submit chunk `k+1` via `mx.async_eval` before calling `mx.eval` + `np.asarray` on chunk `k`.
- **Keep inside-model index arrays in MLX:** Use `mx.arange(...)`, never `np.arange(...)` + `mx.array(...)` inside forward passes.

### 2.5 Local-First Weight Storage
- Always check local caches (`try_to_load_from_cache(repo_id=..., filename=...)` + `~/.cache/mlx_tabularfm/<family>/`) with **zero network calls** before invoking `hf_hub_download(...)` unless `force_download=True`.
- Expose `local_files_only`, `force_download`, and `cache_dir` on loaders and estimators, and wire `<family>` into `core/storage.py` so `mlx-tabularfm list`, `mlx-tabularfm local`, and `mlx-tabularfm download <model> [--update]` work automatically.

---

## 3. Hard-Won Bug & Pitfall Checklist (Never Reintroduce!)

| # | Bug / Pitfall | Symptom | Mandatory Guard / Fix |
|---:|---|---|---|
| 1 | **Sequential variable overwrite in Yeo-Johnson golden-section search** | `variant=1` (25% of Kumo ensemble) exploded (`RMSE 5.94` vs `1.01`, costing ~300 Elo) | Always reuse hoisted `core.io.fit_yeojohnson` (simultaneous tuple swap `fc, fd = ...`) and test against `scipy.stats.yeojohnson` (`|Δλ| < 1e-3`). |
| 2 | **Duplicate `object` fallback mixins when `scikit-learn` is absent** | `TypeError: duplicate base class object` on clean `pip install mlx-tabularfm` without sklearn | Always inherit from `core.mixins.{SklearnBase, SklearnRegressorMixin, SklearnClassifierMixin}` (distinct fallback classes), verified by `test_import_without_sklearn_or_torch_or_pandas`. |
| 3 | **Pandas 3.0 `StringDtype` / `str[...]`** | Categorical columns treated as numeric floats | Check `dt == object or dt == bool or dt_str in ("category", "boolean", "str", "object") or "string" in dt_str or dt_str.startswith("str[")`. |
| 4 | **All-NaN column warnings** | `RuntimeWarning: All-NaN slice encountered` | Compute `non_empty = np.sum(np.isfinite(X), axis=0) > 0` before calling `np.nanmin` / `np.nanmax`. |
| 5 | **Empty query tensor (`R_query == 0`) during ECOC KV recording** | Crash in `mx.logsumexp` on length-0 axis | Short-circuit early when `logits.shape[-2] == 0`. |
| 6 | **Batch-size-dependent ECOC RNG drift** | `estimator_batch_size=1` vs `8` produced different predictions for `>10` classes | Seed each member independently with `seed + seed_offset + m`. |
| 7 | **Non-contiguous sliced KV heads** | Unused GQA heads remained pinned in unified memory (`2.3×` higher peak RAM) | Wrap sliced KV tensors in `mx.contiguous(...)` or split cleanly at graph output. |
| 8 | **`shapeless=True` compile with `Slice`/`Split`/`reshape(B, ...)`** | `ValueError: Slice/Split cannot infer output shapes` or baked batch shape mismatch | Use `mx.unflatten`/`mx.flatten` in `shapeless=True`, or shape-cached `mx.compile(fn)` without `shapeless=True` for full attention blocks. |
| 9 | **`fit_predict()` leaving estimator unfitted** | `model.fit_predict(...); model.score(...)` raised `RuntimeError` | `fit_predict()` MUST populate `self._caches` / `self.recipe_` / `self.classes_`; reserve cache-freeing streaming for `fit_predict_all_quantiles()` / `fit_predict_proba()`. |
| 10 | **PyTorch `tabicl` parity test device mismatch on Mac** | `RuntimeError: weight on cpu but expected on mps` | Pass explicit `InferenceConfig` with `{"device": "cpu", "use_amp": False, "offload": False}` for `COL_CONFIG`/`ROW_CONFIG`/`ICL_CONFIG` when testing CPU PyTorch parity. |
| 11 | **Single-split unpaired TabArena Elo bias** | Strong models lose ~150–250 Elo due to Jensen's inequality when local fold ≠ OpenML fold | Always evaluate across all repeats/folds (`≥3` splits per dataset) and score with `average_seeds=True` and `method_type="baseline"`. |
| 12 | **Quantization scope** | Quantizing tiny `in_dim=1` (`y_lin`), Fourier cell embeddings, or gate layers ruins accuracy | Restrict `nn.quantize` predicate to `in_dim >= group_size and in_dim % group_size == 0` and exclude `cell_embedding`, `y_lin`, and `gate_`. |

---

## 4. Mandatory Verification Matrix Before Any Release or PR

Run every check below before merging a new backend or optimization:

1. **Full test suite (TF32 disabled for strict parity):**
   ```bash
   MLX_ENABLE_TF32=0 .venv/bin/pytest -v mlx_tabularfm/tests/
   ```
   Must pass:
   - Exact `float32` parity against official PyTorch checkpoints (`max_abs_diff < 5e-4` on real weights, `< 1e-4` on small synthetic models).
   - KV-cache record/replay equivalence & multi-replay immutability across `float32`, `float16`, `bfloat16` (`replay_drift == 0.0`).
   - Strict query isolation & query-order permutation equivariance.
   - `N_q = 0`, `N_q = 1`, `query_batch_size` chunking, `estimator_batch_size` slicing, `fit_predict` vs `fit + predict` equivalence.
   - `>10`-class classification (ECOC or mixed-radix + hierarchical).
   - Regression quantile monotonicity (`diff >= -1e-12`) & affine equivariance (`y' = a·y + b`).
   - Mixed pandas/Polars/NumPy/list inputs, `NaN`/`None`/`NaT`/`±inf`, all-constant & all-NaN tables, `≥50`-cardinality categoricals.
   - Zero-PyTorch & zero-sklearn/pandas isolated subprocess tests.
2. **Clean-room wheel build & Python 3.14 install test:**
   - `uv build --out-dir /tmp/rc_dist mlx_tabularfm` → **0 warnings**, verify `LICENSE` & `THIRD_PARTY_LICENSES.md` inside wheel.
   - Install wheel into a fresh Python 3.14 venv (only core deps: `mlx`, `numpy`, `scipy`, `safetensors`, `huggingface_hub`) and run `mlx-tabularfm list`, `mlx-tabularfm local`, and real pretrained regression + classification inference.
3. **Performance & memory regression check:**
   - Re-run `scripts/benchmark_runtime_mlx_vs_cpu.py` / `scripts/benchmark_tabicl_eval.py --skip-panel` (plus large-table `APSFailure` 76K×170 & `GiveMeSomeCredit` 150K×10 stress checks) whenever touching model kernels, batching, or post-processing.

---

## 5. Living-Document Maintenance Instructions for Future Agents

When you modify `mlx-tabularfm` or add a new model family:
- **Add new empirical findings** (e.g., new `mx.compile` capabilities in newer MLX versions, optimal `max_batch_cells` on newer Apple Silicon chips, or quantization thresholds) directly into Section 2.
- **Record every non-obvious bug you hit** as a new numbered row in Section 3 with its symptom and permanent regression test name.
- **Keep [CONVERSION_AND_BENCHMARK_REPORT.md](CONVERSION_AND_BENCHMARK_REPORT.md) high-level and human-focused:** put deep implementation checklists, API caveats, and agent instructions *here*, and reserve the main report for methodology, theoretical rationale, and verified benchmark results.
