# Contributing a New Tabular Foundation Model to `mlx-tabularfm`

`mlx-tabularfm` is an open, Apple Silicon MLX runtime for **commercially usable Tabular Foundation Models** (TFMs). Adding a new model family (e.g., TabICLv2, Mitra, TabDPT, LimiX, etc.) requires just one self-contained pull request.

> **Using an AI coding agent (Claude Code, Codex, Gemini, Cursor, Antigravity)?** Point it at [CONVERSION_AND_BENCHMARK_REPORT_LLM_guide.md](CONVERSION_AND_BENCHMARK_REPORT_LLM_guide.md) first — it captures every proven MLX optimization pattern, Apple Silicon memory rule, pitfall checklist, and verification test from our Kumo-Tabular & TabICLv2 ports.

## 1. Commercial-Use License Requirement

Every model registered in `mlx-tabularfm` **must be commercially usable** for both its code and its pretrained weights:

- Accepted SPDX / open-weight licenses (`ALLOWED_COMMERCIAL_LICENSES` in `mlx_tabularfm/registry.py`):
  `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `MPL-2.0`, `CC-BY-4.0`, `OpenMDW-1.0`, `OpenMDW-1.1`.
- Models with non-commercial or research-only weights are rejected by `register_model(...)` and CI.
- Include upstream copyright & license notices in `THIRD_PARTY_LICENSES.md` and in the Hugging Face MLX weight repo (`<Model>-mlx`).

## 2. Plugin Directory Layout

Create a single self-contained package under `mlx_tabularfm/models/<family>/`:

```text
mlx_tabularfm/models/<family>/
├── __init__.py      # Calls register_model(ModelSpec(...)) on import
├── model.py         # Native MLX nn.Module architecture + weight remapper
├── recipe.py        # Pure NumPy/SciPy preprocessing & postprocessing (zero PyTorch!)
├── weights.py       # HF .safetensors loader + optional .pt -> .safetensors converter
├── estimator.py     # Classifier and/or Regressor matching Tabular*Backend protocols
└── HF_README.md     # Model card template for <Model>-mlx on Hugging Face
```

Then import `<family>` inside `mlx_tabularfm/models/__init__.py` so it auto-registers on package import.

> **Out-of-tree plugins:** You can also ship a separate PyPI package that exposes an entry point under `[project.entry-points."mlx_tabularfm.models"]` pointing to a callable that invokes `register_model(...)`.

## 3. Shared Core Primitives You Can Reuse

- `mlx_tabularfm.core.cache`: `KVCacheEntry`, `MLXCache` (zero-transpose SDPA-native KV cache)
- `mlx_tabularfm.core.ecoc`: `ECOCMLX` (extends fixed-class models to arbitrary class counts)
- `mlx_tabularfm.core.dtypes`: `resolve_dtype`, `DTYPE_MAP`
- `mlx_tabularfm.core.mixins`: `SklearnBase`, `SklearnClassifierMixin`, `SklearnRegressorMixin` (zero hard dependency on `scikit-learn`)

## 4. Zero-PyTorch Runtime & PR Checklist

Before opening a PR, please verify:

1. **Zero PyTorch at inference time:** PyTorch may only be imported inside conversion functions (`convert_pt_to_safetensors`), never during `.fit()` / `.predict()`.
2. **Numerical parity:** Add a test verifying `max_abs_diff < 1e-3` in `float32` (`MLX_ENABLE_TF32=0`) against the official upstream PyTorch/JAX implementation.
3. **Conformance tests pass:** Run `MLX_ENABLE_TF32=0 pytest -v tests/` — `tests/test_platform_registry.py` automatically checks every registered model for license compliance, metadata completeness, and unified `TabularFM` / `TabularFMClassifier` / `TabularFMRegressor` API compatibility.
4. **Hugging Face MLX weights:** Export `.safetensors` weights as `<handle>/<Model>-mlx` with the exact upstream `LICENSE` file and `config.json`.
