# SPDX-FileCopyrightText: Copyright (c) 2025, Soda team @ Inria.
# SPDX-License-Identifier: BSD-3-Clause
"""Weight downloading, .ckpt -> MLX .safetensors conversion, and loading for TabICLv2."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Literal

import mlx.core as mx
from huggingface_hub import hf_hub_download, try_to_load_from_cache

from ...core.dtypes import dtype_name, resolve_dtype
from ...core.storage import verify_file_sha256
from .model import TABICL_CONFIGS, TabICLMLX, load_remapped_tabicl_weights, remap_tabicl_weights

TABICL_UPSTREAM_REPO = "jingang/TabICL"
TABICL_MLX_REPO = "stekien/TabICLv2-mlx"
TABICL_MLX_REVISION: str | None = None
TABICL_CKPT_FILES: dict[str, str] = {
    "classification": "tabicl-classifier-v2-20260212.ckpt",
    "regression": "tabicl-regressor-v2-20260212.ckpt",
}

# Verified SHA-256 digests for native float16 MLX safetensors published in TABICL_MLX_REPO.
TABICL_MLX_SHA256: dict[str, str] = {
    "classifier.safetensors": "0587caf3ba2138f4647ec1159f6c4f2eb3ad7af3f73c9f5fce0c43cf52c491b8",
    "regressor.safetensors": "76123b65882b0c8e2f1ae40ed1265dcd2e45394ab9e163ab094c1562fad5455b",
}

_CACHE_DIR = Path.home() / ".cache" / "mlx_tabularfm" / "tabicl"


def _resolve_tabicl_mlx_repo(hf_repo: str | None) -> str:
    return hf_repo or os.environ.get("MLX_TABULARFM_TABICL_REPO") or TABICL_MLX_REPO


def _maybe_verify_tabicl_sha256(path: Path, repo: str, rel_name: str, verify_sha256: bool) -> None:
    if verify_sha256 and repo == TABICL_MLX_REPO and rel_name in TABICL_MLX_SHA256:
        verify_file_sha256(path, TABICL_MLX_SHA256[rel_name])


def _torch_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("torch") is not None


def _try_hf_cache(repo: str, filename: str, revision: str | None = None) -> Path | None:
    try:
        hit = try_to_load_from_cache(repo_id=repo, filename=filename, revision=revision)
    except Exception:
        return None
    if isinstance(hit, str):
        p = Path(hit)
        if p.exists():
            return p
    return None


def find_local_tabicl_weights(
    task: Literal["classification", "regression"] = "classification",
    dtype: Literal["float16", "bfloat16", "float32"] = "float16",
    hf_repo: str | None = None,
    cache_dir: str | Path | None = None,
    revision: str | None = None,
) -> tuple[Path, str] | None:
    """Check whether TabICLv2 MLX weights are already stored locally (zero network requests)."""
    repo = _resolve_tabicl_mlx_repo(hf_repo)
    rev = revision if revision is not None else (TABICL_MLX_REVISION if repo == TABICL_MLX_REPO else None)
    stem = "classifier" if task == "classification" else "regressor"
    rel_name = f"{stem}.safetensors"

    prefer_hf_mlx = hf_repo is not None or dtype != "float32"
    if prefer_hf_mlx and repo:
        hit = _try_hf_cache(repo, rel_name, revision=rev)
        if hit is not None:
            return hit, "hf_cache"

    cdir = Path(cache_dir) if cache_dir is not None else _CACHE_DIR
    candidate_dtypes = (dtype,) if dtype == "float32" else (dtype, "bfloat16" if dtype == "float16" else "float16")
    for dt in candidate_dtypes:
        cached_st = cdir / f"tabiclv2_{stem}_{dt}.safetensors"
        if cached_st.exists():
            return cached_st, "local_cache"

    if not prefer_hf_mlx and repo and not _torch_available():
        hit = _try_hf_cache(repo, rel_name, revision=rev)
        if hit is not None:
            return hit, "hf_cache"

    return None


def convert_tabicl_ckpt_to_safetensors(
    pt_path: str | Path,
    out_path: str | Path,
    dtype: Literal["float16", "bfloat16", "float32", "keep"] = "float16",
    remap_for_mlx: bool = True,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Convert an official ``jingang/TabICL`` ``.ckpt`` checkpoint into a clean MLX ``.safetensors`` file.

    Splits fused ``in_proj_weight`` / ``in_proj_bias`` into ``q_proj`` and ``kv_proj``, drops static
    ``rope.freqs``, preserves the upstream ``config`` JSON in metadata, and embeds ``BSD-3-Clause``
    license provenance. Requires PyTorch only during this one-time conversion step.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Converting a PyTorch TabICL .ckpt checkpoint requires torch (`pip install mlx-tabularfm[convert]`). "
            "If you already have MLX .safetensors weights (e.g. TabICLv2-mlx), pass `weights=` or `hf_repo=`."
        ) from exc

    raw = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    state_dict = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    cfg = raw.get("config") if isinstance(raw, dict) else None

    target_dtype = None if dtype == "keep" else resolve_dtype(dtype)
    mx_tensors: dict[str, mx.array] = {}
    for k, v in state_dict.items():
        t = v.detach().cpu()
        arr = mx.array(t.float().numpy())
        if target_dtype is not None and mx.issubdtype(arr.dtype, mx.floating):
            arr = arr.astype(target_dtype)
        mx_tensors[k] = arr

    if remap_for_mlx:
        mx_tensors = dict(remap_tabicl_weights(mx_tensors))

    meta: dict[str, str] = {
        "format": "mlx",
        "model_family": "tabicl-v2",
        "source_repo": TABICL_UPSTREAM_REPO,
        "license": "BSD-3-Clause",
        "dtype": dtype,
    }
    if cfg is not None:
        meta["config"] = json.dumps(cfg)
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out), mx_tensors, metadata=meta)
    return out


def download_tabicl_weights(
    task: Literal["classification", "regression"] = "classification",
    dtype: Literal["float16", "bfloat16", "float32"] = "float16",
    hf_repo: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    force_download: bool = False,
    revision: str | None = None,
    verify_sha256: bool = True,
) -> Path:
    """Resolve and (if not already cached locally) download pretrained TabICLv2 weights as MLX ``.safetensors``.

    **Local-first behavior:** Checks local caches with zero network requests unless ``force_download=True``.
    Pass ``local_files_only=True`` to require a local copy, or ``force_download=True`` to update from HF.

    Weights fetched from the default official MLX repository (:data:`TABICL_MLX_REPO`) are verified
    against :data:`TABICL_MLX_SHA256` before loading unless ``verify_sha256=False``.
    """
    repo = _resolve_tabicl_mlx_repo(hf_repo)
    rev = revision if revision is not None else (TABICL_MLX_REVISION if repo == TABICL_MLX_REPO else None)
    stem = "classifier" if task == "classification" else "regressor"
    rel_name = f"{stem}.safetensors"

    if not force_download:
        local = find_local_tabicl_weights(
            task=task, dtype=dtype, hf_repo=hf_repo, cache_dir=cache_dir, revision=revision
        )
        if local is not None:
            local_path, local_src = local
            if local_src == "hf_cache" and local_path.name == rel_name:
                _maybe_verify_tabicl_sha256(local_path, repo, rel_name, verify_sha256)
            return local_path

    if local_files_only:
        raise FileNotFoundError(
            f"TabICLv2 weights (task={task!r}) were not found in local cache and local_files_only=True. "
            f"Download them first via `mlx-tabularfm download tabicl-v2` or pass `local_files_only=False`."
        )

    prefer_hf_mlx = hf_repo is not None or dtype != "float32" or not _torch_available()
    if prefer_hf_mlx and repo:
        try:
            dl_path = Path(hf_hub_download(repo, rel_name, revision=rev, force_download=force_download))
        except Exception:
            if hf_repo is not None or not _torch_available():
                raise
        else:
            # Never catch SHA-256 verification failures: tampered/corrupted weights must abort immediately.
            _maybe_verify_tabicl_sha256(dl_path, repo, rel_name, verify_sha256)
            return dl_path

    cdir = Path(cache_dir) if cache_dir is not None else _CACHE_DIR
    cached_st = cdir / f"tabiclv2_{stem}_{dtype}.safetensors"
    if cached_st.exists() and not force_download:
        return cached_st

    ckpt_path = Path(hf_hub_download(TABICL_UPSTREAM_REPO, TABICL_CKPT_FILES[task], force_download=force_download))
    return convert_tabicl_ckpt_to_safetensors(
        ckpt_path,
        cached_st,
        dtype=dtype,
        remap_for_mlx=True,
        metadata={"task": task, "source_file": TABICL_CKPT_FILES[task]},
    )


def load_tabicl_model(
    task: Literal["classification", "regression"] = "classification",
    dtype: Literal["float16", "bfloat16", "float32"] | mx.Dtype = "float16",
    quantize: Literal[None, "int8", "int4"] = None,
    weights: str | Path | dict[str, mx.array] | None = None,
    hf_repo: str | None = None,
    config: dict | None = None,
    local_files_only: bool = False,
    force_download: bool = False,
    cache_dir: str | Path | None = None,
    verify_sha256: bool = True,
) -> TabICLMLX:
    """Construct ``TabICLMLX``, load weights (local-first), cast to ``dtype``, and optionally quantize."""
    mx_dtype = resolve_dtype(dtype)
    assert mx_dtype is not None
    cache_dtype = dtype_name(mx_dtype)

    resolved_cfg = dict(TABICL_CONFIGS[task])
    if config:
        resolved_cfg.update(config)

    if isinstance(weights, dict):
        model = TabICLMLX(task=task, config=resolved_cfg)
        load_remapped_tabicl_weights(model, weights, dtype=mx_dtype)
    else:
        if weights is None:
            wpath = download_tabicl_weights(
                task=task,
                dtype=cache_dtype,
                hf_repo=hf_repo,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                force_download=force_download,
                verify_sha256=verify_sha256,
            )
        else:
            wpath = Path(weights)
            if wpath.suffix in (".ckpt", ".pt", ".pth"):
                digest = hashlib.sha256(f"{wpath.resolve()}:{cache_dtype}".encode()).hexdigest()[:12]
                out_st = _CACHE_DIR / f"{wpath.stem}_{cache_dtype}_{digest}.safetensors"
                if not out_st.exists():
                    convert_tabicl_ckpt_to_safetensors(wpath, out_st, dtype=cache_dtype, remap_for_mlx=True)
                wpath = out_st

        raw_weights, meta = mx.load(str(wpath), return_metadata=True)
        if config is None and isinstance(meta, dict) and "config" in meta:
            resolved_cfg.update(json.loads(meta["config"]))
        model = TabICLMLX(task=task, config=resolved_cfg)
        load_remapped_tabicl_weights(model, raw_weights, dtype=mx_dtype)

    if quantize is not None:
        bits = 8 if quantize == "int8" else 4 if quantize == "int4" else None
        if bits is None:
            raise ValueError(f"Unsupported quantize={quantize!r}; expected None, 'int8', or 'int4'")
        model.quantize_weights(bits=bits)

    return model
