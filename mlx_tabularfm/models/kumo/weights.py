# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight downloading, clean MLX .safetensors conversion, and loading for NVIDIA Kumo-Tabular."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Literal

import mlx.core as mx
from huggingface_hub import hf_hub_download, try_to_load_from_cache

from ...core.dtypes import DTYPE_MAP, dtype_name, resolve_dtype
from ...core.storage import verify_file_sha256
from .model import KumoTabularMLX, load_remapped_weights, remap_kumo_weights

NVIDIA_REPO = "nvidia/Kumo-Tabular"
NVIDIA_REVISION = "v1.0.0"
KUMO_MLX_REPO = "stekien/Kumo-Tabular-mlx"
KUMO_MLX_REVISION: str | None = None
EPICL_SAFETENSORS_REPO = "PotoSacho/epicl"

# Verified SHA-256 digests for native float16 MLX safetensors published in KUMO_MLX_REPO.
KUMO_MLX_SHA256: dict[str, str] = {
    "small/regressor.safetensors": "6c8543a8e334c6d55125467549c42f3ce22b09e9a85de2ad6a6801bd01808142",
    "small/classifier.safetensors": "ff105403a39a5cc4bb4bf0073979d066d737128cf7814836f2f9704350ae1198",
    "medium/regressor.safetensors": "68ea9df8b7a384df7cd1d0d84d3c2df688fdbd5ec9d31239105feea077c1514f",
    "medium/classifier.safetensors": "64995888582d3dc71435978ffabab5b28f3a44000515c2bae4660c7f59364da2",
    "large/regressor.safetensors": "3ed5ded0d89775e7ffd1e5913d2a81d369fdf003841875624b59e408973eb167",
    "large/classifier.safetensors": "2797ab84b04d56859c22c03c044be80f2b66482613f2e36cfcbd43ff25833e05",
}

_CACHE_DIR = Path.home() / ".cache" / "mlx_tabularfm" / "kumo"
_LEGACY_CACHE_DIR = Path.home() / ".cache" / "kumo_mlx"

__all__ = [
    "DTYPE_MAP",
    "EPICL_SAFETENSORS_REPO",
    "KUMO_MLX_REPO",
    "KUMO_MLX_REVISION",
    "KUMO_MLX_SHA256",
    "NVIDIA_REPO",
    "NVIDIA_REVISION",
    "convert_pt_to_safetensors",
    "download_kumo_weights",
    "find_local_kumo_weights",
    "load_kumo_model",
    "resolve_dtype",
]


def _resolve_kumo_mlx_repo(hf_repo: str | None) -> str:
    return hf_repo or os.environ.get("MLX_TABULARFM_KUMO_REPO") or os.environ.get("KUMO_MLX_HF_REPO") or KUMO_MLX_REPO


def _maybe_verify_kumo_sha256(path: Path, repo: str, rel_name: str, verify_sha256: bool) -> None:
    if verify_sha256 and repo == KUMO_MLX_REPO and rel_name in KUMO_MLX_SHA256:
        verify_file_sha256(path, KUMO_MLX_SHA256[rel_name])


def _torch_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("torch") is not None


def _try_hf_cache(repo: str, filename: str, revision: str | None = None) -> Path | None:
    """Zero-network lookup in the local Hugging Face Hub cache."""
    try:
        hit = try_to_load_from_cache(repo_id=repo, filename=filename, revision=revision)
    except Exception:
        return None
    if isinstance(hit, str):
        p = Path(hit)
        if p.exists():
            return p
    return None


def find_local_kumo_weights(
    task: Literal["regression", "classification"] = "regression",
    size: Literal["small", "medium", "large"] = "small",
    dtype: Literal["float16", "bfloat16", "float32"] = "float16",
    hf_repo: str | None = None,
    source: Literal["auto", "hf_mlx", "nvidia", "epicl"] = "auto",
    cache_dir: str | Path | None = None,
    revision: str | None = None,
) -> tuple[Path, str] | None:
    """Check whether Kumo-Tabular MLX weights are already stored locally (zero network requests).

    Returns ``(path, source_label)`` if cached locally, else ``None``.
    """
    repo = _resolve_kumo_mlx_repo(hf_repo)
    rev = revision if revision is not None else (KUMO_MLX_REVISION if repo == KUMO_MLX_REPO else None)
    stem = "classifier" if task == "classification" else "regressor"
    rel_name = f"{size}/{stem}.safetensors"

    # Prefer exact float32 local cache when float32 is requested unless hf_mlx/hf_repo is explicitly forced.
    prefer_hf_mlx = source == "hf_mlx" or hf_repo is not None or dtype != "float32"
    if prefer_hf_mlx and repo and source in ("auto", "hf_mlx"):
        hit = _try_hf_cache(repo, rel_name, revision=rev)
        if hit is not None:
            return hit, "hf_cache"

    cdir = Path(cache_dir) if cache_dir is not None else _CACHE_DIR
    candidate_dtypes = (dtype,) if dtype == "float32" else (dtype, "bfloat16" if dtype == "float16" else "float16")
    for dt in candidate_dtypes:
        filename = f"kumo_{size}_{stem}_{dt}.safetensors"
        cached_st = cdir / filename
        if cached_st.exists():
            return cached_st, "local_cache"
        if cache_dir is None:
            legacy_st = _LEGACY_CACHE_DIR / filename
            if legacy_st.exists():
                return legacy_st, "local_cache"

    if not prefer_hf_mlx and repo and source == "auto" and not _torch_available():
        hit = _try_hf_cache(repo, rel_name, revision=rev)
        if hit is not None:
            return hit, "hf_cache"

    if source in ("auto", "epicl") and task == "regression" and size in ("small", "large"):
        hit = _try_hf_cache(EPICL_SAFETENSORS_REPO, f"kumo-{size}.safetensors")
        if hit is not None:
            return hit, "hf_cache"

    return None


def convert_pt_to_safetensors(
    pt_path: str | Path,
    out_path: str | Path,
    dtype: Literal["float16", "bfloat16", "float32", "keep"] = "float16",
    remap_for_mlx: bool = True,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Convert an official NVIDIA Kumo-Tabular ``.pt`` checkpoint into a clean MLX ``.safetensors`` file.

    Uses ``mx.save_safetensors`` so native ``bfloat16``/``float16`` weights are written at half the
    disk/memory footprint (keeping learned Fourier frequencies ``num_freq``/``cat_freq`` in ``float32``
    for phase accuracy). Requires PyTorch only during this one-time conversion step.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Converting a PyTorch .pt checkpoint requires torch (`pip install mlx-tabularfm[convert]`). "
            "If you already have a .safetensors checkpoint or an MLX Hugging Face repo (e.g. Kumo-Tabular-mlx), "
            "pass `weights=` or `hf_repo=`."
        ) from exc

    raw = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    state_dict = raw.get("state_dict", raw.get("model", raw)) if isinstance(raw, dict) else raw

    mx_tensors: dict[str, mx.array] = {}
    target_dtype = None if dtype == "keep" else resolve_dtype(dtype)

    for k, v in state_dict.items():
        t = v.detach().cpu()
        # PyTorch bfloat16 -> float32 numpy -> MLX bfloat16 (exact bit-preserving roundtrip)
        was_bf16 = t.dtype == torch.bfloat16
        arr = mx.array(t.float().numpy())
        if k.endswith(("num_freq", "cat_freq")):
            arr = arr.astype(mx.float32)
        elif target_dtype is not None and mx.issubdtype(arr.dtype, mx.floating):
            arr = arr.astype(target_dtype)
        elif was_bf16:
            arr = arr.astype(mx.bfloat16)
        mx_tensors[k] = arr

    if remap_for_mlx:
        mx_tensors = dict(remap_kumo_weights(mx_tensors))

    meta = {
        "format": "mlx",
        "model_family": "kumo-tabular",
        "source_repo": NVIDIA_REPO,
        "source_revision": NVIDIA_REVISION,
        "license": "OpenMDW-1.1",
        "dtype": dtype,
    }
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out), mx_tensors, metadata=meta)
    return out


def download_kumo_weights(
    task: Literal["regression", "classification"] = "regression",
    size: Literal["small", "medium", "large"] = "small",
    dtype: Literal["float16", "bfloat16", "float32"] = "float16",
    hf_repo: str | None = None,
    source: Literal["auto", "hf_mlx", "nvidia", "epicl"] = "auto",
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    force_download: bool = False,
    revision: str | None = None,
    verify_sha256: bool = True,
) -> Path:
    """Resolve and (if not already cached locally) download pretrained NVIDIA Kumo-Tabular weights.

    **Local-first behavior:** Unless ``force_download=True``, this function checks local caches
    (``~/.cache/huggingface/hub`` and ``~/.cache/mlx_tabularfm/kumo``) with zero network requests
    before contacting Hugging Face Hub. Pass ``local_files_only=True`` to forbid downloads, or
    ``force_download=True`` to explicitly pull the latest weights from Hugging Face.

    Weights fetched from the default official MLX repository (:data:`KUMO_MLX_REPO`) are verified
    against :data:`KUMO_MLX_SHA256` before loading unless ``verify_sha256=False``.
    """
    repo = _resolve_kumo_mlx_repo(hf_repo)
    rev = revision if revision is not None else (KUMO_MLX_REVISION if repo == KUMO_MLX_REPO else None)
    stem = "classifier" if task == "classification" else "regressor"
    rel_name = f"{size}/{stem}.safetensors"

    if not force_download:
        local = find_local_kumo_weights(
            task=task,
            size=size,
            dtype=dtype,
            hf_repo=hf_repo,
            source=source,
            cache_dir=cache_dir,
            revision=revision,
        )
        if local is not None:
            local_path, local_src = local
            if local_src == "hf_cache" and local_path.name == f"{stem}.safetensors":
                _maybe_verify_kumo_sha256(local_path, repo, rel_name, verify_sha256)
            return local_path

    if local_files_only:
        raise FileNotFoundError(
            f"Kumo-Tabular weights (size={size!r}, task={task!r}) were not found in local cache and "
            f"local_files_only=True. Download them first via `mlx-tabularfm download kumo-{size}` "
            f"or pass `local_files_only=False`."
        )

    prefer_hf_mlx = source == "hf_mlx" or hf_repo is not None or dtype != "float32" or not _torch_available()
    if prefer_hf_mlx and repo and source in ("auto", "hf_mlx"):
        try:
            dl_path = Path(hf_hub_download(repo, rel_name, revision=rev, force_download=force_download))
        except Exception:
            if source == "hf_mlx" or not _torch_available():
                raise
        else:
            # Never catch SHA-256 verification failures: tampered/corrupted weights must abort immediately.
            _maybe_verify_kumo_sha256(dl_path, repo, rel_name, verify_sha256)
            return dl_path

    cdir = Path(cache_dir) if cache_dir is not None else _CACHE_DIR
    filename = f"kumo_{size}_{stem}_{dtype}.safetensors"
    cached_st = cdir / filename
    if cached_st.exists() and not force_download:
        return cached_st

    if source in ("auto", "epicl") and task == "regression" and size in ("small", "large"):
        try:
            return Path(
                hf_hub_download(EPICL_SAFETENSORS_REPO, f"kumo-{size}.safetensors", force_download=force_download)
            )
        except Exception:
            if source == "epicl":
                raise

    pt_path = Path(
        hf_hub_download(NVIDIA_REPO, f"{size}/{stem}.pt", revision=NVIDIA_REVISION, force_download=force_download)
    )
    return convert_pt_to_safetensors(pt_path, cached_st, dtype=dtype, remap_for_mlx=True)


def load_kumo_model(
    task: Literal["regression", "classification"] = "regression",
    size: Literal["small", "medium", "large"] = "small",
    dtype: Literal["float16", "bfloat16", "float32"] | mx.Dtype = "float16",
    quantize: Literal[None, "int8", "int4"] = None,
    weights: str | Path | dict[str, mx.array] | None = None,
    hf_repo: str | None = None,
    source: Literal["auto", "hf_mlx", "nvidia", "epicl"] = "auto",
    local_files_only: bool = False,
    force_download: bool = False,
    cache_dir: str | Path | None = None,
    verify_sha256: bool = True,
) -> KumoTabularMLX:
    """Construct ``KumoTabularMLX``, load weights (local-first), cast to ``dtype``, and optionally quantize."""
    mx_dtype = resolve_dtype(dtype)
    assert mx_dtype is not None
    cache_dtype = dtype_name(mx_dtype)

    model = KumoTabularMLX(task=task, size=size)
    if isinstance(weights, dict):
        load_remapped_weights(model, weights, dtype=mx_dtype)
    else:
        if weights is None:
            wpath = download_kumo_weights(
                task=task,
                size=size,
                dtype=cache_dtype,
                hf_repo=hf_repo,
                source=source,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                force_download=force_download,
                verify_sha256=verify_sha256,
            )
        else:
            wpath = Path(weights)
            if wpath.suffix in (".pt", ".pth", ".ckpt"):
                digest = hashlib.sha256(f"{wpath.resolve()}:{cache_dtype}".encode()).hexdigest()[:12]
                out_st = _CACHE_DIR / f"{wpath.stem}_{cache_dtype}_{digest}.safetensors"
                if not out_st.exists():
                    convert_pt_to_safetensors(wpath, out_st, dtype=cache_dtype, remap_for_mlx=True)
                wpath = out_st

        raw_weights = mx.load(str(wpath))
        load_remapped_weights(model, raw_weights, dtype=mx_dtype)

    if quantize is not None:
        bits = 8 if quantize == "int8" else 4 if quantize == "int4" else None
        if bits is None:
            raise ValueError(f"Unsupported quantize={quantize!r}; expected None, 'int8', or 'int4'")
        model.quantize_weights(bits=bits)

    return model
