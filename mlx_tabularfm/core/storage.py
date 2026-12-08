# SPDX-License-Identifier: Apache-2.0
"""Local weight discovery, cache inspection, and explicit Hugging Face download/update helpers."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Literal

from ..registry import describe_models, get_model_spec


def verify_file_sha256(path: Path, expected_sha256: str) -> None:
    """Verify ``path`` matches ``expected_sha256`` (hex) before loading weights into memory."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest()
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise ValueError(
            f"SHA-256 integrity check FAILED for {path.name!r}!\n"
            f"  expected: {expected}\n"
            f"  actual:   {actual}\n"
            "Refusing to load potentially corrupted or tampered weights."
        )


@dataclass(frozen=True)
class LocalModelEntry:
    """Status of one registered ``(model, task)`` checkpoint on local disk."""

    model: str
    family: str
    task: Literal["regression", "classification"]
    available: bool
    size_mb: float | None = None
    source: str | None = None
    path: Path | None = None


def _find_local_for_spec(
    model: str,
    task: Literal["regression", "classification"],
    dtype: Literal["float16", "bfloat16", "float32"] = "float16",
    hf_repo: str | None = None,
    cache_dir: str | Path | None = None,
) -> tuple[Path, str] | None:
    spec = get_model_spec(model)
    resolved_repo = hf_repo or spec.mlx_hf_repo
    if spec.family == "kumo":
        from ..models.kumo.weights import find_local_kumo_weights

        size = spec.name.removeprefix("kumo-")
        return find_local_kumo_weights(
            task=task,
            size=size,  # type: ignore[arg-type]
            dtype=dtype,
            hf_repo=resolved_repo,
            cache_dir=cache_dir,
        )
    if spec.family == "tabicl":
        from ..models.tabicl.weights import find_local_tabicl_weights

        return find_local_tabicl_weights(
            task=task,
            dtype=dtype,
            hf_repo=resolved_repo,
            cache_dir=cache_dir,
        )
    return None


def list_local_models(
    family: str | None = None,
    dtype: Literal["float16", "bfloat16", "float32"] = "float16",
    cache_dir: str | Path | None = None,
    hf_repo: str | None = None,
    only_available: bool = False,
) -> list[LocalModelEntry]:
    """Inspect which registered models are already cached locally (zero network requests)."""
    entries: list[LocalModelEntry] = []
    for spec in describe_models():
        if family is not None and spec.family != family.lower():
            continue
        for task in spec.tasks:
            hit = _find_local_for_spec(spec.name, task, dtype=dtype, hf_repo=hf_repo, cache_dir=cache_dir)
            if hit is not None:
                path, src = hit
                size_mb = round(path.stat().st_size / (1024 ** 2), 1) if path.exists() else None
                entries.append(
                    LocalModelEntry(
                        model=spec.name,
                        family=spec.family,
                        task=task,
                        available=True,
                        size_mb=size_mb,
                        source=src,
                        path=path,
                    )
                )
            elif not only_available:
                entries.append(
                    LocalModelEntry(
                        model=spec.name,
                        family=spec.family,
                        task=task,
                        available=False,
                    )
                )
    return entries


def is_model_cached(
    model: str,
    task: Literal["regression", "classification"] | None = None,
    dtype: Literal["float16", "bfloat16", "float32"] = "float16",
    cache_dir: str | Path | None = None,
    hf_repo: str | None = None,
) -> bool:
    """Return ``True`` if ``model`` (for ``task``, or all supported tasks if ``None``) is cached locally."""
    spec = get_model_spec(model)
    tasks = (task,) if task is not None else spec.tasks
    return all(
        _find_local_for_spec(spec.name, t, dtype=dtype, hf_repo=hf_repo, cache_dir=cache_dir) is not None
        for t in tasks
    )


def download_model(
    model: str,
    task: Literal["all", "regression", "classification"] = "all",
    dtype: Literal["float16", "bfloat16", "float32"] = "float16",
    *,
    update: bool = False,
    cache_dir: str | Path | None = None,
    hf_repo: str | None = None,
) -> dict[str, Path]:
    """Download (or with ``update=True``, force-refresh from Hugging Face) weights for ``model``."""
    spec = get_model_spec(model)
    tasks = spec.tasks if task == "all" else (task,)
    for t in tasks:
        if t not in spec.tasks:
            raise ValueError(f"Model {spec.name!r} does not support task={t!r} (supports {spec.tasks}).")

    resolved_repo = hf_repo or spec.mlx_hf_repo
    out: dict[str, Path] = {}
    for t in tasks:
        if spec.family == "kumo":
            from ..models.kumo.weights import download_kumo_weights

            size = spec.name.removeprefix("kumo-")
            out[t] = download_kumo_weights(
                task=t,
                size=size,  # type: ignore[arg-type]
                dtype=dtype,
                hf_repo=resolved_repo,
                cache_dir=cache_dir,
                force_download=update,
            )
        elif spec.family == "tabicl":
            from ..models.tabicl.weights import download_tabicl_weights

            out[t] = download_tabicl_weights(
                task=t,
                dtype=dtype,
                hf_repo=resolved_repo,
                cache_dir=cache_dir,
                force_download=update,
            )
        else:
            raise ValueError(f"No built-in weight downloader registered for model family {spec.family!r}.")
    return out


__all__ = [
    "LocalModelEntry",
    "download_model",
    "is_model_cached",
    "list_local_models",
    "verify_file_sha256",
]
