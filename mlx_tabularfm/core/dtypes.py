# SPDX-License-Identifier: Apache-2.0
"""Dtype utilities shared across all mlx-tabularfm model backends."""
from __future__ import annotations

import functools
import math
from typing import Literal

import mlx.core as mx

DTYPE_MAP: dict[str, mx.Dtype] = {
    "float32": mx.float32,
    "fp32": mx.float32,
    "bfloat16": mx.bfloat16,
    "bf16": mx.bfloat16,
    "float16": mx.float16,
    "fp16": mx.float16,
}


def resolve_dtype(dtype: str | mx.Dtype | None) -> mx.Dtype | None:
    """Resolve a string dtype alias ('float16', 'bfloat16', 'float32', etc.) into an ``mx.Dtype``."""
    if dtype is None or isinstance(dtype, mx.Dtype):
        return dtype
    key = dtype.lower()
    if key not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype={dtype!r}; expected 'float16', 'bfloat16', or 'float32'")
    return DTYPE_MAP[key]


def dtype_name(dtype: mx.Dtype) -> Literal["float16", "bfloat16", "float32"]:
    """Return canonical string name for an ``mx.Dtype``."""
    if dtype == mx.float32:
        return "float32"
    if dtype == mx.bfloat16:
        return "bfloat16"
    return "float16"


@functools.lru_cache(maxsize=1)
def recommended_gpu_memory_bytes() -> int:
    """Query Apple Silicon recommended Metal working set size in bytes (cached, 16 GiB fallback)."""
    for fn in (getattr(mx, "device_info", None), getattr(getattr(mx, "metal", None), "device_info", None)):
        if callable(fn):
            try:
                info = fn()
                val = int(info.get("max_recommended_working_set_size", 0))
                if val > 0:
                    return val
            except Exception:
                pass
    return 16 * (1024 ** 3)


def compute_auto_batch_slices(
    n_members: int,
    n_rows: int = 0,
    n_cols: int = 0,
    *,
    max_batch_cells: int = 200_000,
    bytes_per_cell: int = 3_500,
    bytes_per_row: int = 24_000,
    budget_fraction: float = 0.25,
) -> list[slice]:
    """Compute balanced estimator batch slices respecting both Apple Silicon SLC cache sweet-spot and Metal RAM.

    Batching small tables (e.g. <=20K cells/member) across all E estimators improves GPU occupancy,
    while capping total cells per batch around ``max_batch_cells`` (~200K) avoids SLC cache thrashing
    and excessive chunking barriers on medium/large tables (5K–20K+ rows). On memory-constrained Macs
    (8–16 GB), the RAM budget automatically scales ``raw_bs`` down further to prevent OOM.
    """
    if n_members <= 1:
        return [slice(0, n_members)]
    budget = max(512 * (1024 ** 2), int(recommended_gpu_memory_bytes() * budget_fraction))
    n_cells = max(0, int(n_rows)) * max(0, int(n_cols))
    bytes_per_est = max(n_cells * bytes_per_cell, max(0, int(n_rows)) * bytes_per_row, 64 * (1024 ** 2))
    ram_bs = max(1, budget // bytes_per_est)
    cache_bs = max(1, max_batch_cells // n_cells) if n_cells > 0 else n_members
    raw_bs = max(1, min(n_members, ram_bs, cache_bs))
    # Balance slices evenly (e.g., 8 members with raw_bs=6 -> [4, 4] rather than [6, 2])
    n_batches = math.ceil(n_members / raw_bs)
    bs = math.ceil(n_members / n_batches)
    return [slice(s, min(s + bs, n_members)) for s in range(0, n_members, bs)]
