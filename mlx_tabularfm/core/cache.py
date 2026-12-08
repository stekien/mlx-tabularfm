# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic SDPA-native KV cache primitives for in-context tabular foundation models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx


@dataclass
class KVCacheEntry:
    """Cached key/value projections in SDPA-native ``[..., H, KV, head_dim]`` layout."""

    key: mx.array
    value: mx.array


class MLXCache:
    """Record/replay cache for in-context tabular transformer blocks."""

    def __init__(self) -> None:
        self._recording = True
        self._items: dict[str, Any] = {}

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def is_replaying(self) -> bool:
        return not self._recording

    def freeze(self) -> "MLXCache":
        """Switch from recording context states to replaying them on query batches."""
        self._recording = False
        return self

    def arrays(self) -> list[mx.array]:
        """Collect all MLX arrays stored in this cache (recursively) for ``mx.eval``."""
        out: list[mx.array] = []
        for v in self._items.values():
            if isinstance(v, KVCacheEntry):
                out.append(v.key)
                out.append(v.value)
            elif isinstance(v, MLXCache):
                out.extend(v.arrays())
            elif isinstance(v, mx.array):
                out.append(v)
        return out

    def __getitem__(self, key: str) -> Any:
        return self._items[key]

    def __setitem__(self, key: str, value: Any) -> None:
        if not self._recording:
            raise RuntimeError("MLXCache is frozen (replay mode)")
        self._items[key] = value
