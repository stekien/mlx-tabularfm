# Portions derived from TabPFN Extensions (Copyright 2025 Prior Labs GmbH, Apache-2.0)
# and NVIDIA structured-data-models (Copyright 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0).
# Ported to Apple Silicon MLX.
"""Error-Correcting Output Codes (ECOC) extending fixed-class tabular FMs to arbitrary class counts."""
from __future__ import annotations

import math
from typing import Callable

import mlx.core as mx
import numpy as np

from .cache import MLXCache


class ECOCMLX:
    """Extend a ``max_classes``-way MLX classifier to ``num_classes > max_classes`` via ECOC."""

    def __init__(self, max_classes: int = 10) -> None:
        self.max_classes = max_classes

    def __call__(
        self,
        model: Callable[..., mx.array],
        x: mx.array,
        y: mx.array,
        *,
        num_classes: int,
        num_members: int = 1,
        categorical_mask: mx.array | None = None,
        cache: MLXCache | None = None,
        seed: int = 0,
        seed_offset: int = 0,
    ) -> mx.array:
        """Predict class scores ``[..., R_query, num_classes]`` (logits if <=max_classes, else averaged log-probs)."""
        if num_classes <= self.max_classes:
            return model(x=x, y=y, categorical_mask=categorical_mask, cache=cache)[..., :num_classes]

        if cache is not None and cache.is_replaying:
            codebook_np: np.ndarray = cache["ecoc_codebook"]
            if num_classes != codebook_np.shape[-1]:
                raise ValueError(
                    f"'num_classes' must match cached ECOC codebook (expected {codebook_np.shape[-1]}, got {num_classes})"
                )
            sub_cache: MLXCache | None = cache["ecoc_model"]
        else:
            # Draw each member's codebook from its own deterministic per-member seed so
            # estimator_batch_size (1 vs 2 vs all) produces bit-identical codebooks!
            if num_members == 1:
                codebook_np = self._draw_codebook(num_classes, np.random.default_rng(seed + seed_offset))  # [T, K]
            else:
                codebook_np = np.stack(
                    [
                        self._draw_codebook(num_classes, np.random.default_rng(seed + seed_offset + m))
                        for m in range(num_members)
                    ],
                    axis=0,
                )  # [E, T, K]
            if cache is not None:
                cache["ecoc_codebook"] = codebook_np
                sub_cache = MLXCache()
                cache["ecoc_model"] = sub_cache
            else:
                sub_cache = None

        T = codebook_np.shape[-2]
        codebook = mx.array(codebook_np, dtype=mx.int32)

        if y.size == 0:
            y_mapped = mx.zeros((T, *y.shape), dtype=mx.int32)
        elif codebook.ndim == 2:
            y_flat = y.astype(mx.int32).reshape(-1)
            y_mapped = mx.take(codebook, y_flat, axis=1).reshape(T, *y.shape)
        else:
            E = codebook.shape[0]
            y_int = y.astype(mx.int32).reshape(E, -1)
            idx = mx.broadcast_to(y_int[:, None, :], (E, T, y_int.shape[1]))
            gathered = mx.take_along_axis(codebook, idx, axis=-1)
            y_mapped = mx.swapaxes(gathered.reshape(E, T, *y.shape[1:]), 0, 1)

        x_exp = mx.broadcast_to(x[None, ...], (T, *x.shape))
        mask_exp = (
            mx.broadcast_to(categorical_mask[None, ...], (T, *categorical_mask.shape))
            if categorical_mask is not None
            else None
        )

        logits = model(x=x_exp, y=y_mapped, categorical_mask=mask_exp, cache=sub_cache)

        if cache is not None and cache.is_recording and sub_cache is not None:
            sub_cache.freeze()

        if logits.shape[-2] == 0:
            return mx.zeros((*logits.shape[1:-1], num_classes), dtype=logits.dtype)

        if codebook.ndim == 2:
            index = codebook.reshape(T, *(1,) * (logits.ndim - 2), num_classes)
        else:
            E = codebook.shape[0]
            index = mx.swapaxes(codebook, 0, 1).reshape(T, E, *(1,) * (logits.ndim - 3), num_classes)

        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        index_exp = mx.broadcast_to(index, (*logits.shape[:-1], num_classes))
        scores = mx.take_along_axis(log_probs, index_exp, axis=-1)
        active = index != (self.max_classes - 1)
        num = mx.sum(mx.where(active, scores, mx.array(0.0, dtype=scores.dtype)), axis=0)
        den = mx.sum(active.astype(scores.dtype), axis=0)
        return num / den

    def _draw_codebook(self, num_classes: int, rng: np.random.Generator) -> np.ndarray:
        rest_idx = self.max_classes - 1
        num_codes = max(
            math.ceil(num_classes / rest_idx),
            4 * math.ceil(math.log(num_classes, self.max_classes)),
        )
        num_draws = 50 if num_classes <= 200 else 1
        codebook = np.full((num_draws, num_codes, num_classes), rest_idx, dtype=np.int32)
        coverage = np.zeros((num_draws, num_classes), dtype=np.float64)

        for t in range(num_codes):
            priority = coverage + 0.1 * rng.random((num_draws, num_classes))
            chosen = np.argsort(priority, axis=-1)[:, :rest_idx]
            symbols = np.argsort(rng.random((num_draws, rest_idx)), axis=-1).astype(np.int32)
            rows = np.arange(num_draws)[:, None]
            codebook[rows, t, chosen] = symbols
            np.add.at(coverage, (rows, chosen), 1.0)

        if num_draws == 1:
            return codebook[0]

        distance = np.zeros((num_draws, num_classes, num_classes), dtype=np.int64)
        for t in range(num_codes):
            c = codebook[:, t, :]
            distance += c[:, :, None] != c[:, None, :]
        r_idx, c_idx = np.triu_indices(num_classes, k=1)
        pairwise = distance[:, r_idx, c_idx]
        score = pairwise.min(axis=-1) * (pairwise.shape[-1] * num_codes + 1) + pairwise.sum(axis=-1)
        return codebook[int(np.argmax(score))]
