# SPDX-FileCopyrightText: Copyright (c) 2025, Soda team @ Inria.
# SPDX-License-Identifier: BSD-3-Clause
# Ported to Apple Silicon MLX for mlx-tabularfm.
"""High-performance Apple Silicon MLX implementation of TabICLv2 (Inria Soda).

Apple Silicon / MLX optimizations included:
- **Split ``q_proj`` / ``kv_proj`` attention weights**: eliminates runtime slicing of PyTorch's
  fused ``in_proj_weight`` and enables native ``nn.quantize`` (``int8`` / ``int4``) on every
  attention projection.
- **Zero-allocation ``OneHotAndLinear``**: replaces dense one-hot + GEMM with direct column gather
  ``weight[:, y].T + bias`` (mathematically exact).
- **Skip-free CLS slot reservation**: avoids running the 3-block SetTransformer on the 4 dummy
  ``-100.0`` CLS slots and prepends ``cls_tokens`` directly before ``RowInteraction`` (exact).
- **Fused Metal kernels**: ``mx.fast.layer_norm``, ``mx.fast.rope(..., traditional=False)``,
  ``mx.fast.scaled_dot_product_attention``, and ``mx.compile(..., shapeless=True)`` fused
  Pre-LayerNorm + FFN residual and QASSMax modulation kernels.
- **SDPA-native KV caching + column/row activation chunking**: caches Stage-1 ISAB inducing KVs
  and Stage-3 ICL KVs directly in ``[..., H, KV, D]`` layout while bounding peak Metal RAM on
  large tables.
"""
from __future__ import annotations

import math
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ...core.cache import KVCacheEntry, MLXCache

TABICL_CONFIGS: dict[str, dict[str, Any]] = {
    "classification": {
        "max_classes": 10,
        "num_quantiles": 999,
        "embed_dim": 128,
        "col_num_blocks": 3,
        "col_nhead": 8,
        "col_num_inds": 128,
        "col_feature_group": "same",
        "col_feature_group_size": 3,
        "col_target_aware": True,
        "col_ssmax": "qassmax-mlp-elementwise",
        "row_num_blocks": 3,
        "row_nhead": 8,
        "row_num_cls": 4,
        "row_rope_base": 100000.0,
        "row_rope_interleaved": False,
        "icl_num_blocks": 12,
        "icl_nhead": 8,
        "icl_ssmax": "qassmax-mlp-elementwise",
        "ff_factor": 2,
        "norm_first": True,
        "bias_free_ln": False,
    },
    "regression": {
        "max_classes": 0,
        "num_quantiles": 999,
        "embed_dim": 128,
        "col_num_blocks": 3,
        "col_nhead": 8,
        "col_num_inds": 128,
        "col_feature_group": "same",
        "col_feature_group_size": 3,
        "col_target_aware": True,
        "col_ssmax": "qassmax-mlp-elementwise",
        "row_num_blocks": 3,
        "row_nhead": 8,
        "row_num_cls": 4,
        "row_rope_base": 100000.0,
        "row_rope_interleaved": False,
        "icl_num_blocks": 12,
        "icl_nhead": 8,
        "icl_ssmax": "qassmax-mlp-elementwise",
        "ff_factor": 2,
        "norm_first": True,
        "bias_free_ln": True,
    },
}

_LN_EPS = 1e-5


def _ln_ffn_res_bias_impl(
    x: mx.array,
    ln_w: mx.array,
    ln_b: mx.array,
    w1: mx.array,
    b1: mx.array,
    w2: mx.array,
    b2: mx.array,
) -> mx.array:
    h = mx.fast.layer_norm(x, ln_w.astype(x.dtype), ln_b.astype(x.dtype), _LN_EPS)
    h = h @ w1.T + b1
    h = nn.gelu(h)
    h = h @ w2.T + b2
    return x + h


def _ln_ffn_res_nobias_impl(
    x: mx.array,
    ln_w: mx.array,
    w1: mx.array,
    b1: mx.array,
    w2: mx.array,
    b2: mx.array,
) -> mx.array:
    h = mx.fast.layer_norm(x, ln_w.astype(x.dtype), None, _LN_EPS)
    h = h @ w1.T + b1
    h = nn.gelu(h)
    h = h @ w2.T + b2
    return x + h


def _qassmax_apply_impl(q: mx.array, base_scales: mx.array, q_mod_logits: mx.array) -> mx.array:
    return q * (base_scales * (1.0 + mx.tanh(q_mod_logits)))


_compiled_ln_ffn_res_bias = mx.compile(_ln_ffn_res_bias_impl, shapeless=True)
_compiled_ln_ffn_res_nobias = mx.compile(_ln_ffn_res_nobias_impl, shapeless=True)
_compiled_qassmax_apply = mx.compile(_qassmax_apply_impl, shapeless=True)


class LayerNorm(nn.Module):
    """LayerNorm matching ``torch.nn.LayerNorm(..., bias=bias)`` via ``mx.fast.layer_norm``."""

    def __init__(self, dims: int, eps: float = _LN_EPS, bias: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.has_bias = bias
        self.weight = mx.ones((dims,))
        if bias:
            self.bias = mx.zeros((dims,))

    def __call__(self, x: mx.array) -> mx.array:
        b = self.bias.astype(x.dtype) if self.has_bias else None
        return mx.fast.layer_norm(x, self.weight.astype(x.dtype), b, self.eps)


class OneHotAndLinear(nn.Module):
    """Exact zero-allocation equivalent of ``F.linear(F.one_hot(y, num_classes), weight, bias)``."""

    def __init__(self, num_classes: int, embed_dim: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.weight = mx.zeros((embed_dim, num_classes))
        self.bias = mx.zeros((embed_dim,))

    def __call__(self, y_idx: mx.array) -> mx.array:
        idx = y_idx.astype(mx.int32)
        # weight: [embed_dim, num_classes] -> weight.T: [num_classes, embed_dim]
        return mx.take(self.weight.T, idx, axis=0) + self.bias


class QASSMaxMLP(nn.Module):
    """Query-Aware Scalable Softmax (elementwise or per-head) matching TabICLv2 ``QASSMaxMLP``."""

    def __init__(self, num_heads: int, head_dim: int, n_hidden: int = 64, elementwise: bool = True) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.elementwise = elementwise
        base_out = num_heads * head_dim if elementwise else num_heads
        query_out = head_dim if elementwise else 1

        self.base_mlp_0 = nn.Linear(1, n_hidden, bias=True)
        self.base_mlp_2 = nn.Linear(n_hidden, base_out, bias=True)
        self.query_mlp_0 = nn.Linear(head_dim, n_hidden, bias=True)
        self.query_mlp_2 = nn.Linear(n_hidden, query_out, bias=True)

    def __call__(self, q: mx.array, src_len: int) -> mx.array:
        # q: [..., num_heads, tgt_len, head_dim]
        logn = mx.array([[math.log(max(src_len, 1))]], dtype=q.dtype)
        b = self.base_mlp_2(nn.gelu(self.base_mlp_0(logn)))
        if self.elementwise:
            base_scales = b.reshape(*(1,) * (q.ndim - 3), self.num_heads, 1, self.head_dim)
        else:
            base_scales = b.reshape(*(1,) * (q.ndim - 3), self.num_heads, 1, 1)
        q_mod = self.query_mlp_2(nn.gelu(self.query_mlp_0(q)))
        return _compiled_qassmax_apply(q, base_scales, q_mod)


class MultiheadAttentionMLX(nn.Module):
    """Multi-head attention with split ``q_proj``/``kv_proj``, split-half RoPE, QASSMax, and KV cache."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ssmax: str = "none",
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.kv_proj = nn.Linear(embed_dim, 2 * embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

        if ssmax == "none":
            self.ssmax_layer: QASSMaxMLP | None = None
        elif ssmax == "qassmax-mlp-elementwise":
            self.ssmax_layer = QASSMaxMLP(num_heads, self.head_dim, elementwise=True)
        elif ssmax == "qassmax-mlp":
            self.ssmax_layer = QASSMaxMLP(num_heads, self.head_dim, elementwise=False)
        else:
            raise ValueError(f"Unsupported TabICL ssmax={ssmax!r}")

    def __call__(
        self,
        query: mx.array,
        key: mx.array | None = None,
        *,
        rope_base: float | None = None,
        rope_traditional: bool = False,
        cached_kv: KVCacheEntry | None = None,
        return_kv: bool = False,
    ) -> mx.array | tuple[mx.array, KVCacheEntry]:
        *batch_shape, tgt_len, d = query.shape
        q = self.q_proj(query).reshape(*batch_shape, tgt_len, self.num_heads, self.head_dim)
        q = mx.swapaxes(q, -3, -2)  # [..., H, tgt_len, head_dim]

        if cached_kv is not None:
            k, v = cached_kv.key, cached_kv.value
            if rope_base is not None:
                q = mx.fast.rope(q, self.head_dim, traditional=rope_traditional, base=rope_base, scale=1.0, offset=0)
        else:
            kv_src = query if key is None else key
            src_len = kv_src.shape[-2]
            kv = self.kv_proj(kv_src)
            k_raw, v_raw = mx.split(kv, 2, axis=-1)
            k = mx.swapaxes(k_raw.reshape(*batch_shape, src_len, self.num_heads, self.head_dim), -3, -2)
            v = mx.swapaxes(v_raw.reshape(*batch_shape, src_len, self.num_heads, self.head_dim), -3, -2)
            if rope_base is not None:
                q = mx.fast.rope(q, self.head_dim, traditional=rope_traditional, base=rope_base, scale=1.0, offset=0)
                k = mx.fast.rope(k, self.head_dim, traditional=rope_traditional, base=rope_base, scale=1.0, offset=0)

        if self.ssmax_layer is not None:
            q = self.ssmax_layer(q, k.shape[-2])

        # Flatten arbitrary leading batch dims to 4D [N, H, L, head_dim] for Metal SDPA
        flat_n = math.prod(batch_shape) if batch_shape else 1
        q4 = q.reshape(flat_n, self.num_heads, tgt_len, self.head_dim)
        k4 = k.reshape(flat_n, self.num_heads, k.shape[-2], self.head_dim)
        v4 = v.reshape(flat_n, self.num_heads, v.shape[-2], self.head_dim)
        out4 = mx.fast.scaled_dot_product_attention(q4, k4, v4, scale=self.scale)
        out = mx.swapaxes(out4, -3, -2).reshape(*batch_shape, tgt_len, d)
        out = self.out_proj(out)

        if return_kv:
            return out, KVCacheEntry(key=k, value=v)
        return out


class TabICLTransformerBlock(nn.Module):
    """Pre-LayerNorm transformer block matching TabICLv2 ``MultiheadAttentionBlock``."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        bias_free_ln: bool = False,
        ssmax: str = "none",
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm(d_model, bias=not bias_free_ln)
        self.norm2 = LayerNorm(d_model, bias=not bias_free_ln)
        self.attn = MultiheadAttentionMLX(d_model, nhead, ssmax=ssmax)
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=True)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=True)

    def _ffn_residual(self, x: mx.array) -> mx.array:
        # Compiled fast path for unquantized Linear layers; falls back cleanly for QuantizedLinear
        if isinstance(self.linear1, nn.Linear) and isinstance(self.linear2, nn.Linear):
            if self.norm2.has_bias:
                return _compiled_ln_ffn_res_bias(
                    x,
                    self.norm2.weight,
                    self.norm2.bias,
                    self.linear1.weight,
                    self.linear1.bias,
                    self.linear2.weight,
                    self.linear2.bias,
                )
            return _compiled_ln_ffn_res_nobias(
                x,
                self.norm2.weight,
                self.linear1.weight,
                self.linear1.bias,
                self.linear2.weight,
                self.linear2.bias,
            )
        return x + self.linear2(nn.gelu(self.linear1(self.norm2(x))))

    def __call__(
        self,
        q: mx.array,
        kv: mx.array | None = None,
        *,
        train_size: int | None = None,
        rope_base: float | None = None,
        rope_traditional: bool = False,
        cached_kv: KVCacheEntry | None = None,
        return_kv: bool = False,
    ) -> mx.array | tuple[mx.array, KVCacheEntry]:
        q_norm = self.norm1(q)
        if cached_kv is not None:
            attn_out = self.attn(
                q_norm,
                rope_base=rope_base,
                rope_traditional=rope_traditional,
                cached_kv=cached_kv,
            )
            kv_entry = None
        else:
            if train_size is not None:
                kv_norm = q_norm[..., :train_size, :]
            elif kv is None:
                kv_norm = q_norm
            else:
                kv_norm = self.norm1(kv)
            res = self.attn(
                q_norm,
                kv_norm,
                rope_base=rope_base,
                rope_traditional=rope_traditional,
                return_kv=return_kv,
            )
            if return_kv:
                attn_out, kv_entry = res  # type: ignore[misc]
            else:
                attn_out = res  # type: ignore[assignment]
                kv_entry = None

        x = self._ffn_residual(q + attn_out)
        if return_kv:
            assert kv_entry is not None
            return x, kv_entry
        return x


class InducedSelfAttentionBlockMLX(nn.Module):
    """TabICLv2 ISAB block: inducing points attend to train rows, then all rows attend to hidden."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        num_inds: int,
        bias_free_ln: bool = False,
        ssmax: str = "qassmax-mlp-elementwise",
    ) -> None:
        super().__init__()
        self.num_inds = num_inds
        self.ind_vectors = mx.zeros((num_inds, d_model))
        self.multihead_attn1 = TabICLTransformerBlock(
            d_model, nhead, dim_feedforward, bias_free_ln=bias_free_ln, ssmax=ssmax
        )
        self.multihead_attn2 = TabICLTransformerBlock(
            d_model, nhead, dim_feedforward, bias_free_ln=bias_free_ln, ssmax="none"
        )

    def __call__(
        self,
        src: mx.array,
        train_size: int | None = None,
        *,
        cached_kv: KVCacheEntry | None = None,
        return_kv: bool = False,
    ) -> mx.array | tuple[mx.array, KVCacheEntry]:
        if cached_kv is not None:
            return self.multihead_attn2(src, cached_kv=cached_kv)

        *batch_shape, _, d = src.shape
        ind = mx.broadcast_to(
            self.ind_vectors.astype(src.dtype).reshape(*(1,) * len(batch_shape), self.num_inds, d),
            (*batch_shape, self.num_inds, d),
        )
        kv_src = src if train_size is None else src[..., :train_size, :]
        hidden = self.multihead_attn1(ind, kv_src)
        return self.multihead_attn2(src, hidden, return_kv=return_kv)


class ColEmbeddingMLX(nn.Module):
    """Stage 1: Distribution-aware target-conditioned column-wise SetTransformer."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_blocks: int = 3,
        nhead: int = 8,
        dim_feedforward: int = 256,
        num_inds: int = 128,
        feature_group_size: int = 3,
        max_classes: int = 10,
        bias_free_ln: bool = False,
        ssmax: str = "qassmax-mlp-elementwise",
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.feature_group_size = feature_group_size
        self.max_classes = max_classes

        self.in_linear = nn.Linear(feature_group_size, embed_dim, bias=True)
        self.tf_col = [
            InducedSelfAttentionBlockMLX(
                d_model=embed_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                num_inds=num_inds,
                bias_free_ln=bias_free_ln,
                ssmax=ssmax,
            )
            for _ in range(num_blocks)
        ]
        if max_classes > 0:
            self.y_encoder: nn.Module = OneHotAndLinear(max_classes, embed_dim)
        else:
            self.y_encoder = nn.Linear(1, embed_dim, bias=True)

    @staticmethod
    def compute_mixed_radix_bases(num_classes: int, max_classes: int) -> list[int]:
        if num_classes <= max_classes:
            return [num_classes]
        D = math.ceil(math.log(num_classes) / math.log(max_classes))
        k = min(math.ceil(num_classes ** (1.0 / D)), max_classes)
        bases = [k] * D
        prod = k ** D
        idx = 0
        while prod < num_classes and idx < D:
            if bases[idx] < max_classes:
                prod = prod // bases[idx] * (bases[idx] + 1)
                bases[idx] += 1
            idx += 1
        return bases

    def _feature_grouping(self, x: mx.array) -> mx.array:
        # x: [B, T, H] -> [B, T, H, G] using circular shifts (idxs + 2**i) % H
        H = x.shape[-1]
        base = mx.arange(H, dtype=mx.int32)
        groups = [mx.take(x, (base + (1 << i)) % H, axis=-1) for i in range(self.feature_group_size)]
        return mx.stack(groups, axis=-1)

    def _run_tf_col_single(
        self,
        src: mx.array,
        train_size: int | None,
        cache: MLXCache | None,
        cache_prefix: str = "col",
    ) -> mx.array:
        # src: [B, C, T, E] — chunk along C for large tables so peak Metal RAM stays bounded
        B, C, T, _ = src.shape
        max_col_cells = 1_048_576
        col_chunk = max(1, max_col_cells // max(1, B * T))

        if cache is not None and cache.is_replaying:
            cached_kvs: list[KVCacheEntry] = [cache[f"{cache_prefix}_{i}"] for i in range(len(self.tf_col))]
            if C <= col_chunk:
                out = src
                for blk, kv in zip(self.tf_col, cached_kvs):
                    out = blk(out, cached_kv=kv)
                return out
            chunks = []
            for cs in range(0, C, col_chunk):
                ce = min(C, cs + col_chunk)
                sub = src[:, cs:ce, :, :]
                for blk, kv in zip(self.tf_col, cached_kvs):
                    sub_kv = KVCacheEntry(key=kv.key[:, cs:ce], value=kv.value[:, cs:ce])
                    sub = blk(sub, cached_kv=sub_kv)
                mx.eval(sub)
                chunks.append(sub)
            return mx.concatenate(chunks, axis=1)

        if C <= col_chunk:
            out = src
            for i, blk in enumerate(self.tf_col):
                if cache is not None and cache.is_recording:
                    out, kv = blk(out, train_size=train_size, return_kv=True)  # type: ignore[misc]
                    cache[f"{cache_prefix}_{i}"] = kv
                else:
                    out = blk(out, train_size=train_size)
            return out

        chunks = []
        kv_lists: list[list[KVCacheEntry]] = [[] for _ in self.tf_col]
        for cs in range(0, C, col_chunk):
            ce = min(C, cs + col_chunk)
            sub = src[:, cs:ce, :, :]
            for i, blk in enumerate(self.tf_col):
                if cache is not None and cache.is_recording:
                    sub, kv = blk(sub, train_size=train_size, return_kv=True)  # type: ignore[misc]
                    kv_lists[i].append(kv)
                else:
                    sub = blk(sub, train_size=train_size)
            mx.eval(sub)
            chunks.append(sub)
        if cache is not None and cache.is_recording:
            for i, kvs in enumerate(kv_lists):
                cache[f"{cache_prefix}_{i}"] = KVCacheEntry(
                    key=mx.concatenate([c.key for c in kvs], axis=1),
                    value=mx.concatenate([c.value for c in kvs], axis=1),
                )
        return mx.concatenate(chunks, axis=1)

    def __call__(
        self,
        x: mx.array,
        y_train: mx.array | None = None,
        *,
        num_classes: int = 0,
        cache: MLXCache | None = None,
    ) -> mx.array:
        """Compute column embeddings ``[B, T, H, E]`` (without dummy CLS columns)."""
        grouped = self._feature_grouping(x)  # [B, T, H, G]
        feats = mx.swapaxes(grouped, 1, 2)   # [B, H, T, G]
        src = self.in_linear(feats)          # [B, H, T, E]

        if cache is not None and cache.is_replaying:
            num_digits = int(cache["col_num_digits"])
            if num_digits == 1:
                out = self._run_tf_col_single(src, train_size=None, cache=cache, cache_prefix="col_d0")
            else:
                acc = self._run_tf_col_single(src, train_size=None, cache=cache, cache_prefix="col_d0")
                for d_i in range(1, num_digits):
                    acc = acc + self._run_tf_col_single(src, train_size=None, cache=cache, cache_prefix=f"col_d{d_i}")
                out = acc / float(num_digits)
            return mx.swapaxes(out, 1, 2)

        assert y_train is not None, "y_train is required when not replaying from cache"
        train_size = y_train.shape[1]
        H = feats.shape[1]
        needs_mixed_radix = self.max_classes > 0 and num_classes > self.max_classes

        if not needs_mixed_radix:
            if cache is not None and cache.is_recording:
                cache["col_num_digits"] = 1
            if self.max_classes > 0:
                y_emb = self.y_encoder(y_train.astype(mx.int32))  # [B, train_size, E]
            else:
                y_emb = self.y_encoder(y_train.astype(src.dtype)[..., None])
            y_emb = mx.broadcast_to(y_emb[:, None, :, :], (src.shape[0], H, train_size, self.embed_dim))
            if train_size == src.shape[2]:
                src_y = src + y_emb
            else:
                src_y = mx.concatenate([src[:, :, :train_size, :] + y_emb, src[:, :, train_size:, :]], axis=2)
            out = self._run_tf_col_single(src_y, train_size=train_size, cache=cache, cache_prefix="col_d0")
            return mx.swapaxes(out, 1, 2)

        # Mixed-radix ensembling for >10 classes (exact TabICLv2 algorithm)
        bases = self.compute_mixed_radix_bases(num_classes, self.max_classes)
        num_digits = len(bases)
        if cache is not None and cache.is_recording:
            cache["col_num_digits"] = num_digits
        y_int = y_train.astype(mx.int32)
        acc: mx.array | None = None
        for d_i in range(num_digits):
            divisor = 1
            for j in range(d_i + 1, num_digits):
                divisor *= bases[j]
            y_digit = (y_int // divisor) % bases[d_i]
            y_emb = self.y_encoder(y_digit)
            y_emb = mx.broadcast_to(y_emb[:, None, :, :], (src.shape[0], H, train_size, self.embed_dim))
            if train_size == src.shape[2]:
                src_y = src + y_emb
            else:
                src_y = mx.concatenate([src[:, :, :train_size, :] + y_emb, src[:, :, train_size:, :]], axis=2)
            part = self._run_tf_col_single(src_y, train_size=train_size, cache=cache, cache_prefix=f"col_d{d_i}")
            acc = part if acc is None else (acc + part)
        assert acc is not None
        out = acc / float(num_digits)
        return mx.swapaxes(out, 1, 2)


class RowInteractionMLX(nn.Module):
    """Stage 2: Row-wise feature interaction with 4 CLS readout tokens and split-half RoPE."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_blocks: int = 3,
        nhead: int = 8,
        dim_feedforward: int = 256,
        num_cls: int = 4,
        rope_base: float = 100000.0,
        rope_interleaved: bool = False,
        bias_free_ln: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_cls = num_cls
        self.rope_base = float(rope_base)
        self.rope_traditional = bool(rope_interleaved)

        self.cls_tokens = mx.zeros((num_cls, embed_dim))
        self.tf_row = [
            TabICLTransformerBlock(
                d_model=embed_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                bias_free_ln=bias_free_ln,
                ssmax="none",
            )
            for _ in range(num_blocks)
        ]
        self.out_ln = LayerNorm(embed_dim, bias=not bias_free_ln)

    def _run_chunk(self, emb: mx.array) -> mx.array:
        # emb: [B, T_chunk, C_cls + H, E]
        for blk in self.tf_row[:-1]:
            emb = blk(emb, rope_base=self.rope_base, rope_traditional=self.rope_traditional)
        # Last block: only CLS tokens query full row sequence
        cls_out = self.tf_row[-1](
            emb[..., : self.num_cls, :],
            emb,
            rope_base=self.rope_base,
            rope_traditional=self.rope_traditional,
        )
        cls_out = self.out_ln(cls_out)
        return cls_out.reshape(*cls_out.shape[:-2], self.num_cls * self.embed_dim)

    def __call__(self, col_embeddings: mx.array) -> mx.array:
        # col_embeddings: [B, T, H, E]
        B, T, H, E = col_embeddings.shape
        total_cols = self.num_cls + H
        max_row_cells = 524_288
        row_chunk = max(1, max_row_cells // max(1, B * total_cols))

        cls_base = self.cls_tokens.astype(col_embeddings.dtype).reshape(1, 1, self.num_cls, E)
        if T <= row_chunk:
            cls_exp = mx.broadcast_to(cls_base, (B, T, self.num_cls, E))
            emb = mx.concatenate([cls_exp, col_embeddings], axis=2)
            return self._run_chunk(emb)

        chunks = []
        for rs in range(0, T, row_chunk):
            re = min(T, rs + row_chunk)
            cls_exp = mx.broadcast_to(cls_base, (B, re - rs, self.num_cls, E))
            emb = mx.concatenate([cls_exp, col_embeddings[:, rs:re, :, :]], axis=2)
            out_chunk = self._run_chunk(emb)
            mx.eval(out_chunk)
            chunks.append(out_chunk)
        return mx.concatenate(chunks, axis=1)


class ICLearningMLX(nn.Module):
    """Stage 3: Dataset-wise In-Context Learning transformer (12 layers, QASSMax, KV caching)."""

    def __init__(
        self,
        max_classes: int = 10,
        out_dim: int = 10,
        d_model: int = 512,
        num_blocks: int = 12,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        bias_free_ln: bool = False,
        ssmax: str = "qassmax-mlp-elementwise",
    ) -> None:
        super().__init__()
        self.max_classes = max_classes
        self.out_dim = out_dim
        self.d_model = d_model

        self.tf_icl = [
            TabICLTransformerBlock(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                bias_free_ln=bias_free_ln,
                ssmax=ssmax,
            )
            for _ in range(num_blocks)
        ]
        self.ln = LayerNorm(d_model, bias=not bias_free_ln)
        if max_classes > 0:
            self.y_encoder: nn.Module = OneHotAndLinear(max_classes, d_model)
        else:
            self.y_encoder = nn.Linear(1, d_model, bias=True)
        self.decoder_0 = nn.Linear(d_model, d_model * 2, bias=True)
        self.decoder_2 = nn.Linear(d_model * 2, out_dim, bias=True)

    def _forward_standard(
        self,
        R: mx.array,
        y_train: mx.array | None = None,
        *,
        cache: MLXCache | None = None,
    ) -> mx.array:
        if cache is not None and cache.is_replaying:
            h = R
            for i, blk in enumerate(self.tf_icl):
                h = blk(h, cached_kv=cache[f"icl_{i}"])
            h = self.ln(h)
            return self.decoder_2(nn.gelu(self.decoder_0(h)))

        assert y_train is not None
        train_size = y_train.shape[1]
        if self.max_classes > 0:
            ry = self.y_encoder(y_train.astype(mx.int32))
        else:
            ry = self.y_encoder(y_train.astype(R.dtype)[..., None])

        if train_size == R.shape[1]:
            h = R + ry
        else:
            h = mx.concatenate([R[:, :train_size, :] + ry, R[:, train_size:, :]], axis=1)

        for i, blk in enumerate(self.tf_icl):
            if cache is not None and cache.is_recording:
                h, kv = blk(h, train_size=train_size, return_kv=True)  # type: ignore[misc]
                cache[f"icl_{i}"] = kv
            else:
                h = blk(h, train_size=train_size)

        h = self.ln(h[:, train_size:, :])
        return self.decoder_2(nn.gelu(self.decoder_0(h)))

    @staticmethod
    def _grouping(num_classes: int, max_classes: int) -> tuple[np.ndarray, int]:
        if num_classes <= max_classes:
            return np.zeros(num_classes, dtype=np.int32), 1
        num_groups = min(math.ceil(num_classes / max_classes), max_classes)
        assignments = np.zeros(num_classes, dtype=np.int32)
        pos = 0
        rem_c, rem_g = num_classes, num_groups
        for g in range(num_groups):
            sz = math.ceil(rem_c / rem_g)
            assignments[pos : pos + sz] = g
            pos += sz
            rem_c -= sz
            rem_g -= 1
        return assignments, num_groups

    def predict_hierarchical(
        self,
        R_train: mx.array,
        y_train_np: np.ndarray,
        R_test: mx.array,
        num_classes: int,
        softmax_temperature: float = 0.9,
    ) -> np.ndarray:
        """Exact hierarchical classification tree matching TabICLv2 for >10 classes (single table)."""
        # R_train: [N_tr, D], R_test: [N_te, D]
        n_test = int(R_test.shape[0])

        def _solve(r_tr: mx.array, y_tr: np.ndarray) -> np.ndarray:
            uniq = np.unique(y_tr).astype(np.int64)
            if len(uniq) <= self.max_classes:
                local_y = np.searchsorted(uniq, y_tr).astype(np.int32)
                r_both = mx.concatenate([r_tr, R_test], axis=0)[None, :, :]
                logits = self._forward_standard(r_both, mx.array(local_y[None, :]))[0, :, : len(uniq)]
                probs = mx.softmax(logits.astype(mx.float32) / softmax_temperature, axis=-1)
                mx.eval(probs)
                p_np = np.asarray(probs, dtype=np.float64)
                out = np.zeros((n_test, num_classes), dtype=np.float64)
                out[:, uniq] = p_np
                return out

            assign, n_groups = self._grouping(len(uniq), self.max_classes)
            c_map = {int(c): int(g) for c, g in zip(uniq, assign)}
            g_y = np.array([c_map[int(c)] for c in y_tr], dtype=np.int32)
            r_both = mx.concatenate([r_tr, R_test], axis=0)[None, :, :]
            g_logits = self._forward_standard(r_both, mx.array(g_y[None, :]))[0, :, :n_groups]
            g_probs = mx.softmax(g_logits.astype(mx.float32) / softmax_temperature, axis=-1)
            mx.eval(g_probs)
            gp_np = np.asarray(g_probs, dtype=np.float64)

            final = np.zeros((n_test, num_classes), dtype=np.float64)
            for g in range(n_groups):
                idx = np.where(g_y == g)[0]
                child_r = mx.take(r_tr, mx.array(idx, dtype=mx.int32), axis=0)
                child_p = _solve(child_r, y_tr[idx])
                final += child_p * gp_np[:, g : g + 1]
            return final

        return _solve(R_train, y_train_np.astype(np.int64))

    def __call__(
        self,
        R: mx.array,
        y_train: mx.array | None = None,
        *,
        num_classes: int = 0,
        cache: MLXCache | None = None,
    ) -> mx.array:
        out = self._forward_standard(R, y_train=y_train, cache=cache)
        if self.max_classes > 0 and num_classes > 0:
            out = out[..., :num_classes]
        return out


class TabICLMLX(nn.Module):
    """Complete 3-stage TabICLv2 model in standalone Apple Silicon MLX."""

    def __init__(
        self,
        task: Literal["classification", "regression"] = "classification",
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        cfg = dict(TABICL_CONFIGS[task])
        if config:
            cfg.update(config)
        self.task = task
        self.config = cfg

        embed_dim = int(cfg["embed_dim"])
        ff_factor = int(cfg["ff_factor"])
        row_num_cls = int(cfg["row_num_cls"])
        icl_dim = embed_dim * row_num_cls
        max_classes = int(cfg["max_classes"])
        out_dim = max_classes if max_classes > 0 else int(cfg["num_quantiles"])
        bias_free_ln = bool(cfg["bias_free_ln"])

        self.max_classes = max_classes
        self.num_quantiles = int(cfg["num_quantiles"])

        self.col_embedder = ColEmbeddingMLX(
            embed_dim=embed_dim,
            num_blocks=int(cfg["col_num_blocks"]),
            nhead=int(cfg["col_nhead"]),
            dim_feedforward=embed_dim * ff_factor,
            num_inds=int(cfg["col_num_inds"]),
            feature_group_size=int(cfg["col_feature_group_size"]),
            max_classes=max_classes,
            bias_free_ln=bias_free_ln,
            ssmax=str(cfg["col_ssmax"]),
        )
        self.row_interactor = RowInteractionMLX(
            embed_dim=embed_dim,
            num_blocks=int(cfg["row_num_blocks"]),
            nhead=int(cfg["row_nhead"]),
            dim_feedforward=embed_dim * ff_factor,
            num_cls=row_num_cls,
            rope_base=float(cfg["row_rope_base"]),
            rope_interleaved=bool(cfg["row_rope_interleaved"]),
            bias_free_ln=bias_free_ln,
        )
        self.icl_predictor = ICLearningMLX(
            max_classes=max_classes,
            out_dim=out_dim,
            d_model=icl_dim,
            num_blocks=int(cfg["icl_num_blocks"]),
            nhead=int(cfg["icl_nhead"]),
            dim_feedforward=icl_dim * ff_factor,
            bias_free_ln=bias_free_ln,
            ssmax=str(cfg["icl_ssmax"]),
        )

    def encode_rows(
        self,
        x: mx.array,
        y_train: mx.array | None = None,
        *,
        num_classes: int = 0,
        cache: MLXCache | None = None,
    ) -> mx.array:
        col_emb = self.col_embedder(x, y_train=y_train, num_classes=num_classes, cache=cache)
        return self.row_interactor(col_emb)

    def __call__(
        self,
        x: mx.array,
        y_train: mx.array | None = None,
        *,
        num_classes: int = 0,
        cache: MLXCache | None = None,
    ) -> mx.array:
        """Forward pass supporting both full ``[train; test]`` and KV-cached record/replay."""
        R = self.encode_rows(x, y_train=y_train, num_classes=num_classes, cache=cache)
        return self.icl_predictor(R, y_train=y_train, num_classes=num_classes, cache=cache)

    def quantize_weights(self, bits: int = 8, group_size: int = 64) -> "TabICLMLX":
        """Quantize compatible Linear layers in-place using ``mlx.nn.quantize``."""
        def _pred(path: str, module: nn.Module) -> bool:
            if not isinstance(module, nn.Linear):
                return False
            # Keep small 1-d / 3-d / 16-d projections in full precision; quantize attention & FFN projections
            return module.weight.shape[-1] >= group_size and module.weight.shape[-1] % group_size == 0

        nn.quantize(self, group_size=group_size, bits=bits, class_predicate=_pred)
        return self


def remap_tabicl_weights(raw_weights: dict[str, mx.array]) -> list[tuple[str, mx.array]]:
    """Remap upstream TabICLv2 PyTorch state_dict keys into clean MLX module keys.

    - Drops static ``row_interactor.tf_row.rope.freqs``.
    - Splits fused ``*.attn.in_proj_weight`` & ``*.attn.in_proj_bias`` into ``q_proj`` + ``kv_proj``.
    - Flattens ``.blocks.{i}.`` to ``.{i}.`` and Sequential ``.base_mlp.{0,2}.`` / ``.query_mlp.{0,2}.``
      / ``.decoder.{0,2}.`` into clean attribute names.
    """
    out: list[tuple[str, mx.array]] = []
    for k, v in raw_weights.items():
        if k.endswith(".rope.freqs"):
            continue

        nk = (
            k.replace(".tf_col.blocks.", ".tf_col.")
            .replace(".tf_row.blocks.", ".tf_row.")
            .replace(".tf_icl.blocks.", ".tf_icl.")
            .replace(".base_mlp.0.", ".base_mlp_0.")
            .replace(".base_mlp.2.", ".base_mlp_2.")
            .replace(".query_mlp.0.", ".query_mlp_0.")
            .replace(".query_mlp.2.", ".query_mlp_2.")
            .replace(".decoder.0.", ".decoder_0.")
            .replace(".decoder.2.", ".decoder_2.")
        )

        if nk.endswith(".attn.in_proj_weight"):
            prefix = nk[: -len("in_proj_weight")]
            d = v.shape[0] // 3
            out.append((prefix + "q_proj.weight", v[:d]))
            out.append((prefix + "kv_proj.weight", v[d:]))
        elif nk.endswith(".attn.in_proj_bias"):
            prefix = nk[: -len("in_proj_bias")]
            d = v.shape[0] // 3
            out.append((prefix + "q_proj.bias", v[:d]))
            out.append((prefix + "kv_proj.bias", v[d:]))
        else:
            out.append((nk, v))
    return out


def load_remapped_tabicl_weights(
    model: TabICLMLX,
    raw_weights: dict[str, mx.array],
    dtype: mx.Dtype | None = None,
) -> TabICLMLX:
    """Load either raw upstream or pre-remapped MLX TabICLv2 weights with ``strict=True``."""
    is_already_mlx = any(".q_proj.weight" in k for k in raw_weights)
    items = list(raw_weights.items()) if is_already_mlx else remap_tabicl_weights(raw_weights)

    if dtype is not None:
        cast_items: list[tuple[str, mx.array]] = []
        for k, v in items:
            if mx.issubdtype(v.dtype, mx.floating) and v.dtype != dtype:
                cast_items.append((k, v.astype(dtype)))
            else:
                cast_items.append((k, v))
        items = cast_items

    model.load_weights(items, strict=True)
    mx.eval(model.parameters())
    return model
