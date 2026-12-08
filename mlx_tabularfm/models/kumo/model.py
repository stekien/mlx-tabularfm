# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ported from NVIDIA structured-data-models (Kumo-Tabular) to Apple Silicon MLX.
"""High-performance Apple Silicon MLX implementation of the NVIDIA Kumo-Tabular Foundation Model.

Apple Silicon / MLX optimizations included:
- **Algebraically factored ``CellEmbedding``**: collapses the group-expanded ``[B, 1, C, G, D, 2F]``
  weight tensor into 1–2 coalesced Metal GEMMs (mathematically exact, 10–100x less temporary RAM).
- **Native Metal GQA SDPA**: passes Medium/Large 2-head KV caches directly to
  ``mx.fast.scaled_dot_product_attention`` without ``mx.repeat`` (4x–8x less KV memory traffic).
- **Zero-transpose KV cache layout**: caches ``[..., H, KV, D]`` directly in SDPA layout.
- **Fused Metal kernels**: ``mx.fast.rms_norm``, ``mx.fast.rope`` (split-half RoPE), and
  ``mx.compile``-fused residual MLP and ``GatedLogScale`` blocks.
- **Native ``bfloat16`` & optional 8-bit/4-bit quantization**: halves memory bandwidth on M-series
  GPUs while keeping Fourier angle computation and RMSNorm accumulation numerically stable.
"""
from __future__ import annotations

import math
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn

from ...core.cache import KVCacheEntry, MLXCache

KUMO_CONFIGS: dict[str, dict[str, Any]] = {
    "small": {
        "cell_channels": 128,
        "num_embedding_layers": 4,
        "num_embedding_heads": 4,
        "num_inducing_points": 128,
        "group_size": 3,
        "num_frequencies": 32,
        "num_readout_tokens": 4,
        "icl_channels": 512,
        "num_icl_layers": 12,
        "num_icl_heads": 8,
        "num_icl_key_value_heads_for_query": None,
    },
    "medium": {
        "cell_channels": 256,
        "num_embedding_layers": 6,
        "num_embedding_heads": 4,
        "num_inducing_points": 256,
        "group_size": 3,
        "num_frequencies": 32,
        "num_readout_tokens": 4,
        "icl_channels": 512,
        "num_icl_layers": 24,
        "num_icl_heads": 8,
        "num_icl_key_value_heads_for_query": 2,
    },
    "large": {
        "cell_channels": 256,
        "num_embedding_layers": 6,
        "num_embedding_heads": 4,
        "num_inducing_points": 256,
        "group_size": 3,
        "num_frequencies": 32,
        "num_readout_tokens": 4,
        "icl_channels": 1024,
        "num_icl_layers": 24,
        "num_icl_heads": 16,
        "num_icl_key_value_heads_for_query": 2,
    },
}

_FP32_EPS = float(1.1920928955078125e-7)  # torch.finfo(torch.float32).eps


@mx.compile
def _fused_gated_scale(scaled: mx.array, gate: mx.array) -> mx.array:
    return scaled * (1.0 + mx.tanh(gate))


@mx.compile
def _fused_gelu(x: mx.array) -> mx.array:
    return nn.gelu(x)


def _mlp_res_impl(
    tmp: mx.array,
    norm_w: mx.array,
    w1: mx.array,
    b1: mx.array,
    w3: mx.array,
    b3: mx.array,
) -> mx.array:
    h = mx.fast.rms_norm(tmp, norm_w.astype(tmp.dtype), _FP32_EPS)
    h = h @ w1.T + b1
    h = nn.gelu(h)
    h = h @ w3.T + b3
    return tmp + h


_compiled_mlp_res = mx.compile(_mlp_res_impl, shapeless=True)


def _cell_fourier_num_impl(
    x_g: mx.array,
    missing_g: mx.array,
    num_freq_f32: mx.array,
    w_num: mx.array,
    num_bias: mx.array,
    w_nan: mx.array,
) -> mx.array:
    angles = x_g[..., None] * num_freq_f32
    fourier = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1).astype(w_num.dtype)
    fourier_sum = mx.sum(fourier, axis=-2)
    return fourier_sum @ w_num.T + num_bias + missing_g.astype(w_num.dtype) @ w_nan.T


_compiled_cell_fourier_num = mx.compile(_cell_fourier_num_impl, shapeless=True)


def _cell_fourier_mixed_impl(
    x_g: mx.array,
    missing_g: mx.array,
    freq: mx.array,
    cat_f: mx.array,
    w_num: mx.array,
    w_cat: mx.array,
    bias: mx.array,
    w_nan: mx.array,
) -> mx.array:
    dtype = w_num.dtype
    zero = mx.array(0.0, dtype=dtype)
    angles = x_g[..., None] * freq
    fourier = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1).astype(dtype)
    fourier_num = mx.sum(mx.where(cat_f, zero, fourier), axis=-2)
    fourier_cat = mx.sum(mx.where(cat_f, fourier, zero), axis=-2)
    return (
        fourier_num @ w_num.T
        + fourier_cat @ w_cat.T
        + bias
        + missing_g.astype(dtype) @ w_nan.T
    )


_compiled_cell_fourier_mixed = mx.compile(_cell_fourier_mixed_impl, shapeless=True)


_ICL_REPLAY_CACHE: dict[tuple[int, int], Any] = {}
_ICL_RECORD_CACHE: dict[tuple[int, int, int], Any] = {}


def _get_compiled_icl_replay(num_heads: int, head_dim: int) -> Any:
    """Return a shapeless compiled full ICL replay layer (norm+q_proj+qk_norm+LogScale+SDPA+out+MLP)."""
    key = (num_heads, head_dim)
    fn = _ICL_REPLAY_CACHE.get(key)
    if fn is None:
        scale = float(head_dim ** -0.5)

        def _replay_layer(
            x: mx.array,
            k_4d: mx.array,
            v_4d: mx.array,
            q_scale: mx.array,
            qn_w: mx.array,
            wq: mx.array,
            bq: mx.array,
            wo: mx.array,
            bo: mx.array,
            mn_w: mx.array,
            w1: mx.array,
            b1: mx.array,
            w3: mx.array,
            b3: mx.array,
        ) -> mx.array:
            q_in = mx.fast.rms_norm(x, qn_w, _FP32_EPS)
            q = mx.swapaxes(mx.unflatten(q_in @ wq.T + bq, -1, (num_heads, head_dim)), -3, -2)
            q = mx.fast.rms_norm(q, None, 1e-6) * q_scale
            attn = mx.fast.scaled_dot_product_attention(q, k_4d, v_4d, scale=scale)
            attn_out = mx.flatten(mx.swapaxes(attn, -3, -2), -2)
            tmp = attn_out @ wo.T + bo + x
            h = mx.fast.rms_norm(tmp, mn_w, _FP32_EPS)
            h = nn.gelu(h @ w1.T + b1)
            return tmp + h @ w3.T + b3

        fn = mx.compile(_replay_layer)
        _ICL_REPLAY_CACHE[key] = fn
    return fn


def _get_compiled_icl_record(num_heads: int, head_dim: int, save_kv_heads: int) -> Any:
    """Return a compiled full ICL record layer (returns updated context + sliced KV cache)."""
    key = (num_heads, head_dim, save_kv_heads)
    fn = _ICL_RECORD_CACHE.get(key)
    if fn is None:
        scale = float(head_dim ** -0.5)

        def _record_layer(
            x: mx.array,
            q_scale: mx.array,
            qn_w: mx.array,
            kvn_w: mx.array,
            wq: mx.array,
            bq: mx.array,
            wkv: mx.array,
            bkv: mx.array,
            wo: mx.array,
            bo: mx.array,
            mn_w: mx.array,
            w1: mx.array,
            b1: mx.array,
            w3: mx.array,
            b3: mx.array,
        ) -> tuple[mx.array, mx.array, mx.array]:
            q_in = mx.fast.rms_norm(x, qn_w, _FP32_EPS)
            kv_in = mx.fast.rms_norm(x, kvn_w, _FP32_EPS)
            k_raw, v_raw = mx.split(kv_in @ wkv.T + bkv, 2, axis=-1)
            k = mx.swapaxes(mx.unflatten(k_raw, -1, (num_heads, head_dim)), -3, -2)
            v = mx.swapaxes(mx.unflatten(v_raw, -1, (num_heads, head_dim)), -3, -2)
            k = mx.fast.rms_norm(k, None, 1e-6).astype(v.dtype)
            q = mx.swapaxes(mx.unflatten(q_in @ wq.T + bq, -1, (num_heads, head_dim)), -3, -2)
            q = mx.fast.rms_norm(q, None, 1e-6) * q_scale
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
            attn_out = mx.flatten(mx.swapaxes(attn, -3, -2), -2)
            tmp = attn_out @ wo.T + bo + x
            h = mx.fast.rms_norm(tmp, mn_w, _FP32_EPS)
            h = nn.gelu(h @ w1.T + b1)
            out = tmp + h @ w3.T + b3
            if save_kv_heads < num_heads:
                k_save = k[:, :save_kv_heads, :, :]
                v_save = v[:, :save_kv_heads, :, :]
            else:
                k_save = k
                v_save = v
            return out, k_save, v_save

        fn = mx.compile(_record_layer)
        _ICL_RECORD_CACHE[key] = fn
    return fn


class RMSNorm(nn.Module):
    """RMSNorm matching ``torch.nn.RMSNorm`` via ``mx.fast.rms_norm``."""

    def __init__(self, dims: int, eps: float | None = None, elementwise_affine: bool = True) -> None:
        super().__init__()
        self.dims = dims
        self.eps = _FP32_EPS if eps is None else float(eps)
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = mx.ones((dims,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        if not self.elementwise_affine:
            return mx.fast.rms_norm(x, None, self.eps)
        weight = self.weight if self.weight.dtype == x.dtype else self.weight.astype(x.dtype)
        return mx.fast.rms_norm(x, weight, self.eps)


class LogScale(nn.Module):
    """Logarithmic per-head query scaling in ``[B, H, S, D]`` layout."""

    def __init__(self, num_heads: int) -> None:
        super().__init__()
        self.head_scale = mx.ones((num_heads,), dtype=mx.float32)

    def __call__(self, query: mx.array, key_len: int) -> mx.array:
        # query: [B, H, S, D]
        log_n = math.log(max(float(key_len), 1.0))
        scale = (self.head_scale.astype(query.dtype) * log_n).reshape(1, -1, 1, 1)
        return query * scale


class GatedLogScale(LogScale):
    """Gated logarithmic query scaling used in Kumo row-wise self-attention blocks."""

    def __init__(self, channels: int, num_heads: int, hidden_channels: int = 64) -> None:
        super().__init__(num_heads=num_heads)
        self.gate_0 = nn.Linear(channels, hidden_channels)
        self.gate_2 = nn.Linear(hidden_channels, channels)

    def __call__(self, query: mx.array, key_len: int) -> mx.array:
        # query: [B, H, S, D]
        scaled = super().__call__(query, key_len=key_len)
        gate = self.gate_2(_fused_gelu(self.gate_0(query)))
        return _fused_gated_scale(scaled, gate)


class Attention(nn.Module):
    """Multi-head attention with split ``q_proj``/``kv_proj``, fused RoPE, QK RMSNorm, and native Metal GQA SDPA."""

    def __init__(
        self,
        channels: int,
        num_query_heads: int,
        num_key_value_heads: int | None = None,
        query_scaling: LogScale | None = None,
        use_rope: bool = False,
        rope_theta: float = 100_000.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if num_key_value_heads is None:
            num_key_value_heads = num_query_heads
        self.channels = channels
        self.num_query_heads = num_query_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = channels // num_query_heads
        self.q_dim = num_query_heads * self.head_dim
        self.kv_dim = num_key_value_heads * self.head_dim
        self.scale = self.head_dim ** -0.5

        # Separate q_proj and kv_proj eliminate runtime weight slicing and allow full nn.quantize() support.
        self.q_proj = nn.Linear(channels, self.q_dim, bias=bias)
        self.kv_proj = nn.Linear(channels, 2 * self.kv_dim, bias=bias)
        self.out_lin = nn.Linear(channels, channels, bias=bias)
        self.query_scaling = query_scaling

        self.use_rope = use_rope
        self.rope_theta = float(rope_theta)
        self.qk_norm = RMSNorm(self.head_dim, eps=1e-6, elementwise_affine=False)

    def __call__(
        self,
        query: mx.array,  # [..., Q, C]
        key_value: mx.array | KVCacheEntry | None = None,  # [..., KV, C] or KVCacheEntry([..., H, KV, D])
        return_key_value: bool = False,
    ) -> mx.array | tuple[mx.array, KVCacheEntry]:
        q_len = query.shape[-2]
        q_batch = query.shape[:-2]

        if isinstance(key_value, KVCacheEntry):
            k = key_value.key  # [..., H_kv, KV, D]
            v = key_value.value
            kv_batch = k.shape[:-3]
            cached = True
        else:
            kv_src = query if key_value is None else key_value
            kv_batch = kv_src.shape[:-2]
            kv_len_src = kv_src.shape[-2]
            kv_out = self.kv_proj(kv_src)
            k_raw = kv_out[..., : self.kv_dim]
            v_raw = kv_out[..., self.kv_dim :]
            # [..., KV, H_kv, D] -> [..., H_kv, KV, D]
            k = mx.swapaxes(k_raw.reshape(*kv_batch, kv_len_src, self.num_key_value_heads, self.head_dim), -3, -2)
            v = mx.swapaxes(v_raw.reshape(*kv_batch, kv_len_src, self.num_key_value_heads, self.head_dim), -3, -2)
            if self.use_rope and kv_len_src > 0:
                k_flat = k.reshape(-1, self.num_key_value_heads, kv_len_src, self.head_dim)
                k = mx.fast.rope(
                    k_flat, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0
                ).reshape(*kv_batch, self.num_key_value_heads, kv_len_src, self.head_dim)
            k = self.qk_norm(k)
            cached = False

        kv_len = k.shape[-2]
        batch_shape = mx.broadcast_shapes(q_batch, kv_batch)

        if q_len == 0:
            out = mx.zeros((*batch_shape, 0, self.channels), dtype=query.dtype)
            return (out, KVCacheEntry(key=k.astype(v.dtype), value=v)) if return_key_value else out

        if kv_len == 0:
            out = mx.zeros((*batch_shape, q_len, self.channels), dtype=query.dtype)
            return (out, KVCacheEntry(key=k.astype(v.dtype), value=v)) if return_key_value else out

        q_proj = self.q_proj(query)
        q = mx.swapaxes(q_proj.reshape(*q_batch, q_len, self.num_query_heads, self.head_dim), -3, -2)
        q_flat = q.reshape(-1, self.num_query_heads, q_len, self.head_dim)
        if self.use_rope:
            q_flat = mx.fast.rope(
                q_flat, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0
            )
        q_flat = self.qk_norm(q_flat)
        if self.query_scaling is not None:
            q_flat = self.query_scaling(q_flat, key_len=kv_len)
        q = q_flat.reshape(*q_batch, self.num_query_heads, q_len, self.head_dim)

        # Broadcast batch dimensions only when needed (no-op view when equal)
        if q_batch != batch_shape:
            q_b = mx.broadcast_to(q, (*batch_shape, self.num_query_heads, q_len, self.head_dim))
        else:
            q_b = q
        h_kv = k.shape[-3]
        if kv_batch != batch_shape:
            k_b = mx.broadcast_to(k, (*batch_shape, h_kv, kv_len, self.head_dim))
            v_b = mx.broadcast_to(v, (*batch_shape, h_kv, kv_len, self.head_dim))
        else:
            k_b, v_b = k, v

        q_4d = q_b.reshape(-1, self.num_query_heads, q_len, self.head_dim)
        k_4d = k_b.reshape(-1, h_kv, kv_len, self.head_dim)
        v_4d = v_b.reshape(-1, h_kv, kv_len, self.head_dim)

        # Metal SDPA supports GQA (h_kv < num_query_heads) natively with zero KV repetition!
        attn_out = mx.fast.scaled_dot_product_attention(q_4d, k_4d, v_4d, scale=self.scale)
        attn_out = mx.swapaxes(attn_out, -3, -2).reshape(*batch_shape, q_len, self.channels)
        out = self.out_lin(attn_out)

        if return_key_value:
            return out, KVCacheEntry(key=k.astype(v.dtype), value=v)
        return out


class KumoTabularTransformerBlock(nn.Module):
    """Pre-RMSNorm attention + GELU MLP residual block from NVIDIA Kumo-Tabular."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        query_scaling: LogScale | None,
        use_rope: bool = False,
        rope_theta: float = 100_000.0,
    ) -> None:
        super().__init__()
        self.query_norm = RMSNorm(channels)
        self.key_value_norm = RMSNorm(channels)
        self.attn = Attention(
            channels=channels,
            num_query_heads=num_heads,
            query_scaling=query_scaling,
            use_rope=use_rope,
            rope_theta=rope_theta,
        )
        self.mlp_0 = RMSNorm(channels)
        self.mlp_1 = nn.Linear(channels, 2 * channels)
        self.mlp_3 = nn.Linear(2 * channels, channels)

    def __call__(
        self,
        query: mx.array,
        key_value: mx.array | KVCacheEntry | None = None,
        return_key_value: bool = False,
    ) -> mx.array | tuple[mx.array, KVCacheEntry]:
        if key_value is None:
            kv_in: mx.array | KVCacheEntry = self.key_value_norm(query)
        elif isinstance(key_value, KVCacheEntry):
            kv_in = key_value
        else:
            kv_in = self.key_value_norm(key_value)

        q_in = self.query_norm(query)
        res = self.attn(query=q_in, key_value=kv_in, return_key_value=return_key_value)
        if return_key_value:
            attn_out, kv = res  # type: ignore[misc]
        else:
            attn_out = res  # type: ignore[assignment]

        tmp = attn_out + query
        if (
            isinstance(self.mlp_1, nn.Linear)
            and isinstance(self.mlp_3, nn.Linear)
            and self.mlp_1.bias is not None
            and self.mlp_3.bias is not None
            and tmp.size > 0
        ):
            out = _compiled_mlp_res(
                tmp,
                self.mlp_0.weight,
                self.mlp_1.weight,
                self.mlp_1.bias,
                self.mlp_3.weight,
                self.mlp_3.bias,
            )
        else:
            out = tmp + self.mlp_3(_fused_gelu(self.mlp_1(self.mlp_0(tmp))))
        return (out, kv) if return_key_value else out


class InducedTransformerBlock(nn.Module):
    """Induced Set Attention Block (ISAB) used for column-wise feature interaction across rows."""

    def __init__(self, channels: int, num_heads: int, num_inducing_points: int) -> None:
        super().__init__()
        self.inducing_points = mx.zeros((num_inducing_points, channels), dtype=mx.float32)
        self.inducing_block = KumoTabularTransformerBlock(
            channels=channels,
            num_heads=num_heads,
            query_scaling=LogScale(num_heads=num_heads),
        )
        self.output_block = KumoTabularTransformerBlock(
            channels=channels,
            num_heads=num_heads,
            query_scaling=None,
        )

    def __call__(
        self,
        query: mx.array,
        key_value: mx.array | KVCacheEntry | None = None,
        return_key_value: bool = False,
    ) -> mx.array | tuple[mx.array, KVCacheEntry]:
        if not isinstance(key_value, KVCacheEntry):
            kv_src = query if key_value is None else key_value
            key_value = self.inducing_block(
                query=self.inducing_points.astype(query.dtype),
                key_value=kv_src,
            )
        return self.output_block(query=query, key_value=key_value, return_key_value=return_key_value)


class CellEmbedding(nn.Module):
    """Algebraically factored Fourier cell embedding with context-only NaN imputation.

    Because ``num_lin`` and ``cat_lin`` share projection weights across group slots ``g``, summing the
    Fourier features per semantic type *before* multiplying by ``W_num.T`` and ``W_cat.T`` avoids
    allocating the ``[..., 1, C, G, D, 2F]`` expanded weight tensor and turns ``B * C`` tiny GEMMs
    into 1–2 coalesced Metal GEMMs while remaining mathematically identical.
    """

    def __init__(self, channels: int, group_size: int, num_frequencies: int) -> None:
        super().__init__()
        self.channels = channels
        self.group_size = group_size
        self.num_frequencies = num_frequencies

        self.num_freq = mx.zeros((group_size, num_frequencies), dtype=mx.float32)
        self.cat_freq = mx.zeros((group_size, num_frequencies), dtype=mx.float32)
        self.num_lin = nn.Linear(2 * num_frequencies, channels)
        self.cat_lin = nn.Linear(2 * num_frequencies, channels)
        self.nan_lin = nn.Linear(group_size, channels, bias=False)

    def __call__(
        self,
        x: mx.array,  # [..., R, C]
        categorical_mask: mx.array,  # [..., C] bool
        train_size: int | None = None,
        cache: MLXCache | None = None,
        has_categoricals: bool = True,
    ) -> mx.array:  # [..., R, C, D]
        missing = mx.isnan(x)

        if cache is not None and cache.is_replaying:
            impute_mean = cache["cell_impute_mean"]
        else:
            assert train_size is not None
            x_tr = x[..., :train_size, :].astype(mx.float32)
            valid = ~mx.isnan(x_tr)
            count = mx.sum(valid.astype(mx.float32), axis=-2, keepdims=True)
            total = mx.sum(mx.where(valid, x_tr, 0.0), axis=-2, keepdims=True)
            impute_mean = mx.where(count > 0, total / mx.maximum(count, 1.0), 0.0)

        if cache is not None and cache.is_recording:
            cache["cell_impute_mean"] = impute_mean

        x_f32 = mx.where(missing, impute_mean, x.astype(mx.float32))

        C = x_f32.shape[-1]
        R = x_f32.shape[-2]
        batch_size = math.prod(x_f32.shape[:-2]) if x_f32.ndim > 2 else 1
        col_idx = mx.arange(C, dtype=mx.int32)
        shift = mx.array([(1 << g) - 1 for g in range(self.group_size)], dtype=mx.int32)
        index = (col_idx[:, None] + shift[None, :]) % C  # [C, G]
        dtype = self.num_lin.weight.dtype

        if not has_categoricals:
            num_freq_f32 = self.num_freq if self.num_freq.dtype == mx.float32 else self.num_freq.astype(mx.float32)
            num_bias = self.group_size * self.num_lin.bias.astype(dtype)
            use_compiled = isinstance(self.num_lin, nn.Linear) and isinstance(self.nan_lin, nn.Linear)

            def _embed_num(xr: mx.array, mr: mx.array) -> mx.array:
                x_g = mx.take(xr, index, axis=-1)  # [..., r, C, G]
                missing_g = mx.take(mr, index, axis=-1)
                if use_compiled:
                    return _compiled_cell_fourier_num(
                        x_g, missing_g, num_freq_f32, self.num_lin.weight, num_bias, self.nan_lin.weight
                    )
                angles = x_g[..., None] * num_freq_f32  # [..., r, C, G, F]
                fourier = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1).astype(dtype)
                fourier_sum = mx.sum(fourier, axis=-2)  # [..., r, C, 2F]
                return fourier_sum @ self.num_lin.weight.T + num_bias + self.nan_lin(missing_g.astype(dtype))

            # Bound peak Fourier tensor [..., r, C, G, 2F] to ~500 MB on large tables (e.g. 76K x 170)
            max_cells = 131_072
            if batch_size * R * C <= max_cells:
                return _embed_num(x_f32, missing)
            row_chunk = max(1, max_cells // max(1, batch_size * C))
            chunks = []
            for r0 in range(0, R, row_chunk):
                r1 = min(R, r0 + row_chunk)
                ch = _embed_num(x_f32[..., r0:r1, :], missing[..., r0:r1, :])
                mx.eval(ch)
                chunks.append(ch)
            return mx.concatenate(chunks, axis=-3)

        cat_g = mx.take(categorical_mask, index, axis=-1)[..., None, :, :]  # [..., 1, C, G]
        cat_freq_f32 = self.cat_freq if self.cat_freq.dtype == mx.float32 else self.cat_freq.astype(mx.float32)
        num_freq_f32 = self.num_freq if self.num_freq.dtype == mx.float32 else self.num_freq.astype(mx.float32)
        freq = mx.where(cat_g[..., None], cat_freq_f32, num_freq_f32)  # [..., 1, C, G, F]
        zero = mx.array(0.0, dtype=dtype)
        cat_f = cat_g[..., None]
        cat_cnt = mx.sum(cat_g.astype(dtype), axis=-1, keepdims=True)  # [..., 1, C, 1]
        num_cnt = self.group_size - cat_cnt
        bias = num_cnt * self.num_lin.bias.astype(dtype) + cat_cnt * self.cat_lin.bias.astype(dtype)
        use_compiled_m = (
            isinstance(self.num_lin, nn.Linear)
            and isinstance(self.cat_lin, nn.Linear)
            and isinstance(self.nan_lin, nn.Linear)
        )

        def _embed_mixed(xr: mx.array, mr: mx.array) -> mx.array:
            x_g = mx.take(xr, index, axis=-1)
            missing_g = mx.take(mr, index, axis=-1)
            if use_compiled_m:
                return _compiled_cell_fourier_mixed(
                    x_g,
                    missing_g,
                    freq,
                    cat_f,
                    self.num_lin.weight,
                    self.cat_lin.weight,
                    bias,
                    self.nan_lin.weight,
                )
            angles = x_g[..., None] * freq
            fourier = mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1).astype(dtype)
            fourier_num = mx.sum(mx.where(cat_f, zero, fourier), axis=-2)
            fourier_cat = mx.sum(mx.where(cat_f, fourier, zero), axis=-2)
            return (
                fourier_num @ self.num_lin.weight.T
                + fourier_cat @ self.cat_lin.weight.T
                + bias
                + self.nan_lin(missing_g.astype(dtype))
            )

        max_cells = 131_072
        if batch_size * R * C <= max_cells:
            return _embed_mixed(x_f32, missing)
        row_chunk = max(1, max_cells // max(1, batch_size * C))
        chunks = []
        for r0 in range(0, R, row_chunk):
            r1 = min(R, r0 + row_chunk)
            ch = _embed_mixed(x_f32[..., r0:r1, :], missing[..., r0:r1, :])
            mx.eval(ch)
            chunks.append(ch)
        return mx.concatenate(chunks, axis=-3)


class RowEmbedding(nn.Module):
    """Interleaved column/row encoder transforming raw cells into fixed-size row embeddings."""

    def __init__(
        self,
        num_classes: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        group_size: int,
        num_frequencies: int,
        num_inducing_points: int,
        num_readout_tokens: int,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.channels = channels
        self.num_readout_tokens = num_readout_tokens

        self.cell_embedding = CellEmbedding(
            channels=channels,
            group_size=group_size,
            num_frequencies=num_frequencies,
        )
        if num_classes > 0:
            self.y_emb: nn.Embedding | None = nn.Embedding(num_classes, channels)
            self.y_lin: nn.Linear | None = None
        else:
            self.y_emb = None
            self.y_lin = nn.Linear(1, channels, bias=False)

        self.readout_token = mx.zeros((num_readout_tokens, channels), dtype=mx.float32)

        self.col_blocks = [
            InducedTransformerBlock(
                channels=channels,
                num_heads=num_heads,
                num_inducing_points=num_inducing_points,
            )
            for _ in range(num_layers)
        ]
        self.row_blocks = [
            KumoTabularTransformerBlock(
                channels=channels,
                num_heads=num_heads,
                query_scaling=GatedLogScale(
                    channels=channels // num_heads,
                    num_heads=num_heads,
                    hidden_channels=64,
                ),
                use_rope=True,
                rope_theta=100_000.0,
            )
            for _ in range(num_layers)
        ]
        self.norm = RMSNorm(channels)

    def __call__(
        self,
        x: mx.array,  # [..., R, C]
        y: mx.array,  # [..., R_train]
        categorical_mask: mx.array,  # [..., C]
        cache: MLXCache | None = None,
        has_categoricals: bool = True,
    ) -> mx.array:  # [..., R, K * D]
        *B, R, _ = x.shape
        R_train = y.shape[-1]
        K = self.num_readout_tokens
        D = self.channels

        cells = self.cell_embedding(
            x,
            categorical_mask,
            train_size=R_train,
            cache=cache,
            has_categoricals=has_categoricals,
        )
        readout = mx.broadcast_to(self.readout_token.astype(cells.dtype), (*B, R, K, D))

        if y.size > 0:
            if self.y_emb is not None:
                y_emb = self.y_emb(y.astype(mx.int32))[..., None, :].astype(cells.dtype)
            else:
                assert self.y_lin is not None
                y_emb = self.y_lin(y[..., None].astype(cells.dtype))[..., None, :].astype(cells.dtype)

            if R_train == R:
                cells = cells + y_emb
            else:
                cells = mx.concatenate([cells[..., :R_train, :, :] + y_emb, cells[..., R_train:, :, :]], axis=-3)

        last_idx = len(self.row_blocks) - 1
        C = x.shape[-1]
        batch_size = math.prod(B) if B else 1
        max_col_cells = 1_048_576
        max_row_cells = 524_288

        for i, (col_block, row_block) in enumerate(zip(self.col_blocks, self.row_blocks)):
            cells_c = mx.swapaxes(cells, -2, -3)  # [..., C, R, D]
            key = f"row_embedding.col_block{i}"
            is_rec = cache is not None and cache.is_recording
            is_rep = cache is not None and cache.is_replaying

            if batch_size * C * R <= max_col_cells:
                kv = cache[key] if is_rep else cells_c[..., :R_train, :]
                res = col_block(query=cells_c, key_value=kv, return_key_value=is_rec)
                if is_rec:
                    cells_c, cache[key] = res  # type: ignore[misc]
                else:
                    cells_c = res  # type: ignore[assignment]
            else:
                # Columns are independent in col_block; chunk along C to bound peak Metal memory
                col_chunk = max(1, max_col_cells // max(1, batch_size * R))
                c_outs = []
                k_chunks = []
                v_chunks = []
                for c0 in range(0, C, col_chunk):
                    c1 = min(C, c0 + col_chunk)
                    q_c = cells_c[..., c0:c1, :, :]
                    if is_rep:
                        full_kv = cache[key]
                        kv_c = KVCacheEntry(
                            key=full_kv.key[..., c0:c1, :, :, :],
                            value=full_kv.value[..., c0:c1, :, :, :],
                        )
                    else:
                        kv_c = q_c[..., :R_train, :]
                    res_c = col_block(query=q_c, key_value=kv_c, return_key_value=is_rec)
                    if is_rec:
                        out_c, entry_c = res_c  # type: ignore[misc]
                        mx.eval(out_c, entry_c.key, entry_c.value)
                        c_outs.append(out_c)
                        k_chunks.append(entry_c.key)
                        v_chunks.append(entry_c.value)
                    else:
                        mx.eval(res_c)
                        c_outs.append(res_c)
                cells_c = mx.concatenate(c_outs, axis=-3)
                if is_rec:
                    cache[key] = KVCacheEntry(
                        key=mx.concatenate(k_chunks, axis=-4),
                        value=mx.concatenate(v_chunks, axis=-4),
                    )
            cells = mx.swapaxes(cells_c, -2, -3)  # [..., R, C, D]

            if batch_size * R * (K + C) <= max_row_cells:
                tokens = mx.concatenate([readout, cells], axis=-2)  # [..., R, K + C, D]
                if i == last_idx:
                    out = row_block(query=tokens[..., :K, :], key_value=tokens)
                else:
                    tokens = row_block(query=tokens, key_value=tokens)
                    readout = tokens[..., :K, :]
                    cells = tokens[..., K:, :]
            else:
                # Rows are independent in row_block; chunk along R to bound peak Metal memory
                row_chunk = max(1, max_row_cells // max(1, batch_size * (K + C)))
                if i == last_idx:
                    out_chunks = []
                    for r0 in range(0, R, row_chunk):
                        r1 = min(R, r0 + row_chunk)
                        tok = mx.concatenate([readout[..., r0:r1, :, :], cells[..., r0:r1, :, :]], axis=-2)
                        ch = row_block(query=tok[..., :K, :], key_value=tok)
                        mx.eval(ch)
                        out_chunks.append(ch)
                    out = mx.concatenate(out_chunks, axis=-3)
                else:
                    ro_chunks = []
                    ce_chunks = []
                    for r0 in range(0, R, row_chunk):
                        r1 = min(R, r0 + row_chunk)
                        tok = mx.concatenate([readout[..., r0:r1, :, :], cells[..., r0:r1, :, :]], axis=-2)
                        tok = row_block(query=tok, key_value=tok)
                        ro_c = tok[..., :K, :]
                        ce_c = tok[..., K:, :]
                        mx.eval(ro_c, ce_c)
                        ro_chunks.append(ro_c)
                        ce_chunks.append(ce_c)
                    readout = mx.concatenate(ro_chunks, axis=-3)
                    cells = mx.concatenate(ce_chunks, axis=-3)

        return self.norm(out).reshape(*B, R, K * D)


class ICLBlock(nn.Module):
    """Dataset-wise in-context learning transformer with native GQA and record/replay KV cache."""

    def __init__(
        self,
        num_classes: int,
        out_channels: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        num_key_value_heads_for_query: int | None = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.kv_heads = num_key_value_heads_for_query

        if num_classes > 0:
            self.y_emb: nn.Embedding | None = nn.Embedding(num_classes, channels)
            self.y_lin: nn.Linear | None = None
        else:
            self.y_emb = None
            self.y_lin = nn.Linear(1, channels, bias=False)

        self.layers = [
            KumoTabularTransformerBlock(
                channels=channels,
                num_heads=num_heads,
                query_scaling=LogScale(num_heads=num_heads),
            )
            for _ in range(num_layers)
        ]
        self.norm = RMSNorm(channels)
        self.head_0 = nn.Linear(channels, 2 * channels)
        self.head_2 = nn.Linear(2 * channels, out_channels)

    def apply_head(self, h: mx.array) -> mx.array:
        return self.head_2(_fused_gelu(self.head_0(self.norm(h))))

    def __call__(
        self,
        x: mx.array,  # [..., R, D]
        y: mx.array,  # [..., R_train]
        cache: MLXCache | None = None,
    ) -> mx.array:  # [..., R_query, out_channels]
        R_train = y.shape[-1]

        if y.size > 0:
            if self.y_emb is not None:
                y_emb = self.y_emb(y.astype(mx.int32)).astype(x.dtype)
            else:
                assert self.y_lin is not None
                y_emb = self.y_lin(y[..., None].astype(x.dtype)).astype(x.dtype)

            if R_train == x.shape[-2]:
                x = x + y_emb
            else:
                x = mx.concatenate([x[..., :R_train, :] + y_emb, x[..., R_train:, :]], axis=-2)

        is_recording = cache is not None and cache.is_recording
        is_replaying = cache is not None and cache.is_replaying

        for i, layer in enumerate(self.layers):
            cache_key = f"icl_block.layer{i}"
            last_layer = i == len(self.layers) - 1

            # Compiled fast path for 3D batched [B, R, C] non-quantized replay (t5) & record (t3)
            if (
                x.ndim == 3
                and isinstance(layer.attn.q_proj, nn.Linear)
                and isinstance(layer.attn.out_lin, nn.Linear)
                and isinstance(layer.mlp_1, nn.Linear)
                and isinstance(layer.mlp_3, nn.Linear)
                and layer.attn.q_proj.bias is not None
                and layer.attn.out_lin.bias is not None
                and layer.mlp_1.bias is not None
                and layer.mlp_3.bias is not None
                and layer.attn.query_scaling is not None
            ):
                if is_replaying and x.shape[1] > 0:
                    kv_cached = cache[cache_key]  # type: ignore[index]
                    if kv_cached.key.ndim == 4 and kv_cached.key.shape[2] > 0 and kv_cached.key.shape[0] == x.shape[0]:
                        log_n = math.log(max(float(kv_cached.key.shape[2]), 1.0))
                        qs = layer.attn.query_scaling.head_scale
                        q_scale = ((qs if qs.dtype == x.dtype else qs.astype(x.dtype)) * log_n).reshape(1, -1, 1, 1)
                        qn_w = layer.query_norm.weight
                        qn_w = qn_w if qn_w.dtype == x.dtype else qn_w.astype(x.dtype)
                        mn_w = layer.mlp_0.weight
                        mn_w = mn_w if mn_w.dtype == x.dtype else mn_w.astype(x.dtype)
                        replay_fn = _get_compiled_icl_replay(layer.attn.num_query_heads, layer.attn.head_dim)
                        x = replay_fn(
                            x,
                            kv_cached.key,
                            kv_cached.value,
                            q_scale,
                            qn_w,
                            layer.attn.q_proj.weight,
                            layer.attn.q_proj.bias,
                            layer.attn.out_lin.weight,
                            layer.attn.out_lin.bias,
                            mn_w,
                            layer.mlp_1.weight,
                            layer.mlp_1.bias,
                            layer.mlp_3.weight,
                            layer.mlp_3.bias,
                        )
                        continue

                if (
                    is_recording
                    and not last_layer
                    and R_train == x.shape[1]
                    and R_train > 0
                    and isinstance(layer.attn.kv_proj, nn.Linear)
                    and layer.attn.kv_proj.bias is not None
                ):
                    save_h = self.kv_heads if self.kv_heads is not None else layer.attn.num_key_value_heads
                    log_n = math.log(max(float(R_train), 1.0))
                    qs = layer.attn.query_scaling.head_scale
                    q_scale = ((qs if qs.dtype == x.dtype else qs.astype(x.dtype)) * log_n).reshape(1, -1, 1, 1)
                    qn_w = layer.query_norm.weight
                    qn_w = qn_w if qn_w.dtype == x.dtype else qn_w.astype(x.dtype)
                    kvn_w = layer.key_value_norm.weight
                    kvn_w = kvn_w if kvn_w.dtype == x.dtype else kvn_w.astype(x.dtype)
                    mn_w = layer.mlp_0.weight
                    mn_w = mn_w if mn_w.dtype == x.dtype else mn_w.astype(x.dtype)
                    rec_fn = _get_compiled_icl_record(layer.attn.num_query_heads, layer.attn.head_dim, save_h)
                    x, k_save, v_save = rec_fn(
                        x,
                        q_scale,
                        qn_w,
                        kvn_w,
                        layer.attn.q_proj.weight,
                        layer.attn.q_proj.bias,
                        layer.attn.kv_proj.weight,
                        layer.attn.kv_proj.bias,
                        layer.attn.out_lin.weight,
                        layer.attn.out_lin.bias,
                        mn_w,
                        layer.mlp_1.weight,
                        layer.mlp_1.bias,
                        layer.mlp_3.weight,
                        layer.mlp_3.bias,
                    )
                    assert cache is not None
                    if k_save.shape[1] != save_h:
                        k_save = mx.contiguous(k_save[:, :save_h, :, :])
                        v_save = mx.contiguous(v_save[:, :save_h, :, :])
                    cache[cache_key] = KVCacheEntry(key=k_save, value=v_save)
                    continue

            if self.kv_heads is None or cache is not None:
                q_in = x[..., R_train:, :] if last_layer else x
                kv_in = (
                    cache[cache_key]
                    if is_replaying
                    else x[..., :R_train, :]
                )
                res = layer(
                    query=q_in,
                    key_value=kv_in,
                    return_key_value=is_recording,
                )
                if is_recording:
                    x, kv = res  # type: ignore[misc]
                    if self.kv_heads is not None:
                        # KVCacheEntry is in [..., H, KV, D] layout -> contiguous slice frees unused heads
                        kv = KVCacheEntry(
                            key=mx.contiguous(kv.key[..., : self.kv_heads, :, :]),
                            value=mx.contiguous(kv.value[..., : self.kv_heads, :, :]),
                        )
                    assert cache is not None
                    cache[cache_key] = kv
                else:
                    x = res  # type: ignore[assignment]
                continue

            # Uncached GQA path (Medium / Large): context uses all heads, queries use first `kv_heads`
            x_ctx, kv = layer(
                query=x[..., :0, :] if last_layer else x[..., :R_train, :],
                key_value=x[..., :R_train, :],
                return_key_value=True,
            )
            kv_q = KVCacheEntry(
                key=kv.key[..., : self.kv_heads, :, :],
                value=kv.value[..., : self.kv_heads, :, :],
            )
            x_q = layer(query=x[..., R_train:, :], key_value=kv_q)
            x = x_q if last_layer else mx.concatenate([x_ctx, x_q], axis=-2)

        return self.apply_head(x)


class KumoTabularMLX(nn.Module):
    """Standalone NVIDIA Kumo-Tabular neural network in Apple Silicon MLX.

    Args:
        task: ``"regression"`` (999 quantiles) or ``"classification"`` (10 class logits).
        size: One of ``"small"``, ``"medium"``, or ``"large"``.
    """

    def __init__(
        self,
        task: Literal["regression", "classification"] = "regression",
        size: Literal["small", "medium", "large"] = "small",
    ) -> None:
        super().__init__()
        if size not in KUMO_CONFIGS:
            raise ValueError(f"Unknown size {size!r}; expected one of {tuple(KUMO_CONFIGS)}")
        if task not in ("regression", "classification"):
            raise ValueError(f"Unknown task {task!r}; expected 'regression' or 'classification'")

        cfg = KUMO_CONFIGS[size]
        self.task = task
        self.size = size
        self.num_classes = 10 if task == "classification" else 0
        self.num_quantiles = 999 if task == "regression" else 0

        self.row_embedding = RowEmbedding(
            num_classes=self.num_classes,
            channels=cfg["cell_channels"],
            num_layers=cfg["num_embedding_layers"],
            num_heads=cfg["num_embedding_heads"],
            group_size=cfg["group_size"],
            num_frequencies=cfg["num_frequencies"],
            num_inducing_points=cfg["num_inducing_points"],
            num_readout_tokens=cfg["num_readout_tokens"],
        )
        in_dim = cfg["cell_channels"] * cfg["num_readout_tokens"]
        if in_dim != cfg["icl_channels"]:
            self.row_project: nn.Linear | None = nn.Linear(in_dim, cfg["icl_channels"])
        else:
            self.row_project = None

        self.icl_block = ICLBlock(
            num_classes=self.num_classes,
            out_channels=self.num_classes or self.num_quantiles,
            channels=cfg["icl_channels"],
            num_layers=cfg["num_icl_layers"],
            num_heads=cfg["num_icl_heads"],
            num_key_value_heads_for_query=cfg["num_icl_key_value_heads_for_query"],
        )

    def cast_weights(self, dtype: mx.Dtype) -> "KumoTabularMLX":
        """Cast model weights to ``dtype`` (zero-op when already matching), keeping frequencies in fp32."""
        self.apply(
            lambda p: p.astype(dtype)
            if isinstance(p, mx.array) and mx.issubdtype(p.dtype, mx.floating) and p.dtype != dtype
            else p
        )
        # Keep learned Fourier frequencies in float32 for clean sin/cos phase accuracy
        ce = self.row_embedding.cell_embedding
        if ce.num_freq.dtype != mx.float32:
            ce.num_freq = ce.num_freq.astype(mx.float32)
        if ce.cat_freq.dtype != mx.float32:
            ce.cat_freq = ce.cat_freq.astype(mx.float32)
        mx.eval(self.parameters())
        return self

    def quantize_weights(self, bits: int = 8, group_size: int = 64) -> "KumoTabularMLX":
        """Apply MLX affine weight quantization (8-bit or 4-bit) to transformer & head linear layers."""
        if bits not in (4, 8):
            raise ValueError(f"Unsupported bits={bits}; expected 4 or 8")

        def _predicate(path: str, module: nn.Module) -> bool:
            if not isinstance(module, nn.Linear):
                return False
            # Keep tiny Fourier cell embedding, y_lin (in=1), and gate layers in full precision
            if "cell_embedding" in path or "y_lin" in path or "gate_" in path:
                return False
            in_dim = module.weight.shape[-1]
            return in_dim >= group_size and (in_dim % group_size == 0)

        nn.quantize(self, group_size=group_size, bits=bits, class_predicate=_predicate)
        mx.eval(self.parameters())
        return self

    def __call__(
        self,
        x: mx.array,  # [..., R, C]
        y: mx.array,  # [..., R_train]
        categorical_mask: mx.array | None = None,  # [..., C] bool
        cache: MLXCache | None = None,
        has_categoricals: bool | None = None,
    ) -> mx.array:  # [..., R_query, 999 or 10]
        if categorical_mask is None:
            categorical_mask = mx.zeros((*x.shape[:-2], x.shape[-1]), dtype=mx.bool_)
            use_cats = False
        else:
            categorical_mask = mx.broadcast_to(categorical_mask.astype(mx.bool_), (*x.shape[:-2], x.shape[-1]))
            use_cats = True if has_categoricals is None else has_categoricals

        h = self.row_embedding(x, y, categorical_mask, cache=cache, has_categoricals=use_cats)
        if self.row_project is not None:
            h = self.row_project(h)
        return self.icl_block(h, y, cache=cache)


def remap_kumo_weights(weights: dict[str, mx.array]) -> list[tuple[str, mx.array]]:
    """Map upstream NVIDIA PyTorch or pre-split MLX safetensors weight dict to ``KumoTabularMLX`` keys."""
    out: list[tuple[str, mx.array]] = []
    for raw_k, v in weights.items():
        k = raw_k.removeprefix("models.regression.").removeprefix("models.classification.")
        # Constant RoPE inv_freq buffers are computed analytically by mx.fast.rope
        if k.endswith(".inv_freq"):
            continue
        k = k.replace(".mlp.0.", ".mlp_0.")
        k = k.replace(".mlp.1.", ".mlp_1.")
        k = k.replace(".mlp.3.", ".mlp_3.")
        k = k.replace(".head.0.", ".head_0.")
        k = k.replace(".head.2.", ".head_2.")
        k = k.replace(".sdpa.query_scaling.", ".query_scaling.")
        k = k.replace(".gate.0.", ".gate_0.")
        k = k.replace(".gate.2.", ".gate_2.")

        # Split fused upstream qkv_lin into q_proj (first 1/3) and kv_proj (remaining 2/3)
        if k.endswith(".qkv_lin.weight") or k.endswith(".qkv_lin.bias"):
            suffix = "weight" if k.endswith(".weight") else "bias"
            prefix = k[: -len(f".qkv_lin.{suffix}")]
            q_dim = v.shape[0] // 3
            out.append((f"{prefix}.q_proj.{suffix}", v[:q_dim]))
            out.append((f"{prefix}.kv_proj.{suffix}", v[q_dim:]))
            continue

        out.append((k, v))
    return out


def load_remapped_weights(
    model: KumoTabularMLX,
    weights: dict[str, mx.array],
    dtype: mx.Dtype | None = None,
) -> None:
    """Load flat NVIDIA or MLX weights into ``KumoTabularMLX`` with strict key checking."""
    remapped = remap_kumo_weights(weights)
    model.load_weights(remapped, strict=True)
    if dtype is not None:
        model.cast_weights(dtype)
    else:
        mx.eval(model.parameters())
