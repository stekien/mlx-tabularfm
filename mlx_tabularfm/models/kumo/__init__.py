# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA Kumo-Tabular plugin backend for mlx-tabularfm (Small / Medium / Large)."""
from __future__ import annotations

from ...registry import ModelSpec, register_converter, register_model
from .estimator import (
    QUANTILE_GRID,
    KumoMLXClassifier,
    KumoMLXRegressor,
    KumoTabular,
    KumoTabularClassifier,
    KumoTabularRegressor,
)
from .model import (
    KUMO_CONFIGS,
    KVCacheEntry,
    KumoTabularMLX,
    MLXCache,
    load_remapped_weights,
    remap_kumo_weights,
)
from .recipe import KumoRecipe, infer_task
from .weights import (
    KUMO_MLX_REPO,
    KUMO_MLX_REVISION,
    KUMO_MLX_SHA256,
    NVIDIA_REPO,
    NVIDIA_REVISION,
    convert_pt_to_safetensors,
    download_kumo_weights,
    load_kumo_model,
    resolve_dtype,
)

_KUMO_SPECS = [
    ModelSpec(
        name="kumo-small",
        family="kumo",
        size="small",
        tasks=("classification", "regression"),
        code_license="Apache-2.0",
        weight_license="OpenMDW-1.1",
        commercial_use=True,
        upstream_repo=NVIDIA_REPO,
        mlx_hf_repo=KUMO_MLX_REPO,
        default_estimators=8,
        default_dtype="float16",
        params_millions=28.5,
        description="NVIDIA Kumo-Tabular Small (28.5M reg / 27.5M clf; ultra-fast Apple Silicon baseline)",
        classifier_cls=KumoMLXClassifier,
        regressor_cls=KumoMLXRegressor,
        default_kwargs={"size": "small", "dtype": "float16"},
    ),
    ModelSpec(
        name="kumo-medium",
        family="kumo",
        size="medium",
        tasks=("classification", "regression"),
        code_license="Apache-2.0",
        weight_license="OpenMDW-1.1",
        commercial_use=True,
        upstream_repo=NVIDIA_REPO,
        mlx_hf_repo=KUMO_MLX_REPO,
        default_estimators=8,
        default_dtype="float16",
        params_millions=62.5,
        description="NVIDIA Kumo-Tabular Medium (62.5M reg / 61.5M clf; #3 overall TabArena Elo, sweet spot)",
        classifier_cls=KumoMLXClassifier,
        regressor_cls=KumoMLXRegressor,
        default_kwargs={"size": "medium", "dtype": "float16"},
    ),
    ModelSpec(
        name="kumo-large",
        family="kumo",
        size="large",
        tasks=("classification", "regression"),
        code_license="Apache-2.0",
        weight_license="OpenMDW-1.1",
        commercial_use=True,
        upstream_repo=NVIDIA_REPO,
        mlx_hf_repo=KUMO_MLX_REPO,
        default_estimators=16,
        default_dtype="float16",
        params_millions=215.7,
        description="NVIDIA Kumo-Tabular Large (215.7M reg / 213.7M clf; highest accuracy, GQA-2)",
        classifier_cls=KumoMLXClassifier,
        regressor_cls=KumoMLXRegressor,
        default_kwargs={"size": "large", "dtype": "float16"},
    ),
]


def register_kumo_models() -> None:
    """Register all three NVIDIA Kumo-Tabular sizes into the global mlx-tabularfm registry."""
    for spec in _KUMO_SPECS:
        register_model(spec, overwrite=True)
    register_converter("kumo", convert_pt_to_safetensors)


register_kumo_models()

__all__ = [
    "KUMO_CONFIGS",
    "KUMO_MLX_REPO",
    "KUMO_MLX_REVISION",
    "KUMO_MLX_SHA256",
    "KVCacheEntry",
    "KumoMLXClassifier",
    "KumoMLXRegressor",
    "KumoRecipe",
    "KumoTabular",
    "KumoTabularClassifier",
    "KumoTabularMLX",
    "KumoTabularRegressor",
    "MLXCache",
    "NVIDIA_REPO",
    "NVIDIA_REVISION",
    "QUANTILE_GRID",
    "convert_pt_to_safetensors",
    "download_kumo_weights",
    "infer_task",
    "load_kumo_model",
    "load_remapped_weights",
    "register_kumo_models",
    "remap_kumo_weights",
    "resolve_dtype",
]
