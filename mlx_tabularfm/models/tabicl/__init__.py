# SPDX-FileCopyrightText: Copyright (c) 2025, Soda team @ Inria.
# SPDX-License-Identifier: BSD-3-Clause
"""TabICLv2 (Inria Soda) plugin backend for mlx-tabularfm."""
from __future__ import annotations

from ...registry import ModelSpec, register_converter, register_model
from .estimator import TABICL_QUANTILE_GRID, TabICLMLXClassifier, TabICLMLXRegressor, TabICLTabular
from .model import TABICL_CONFIGS, TabICLMLX, load_remapped_tabicl_weights, remap_tabicl_weights
from .recipe import TabICLRecipe
from .weights import (
    TABICL_CKPT_FILES,
    TABICL_MLX_REPO,
    TABICL_MLX_REVISION,
    TABICL_MLX_SHA256,
    TABICL_UPSTREAM_REPO,
    convert_tabicl_ckpt_to_safetensors,
    download_tabicl_weights,
    load_tabicl_model,
)

_TABICL_SPEC = ModelSpec(
    name="tabicl-v2",
    family="tabicl",
    size="base",
    tasks=("classification", "regression"),
    code_license="BSD-3-Clause",
    weight_license="BSD-3-Clause",
    commercial_use=True,
    upstream_repo=TABICL_UPSTREAM_REPO,
    mlx_hf_repo=TABICL_MLX_REPO,
    default_estimators=8,
    default_dtype="float16",
    params_millions=28.5,
    description="Inria Soda TabICLv2 (28.5M reg / 27.5M clf; QASSMax + mixed-radix/hierarchical classification)",
    classifier_cls=TabICLMLXClassifier,
    regressor_cls=TabICLMLXRegressor,
    default_kwargs={"dtype": "float16"},
)


def register_tabicl_models() -> None:
    """Register TabICLv2 and its checkpoint converter in the global mlx-tabularfm registry."""
    register_model(_TABICL_SPEC, overwrite=True)
    register_converter("tabicl", convert_tabicl_ckpt_to_safetensors)


register_tabicl_models()

__all__ = [
    "TABICL_CKPT_FILES",
    "TABICL_CONFIGS",
    "TABICL_MLX_REPO",
    "TABICL_MLX_REVISION",
    "TABICL_MLX_SHA256",
    "TABICL_QUANTILE_GRID",
    "TABICL_UPSTREAM_REPO",
    "TabICLMLX",
    "TabICLMLXClassifier",
    "TabICLMLXRegressor",
    "TabICLRecipe",
    "TabICLTabular",
    "convert_tabicl_ckpt_to_safetensors",
    "download_tabicl_weights",
    "load_remapped_tabicl_weights",
    "load_tabicl_model",
    "register_tabicl_models",
    "remap_tabicl_weights",
]
