# SPDX-License-Identifier: Apache-2.0
"""Reusable core utilities for mlx-tabularfm model backends."""
from __future__ import annotations

from .cache import KVCacheEntry, MLXCache
from .dtypes import DTYPE_MAP, resolve_dtype
from .ecoc import ECOCMLX
from .io import coerce_target, fit_yeojohnson, infer_task, is_missing_scalar, yeojohnson_transform
from .mixins import SklearnBase, SklearnClassifierMixin, SklearnRegressorMixin
from .storage import LocalModelEntry, download_model, is_model_cached, list_local_models, verify_file_sha256

__all__ = [
    "DTYPE_MAP",
    "ECOCMLX",
    "KVCacheEntry",
    "LocalModelEntry",
    "MLXCache",
    "SklearnBase",
    "SklearnClassifierMixin",
    "SklearnRegressorMixin",
    "coerce_target",
    "download_model",
    "fit_yeojohnson",
    "infer_task",
    "is_missing_scalar",
    "is_model_cached",
    "list_local_models",
    "resolve_dtype",
    "verify_file_sha256",
    "yeojohnson_transform",
]
