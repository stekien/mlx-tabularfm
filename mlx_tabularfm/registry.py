# SPDX-License-Identifier: Apache-2.0
"""Commercial-use-gated model registry & plugin discovery for mlx-tabularfm."""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from typing import Any, Literal

TaskType = Literal["classification", "regression"]

# Permissive / commercial-friendly SPDX and open-weight model licenses accepted by mlx-tabularfm.
ALLOWED_COMMERCIAL_LICENSES: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "MPL-2.0",
        "CC-BY-4.0",
        "OpenMDW-1.0",
        "OpenMDW-1.1",
    }
)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and backend factory specification for a registered tabular foundation model."""

    name: str
    family: str
    size: str
    tasks: tuple[TaskType, ...]
    code_license: str
    weight_license: str
    commercial_use: bool
    upstream_repo: str
    mlx_hf_repo: str | None = None
    default_estimators: int = 8
    default_dtype: str = "float16"
    params_millions: float | None = None
    description: str = ""
    classifier_cls: type[Any] | None = None
    regressor_cls: type[Any] | None = None
    default_kwargs: dict[str, Any] = field(default_factory=dict)

    def supports(self, task: TaskType) -> bool:
        return task in self.tasks


_REGISTRY: dict[str, ModelSpec] = {}
_CONVERTERS: dict[str, Any] = {}
_PLUGINS_LOADED = False


def register_converter(family: str, fn: Any) -> None:
    """Register a checkpoint conversion callable for a model family (used by `mlx-tabularfm convert`)."""
    _CONVERTERS[family.strip().lower()] = fn


def get_converter(family: str) -> Any:
    """Look up a registered checkpoint converter callable by model family."""
    _ensure_plugins_loaded()
    key = family.strip().lower()
    if key not in _CONVERTERS:
        avail = ", ".join(sorted(_CONVERTERS))
        raise KeyError(f"No converter registered for family {family!r}. Available: [{avail}]")
    return _CONVERTERS[key]


def register_model(spec: ModelSpec, *, overwrite: bool = False) -> ModelSpec:
    """Register a commercially usable tabular foundation model backend.

    Enforces that ``spec.commercial_use`` is ``True`` and that both ``code_license`` and
    ``weight_license`` belong to :data:`ALLOWED_COMMERCIAL_LICENSES`.
    """
    if not spec.commercial_use:
        raise ValueError(
            f"Model {spec.name!r} has commercial_use=False; mlx-tabularfm only accepts "
            "commercially usable tabular foundation models."
        )
    if spec.code_license not in ALLOWED_COMMERCIAL_LICENSES:
        raise ValueError(
            f"Model {spec.name!r} code_license={spec.code_license!r} is not in "
            f"ALLOWED_COMMERCIAL_LICENSES={sorted(ALLOWED_COMMERCIAL_LICENSES)}"
        )
    if spec.weight_license not in ALLOWED_COMMERCIAL_LICENSES:
        raise ValueError(
            f"Model {spec.name!r} weight_license={spec.weight_license!r} is not in "
            f"ALLOWED_COMMERCIAL_LICENSES={sorted(ALLOWED_COMMERCIAL_LICENSES)}"
        )
    if "classification" in spec.tasks and spec.classifier_cls is None:
        raise ValueError(f"Model {spec.name!r} declares classification support without classifier_cls")
    if "regression" in spec.tasks and spec.regressor_cls is None:
        raise ValueError(f"Model {spec.name!r} declares regression support without regressor_cls")
    if not overwrite and spec.name in _REGISTRY:
        raise ValueError(f"Model {spec.name!r} is already registered (pass overwrite=True to replace)")

    _REGISTRY[spec.name] = spec
    return spec


def _ensure_plugins_loaded() -> None:
    global _PLUGINS_LOADED
    if _PLUGINS_LOADED:
        return
    _PLUGINS_LOADED = True
    # Load built-in backends first
    from . import models as _models  # noqa: F401

    # Discover optional third-party entry-point plugins (`mlx_tabularfm.models`)
    try:
        eps = importlib_metadata.entry_points(group="mlx_tabularfm.models")
    except TypeError:  # Python 3.9 compat fallback
        eps = importlib_metadata.entry_points().get("mlx_tabularfm.models", [])  # type: ignore[arg-type]
    for ep in eps:
        loader = ep.load()
        if callable(loader):
            loader()


def get_model_spec(name: str) -> ModelSpec:
    """Look up a registered :class:`ModelSpec` by name (case-insensitive)."""
    _ensure_plugins_loaded()
    key = name.strip().lower()
    if key not in _REGISTRY:
        avail = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown model {name!r}. Registered models: [{avail}]")
    return _REGISTRY[key]


def list_models(
    *,
    family: str | None = None,
    task: TaskType | None = None,
) -> list[str]:
    """Return names of all registered commercially usable tabular foundation models."""
    _ensure_plugins_loaded()
    out: list[str] = []
    for name, spec in _REGISTRY.items():
        if family is not None and spec.family != family.lower():
            continue
        if task is not None and task not in spec.tasks:
            continue
        out.append(name)
    return out


def describe_models() -> list[ModelSpec]:
    """Return full :class:`ModelSpec` entries for all registered models."""
    _ensure_plugins_loaded()
    return list(_REGISTRY.values())
