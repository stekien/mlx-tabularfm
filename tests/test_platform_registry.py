"""Platform registry, commercial-license enforcement, plugin extensibility, and unified TabularFM API tests."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pandas as pd
import pytest

from mlx_tabularfm import (
    ALLOWED_COMMERCIAL_LICENSES,
    KUMO_CONFIGS,
    KumoTabularMLX,
    ModelSpec,
    TabularClassifierBackend,
    TabularFM,
    TabularFMClassifier,
    TabularFMRegressor,
    TabularRegressorBackend,
    describe_models,
    get_model_spec,
    list_models,
    register_model,
)
from mlx_tabularfm.registry import _REGISTRY

_PKG_ROOT = Path(__file__).resolve().parents[1]


def _tiny_kumo_model(task: str) -> KumoTabularMLX:
    orig = KUMO_CONFIGS["small"]
    KUMO_CONFIGS["small"] = dict(orig, num_embedding_layers=1, num_icl_layers=2, num_inducing_points=8)
    try:
        m = KumoTabularMLX(task=task, size="small")
    finally:
        KUMO_CONFIGS["small"] = orig
    mx.eval(m.parameters())
    return m


def test_builtin_models_registered_and_commercially_licensed() -> None:
    """Every built-in model must pass commercial-use license and protocol conformance checks."""
    models = list_models()
    assert {"kumo-small", "kumo-medium", "kumo-large"}.issubset(set(models))
    assert list_models(family="kumo") == ["kumo-small", "kumo-medium", "kumo-large"]
    assert "kumo-medium" in list_models(task="classification")
    assert "kumo-medium" in list_models(task="regression")

    specs = describe_models()
    assert len(specs) >= 3
    for spec in specs:
        assert spec.commercial_use is True
        assert spec.code_license in ALLOWED_COMMERCIAL_LICENSES
        assert spec.weight_license in ALLOWED_COMMERCIAL_LICENSES
        if spec.supports("classification"):
            assert spec.classifier_cls is not None
            assert isinstance(spec.classifier_cls(**spec.default_kwargs), TabularClassifierBackend)
        if spec.supports("regression"):
            assert spec.regressor_cls is not None
            assert isinstance(spec.regressor_cls(**spec.default_kwargs), TabularRegressorBackend)

    # Case-insensitive lookup + clear error on unknown model
    assert get_model_spec("KUMO-MEDIUM").name == "kumo-medium"
    with pytest.raises(KeyError, match="Unknown model"):
        get_model_spec("nonexistent-model-xyz")


def test_registry_rejects_noncommercial_models() -> None:
    """Registry enforces commercial_use=True and allowed licenses for both code and weights."""
    class _DummyReg:
        def fit(self, X, y, categorical_features=None):
            return self
        def predict(self, X, **kwargs):
            return np.zeros(len(X))
        def fit_predict(self, X_train, y_train, X_test, categorical_features=None, **kwargs):
            return self.fit(X_train, y_train).predict(X_test)
        def score(self, X, y):
            return 0.0
        def clear(self):
            pass

    # 1. commercial_use=False blocked
    with pytest.raises(ValueError, match="commercial_use=False"):
        register_model(
            ModelSpec(
                name="nc-test-1",
                family="dummy",
                size="small",
                tasks=("regression",),
                code_license="Apache-2.0",
                weight_license="Apache-2.0",
                commercial_use=False,
                upstream_repo="org/noncommercial",
                regressor_cls=_DummyReg,
            )
        )

    # 2. Non-commercial weight license blocked
    with pytest.raises(ValueError, match="weight_license"):
        register_model(
            ModelSpec(
                name="nc-test-2",
                family="dummy",
                size="small",
                tasks=("regression",),
                code_license="Apache-2.0",
                weight_license="CC-BY-NC-4.0",
                commercial_use=True,
                upstream_repo="org/noncommercial",
                regressor_cls=_DummyReg,
            )
        )

    # 3. Non-commercial code license blocked
    with pytest.raises(ValueError, match="code_license"):
        register_model(
            ModelSpec(
                name="nc-test-3",
                family="dummy",
                size="small",
                tasks=("regression",),
                code_license="GPL-3.0-noncommercial",
                weight_license="MIT",
                commercial_use=True,
                upstream_repo="org/noncommercial",
                regressor_cls=_DummyReg,
            )
        )


def test_custom_contributor_plugin_registration_and_dispatch() -> None:
    """Verify a third-party contributor can register a custom commercial TFM and use TabularFM seamlessly."""
    class _MeanReg:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.mean_ = 0.0
        def fit(self, X, y, categorical_features=None):
            self.mean_ = float(np.mean(y))
            return self
        def predict(self, X, **kwargs):
            return np.full(len(X), self.mean_, dtype=np.float64)
        def fit_predict(self, X_train, y_train, X_test, categorical_features=None, **kwargs):
            return self.fit(X_train, y_train).predict(X_test)
        def score(self, X, y):
            return 0.0
        def clear(self):
            pass
        def __sklearn_is_fitted__(self):
            return True

    spec = ModelSpec(
        name="toy-commercial-tfm",
        family="toy",
        size="tiny",
        tasks=("regression",),
        code_license="MIT",
        weight_license="Apache-2.0",
        commercial_use=True,
        upstream_repo="community/toy-tfm",
        regressor_cls=_MeanReg,
    )
    register_model(spec, overwrite=True)
    try:
        assert "toy-commercial-tfm" in list_models(family="toy")
        fm = TabularFM("toy-commercial-tfm", task="regression")
        preds = fm.fit_predict(np.zeros((10, 2)), np.full(10, 7.5), np.zeros((4, 2)))
        assert np.allclose(preds, 7.5)
        with pytest.raises(ValueError, match="does not support task='classification'"):
            TabularFMClassifier("toy-commercial-tfm").fit(np.zeros((6, 2)), np.array([0, 1, 0, 1, 0, 1]))
    finally:
        _REGISTRY.pop("toy-commercial-tfm", None)


def test_unified_tabularfm_regression_classification_and_sklearn_pipeline() -> None:
    """Verify TabularFM, TabularFMRegressor, TabularFMClassifier work end-to-end and inside sklearn Pipeline."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    rng = np.random.default_rng(123)
    X_df = pd.DataFrame({"a": rng.normal(size=40), "b": rng.normal(size=40), "c": ["x", "y"] * 20})
    y_reg = 2.0 * X_df["a"].to_numpy() - X_df["b"].to_numpy()
    y_clf = np.array(["cat", "dog", "bird", "cat"] * 10)

    # Unified auto-task facade (regression)
    fm_reg = TabularFM("kumo-small", n_estimators=2, dtype="float32", seed=0)
    reg_est = fm_reg._get_estimator("regression")
    reg_est._ensure_backend().model_ = _tiny_kumo_model("regression")
    fm_reg.fit(X_df.iloc[:30], y_reg[:30])
    assert fm_reg.active_task_ == "regression"
    assert fm_reg.__sklearn_is_fitted__() is True
    preds = fm_reg.predict(X_df.iloc[30:])
    lo, hi = fm_reg.predict_interval(X_df.iloc[30:], coverage=0.90)
    assert preds.shape == (10,) and np.all(np.isfinite(preds))
    assert np.all(lo <= hi)

    # Unified auto-task facade (classification)
    fm_clf = TabularFM("kumo-small", n_estimators=2, dtype="float32", seed=0)
    clf_est = fm_clf._get_estimator("classification")
    clf_est._ensure_backend().model_ = _tiny_kumo_model("classification")
    fm_clf.fit(X_df.iloc[:30], y_clf[:30])
    assert fm_clf.active_task_ == "classification"
    probs = fm_clf.predict_proba(X_df.iloc[30:])
    assert probs.shape == (10, 3)
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-5)

    # scikit-learn Pipeline compatibility
    X_num = rng.normal(size=(36, 4))
    X_num[0, 1] = np.nan
    y_num = X_num[:, 0] + 0.5 * X_num[:, 2]
    reg = TabularFMRegressor("kumo-small", n_estimators=2, dtype="float32", seed=0)
    reg._ensure_backend().model_ = _tiny_kumo_model("regression")
    pipe = make_pipeline(SimpleImputer(strategy="median"), reg)
    pipe.fit(X_num[:28], y_num[:28])
    out = pipe.predict(X_num[28:])
    assert out.shape == (8,) and np.all(np.isfinite(out))


def test_cli_list_command() -> None:
    """Verify `python -m mlx_tabularfm list` lists built-in models and commercial licenses cleanly."""
    res = subprocess.run(
        [sys.executable, "-m", "mlx_tabularfm", "list"],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(_PKG_ROOT)},
    )
    assert res.returncode == 0, res.stderr
    for expected in ("kumo-small", "kumo-medium", "kumo-large", "OpenMDW-1.1", "Apache-2.0"):
        assert expected in res.stdout


def test_import_without_sklearn_or_torch_or_pandas() -> None:
    """Verify mlx_tabularfm imports cleanly without optional sklearn, torch, or pandas (no duplicate base class)."""
    script = f"""
import sys
class _BlockOptional:
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in ('sklearn', 'torch', 'pandas', 'polars'):
            raise ImportError(f'Blocked optional dep: {{fullname}}')
        return None
sys.meta_path.insert(0, _BlockOptional())
sys.path.insert(0, {str(_PKG_ROOT)!r})
import mlx_tabularfm
assert 'kumo-medium' in mlx_tabularfm.list_models()
assert 'tabicl-v2' in mlx_tabularfm.list_models()
print('NO_OPTIONAL_DEPS_OK')
"""
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "NO_OPTIONAL_DEPS_OK" in res.stdout


def test_local_first_weight_discovery_and_cli_local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify local-first cache lookup (zero network calls), local_files_only guard, and `mlx-tabularfm local` CLI."""
    from mlx_tabularfm import is_model_cached, list_local_models
    from mlx_tabularfm.models.kumo import weights as kumo_w
    from mlx_tabularfm.models.tabicl import weights as tabicl_w

    # Ensure no network download can happen during local-first checks
    def _boom(*args, **kwargs):
        raise AssertionError("Unexpected network call to hf_hub_download!")

    monkeypatch.setattr(kumo_w, "hf_hub_download", _boom)
    monkeypatch.setattr(tabicl_w, "hf_hub_download", _boom)
    monkeypatch.setattr(kumo_w, "_try_hf_cache", lambda *a, **kw: None)
    monkeypatch.setattr(tabicl_w, "_try_hf_cache", lambda *a, **kw: None)

    empty_dir = tmp_path / "empty_cache"
    empty_dir.mkdir()
    assert not is_model_cached("kumo-medium", task="regression", cache_dir=empty_dir)
    assert not is_model_cached("tabicl-v2", task="classification", cache_dir=empty_dir)

    with pytest.raises(FileNotFoundError, match="local_files_only=True"):
        kumo_w.download_kumo_weights(task="regression", size="medium", cache_dir=empty_dir, local_files_only=True)
    with pytest.raises(FileNotFoundError, match="local_files_only=True"):
        tabicl_w.download_tabicl_weights(task="classification", cache_dir=empty_dir, local_files_only=True)

    # Place dummy cached safetensors files -> local-first lookup must find them with zero network calls!
    kumo_file = empty_dir / "kumo_medium_regressor_float16.safetensors"
    tabicl_file = empty_dir / "tabiclv2_classifier_float16.safetensors"
    kumo_file.write_bytes(b"0" * 1024)
    tabicl_file.write_bytes(b"0" * 2048)

    assert is_model_cached("kumo-medium", task="regression", cache_dir=empty_dir)
    assert is_model_cached("tabicl-v2", task="classification", cache_dir=empty_dir)
    assert kumo_w.download_kumo_weights(task="regression", size="medium", cache_dir=empty_dir) == kumo_file
    assert tabicl_w.download_tabicl_weights(task="classification", cache_dir=empty_dir) == tabicl_file

    entries = list_local_models(cache_dir=empty_dir, only_available=True)
    found = {(e.model, e.task) for e in entries}
    assert ("kumo-medium", "regression") in found
    assert ("tabicl-v2", "classification") in found

    res = subprocess.run(
        [sys.executable, "-m", "mlx_tabularfm", "local", "--cache-dir", str(empty_dir)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(_PKG_ROOT)},
    )
    assert res.returncode == 0, res.stderr
    assert "kumo-medium" in res.stdout and "cached" in res.stdout


def test_default_mlx_hf_repos_and_sha256_verification(tmp_path, monkeypatch):
    """Default MLX HF repos are wired and SHA-256 verification blocks tampered weights immediately."""
    from mlx_tabularfm.models.kumo import weights as kumo_w
    from mlx_tabularfm.models.tabicl import weights as tabicl_w

    assert get_model_spec("kumo-small").mlx_hf_repo == "stekien/Kumo-Tabular-mlx"
    assert get_model_spec("kumo-medium").mlx_hf_repo == "stekien/Kumo-Tabular-mlx"
    assert get_model_spec("kumo-large").mlx_hf_repo == "stekien/Kumo-Tabular-mlx"
    assert get_model_spec("tabicl-v2").mlx_hf_repo == "stekien/TabICLv2-mlx"

    empty_dir = tmp_path / "empty_cache"
    empty_dir.mkdir()
    monkeypatch.setattr(kumo_w, "_try_hf_cache", lambda *a, **kw: None)
    monkeypatch.setattr(tabicl_w, "_try_hf_cache", lambda *a, **kw: None)

    tampered = tmp_path / "regressor.safetensors"
    tampered.write_bytes(b"tampered payload")

    monkeypatch.setattr(kumo_w, "hf_hub_download", lambda *a, **kw: str(tampered))
    monkeypatch.setattr(tabicl_w, "hf_hub_download", lambda *a, **kw: str(tampered))

    # Tampered file from official repo must abort with ValueError (never silently fall back)
    with pytest.raises(ValueError, match="SHA-256 integrity check FAILED"):
        kumo_w.download_kumo_weights(task="regression", size="small", cache_dir=empty_dir)
    with pytest.raises(ValueError, match="SHA-256 integrity check FAILED"):
        tabicl_w.download_tabicl_weights(task="regression", cache_dir=empty_dir)

    # Explicit verify_sha256=False or a custom user fork allows non-pinned files
    assert kumo_w.download_kumo_weights(
        task="regression", size="small", cache_dir=empty_dir, verify_sha256=False
    ) == tampered
    assert kumo_w.download_kumo_weights(
        task="regression", size="small", cache_dir=empty_dir, hf_repo="custom/fork"
    ) == tampered
    assert tabicl_w.download_tabicl_weights(
        task="regression", cache_dir=empty_dir, verify_sha256=False
    ) == tampered
    assert tabicl_w.download_tabicl_weights(
        task="regression", cache_dir=empty_dir, hf_repo="custom/fork"
    ) == tampered
