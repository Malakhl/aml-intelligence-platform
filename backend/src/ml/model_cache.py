"""Bounded per-process model bundle and SHAP explainer caches."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

_MODEL_CACHE_MAXSIZE = 8
_SHAP_CACHE_MAXSIZE = 16

_model_cache: OrderedDict[tuple[Any, ...], tuple[Any, Any, dict[str, Any]]] = OrderedDict()
_model_cache_lock = threading.RLock()
_model_info: dict[int, tuple[Any, str, str, tuple[str, ...]]] = {}

_shap_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_shap_cache_lock = threading.RLock()


def sha256_file(path: Path) -> str:
    """Compute a SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def register_model_info(model: Any, dataset_id: Any, run_id: str, model_digest: str, feature_names: list[str] | tuple[str, ...]) -> None:
    """Register model provenance for later SHAP cache isolation."""
    _model_info[id(model)] = (dataset_id, str(run_id), str(model_digest), tuple(feature_names))


def get_model_info(model: Any) -> tuple[Any, str, str, tuple[str, ...]] | None:
    """Return registered model provenance, if available."""
    return _model_info.get(id(model))


def get_model_cache_entry(key: tuple[Any, ...]) -> tuple[Any, Any, dict[str, Any]] | None:
    with _model_cache_lock:
        value = _model_cache.get(key)
        if value is not None:
            _model_cache.move_to_end(key)
        return value


def set_model_cache_entry(key: tuple[Any, ...], value: tuple[Any, Any, dict[str, Any]]) -> None:
    with _model_cache_lock:
        if key in _model_cache:
            _model_cache.move_to_end(key)
        _model_cache[key] = value
        while len(_model_cache) > _MODEL_CACHE_MAXSIZE:
            _model_cache.popitem(last=False)


def clear_model_cache() -> None:
    with _model_cache_lock:
        _model_cache.clear()
    with _shap_cache_lock:
        _shap_cache.clear()
    _model_info.clear()


def clear_shap_cache() -> None:
    with _shap_cache_lock:
        _shap_cache.clear()


def get_shap_cache_entry(key: tuple[Any, ...]) -> Any:
    with _shap_cache_lock:
        value = _shap_cache.get(key)
        if value is not None:
            _shap_cache.move_to_end(key)
        return value


def set_shap_cache_entry(key: tuple[Any, ...], value: Any) -> None:
    with _shap_cache_lock:
        if key in _shap_cache:
            _shap_cache.move_to_end(key)
        _shap_cache[key] = value
        while len(_shap_cache) > _SHAP_CACHE_MAXSIZE:
            _shap_cache.popitem(last=False)
