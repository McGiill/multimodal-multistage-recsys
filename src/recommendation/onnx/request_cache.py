"""Request-local inference reuse; no cross-user or cross-request retained outputs."""
from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
from typing import Callable, Any

import numpy as np

from src.common.config import env, load_config

_cache: ContextVar[dict | None] = ContextVar("onnx_request_cache", default=None)


def request_scope(function: Callable) -> Callable:
    @wraps(function)
    def scoped(*args: Any, **kwargs: Any) -> Any:
        setting = env("REC_REQUEST_REUSE")
        enabled = load_config("onnx").get("request_reuse", True) if setting is None else setting == "1"
        token = _cache.set({} if enabled else None)
        try:
            return function(*args, **kwargs)
        finally:
            _cache.reset(token)
    return scoped


def infer(owner: Any, inputs: dict[str, np.ndarray], compute: Callable[[], np.ndarray]) -> np.ndarray:
    cache = _cache.get()
    if cache is None:
        return compute()
    key = (owner, tuple((name, value.dtype.str, value.shape, value.tobytes()) for name, value in inputs.items()))
    if key not in cache:
        cache[key] = compute().copy()
    # Callers may edit a view of the result; never mutate the saved value.
    return cache[key].copy()
