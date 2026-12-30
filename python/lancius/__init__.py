"""Lancius Python bindings (thin ctypes wrapper over liblancius.a).

This package exposes the stable C API for loading models, inspecting them,
and running static inference. Training and graph construction stay in C for
now; this wrapper is the entry point for Python users.
"""

from .core import (  # noqa: F401
    LanciusModel,
    load_model,
    model_info,
    run_static,
)

__all__ = ["LanciusModel", "load_model", "model_info", "run_static"]
__version__ = "1.3.0-rc1"
