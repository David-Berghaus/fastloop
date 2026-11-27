"""Inference backends, loaded on demand."""

import platform
from importlib.util import find_spec

from .base import Backend, BackendName


def load_backend(path, config, spec, name, dtype) -> Backend:
    apple = platform.system() == "Darwin" and platform.machine() == "arm64"
    if name == "mlx" or (name == "auto" and apple and spec.mlx and find_spec("mlx")):
        if not spec.mlx:
            raise ValueError("This model is supported by the CUDA and CPU backends.")
        if not apple:
            raise ValueError("The MLX backend requires Apple Silicon.")
        try:
            from .mlx.backend import MLXBackend
        except ImportError as exc:
            raise ImportError("Install the MLX extra with pip install 'fastloop-lm[mlx]'.") from exc
        return MLXBackend(path, config, dtype)

    try:
        import torch
    except ImportError as exc:
        extra = "cuda" if name == "cuda" else "cpu"
        raise ImportError(f"Install the backend with pip install 'fastloop-lm[{extra}]'.") from exc
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() and find_spec("triton") else "cpu"
    if name == "cuda" and not find_spec("triton"):
        raise ImportError("Install the CUDA extra with pip install 'fastloop-lm[cuda]'.")
    from .cuda.backend import TorchBackend

    return TorchBackend(path, config, spec, name, dtype)


__all__ = ["Backend", "BackendName"]
