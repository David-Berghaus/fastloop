"""Model registry and preset selection."""

from dataclasses import dataclass
from typing import Any, Literal

Mode = Literal["fast", "exact", "sequential"]
DORY = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"


@dataclass(frozen=True)
class ModelSpec:
    adapter: str
    default_mode: Mode
    loops: int
    window: int | None = None
    shallow_prefill: bool = False
    wave_width: int | None = None
    mlx: bool = False
    loops_key: str | None = None


_MODELS = {
    "dory": ModelSpec("dory", "fast", 4, window=4096, shallow_prefill=True, mlx=True),
    "ouro": ModelSpec("ouro", "exact", 4, loops_key="total_ut_steps"),
    "huginn_raven": ModelSpec("huginn", "fast", 32, window=64, wave_width=16, loops_key="mean_recurrence"),
}


def resolve_model(config: dict[str, Any]) -> ModelSpec:
    """Resolve a Hub model type to a built-in adapter and preset."""
    kind = config.get("model_type")
    if kind not in _MODELS:
        raise ValueError(f"Unsupported model type {kind!r}. Supported types: {', '.join(_MODELS)}.")
    return _MODELS[kind]
