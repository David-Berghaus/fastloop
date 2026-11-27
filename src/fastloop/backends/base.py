"""Types shared by the inference backends."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict

BackendName = Literal["cuda", "mlx", "cpu"]
Schedule = Literal["seq", "wave"]


@dataclass(frozen=True)
class Settings:
    capacity: int
    loops: int
    width: int
    window: int
    prefill_loops: int
    chunk: int
    temperature: float
    top_p: float


class RunResult(TypedDict):
    ids: list[int]
    passes: int
    prefill_s: float
    decode_s: float


class Backend(Protocol):
    name: BackendName
    dtype: str
    vocab_size: int

    def run(
        self,
        settings: Settings,
        ids: list[int],
        max_new: int,
        mode: Schedule,
        seed: int,
        eos: tuple[int, ...],
        emit: Callable[[int], None] | None,
        stop: Callable[[list[int]], bool] | None,
    ) -> RunResult: ...
