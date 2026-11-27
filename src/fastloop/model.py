"""Public API for local text generation."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from operator import index
from pathlib import Path
from queue import Queue
from threading import Event, Lock, Thread
from typing import Literal, overload

from .backends import Backend, load_backend
from .backends.base import Schedule, Settings
from .models.checkpoint import read_config, snapshot
from .models.registry import Mode, ModelSpec, resolve_model
from .streaming import TextOutput

Message = Mapping[str, str]
FinishReason = Literal["stop", "length"]
DType = Literal["auto", "float16", "bfloat16", "float32"]


@dataclass(frozen=True)
class GenerationStats:
    """Engine timings and equivalent recurrent passes for a generation."""

    prompt_tokens: int
    completion_tokens: int
    prefill_seconds: float
    decode_seconds: float
    passes: int

    @property
    def tokens_per_second(self) -> float:
        """Decode throughput, excluding the first token produced by prefill."""
        return (self.completion_tokens - 1) / self.decode_seconds if self.decode_seconds else 0.0

    @property
    def passes_per_token(self) -> float:
        """Mean recurrent passes per token after prefill."""
        return self.passes / (self.completion_tokens - 1) if self.completion_tokens > 1 else 0.0


@dataclass(frozen=True)
class GenerationResult:
    """Generated text, finish reason and measurements."""

    text: str
    stats: GenerationStats
    finish_reason: FinishReason


@dataclass(frozen=True)
class TokenResult:
    """Committed token IDs, finish reason and measurements."""

    token_ids: tuple[int, ...]
    stats: GenerationStats
    finish_reason: FinishReason


class TextStream(Iterator[str]):
    """An iterator of decoded text. Read result after exhausting the stream."""

    def __init__(self, run: Callable, args: tuple, options: dict):
        self.result: GenerationResult | None = None
        self._iterator = self._iterate(run, args, options)

    def __next__(self) -> str:
        return next(self._iterator)

    def close(self) -> None:
        """Cancel decoding and release the model for another request."""
        self._iterator.close()

    def _iterate(self, run, args, options) -> Iterator[str]:
        queue = Queue()
        cancel = Event()

        def produce():
            try:
                queue.put(run(*args, **options, emit=queue.put, cancel=cancel))
            except BaseException as exc:
                queue.put(exc)

        worker = Thread(target=produce, name="fastloop-stream", daemon=True)
        worker.start()
        try:
            while isinstance(item := queue.get(), str):
                yield item
            if isinstance(item, BaseException):
                raise item
            self.result = item
        finally:
            cancel.set()
            worker.join()


class LoopLM:
    """A loaded looped language model for batch-one inference."""

    def __init__(self, model_id, tokenizer, backend: Backend, spec: ModelSpec, loops, mode, max_context, eos):
        self.model_id = model_id
        self.tokenizer = tokenizer
        self.backend = backend.name
        self.dtype = backend.dtype
        self.loops = loops
        self.mode = mode
        self.max_context = max_context
        self._backend, self._spec = backend, spec
        self._eos = eos
        self._lock = Lock()

    @classmethod
    def from_pretrained(
        cls,
        model: str | Path,
        *,
        backend: Literal["auto", "cuda", "mlx", "cpu"] = "auto",
        mode: Mode | None = None,
        dtype: DType = "auto",
        revision: str | None = None,
        local_files_only: bool = False,
        max_context: int | None = None,
    ) -> "LoopLM":
        """Load a Hub model or local safetensors checkpoint directory.

        Select an installed backend automatically, or set it explicitly. Use
        max_context to cap the prompt and completion combined. Mode selects
        the default preset for all requests made through this instance.
        """
        if backend not in ("auto", "cuda", "mlx", "cpu"):
            raise ValueError(f"Unknown backend {backend!r}.")
        if dtype not in ("auto", "float16", "bfloat16", "float32"):
            raise ValueError(f"Unknown dtype {dtype!r}.")
        if max_context is not None and max_context < 2:
            raise ValueError("max_context must be at least two tokens.")
        path = snapshot(str(model), revision, local_files_only)
        config = read_config(path)
        spec = resolve_model(config)
        mode = spec.default_mode if mode is None else mode
        cls._check_mode(mode)
        loops = config.get(spec.loops_key, spec.loops) if spec.loops_key else spec.loops
        capacity = config.get("max_position_embeddings", config.get("block_size", 32768))
        if max_context is not None:
            capacity = min(capacity, max_context)

        from transformers import PreTrainedTokenizerFast

        tokenizer = PreTrainedTokenizerFast.from_pretrained(path, fix_mistral_regex=False)
        if tokenizer.chat_template is None and (path / "chat_template.jinja").is_file():
            tokenizer.chat_template = (path / "chat_template.jinja").read_text(encoding="utf-8")
        generation_config = path / "generation_config.json"
        eos = config.get("eos_token_id", tokenizer.eos_token_id)
        if generation_config.is_file():
            import json

            eos = json.loads(generation_config.read_text(encoding="utf-8")).get("eos_token_id", eos)
        eos_ids = tuple(eos) if isinstance(eos, list) else () if eos is None else (eos,)
        engine = load_backend(path, config, spec, backend, dtype)
        model_id = path.name if Path(model).expanduser().is_dir() else str(model)
        return cls(model_id, tokenizer, engine, spec, loops, mode, capacity, eos_ids)

    def encode(self, prompt: str) -> list[int]:
        """Tokenize a plain completion prompt."""
        return self.tokenizer.encode(prompt)

    def encode_chat(self, messages: Sequence[Message]) -> list[int]:
        """Format text messages with the checkpoint's chat template."""
        if not messages or any(
            m.get("role") not in ("system", "user", "assistant") or not isinstance(m.get("content"), str)
            for m in messages
        ):
            raise ValueError("Provide text messages with system, user, or assistant roles.")
        if self.tokenizer.chat_template is None:
            raise ValueError("This checkpoint has no chat template. Use generate with a plain prompt.")
        prompt = self.tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    @staticmethod
    def _check_mode(mode: Mode) -> None:
        if mode not in ("fast", "exact", "sequential"):
            raise ValueError(f"Unknown mode {mode!r}. Choose fast, exact, or sequential.")

    def _settings(
        self,
        count: int,
        max_new: int,
        mode: Mode | None,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> tuple[Settings, Schedule]:
        mode = self.mode if mode is None else mode
        self._check_mode(mode)
        if not count or max_new < 1 or count + max_new > self.max_context:
            raise ValueError(
                f"Provide a nonempty prompt and a positive token budget within {self.max_context} tokens."
            )
        if not 0 <= temperature < float("inf") or not 0 < top_p <= 1:
            raise ValueError("Require a finite nonnegative temperature and 0 < top_p <= 1.")
        if not 0 <= seed <= (2**63 - 18) // 7919:
            raise ValueError("Seed is outside the supported range.")

        width = min(self._spec.wave_width or self.loops, self.loops)
        required = count + max_new + width
        capacity = max(128, (required + 127) // 128 * 128)
        shortcut = mode == "fast" and self._spec.window is not None
        window = min(self._spec.window, capacity) if shortcut else capacity
        shallow = shortcut and self._spec.shallow_prefill
        # Huginn's fast preset prefills at full depth in one chunk, then
        # decodes with a finite loop cache. Dory retains its deep prompt tail.
        chunk = capacity if shortcut and not shallow else 1024 if self.backend == "mlx" else 2048
        settings = Settings(
            capacity, self.loops, width, window, 1 if shallow else self.loops, chunk, temperature, top_p
        )
        return settings, "seq" if mode == "sequential" else "wave"

    def generate_tokens(
        self,
        token_ids: Sequence[int],
        *,
        max_new_tokens: int = 256,
        mode: Mode | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        ignore_eos: bool = False,
        on_token: Callable[[int], None] | None = None,
    ) -> TokenResult:
        """Generate token IDs and optionally call on_token for each committed ID.

        Prompt IDs must be integers within the model's embedding table.
        Set ignore_eos for fixed-length timing runs. Callbacks execute on the
        caller's thread while the model is in use.
        """
        return self._run(
            list(token_ids),
            max_new_tokens,
            mode,
            temperature,
            top_p,
            seed,
            ignore_eos,
            on_token,
            None,
        )

    def _run(self, ids, max_new, mode, temperature, top_p, seed, ignore_eos, emit, stop) -> TokenResult:
        settings, schedule = self._settings(len(ids), max_new, mode, temperature, top_p, seed)
        vocab_size = self._backend.vocab_size
        for position, token in enumerate(ids):
            if isinstance(token, bool):
                raise ValueError(f"Prompt token ID at index {position} must be an integer.")
            try:
                token_id = index(token)
            except TypeError as exc:
                raise ValueError(f"Prompt token ID at index {position} must be an integer.") from exc
            if not 0 <= token_id < vocab_size:
                raise ValueError(f"Prompt token ID at index {position} must be in [0, {vocab_size}).")
            ids[position] = token_id
        eos = () if ignore_eos else self._eos
        with self._lock:
            result = self._backend.run(settings, ids, max_new, schedule, seed, eos, emit, stop)
        tokens = result["ids"]
        finish = "stop" if len(tokens) < max_new or tokens[-1] in eos else "length"
        stats = GenerationStats(
            len(ids), len(tokens), result["prefill_s"], result["decode_s"], result["passes"]
        )
        return TokenResult(tuple(tokens), stats, finish)

    def _text(
        self,
        ids,
        *,
        max_new_tokens=256,
        mode=None,
        temperature=0.0,
        top_p=1.0,
        seed=0,
        stop=None,
        emit=None,
        cancel=None,
    ) -> GenerationResult:
        stops = (stop,) if isinstance(stop, str) else tuple(stop or ())
        if any(not isinstance(marker, str) or not marker for marker in stops):
            raise ValueError("Stop sequences must be nonempty strings.")
        output = TextOutput(self.tokenizer, stops, emit or (lambda _: None)) if emit or stops else None

        def should_stop(_):
            return (output is not None and output.stopped) or (cancel is not None and cancel.is_set())

        result = self._run(
            ids,
            max_new_tokens,
            mode,
            temperature,
            top_p,
            seed,
            False,
            output.token if output else None,
            should_stop if stops or cancel is not None else None,
        )
        text = self.tokenizer.decode(
            result.token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if output is not None:
            text = output.finish(text)
        reason = "stop" if output is not None and output.stopped else result.finish_reason
        return GenerationResult(text, result.stats, reason)

    @overload
    def generate(self, prompt: str, *, return_stats: Literal[False] = False, **options) -> str: ...

    @overload
    def generate(self, prompt: str, *, return_stats: Literal[True], **options) -> GenerationResult: ...

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        mode: Mode | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        stop: str | Sequence[str] | None = None,
        return_stats: bool = False,
    ) -> str | GenerationResult:
        """Complete a plain prompt. Request return_stats for timings and finish reason."""
        result = self._text(
            self.encode(prompt),
            max_new_tokens=max_new_tokens,
            mode=mode,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            stop=stop,
        )
        return result if return_stats else result.text

    def chat(
        self,
        messages: Sequence[Message],
        *,
        max_new_tokens: int = 256,
        mode: Mode | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        stop: str | Sequence[str] | None = None,
        return_stats: bool = False,
    ) -> str | GenerationResult:
        """Generate the assistant turn using the checkpoint's chat template."""
        result = self._text(
            self.encode_chat(messages),
            max_new_tokens=max_new_tokens,
            mode=mode,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            stop=stop,
        )
        return result if return_stats else result.text

    def stream(
        self,
        prompt: str | None = None,
        *,
        messages: Sequence[Message] | None = None,
        max_new_tokens: int = 256,
        mode: Mode | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        stop: str | Sequence[str] | None = None,
    ) -> TextStream:
        """Yield text chunks for a prompt or chat. Call close if ending early."""
        if (prompt is None) == (messages is None):
            raise ValueError("Pass either a prompt or messages.")
        ids = self.encode_chat(messages) if messages is not None else self.encode(prompt)
        self._settings(len(ids), max_new_tokens, mode, temperature, top_p, seed)
        return TextStream(
            self._text,
            (ids,),
            {
                "max_new_tokens": max_new_tokens,
                "mode": mode,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
                "stop": stop,
            },
        )
