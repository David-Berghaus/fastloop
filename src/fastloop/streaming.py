"""Incremental text decoding and stop sequence handling."""

from collections.abc import Callable

from tokenizers.decoders import DecodeStream


class TextOutput:
    def __init__(self, tokenizer, stops: tuple[str, ...], emit: Callable[[str], None]):
        self._decoder = DecodeStream(skip_special_tokens=True)
        self._tokenizer = tokenizer
        self._stops = stops
        self._emit = emit
        self._pending = ""
        self._sent = 0
        self.stopped = False

    def token(self, token: int) -> None:
        self._push(self._decoder.step(self._tokenizer.backend_tokenizer, token) or "")

    def finish(self, full_text: str) -> str:
        text = self.trim(full_text, self._stops)
        if not self.stopped:
            self._push(text[self._sent + len(self._pending) :], final=True)
        return text

    @staticmethod
    def trim(text: str, stops: tuple[str, ...]) -> str:
        return text[: min((idx for stop in stops if (idx := text.find(stop)) >= 0), default=len(text))]

    def _push(self, chunk: str, *, final: bool = False) -> None:
        self._pending += chunk
        text = self.trim(self._pending, self._stops)
        if text != self._pending:
            self.stopped = True
        elif not final:
            # Hold a suffix that might become a stop marker at the next token.
            length = max(
                (
                    size
                    for stop in self._stops
                    for size in range(1, min(len(text), len(stop) - 1) + 1)
                    if text.endswith(stop[:size])
                ),
                default=0,
            )
            text = text[: len(text) - length]
        if text:
            self._emit(text)
            self._sent += len(text)
        self._pending = self._pending[len(text) :]
