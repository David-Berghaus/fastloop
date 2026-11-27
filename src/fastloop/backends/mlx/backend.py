"""Load Dory weights and manage per-model caches on Apple Silicon."""

import mlx.core as mx

from .engine import Runner, Weights


class MLXBackend:
    name = "mlx"

    def __init__(self, path, config, dtype):
        self.dtype = "bfloat16" if dtype == "auto" else dtype
        self.weights = Weights(path, config, getattr(mx, self.dtype))
        self.vocab_size = self.weights.emb.shape[0]
        self._settings = None
        self._runner = None

    def run(self, settings, ids, max_new, mode, seed, eos, emit, stop):
        if self._settings != settings:
            self._settings = self._runner = None
            self._runner = Runner(
                self.weights,
                K=settings.loops,
                R=settings.window,
                max_len=settings.capacity,
                chunk=settings.chunk,
                k_ctx=settings.prefill_loops,
                temperature=settings.temperature,
                top_p=settings.top_p,
            )
            self._settings = settings
        result = self._runner.generate(ids, max_new, mode=mode, seed=seed, eos=eos, emit=emit, stop=stop)
        if mode == "seq":
            result["passes"] *= settings.loops
        return result
