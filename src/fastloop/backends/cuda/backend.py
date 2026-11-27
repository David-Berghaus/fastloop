"""Load PyTorch weights and manage per-model caches on CUDA or CPU."""

from contextlib import nullcontext
from importlib import import_module

import torch

from ...models.checkpoint import open_tensors
from .core import Runner


class TorchBackend:
    def __init__(self, path, config, spec, name, dtype):
        self.name = name
        self.device = torch.device(name)
        if name == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch build or choose CPU.")
            self.device = torch.device("cuda", torch.cuda.current_device())
        if dtype == "auto":
            dtype = "float32"
            if name == "cuda":
                dtype = "bfloat16" if torch.cuda.get_device_capability(self.device)[0] >= 8 else "float16"
        if name == "cuda" and dtype == "bfloat16" and torch.cuda.get_device_capability(self.device)[0] < 8:
            raise ValueError("This CUDA device requires float16 or float32.")
        self.dtype = dtype
        adapter = import_module(f"fastloop.models.{spec.adapter}")
        torch_dtype = getattr(torch, dtype)
        with torch.no_grad(), open_tensors(path, self.device, torch_dtype) as read:
            self.weights = adapter.Weights(config, read, self.device, torch_dtype)
        self.vocab_size = self.weights.emb.shape[0]
        self._settings = None
        self._runner = None

    def run(self, settings, ids, max_new, mode, seed, eos, emit, stop):
        device_scope = torch.cuda.device(self.device) if self.name == "cuda" else nullcontext()
        with device_scope:
            if self._settings != settings:
                self._settings = self._runner = None
                self._runner = Runner(
                    self.weights,
                    K=settings.loops,
                    R=settings.window,
                    W=settings.width,
                    max_len=settings.capacity,
                    chunk=settings.chunk,
                    k_ctx=settings.prefill_loops,
                    temperature=settings.temperature,
                    top_p=settings.top_p,
                    device=self.device,
                    compile=self.name == "cuda",
                )
                self._settings = settings
            result = self._runner.generate(ids, max_new, mode=mode, seed=seed, eos=eos, emit=emit, stop=stop)
        if mode == "seq":
            result["passes"] *= settings.loops
        return result
