# Contributing

Install development dependencies in a fresh environment. On Linux, the first command selects the CPU-only PyTorch distribution for local tests.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[cpu,dev,serve]'
ruff check .
ruff format --check .
python -m pytest
```

Install `pre-commit` and run `pre-commit install` to check changes before committing. The test suite uses a tiny random-weight checkpoint and runs offline. MLX tests need an MLX runtime. The opt-in CUDA reference check uses an existing local reference checkout and cached Dory weights.

Add an architecture by implementing its checkpoint adapter in `src/fastloop/models` and registering its model type, loop depth, and preset in the registry. Adapters prepare tensors and implement the embedding, attention, recurrence, and output transformations. Keep cache addressing, token scheduling, and sampling in the engine. Use a position-indexed initial state for models with randomized recurrence so the state survives retries and wave slot changes.

To recreate the animation, install `.[demo]` and run `python scripts/make_demo.py`. To capture a new trace, install the CUDA extra, select an idle device, and run `python scripts/record_demo.py` before rendering.
