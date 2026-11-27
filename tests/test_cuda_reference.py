"""Opt-in token parity and throughput checks against the reference checkout."""

import os
import sys
from statistics import median

import pytest
import torch

from fastloop.backends.cuda.core import Runner
from fastloop.cli import BENCH_PROMPT
from fastloop.models.checkpoint import open_tensors, read_config, snapshot
from fastloop.models.dory import Weights
from fastloop.models.registry import DORY


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("check", ["parity", "speed"])
def test_dory_matches_reference(monkeypatch, check):
    root = os.environ.get("FASTLOOP_REFERENCE_PATH")
    if not root:
        pytest.skip("Set FASTLOOP_REFERENCE_PATH to the reference checkout.")
    if check == "speed" and os.environ.get("FASTLOOP_REFERENCE_SPEED") != "1":
        pytest.skip("Set FASTLOOP_REFERENCE_SPEED=1 to run the throughput check.")
    monkeypatch.syspath_prepend(root)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    from dorylab.fast.core import Runner as ReferenceRunner
    from dorylab.fast.dory import Weights as ReferenceWeights
    from dorylab.model import load_dory, load_tokenizer

    path = snapshot(DORY, None, local_files_only=True)
    tokenizer = load_tokenizer(path)
    options = dict(K=4, temperature=1.0, top_p=0.95, max_len=128, R=128)
    if check == "parity":
        dtype = torch.float32
        options.update(k_ctx=4, chunk=3)
        ids = tokenizer.encode("Explain looped transformers.")
        with open_tensors(path, "cuda", dtype) as read:
            weights = Weights(read_config(path), read, "cuda", dtype)
        runner = Runner(weights, **options)
        actual = {
            mode: runner.generate(ids, 32, mode=mode, seed=17, eos=())["ids"] for mode in ("seq", "wave")
        }
        del runner, weights
        torch.cuda.empty_cache()

        reference = ReferenceRunner(ReferenceWeights(load_dory(path, dtype=dtype), dtype=dtype), **options)
        expected = {
            mode: reference.generate(ids, 32, mode=mode, seed=17, eos=())["ids"] for mode in ("seq", "wave")
        }
        assert actual == expected
        assert actual["seq"] == actual["wave"]
        print("32/32 identical IDs for both fp32 schedules, with chunked full-depth prefill.")
        return

    from fastloop import LoopLM

    dtype = torch.float16
    ids = tokenizer.encode(BENCH_PROMPT)
    model = LoopLM.from_pretrained(DORY, backend="cuda", dtype="float16", local_files_only=True)
    assert model.encode(BENCH_PROMPT) == ids
    measured = {}
    for preset in ("sequential", "fast"):
        settings = dict(max_new_tokens=96, mode=preset, temperature=1.0, top_p=0.95, seed=17, ignore_eos=True)
        model.generate_tokens(ids, **settings)
        measured[preset] = median(
            model.generate_tokens(ids, **settings).stats.tokens_per_second for _ in range(3)
        )
    del model
    torch.cuda.empty_cache()

    weights = ReferenceWeights(load_dory(path, dtype=dtype), dtype=dtype)
    for preset, schedule, k_ctx in (("sequential", "seq", 4), ("fast", "wave", 1)):
        runner = ReferenceRunner(weights, **(options | {"max_len": 256, "R": 256}), k_ctx=k_ctx, compile=True)
        runner.generate(ids, 96, mode=schedule, seed=17, eos=())
        rows = [runner.generate(ids, 96, mode=schedule, seed=17, eos=()) for _ in range(3)]
        ref_tps = median((len(row["ids"]) - 1) / row["decode_s"] for row in rows)
        delta = (measured[preset] / ref_tps - 1) * 100
        print(
            f"{preset}: library={measured[preset]:.2f} tok/s reference={ref_tps:.2f} tok/s delta={delta:+.2f}%"
        )
        assert abs(delta) <= 5
