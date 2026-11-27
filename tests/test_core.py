import pytest
import torch

from fastloop.backends.cuda.core import Runner
from fastloop.backends.cuda.sampling import sample_gumbel
from fastloop.models.checkpoint import open_tensors, read_config
from fastloop.models.dory import Weights
from fastloop.models.registry import resolve_model


@pytest.fixture(scope="module")
def weights(tiny_checkpoint):
    with open_tensors(tiny_checkpoint, "cpu", torch.float32) as read:
        return Weights(read_config(tiny_checkpoint), read, "cpu", torch.float32)


@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("window", [4, 192])
def test_wave_matches_sequential_and_wraps(weights, temperature, window):
    runner = Runner(
        weights,
        R=window,
        max_len=192,
        k_ctx=1 if window == 4 else 4,
        tail=5,
        chunk=3,
        temperature=temperature,
        top_p=0.95,
        device="cpu",
    )
    prompt = [3, 4, 5, 6, 7, 8, 9]
    seq = runner.generate(prompt, 85, mode="seq", seed=19)
    emitted = []
    wave = runner.generate(prompt, 85, mode="wave", seed=19, emit=emitted.append)
    assert wave["ids"] == seq["ids"] == emitted
    if window == 4:
        assert len(prompt) + len(emitted) > runner.rings[False]["Rc"]


def test_chunked_prefill_preserves_logits(weights):
    ids = [i % 20 + 3 for i in range(37)]
    for k_ctx in (1, 4):
        opts = dict(R=128, tail=6, max_len=128, k_ctx=k_ctx, device="cpu")
        one = Runner(weights, chunk=128, **opts)
        split = Runner(weights, chunk=5, **opts)
        torch.testing.assert_close(one.prefill(ids), split.prefill(ids), atol=2e-5, rtol=1e-5)


def test_gumbel_sampling_couples_position_and_seed():
    logits = torch.randn(4, 29, generator=torch.Generator().manual_seed(7))
    positions = torch.tensor([9, 5, 7, 11])
    seed = torch.tensor(12)
    batch = sample_gumbel(logits, positions, seed, 1.0, 0.95)
    singles = [
        sample_gumbel(row[None], pos[None], seed, 1.0, 0.95).item() for row, pos in zip(logits, positions)
    ]
    assert batch.tolist() == singles


def test_registry():
    dory, ouro, huginn = (resolve_model({"model_type": kind}) for kind in ("dory", "ouro", "huginn_raven"))
    assert dory.default_mode == "fast" and dory.shallow_prefill
    assert ouro.default_mode == "exact" and ouro.window is None
    assert huginn.window and not huginn.shallow_prefill
    with pytest.raises(ValueError, match="Unsupported model type"):
        resolve_model({"model_type": "unknown"})
