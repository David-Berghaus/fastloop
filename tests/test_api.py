from importlib.util import find_spec

import pytest
import torch

from fastloop import GenerationResult, LoopLM
from fastloop.cli import main


@pytest.fixture
def llm(tiny_checkpoint):
    return LoopLM.from_pretrained(tiny_checkpoint, backend="cpu")


def test_generation_and_stream_agree(llm):
    prompt = "word1 word2 word3"
    opts = dict(max_new_tokens=18, mode="exact", temperature=1.0, top_p=0.95, seed=19)
    result = llm.generate(prompt, return_stats=True, **opts)
    stream = llm.stream(prompt, **opts)
    assert isinstance(result, GenerationResult)
    assert result.text and "".join(stream) == result.text
    assert stream.result.text == result.text
    assert result.stats.prompt_tokens == 3
    assert result.stats.tokens_per_second >= 0
    assert llm.generate(prompt, **opts) == result.text


def test_chat_and_token_stats(llm):
    messages = [{"role": "user", "content": "word3 word4"}]
    assert llm.encode_chat(messages) == llm.encode("word3 word4 word1")
    options = dict(max_new_tokens=6, ignore_eos=True, mode="sequential")
    events = []
    result = llm.generate_tokens(llm.encode_chat(messages), on_token=events.append, **options)
    assert tuple(events) == result.token_ids
    assert result.stats.passes_per_token == llm.loops
    assert result.stats.completion_tokens == 6
    assert result.finish_reason == "length"
    assert isinstance(llm.chat(messages, max_new_tokens=6), str)


@pytest.mark.parametrize(
    "backend",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.cuda,
                pytest.mark.skipif(
                    not torch.cuda.is_available() or find_spec("triton") is None,
                    reason="CUDA and Triton are required",
                ),
            ],
        ),
    ],
)
def test_invalid_prompt_ids_do_not_interrupt_generation(tiny_checkpoint, backend):
    model = LoopLM.from_pretrained(tiny_checkpoint, backend=backend)
    vocab_size = len(model.tokenizer)
    assert model.tokenizer.add_tokens(["outside"]) == 1
    options = dict(max_new_tokens=1, ignore_eos=True)
    valid = [0, vocab_size - 1]
    expected = model.generate_tokens(valid, **options).token_ids

    for token in (-1, vocab_size, 2**100):
        with pytest.raises(ValueError, match="Prompt token ID at index 1 must be in"):
            model.generate_tokens([valid[0], token], **options)
    for token in (1.0, True):
        with pytest.raises(ValueError, match="Prompt token ID at index 1 must be an integer"):
            model.generate_tokens([valid[0], token], **options)
    with pytest.raises(ValueError, match="Prompt token ID at index 0 must be in"):
        model.generate("outside", max_new_tokens=1)

    assert model.generate_tokens(valid, **options).token_ids == expected


def test_stop_across_chunks(llm):
    prompt = "word1 word2 word3"
    opts = dict(max_new_tokens=22, temperature=1.0, seed=19)
    full = llm.generate(prompt, **opts)
    first, second, *_ = full.split()
    stop = first[-2:] + " " + second[:2]
    expected = full[: full.index(stop)]
    result = llm.generate(prompt, stop=stop, return_stats=True, **opts)
    stream = llm.stream(prompt, stop=[stop], **opts)
    assert "".join(stream) == result.text == expected
    assert stream.result.finish_reason == result.finish_reason == "stop"
    assert result.stats.completion_tokens < 22


def test_validation_and_cancel(llm):
    with pytest.raises(ValueError, match="either a prompt or messages"):
        llm.stream("word1", messages=[])
    with pytest.raises(ValueError, match="nonempty prompt"):
        llm.generate("")
    with pytest.raises(ValueError, match="Unknown mode"):
        llm.generate("word1", mode="invalid")
    stream = llm.stream("word1 word2", max_new_tokens=90)
    next(stream)
    stream.close()
    assert llm.generate("word1 word2", max_new_tokens=2)


def test_cli_bench(tiny_checkpoint, capsys):
    main(
        [
            "bench",
            str(tiny_checkpoint),
            "--backend",
            "cpu",
            "--tokens",
            "4",
            "--repeat",
            "1",
            "--prompt",
            "word1",
        ]
    )
    output = capsys.readouterr().out
    assert "sequential" in output and "fast" in output and "tok/s" in output
