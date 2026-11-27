"""A tiny local Dory checkpoint for integration tests."""

import json

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("dory")
    hidden, heads, kv_heads, dim, inner, vocab = 8, 2, 1, 4, 12, 24
    kinds = ["full_attention", "sliding_attention", "mlp"] * 3
    config = {
        "model_type": "dory",
        "hidden_size": hidden,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": dim,
        "layer_types": kinds,
        "n_input_layers": 3,
        "n_recurrent_layers": 3,
        "initializer_range": 0.5,
        "ngpt_alpha_init": 0.4,
        "rope_parameters": {kind: {"rope_theta": 10000} for kind in kinds[:2]},
        "max_position_embeddings": 4096,
        "eos_token_id": 2,
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    rng = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.randn(shape, generator=rng) * 0.3

    weights = {
        "backbone.embeddings.weight": rand(vocab, hidden),
        "lm_head.weight": rand(vocab, hidden),
        "lm_head.logit_scale": torch.full((vocab,), 5.0),
    }
    for i, kind in enumerate(kinds):
        prefix = f"backbone.layers.{i}."
        if kind == "mlp":
            for name in ("gate", "up"):
                weights[prefix + f"mixer.{name}_proj.weight"] = rand(inner, hidden)
                weights[prefix + f"mixer.suv_{name}"] = torch.ones(inner)
            weights[prefix + "mixer.down_proj.weight"] = rand(hidden, inner)
        else:
            for name, width in zip("qkvg", (heads, kv_heads, kv_heads, heads)):
                weights[prefix + f"mixer.{name}_proj.weight"] = rand(width * dim, hidden)
            weights[prefix + "mixer.o_proj.weight"] = rand(hidden, heads * dim)
            weights[prefix + "mixer.sqk"] = torch.full((heads * dim,), 0.5)
            weights[prefix + "mixer.s_gate"] = torch.full((heads * dim,), 0.5)
        alpha_name = "mlp_alpha" if kind == "mlp" else "attn_alpha"
        weights[prefix + alpha_name] = torch.full((hidden,), 0.5)
    save_file(weights, path / "model.safetensors")

    words = ["[UNK]", "[BOS]", "[EOS]", *[f"word{i}" for i in range(vocab - 3)]]
    raw = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token=words[0]))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token=words[0], eos_token=words[2])
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}word1{% endif %}"
    )
    tokenizer.save_pretrained(path)
    return path
