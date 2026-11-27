"""Ouro: NeoX RoPE/GQA, sandwich residuals, autonomous sphere recurrence."""

import math

import torch

from .dory import jn
from .sandwich import SandwichWeights, ouro_out


class Weights(SandwichWeights):
    out_fn = staticmethod(ouro_out)

    def __init__(self, c, read, device, dtype):
        self.setup(
            device,
            dtype,
            c["hidden_size"],
            c["num_attention_heads"],
            c["num_key_value_heads"],
            c["head_dim"],
            c["rms_norm_eps"],
            c["rope_theta"],
        )
        self.scale = read("model.norm.weight").float() * math.sqrt(self.d)
        self.emb = read("model.embed_tokens.weight")
        self.head = self.emb if c.get("tie_word_embeddings") else read("lm_head.weight")
        norms = (
            "input_layernorm",
            "input_layernorm_2",
            "post_attention_layernorm",
            "post_attention_layernorm_2",
        )
        for i in range(c["num_hidden_layers"]):
            prefix = f"model.layers.{i}."
            e = dict(idx=i, block="rec", kind="full_attention")
            e["w_qkv"] = torch.cat([read(prefix + f"self_attn.{name}_proj.weight") for name in "qkv"])
            e["wo"] = read(prefix + "self_attn.o_proj.weight")
            e["gu"] = torch.cat([read(prefix + f"mlp.{name}_proj.weight") for name in ("gate", "up")])
            e["down"] = read(prefix + "mlp.down_proj.weight")
            for j, name in enumerate(norms, start=1):
                e[f"n{j}"] = read(prefix + name + ".weight")
            self.layers.append(e)

    def embed(self, x):
        return (x.float() / self.scale).to(x.dtype)

    def loop_input(self, s, x):
        return (s.float() * self.scale).to(s.dtype)

    def loop_output(self, h):
        return jn(h)

    def logits(self, h):
        return ((h.float() * self.scale).to(h.dtype) @ self.head.t()).float()
