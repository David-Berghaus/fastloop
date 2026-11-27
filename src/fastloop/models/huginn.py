"""Huginn: interleaved RoPE/MHA, prelude, injected recurrence and coda."""

import math

import torch

from ..backends.cuda.sampling import hash_uniform
from .dory import jn
from .sandwich import SandwichWeights, huginn_out, rms


class Weights(SandwichWeights):
    interleaved = True
    out_fn = staticmethod(huginn_out)

    def __init__(self, c, read, device, dtype):
        self.setup(
            device,
            dtype,
            c["n_embd"],
            c["n_heads"],
            c["n_heads"],
            c["head_dim"],
            c["norm_eps"],
            c["rope_base"],
        )
        self.emb_scale, self.init_std = (c["init_values"][key] for key in ("embed_scale", "std"))
        self.emb = read("transformer.wte.weight")
        self.head = read("lm_head.weight") if read.has("lm_head.weight") else self.emb
        self.inject = read("transformer.adapter.weight")
        self.final_norm = read("transformer.ln_f.weight")
        blocks = (
            ("in", "prelude", c["n_layers_in_prelude"]),
            ("rec", "core_block", c["n_layers_in_recurrent_block"]),
            ("out", "coda", c["n_layers_in_coda"]),
        )
        for block, name, count in blocks:
            for i in range(count):
                p = f"transformer.{name}.{i}."
                e = dict(idx=len(self.layers), block=block, kind="full_attention")
                e["w_qkv"], e["wo"] = read(p + "attn.Wqkv.weight"), read(p + "attn.proj.weight")
                e["bias"] = read(p + "attn.qk_bias").squeeze(1)
                e["gu"], e["down"] = read(p + "mlp.fc.weight"), read(p + "mlp.proj.weight")
                for j in range(1, 5):
                    e[f"n{j}"] = read(p + f"norm_{j}.weight")
                self.layers.append(e)
        last_core = c["n_layers_in_prelude"] + c["n_layers_in_recurrent_block"] - 1
        self.scale = self.layers[last_core]["n4"].float() * math.sqrt(self.d)

    def embed(self, x):
        return x * self.emb_scale

    def initial(self, x, pos, seed):
        u = hash_uniform(pos.reshape(-1), seed, x.shape[-1])
        z = (torch.erfinv(2 * u - 1) * math.sqrt(2)).clamp(-3, 3)
        x0 = z.reshape(x.shape) * self.init_std * self.emb_scale
        return (x0 / self.scale).to(x.dtype)

    def loop_input(self, s, x):
        h = (s.float() * self.scale).to(x.dtype)
        return torch.nn.functional.linear(torch.cat([h, x], -1), self.inject)

    def loop_output(self, h):
        return jn((h.float() / self.scale).to(h.dtype))

    def block_input(self, block, h):
        if block == "out":
            return rms((h.float() * self.scale).to(h.dtype), self.final_norm, self.eps)
        return h

    def logits(self, h):
        return (rms(h, self.final_norm, self.eps) @ self.head.t()).float()
