"""Fused sandwich transformer operations shared by Ouro and Huginn adapters."""

import torch
import torch.nn.functional as F

from .dory import FN, rope


def rms(x, w, eps):
    xf = x.float()
    return (w.float() * xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def qkv(h, w, norm, eps, bias, pos, inv, H: int, KV: int, D: int, interleaved: bool):
    y = F.linear(rms(h, norm, eps), w)
    q, k, v = y.split((H * D, KV * D, KV * D), -1)
    q, k, v = q.reshape(-1, H, D), k.reshape(-1, KV, D), v.reshape(-1, KV, D)
    if bias is not None:
        q, k = q + bias[0], k + bias[1]
    fr = pos.float()[:, None] * inv
    cos, sin = fr.cos()[:, None], fr.sin()[:, None]
    if interleaved:

        def rotate(x):
            a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
            return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2).to(x.dtype)

        q, k = rotate(q), rotate(k)
    else:
        q, k = rope(q, cos, sin), rope(k, cos, sin)
    return q.contiguous(), k.contiguous(), v.contiguous(), None


def ouro_out(h, out, wo, gu, down, n2, n3, n4, eps):
    a = F.linear(out.reshape(h.shape[0], -1).to(h.dtype), wo)
    h = h + rms(a, n2, eps)
    g, u = F.linear(rms(h, n3, eps), gu).chunk(2, -1)
    return h + rms(F.linear(F.silu(g) * u, down), n4, eps)


def huginn_out(h, out, wo, gu, down, n2, n3, n4, eps):
    a = F.linear(out.reshape(h.shape[0], -1).to(h.dtype), wo)
    h = rms(a + h, n2, eps)
    g, u = F.linear(rms(h, n3, eps), gu).chunk(2, -1)
    return rms(F.linear(F.silu(g) * u, down) + h, n4, eps)


class SandwichWeights:
    @property
    def adapter(self):
        return self

    interleaved = False

    def functions(self, compile, dynamic):
        key = (compile, dynamic)
        if key not in self._functions:
            fs = dict(FN, qkv=qkv, sandwich_out=self.out_fn)
            if compile:
                fs = {k: torch.compile(f, dynamic=dynamic, fullgraph=True) for k, f in fs.items()}
            self._functions[key] = fs
        return self._functions[key]

    def qkv(self, e, h, pos, fn):
        return fn["qkv"](
            h,
            e["w_qkv"],
            e["n1"],
            self.eps,
            e.get("bias"),
            pos,
            self.inv_freq["full_attention"],
            self.H,
            self.KVH,
            self.D,
            self.interleaved,
        )

    def attn_out(self, e, h, out, fn):
        out, _ = out
        return fn["sandwich_out"](h, out, e["wo"], e["gu"], e["down"], e["n2"], e["n3"], e["n4"], self.eps)

    def block_input(self, block, h):
        return h

    def initial(self, x, pos, seed):
        return x

    def setup(self, device, dtype, d, H, KV, D, eps, theta):
        self.d, self.H, self.KVH, self.D = d, H, KV, D
        self.dtype, self.eps = dtype, eps
        self._functions, self.layers = {}, []
        self.inv_freq = {
            "full_attention": 1.0 / (theta ** (torch.arange(0, D, 2, device=device, dtype=torch.float32) / D))
        }
