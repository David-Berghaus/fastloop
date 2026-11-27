"""Dory checkpoint layout and fused nGPT operations."""

import torch
import torch.nn.functional as F

EPS = 1e-6


def jn(x):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) + EPS)).to(x.dtype)


def nlerp(a, b, lr):
    ya, yb = jn(a).float(), jn(b).float()
    return jn(ya + lr * (yb - ya)).to(a.dtype)


def rope(x, cos, sin):  # x (..., T, h, D), cos/sin (T, 1, D/2) fp32
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d].float(), x[..., d:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)


def f_qkvg(h, w, pos, inv_freq, sqk2, H: int, KVH: int, D: int):
    T = h.shape[0]
    y = h @ w.t()
    q = y[:, : H * D].view(T, H, D)
    k = y[:, H * D : H * D + KVH * D].view(T, KVH, D)
    v = y[:, H * D + KVH * D : H * D + 2 * KVH * D].view(T, KVH, D)
    g = y[:, H * D + 2 * KVH * D :]
    fr = pos.float()[:, None] * inv_freq
    cos, sin = fr.cos()[:, None], fr.sin()[:, None]
    q, k = rope(q, cos, sin), rope(k, cos, sin)
    q = (sqk2 * jn(q).float()).to(h.dtype)
    k = jn(k)
    return q.contiguous(), k.contiguous(), v.contiguous(), g


def f_attn_out(h, out, g, sgate, w_o, alpha):
    T = h.shape[0]
    out = out.reshape(T, -1).to(h.dtype).float()
    out = (out * torch.sigmoid(g.float() * sgate)).to(h.dtype)
    return nlerp(h, jn(out) @ w_o.t(), alpha)


def f_mlp(h, w_gu, s_g, s_u, w_down, alpha):
    f = w_down.shape[1]
    y = h @ w_gu.t()
    g = y[:, :f].float() * s_g
    u = y[:, f:].float() * s_u
    return nlerp(h, jn((F.silu(g) * u).to(h.dtype)) @ w_down.t(), alpha)


def f_merge(mx, ls, acc):
    m = mx.max(-1).values
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    w = torch.exp(mx - m_safe[..., None])
    L = (w * ls).sum(-1)
    out = (w[..., None] * acc).sum(-2) / L.clamp_min(1e-30)[..., None]
    return out, m_safe + torch.log(L)


def f_combine2(o1, l1, o2, l2):
    mx = torch.maximum(l1, l2)
    mx_safe = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    w1, w2 = torch.exp(l1 - mx_safe), torch.exp(l2 - mx_safe)
    tot = (w1 + w2).clamp_min(1e-30)
    return (w1[..., None] * o1 + w2[..., None] * o2) / tot[..., None]


def f_merge2(mx1, ls1, acc1, mx2, ls2, acc2):
    o1, l1 = f_merge(mx1, ls1, acc1)
    o2, l2 = f_merge(mx2, ls2, acc2)
    return f_combine2(o1, l1, o2, l2)


FN = dict(merge2=f_merge2, qkvg=f_qkvg, attn_out=f_attn_out, mlp=f_mlp, merge=f_merge, combine2=f_combine2)


class Weights:
    """Fused Dory weights read directly from safetensors."""

    @property
    def adapter(self):
        return self

    def __init__(self, config, read, device, dtype):
        self.d = config["hidden_size"]
        self.H, self.KVH, self.D = (
            config[key] for key in ("num_attention_heads", "num_key_value_heads", "head_dim")
        )
        self.dtype = dtype
        self.sliding_window = config.get("sliding_window", 1024)
        n_in, n_rec = config["n_input_layers"], config["n_recurrent_layers"]
        std = config["initializer_range"]
        alpha_scale = config["ngpt_alpha_init"] / std
        initial_gate = config.get("attention_output_gate_logit_scale_init") or self.d**0.5
        gate_factor = initial_gate**0.5 / std
        self.layers = []
        self._functions = {}
        for i, kind in enumerate(config["layer_types"]):
            prefix = f"backbone.layers.{i}."
            block = "in" if i < n_in else "rec" if i < n_in + n_rec else "out"
            e = dict(kind=kind, idx=i, block=block)
            if kind == "mlp":
                e["w_gu"] = torch.cat([read(prefix + f"mixer.{name}_proj.weight") for name in ("gate", "up")])
                e["s_g"] = read(prefix + "mixer.suv_gate").float() * self.d**0.5
                e["s_u"] = read(prefix + "mixer.suv_up").float() * self.d**0.5
                e["w_down"] = read(prefix + "mixer.down_proj.weight")
                e["alpha"] = (read(prefix + "mlp_alpha").float() * alpha_scale).abs()
            else:
                e["w_qkvg"] = torch.cat([read(prefix + f"mixer.{name}_proj.weight") for name in "qkvg"])
                e["sqk2"] = (
                    (read(prefix + "mixer.sqk").float() * (self.D**0.5 / std)).square().view(self.H, self.D)
                )
                e["sgate"] = (read(prefix + "mixer.s_gate").float() * gate_factor).square()
                e["w_o"] = read(prefix + "mixer.o_proj.weight")
                e["alpha"] = (read(prefix + "attn_alpha").float() * alpha_scale).abs()
            self.layers.append(e)
        self.emb = read("backbone.embeddings.weight")
        self.head = read("lm_head.weight")
        self.head_scale = read("lm_head.logit_scale").float() / std
        self.inv_freq = {}
        for kind in ("sliding_attention", "full_attention"):
            theta = config["rope_parameters"][kind]["rope_theta"]
            self.inv_freq[kind] = 1.0 / (
                theta ** (torch.arange(0, self.D, 2, device=device, dtype=torch.float32) / self.D)
            )

    def functions(self, compile, dynamic):
        if not compile:
            return FN
        if dynamic not in self._functions:
            self._functions[dynamic] = {
                name: torch.compile(fn, dynamic=dynamic, fullgraph=True) for name, fn in FN.items()
            }
        return self._functions[dynamic]

    def qkv(self, e, h, pos, fn):
        return fn["qkvg"](h, e["w_qkvg"], pos, self.inv_freq[e["kind"]], e["sqk2"], self.H, self.KVH, self.D)

    def attn_out(self, e, h, out, fn):
        # qkv returns Dory's attention gate separately; core passes it through.
        out, g = out
        return fn["attn_out"](h, out, g, e["sgate"], e["w_o"], e["alpha"])

    def mlp(self, e, h, fn):
        return fn["mlp"](h, e["w_gu"], e["s_g"], e["s_u"], e["w_down"], e["alpha"])

    def embed(self, x):
        return x

    def initial(self, x, pos, seed):
        return x

    def loop_input(self, s, x):
        return jn(s + x)

    def loop_output(self, h):
        return jn(h)

    def block_input(self, block, h):
        return h

    def logits(self, h):
        return (h @ self.head.t()).float() * self.head_scale
