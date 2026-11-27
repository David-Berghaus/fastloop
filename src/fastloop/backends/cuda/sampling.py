"""Position-coupled sampling, independent of the model and schedule."""

import torch


def _i64(c):
    return c - (1 << 64) if c >= (1 << 63) else c


def _lsr(x, k):
    return (x >> k) & ((1 << (64 - k)) - 1)


def hash_uniform(pos, seed, V):
    """Deterministic U(0,1) noise for (seed, position, token id): splitmix64 on int64 (wrapping).  pos: (n,) long."""
    v = torch.arange(V, device=pos.device, dtype=torch.long)
    z = seed + pos[:, None] * _i64(0xD1342543DE82EF95) + v[None, :] * _i64(0x9E3779B97F4A7C15)
    z = (z ^ _lsr(z, 30)) * _i64(0xBF58476D1CE4E5B9)
    z = (z ^ _lsr(z, 27)) * _i64(0x94D049BB133111EB)
    z = z ^ _lsr(z, 31)
    return ((_lsr(z, 11).double() + 0.5) * (1.0 / (1 << 53))).float().clamp(1e-12, 1 - 1e-7)


def fast_cumsum(x, blk=256):
    """Inclusive cumsum over the last dim via two-level blocking (much more parallel than one scan per row)."""
    n, V = x.shape
    pad = (-V) % blk
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    xb = x.view(n, -1, blk).cumsum(-1)
    tot = xb[..., -1]
    offs = tot.cumsum(-1) - tot
    return (xb + offs[..., None]).view(n, -1)[:, :V]


def sample_gumbel(logits, pos_next, seed, temperature, top_p):
    """Gumbel-max top-p sampling with noise fixed per (seed, position, token): exact sampling from the top-p
    distribution, and draft/final samples for the same position agree unless the perturbed argmax changes."""
    if temperature == 0:
        return logits.argmax(-1)
    z = logits / temperature
    if top_p < 1.0:
        p = z.softmax(-1)
        sp, si = p.sort(dim=-1, descending=True, stable=True)
        keep_s = (fast_cumsum(sp) - sp) < top_p
        keep = torch.zeros_like(keep_s).scatter(-1, si, keep_s)
        z = torch.where(keep, z, torch.full_like(z, float("-inf")))
    g = -torch.log(-torch.log(hash_uniform(pos_next, seed, z.shape[-1])))
    return (z + g).argmax(-1)
