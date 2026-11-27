"""Triton split-K decode attention ("flash decoding") with per-query key ranges, for small query windows.

RangeAttention(n, ...)(q, kc, vc, lo, hi, scale, off=None) -> (out, lse)
    q  : (n, H, D)       queries (bf16), n = window size (static)
    kc : (KVH, S_alloc, D) key cache; position p lives in slot (p % S) [+ off_i], S passed explicitly
    lo, hi : (n,) int32  query i attends to positions [lo_i, hi_i)   (empty range -> lse = -inf, out = 0)
    off : None  -> SHARED mode: all queries read the same cache; one program per (kv head, split) holds the
                   rows of all n queries, so every key block is loaded once per pass (union of the ranges,
                   masked per row).
          (n,) int32 -> PER-QUERY mode: query i reads slots (p % S) + off_i (e.g. its own loop's ring buffer).
Returns out (n, H, D) fp32 normalised, lse (n, H) fp32.  Static shapes, device-side ranges -> CUDA-graph safe.
"""

import torch
import triton
import triton.language as tl

NEG = tl.constexpr(float("-inf"))


@triton.jit
def _split_kernel(
    Q,
    Kc,
    Vc,
    LO,
    HI,
    OFF,
    Acc,
    Mx,
    Ls,
    S,
    scale,
    s_qn,
    s_qh,
    s_kh,
    s_ks,
    N: tl.constexpr,
    NP: tl.constexpr,
    KVH: tl.constexpr,
    G: tl.constexpr,
    RP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NSPLIT: tl.constexpr,
    PERQ: tl.constexpr,
):
    _body(
        tl.program_id(0),
        tl.program_id(1),
        Q,
        Kc,
        Vc,
        LO,
        HI,
        OFF,
        Acc,
        Mx,
        Ls,
        S,
        scale,
        s_qn,
        s_qh,
        s_kh,
        s_ks,
        N,
        NP,
        KVH,
        G,
        RP,
        D,
        BLOCK_N,
        NSPLIT,
        PERQ,
    )


@triton.jit
def _dual_kernel(
    Q,
    Kc,
    Vc,
    LO,
    HI,
    Acc,
    Mx,
    Ls,
    S,
    K2,
    V2,
    LO2,
    HI2,
    OFF2,
    Acc2,
    Mx2,
    Ls2,
    S2,
    scale,
    s_qn,
    s_qh,
    s_kh,
    s_ks,
    s_kh2,
    s_ks2,
    N: tl.constexpr,
    NP: tl.constexpr,
    KVH: tl.constexpr,
    G: tl.constexpr,
    RP: tl.constexpr,
    RP2: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NSPLIT: tl.constexpr,
):
    """Programs [0, KVH): shared-mode attention on cache 1; programs [KVH, KVH + N*KVH): per-query mode on cache 2."""
    pid = tl.program_id(0)
    sp = tl.program_id(1)
    if pid < KVH:
        _body(
            pid,
            sp,
            Q,
            Kc,
            Vc,
            LO,
            HI,
            LO,
            Acc,
            Mx,
            Ls,
            S,
            scale,
            s_qn,
            s_qh,
            s_kh,
            s_ks,
            N,
            NP,
            KVH,
            G,
            RP,
            D,
            BLOCK_N,
            NSPLIT,
            False,
        )
    else:
        _body(
            pid - KVH,
            sp,
            Q,
            K2,
            V2,
            LO2,
            HI2,
            OFF2,
            Acc2,
            Mx2,
            Ls2,
            S2,
            scale,
            s_qn,
            s_qh,
            s_kh2,
            s_ks2,
            N,
            NP,
            KVH,
            G,
            RP2,
            D,
            BLOCK_N,
            NSPLIT,
            True,
        )


@triton.jit
def _body(
    pid,
    sp,
    Q,
    Kc,
    Vc,
    LO,
    HI,
    OFF,
    Acc,
    Mx,
    Ls,
    S,
    scale,
    s_qn,
    s_qh,
    s_kh,
    s_ks,
    N: tl.constexpr,
    NP: tl.constexpr,
    KVH: tl.constexpr,
    G: tl.constexpr,
    RP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NSPLIT: tl.constexpr,
    PERQ: tl.constexpr,
):
    rr = tl.arange(0, RP)
    if PERQ:
        qi0 = pid // KVH
        kvh = pid % KVH
        qi = qi0 + rr * 0
        rvalid = rr < G
        g = rr
        lo_u = tl.load(LO + qi0)
        hi_u = tl.load(HI + qi0)
        off = tl.load(OFF + qi0)
    else:
        kvh = pid
        qi = rr // G
        g = rr % G
        rvalid = qi < N
        on_ = tl.arange(0, NP)
        lv = tl.load(LO + on_, mask=on_ < N, other=0)
        hv = tl.load(HI + on_, mask=on_ < N, other=0)
        nonempty = (hv > lv) & (on_ < N)
        lo_u = tl.min(tl.where(nonempty, lv, 2147483647), 0)
        hi_u = tl.max(tl.where(nonempty, hv, 0), 0)
        off = 0
    lo_r = tl.load(LO + qi, mask=rvalid, other=0)
    hi_r = tl.load(HI + qi, mask=rvalid, other=0)
    head = kvh * G + g
    od = tl.arange(0, triton.next_power_of_2(D))
    on = tl.arange(0, BLOCK_N)
    q = tl.load(
        Q + qi[:, None] * s_qn + head[:, None] * s_qh + od[None, :],
        mask=rvalid[:, None] & (od[None, :] < D),
        other=0.0,
    )
    base0 = (
        lo_u - lo_u % BLOCK_N
    )  # block-aligned start (S and off are multiples of BLOCK_N -> blocks never wrap)
    span = tl.maximum(hi_u - base0, 0)
    chunk = tl.cdiv(tl.cdiv(span, NSPLIT), BLOCK_N) * BLOCK_N
    start = base0 + sp * chunk
    end = tl.minimum(hi_u, start + chunk)
    m_i = tl.full([RP], NEG, tl.float32)
    l_i = tl.zeros([RP], tl.float32)
    acc = tl.zeros([RP, triton.next_power_of_2(D)], tl.float32)
    for p0 in range(start, end, BLOCK_N):
        pos = p0 + on
        kval = pos < end
        s0 = tl.multiple_of(p0 % S + off, BLOCK_N)
        slot = tl.max_contiguous(s0 + on, BLOCK_N)
        k = tl.load(
            Kc + kvh * s_kh + slot[:, None] * s_ks + od[None, :],
            mask=kval[:, None] & (od[None, :] < D),
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k)) * scale
        ok = (pos[None, :] >= lo_r[:, None]) & (pos[None, :] < hi_r[:, None]) & kval[None, :]
        s = tl.where(ok, s, NEG)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        fin = m_new > NEG
        m_use = tl.where(fin, m_new, 0.0)
        alpha = tl.where(fin, tl.exp(m_i - m_use), 1.0)
        p = tl.exp(s - m_use[:, None])
        p = tl.where(ok, p, 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            Vc + kvh * s_kh + slot[:, None] * s_ks + od[None, :],
            mask=kval[:, None] & (od[None, :] < D),
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    base = (qi * (KVH * G) + head) * NSPLIT + sp
    tl.store(Acc + base[:, None] * D + od[None, :], acc, mask=rvalid[:, None] & (od[None, :] < D))
    tl.store(Mx + base, m_i, mask=rvalid)
    tl.store(Ls + base, l_i, mask=rvalid)


class RangeAttention:
    def __init__(self, n, H, KVH, D, device, nsplit=32, block_n=32, num_warps=4, num_stages=2):
        self.n, self.H, self.KVH, self.D, self.ns, self.bn = n, H, KVH, D, nsplit, block_n
        self.nw, self.nst = num_warps, num_stages
        self.G = H // KVH
        self.NP = triton.next_power_of_2(n)
        self.RP_shared = max(16, triton.next_power_of_2(n * self.G))
        self.RP_perq = max(16, triton.next_power_of_2(self.G))
        self.acc = torch.zeros(n, H, nsplit, D, device=device, dtype=torch.float32)
        self.mx = torch.zeros(n, H, nsplit, device=device, dtype=torch.float32)
        self.ls = torch.zeros(n, H, nsplit, device=device, dtype=torch.float32)
        self.zero_off = torch.zeros(n, dtype=torch.int32, device=device)

    def dual(self, other, q, kc, vc, lo, hi, S, k2, v2, lo2, hi2, off2, S2, scale):
        """Far (shared, this object's buffers) + near (per-query, `other`'s buffers) in one launch; returns raw parts."""
        n = q.shape[0]
        assert S % self.bn == 0 and S2 % self.bn == 0
        _dual_kernel[(self.KVH + n * self.KVH, self.ns)](
            q,
            kc,
            vc,
            lo,
            hi,
            self.acc,
            self.mx,
            self.ls,
            S,
            k2,
            v2,
            lo2,
            hi2,
            off2,
            other.acc,
            other.mx,
            other.ls,
            S2,
            scale,
            q.stride(0),
            q.stride(1),
            kc.stride(0),
            kc.stride(1),
            k2.stride(0),
            k2.stride(1),
            N=n,
            NP=self.NP,
            KVH=self.KVH,
            G=self.G,
            RP=self.RP_shared,
            RP2=self.RP_perq,
            D=self.D,
            BLOCK_N=self.bn,
            NSPLIT=self.ns,
            num_warps=self.nw,
            num_stages=self.nst,
        )
        return (self.mx, self.ls, self.acc), (other.mx, other.ls, other.acc)

    def __call__(self, q, kc, vc, lo, hi, scale, S, off=None, merge=None, raw=False):
        n = q.shape[0]
        assert n == self.n and q.stride(-1) == 1 and kc.stride(-1) == 1 and S % self.bn == 0
        perq = off is not None
        grid = (n * self.KVH if perq else self.KVH, self.ns)
        _split_kernel[grid](
            q,
            kc,
            vc,
            lo,
            hi,
            off if perq else self.zero_off,
            self.acc,
            self.mx,
            self.ls,
            S,
            scale,
            q.stride(0),
            q.stride(1),
            kc.stride(0),
            kc.stride(1),
            N=n,
            NP=self.NP,
            KVH=self.KVH,
            G=self.G,
            RP=self.RP_perq if perq else self.RP_shared,
            D=self.D,
            BLOCK_N=self.bn,
            NSPLIT=self.ns,
            PERQ=perq,
            num_warps=self.nw,
            num_stages=self.nst,
        )
        mx, ls, acc = self.mx, self.ls, self.acc
        if raw:
            return mx, ls, acc
        if merge is not None:
            return merge(mx, ls, acc)
        m = mx.max(-1).values
        m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        w = torch.exp(mx - m_safe[..., None])
        L = (w * ls).sum(-1)
        out = (w[..., None] * acc).sum(-2) / L.clamp_min(1e-30)[..., None]
        return out, m_safe + torch.log(L)
