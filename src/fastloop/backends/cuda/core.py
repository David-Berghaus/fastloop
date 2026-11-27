"""Batch-one wavefront decoding and its sequential reference."""

import math
import time

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from .sampling import sample_gumbel

SWA_WIN = 1024


def attn_lse(q, k, v, causal, scale):
    """q,k,v: (1, h, L, D) with equal head counts.  Returns (out (1,h,Lq,D), lse (1,h,Lq) fp32) via the fused kernels."""
    Lq = q.shape[2]
    if q.dtype in (torch.float16, torch.bfloat16) and torch.cuda.get_device_capability(q.device)[0] >= 8:
        r = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, causal, False, scale=scale)
        return r[0], r[1][..., :Lq].float()
    r = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, causal, scale=scale)
    return r[0], r[1][..., :Lq].float()


def merge_lse(o1, l1, o2, l2):
    m = torch.maximum(l1, l2)
    w1, w2 = torch.exp(l1 - m)[..., None], torch.exp(l2 - m)[..., None]
    return ((o1.float() * w1 + o2.float() * w2) / (w1 + w2)).to(o1.dtype)


class Runner:
    def __init__(
        self,
        w,
        K=None,
        R=1024,
        max_len=32768,
        chunk=2048,
        tail=512,
        k_ctx=1,
        W=None,
        temperature=0.0,
        top_p=1.0,
        device="cuda",
        use_graphs=True,
        nsplit=32,
        compile=False,
        draft_depth=1,
    ):
        K = getattr(w, "loops", 4) if K is None else K
        self.w, self.K, self.R, self.max_len, self.chunk, self.tail, self.k_ctx = (
            w,
            K,
            R,
            max_len,
            chunk,
            tail,
            k_ctx,
        )
        self.W = K if W is None else W
        if not (1 <= self.W <= K and 1 <= draft_depth <= K):
            raise ValueError("require 1 <= W <= K and 1 <= draft_depth <= K")
        if not (1 <= k_ctx <= K) or R < 1 or chunk < 1 or tail < 1:
            raise ValueError("require 1 <= k_ctx <= K, R >= 1, chunk >= 1, tail >= 1")
        self.draft_depth = draft_depth
        self.adapter = w.adapter
        self.temperature, self.top_p = temperature, top_p
        self.dev = device
        self.cuda = torch.device(device).type == "cuda"
        self.use_graphs = use_graphs and self.cuda
        self.fn = self.adapter.functions(compile, dynamic=True)
        self.fd = self.adapter.functions(compile, dynamic=False)
        H, KVH, D = w.H, w.KVH, w.D
        self.scale = 1.0 / math.sqrt(D)

        # Use cache moduli aligned to the Triton key blocks.
        def aligned(size):
            return (size + 63) // 64 * 64

        self.sliding_window = getattr(w, "sliding_window", SWA_WIN)
        self.S_full = aligned(max_len)
        self.S_swa = aligned(self.sliding_window + max(chunk, tail, self.W) + 8)
        dt = w.dtype
        self.cache = {}  # layer idx -> dict(k, v, S, [rk, rv])
        self.blocks = {block: [e for e in w.layers if e["block"] == block] for block in ("in", "rec", "out")}
        self.rings = {}
        for e in w.layers:
            if e["kind"] == "mlp":
                continue
            S = self.S_swa if e["kind"] == "sliding_attention" else self.S_full
            ent = dict(
                S=S,
                k=torch.zeros(KVH, S + 64, D, dtype=dt, device=device),
                v=torch.zeros(KVH, S + 64, D, dtype=dt, device=device),
            )
            if e["block"] == "rec" and K > 1:
                ent["Rc"] = aligned(
                    (min(R, self.sliding_window) if e["kind"] == "sliding_attention" else R) + self.W + 8
                )
                ent["Rs"] = ent["Rc"] + 64  # per-loop stride; slot Rc of each loop is the dummy slot
                ent["rk"] = torch.zeros(KVH, K * ent["Rs"], D, dtype=dt, device=device)
                ent["rv"] = torch.zeros_like(ent["rk"])
                self.rings[e["kind"] == "sliding_attention"] = ent
            self.cache[e["idx"]] = ent
        n = self.W
        if self.cuda:
            from .kernels import RangeAttention

            self.ras = tuple(RangeAttention(n, H, KVH, D, device, nsplit=nsplit) for _ in range(2))
            self.ras1 = tuple(RangeAttention(1, H, KVH, D, device, nsplit=nsplit) for _ in range(2))
        else:
            self.ras = self.ras1 = None
        # static decode inputs (indexed by physical slot = position % W)
        self.tok = torch.zeros(n, dtype=torch.long, device=device)
        self.pos = torch.zeros(n, dtype=torch.long, device=device)
        self.loopi = torch.zeros(n, dtype=torch.long, device=device)
        self.active = torch.zeros(n, dtype=torch.bool, device=device)
        self.P0 = torch.zeros((), dtype=torch.long, device=device)
        self.s_buf = torch.zeros(n, w.d, dtype=dt, device=device)
        self.init_seed_t = torch.zeros((), dtype=torch.long, device=device)
        self.seed_t = torch.zeros((), dtype=torch.long, device=device)
        self.host_in = torch.zeros(4, n, dtype=torch.long)
        self.host_out = torch.zeros(n, dtype=torch.long)
        if self.cuda:
            self.host_in = self.host_in.pin_memory()
            self.host_out = self.host_out.pin_memory()
        self.graphs = {}

    # ------------------------------------------------------------------ layers
    def _qkvg(self, e, h, pos, fn=None):
        return self.adapter.qkv(e, h, pos, fn or self.fn)

    def _attn_out(self, e, h, out, g, fn=None):
        return self.adapter.attn_out(e, h, (out, g), fn or self.fn)

    def _mlp(self, e, h, fn=None):
        return self.adapter.mlp(e, h, fn or self.fn)

    def _embed(self, ids):
        return self.adapter.embed(self.w.emb[ids])

    def _initial(self, x, pos):
        return self.adapter.initial(x, pos, self.init_seed_t)

    def _loop_input(self, s, x):
        return self.adapter.loop_input(s, x)

    def _loop_output(self, h):
        return self.adapter.loop_output(h)

    def _block_input(self, block, h):
        return self.adapter.block_input(block, h)

    # ---- decode-pass attention (n tokens with arbitrary positions / loops) ----
    def _bundle(self, pos, loopi, active, isfinal):
        """Per-pass index tensors, shared by all layers of the same (block type, attention kind)."""
        B = {}
        for swa in (False, True):
            lo_w = (pos - (self.sliding_window - 1)).clamp_min(0) if swa else torch.zeros_like(pos)
            S = self.S_swa if swa else self.S_full
            B[("io", swa)] = dict(
                slot=torch.where(active, pos % S, torch.full_like(pos, S)),
                lo=lo_w.int(),
                hi=torch.where(active, pos + 1, lo_w).int(),
            )
            if self.K == 1:
                B[("rec", swa)] = dict(
                    slot=torch.where(isfinal, pos % S, torch.full_like(pos, S)),
                    lo=lo_w.int(),
                    hi=torch.where(active, pos + 1, lo_w).int(),
                )
                continue
            ent = self.rings.get(swa)
            if ent is None:
                continue
            Rc, Rs = ent["Rc"], ent["Rs"]
            off = loopi * Rs
            near_lo = torch.maximum(torch.maximum(self.P0, pos - (self.R - 1)), lo_w)
            B[("rec", swa)] = dict(
                slotF=torch.where(active & isfinal, pos % S, torch.full_like(pos, S)),
                slotR=off + torch.where(active, pos % Rc, torch.full_like(pos, Rc)),
                off=off.int(),
                lo=lo_w.int(),
                far_hi=torch.where(active, near_lo, lo_w).int(),
                near_lo=near_lo.int(),
                near_hi=torch.where(active, pos + 1, near_lo).int(),
            )
        return B

    def _attn_pass(self, e, h, pos, B, ras):
        fd = self.fd
        q, k, v, g = self._qkvg(e, h, pos, fd)
        ent = self.cache[e["idx"]]
        S = ent["S"]
        swa = e["kind"] == "sliding_attention"
        kt, vt = k.transpose(0, 1), v.transpose(0, 1)
        if e["block"] != "rec" or self.K == 1:
            b = B[("io" if e["block"] != "rec" else "rec", swa)]
            ent["k"].index_copy_(1, b["slot"], kt)
            ent["v"].index_copy_(1, b["slot"], vt)
            if ras is None:
                out = self._cpu_attention(q, [(ent["k"], ent["v"], b["lo"], b["hi"], S, None)])
            else:
                out, _ = ras[0](q, ent["k"], ent["v"], b["lo"], b["hi"], self.scale, S, merge=fd["merge"])
        else:
            b = B[("rec", swa)]
            ent["k"].index_copy_(1, b["slotF"], kt)
            ent["v"].index_copy_(1, b["slotF"], vt)
            ent["rk"].index_copy_(1, b["slotR"], kt)
            ent["rv"].index_copy_(1, b["slotR"], vt)
            if ras is None:
                out = self._cpu_attention(
                    q,
                    [
                        (ent["k"], ent["v"], b["lo"], b["far_hi"], S, None),
                        (ent["rk"], ent["rv"], b["near_lo"], b["near_hi"], ent["Rc"], b["off"]),
                    ],
                )
            else:
                r1, r2 = ras[0].dual(
                    ras[1],
                    q,
                    ent["k"],
                    ent["v"],
                    b["lo"],
                    b["far_hi"],
                    S,
                    ent["rk"],
                    ent["rv"],
                    b["near_lo"],
                    b["near_hi"],
                    b["off"],
                    ent["Rc"],
                    self.scale,
                )
                out = fd["merge2"](*r1, *r2)
        return self._attn_out(e, h, out, g, fd)

    def _cpu_attention(self, q, ranges):
        """Read the same ranges as the Triton path via PyTorch SDPA."""
        rep = self.w.H // self.w.KVH
        rows = []
        for lane, query in enumerate(q):
            keys, values = [], []
            for k, v, lo, hi, capacity, offsets in ranges:
                offset = 0 if offsets is None else offsets[lane]
                slots = torch.arange(lo[lane], hi[lane]) % capacity + offset
                keys.append(k[:, slots])
                values.append(v[:, slots])
            k, v = (torch.cat(parts, dim=1).repeat_interleave(rep, dim=0) for parts in (keys, values))
            if k.shape[1]:
                query = F.scaled_dot_product_attention(query[:, None, :], k, v, scale=self.scale)[:, 0]
            else:
                query = torch.zeros_like(query)
            rows.append(query)
        return torch.stack(rows)

    def _layer_pass(self, e, h, pos, B, ras):
        if e["kind"] == "mlp":
            return self._mlp(e, h, self.fd)
        return self._attn_pass(e, h, pos, B, ras)

    def _block_pass(self, block, h, pos, B, ras):
        h = self._block_input(block, h)
        for e in self.blocks[block]:
            h = self._layer_pass(e, h, pos, B, ras)
        return h

    def _logits(self, h):
        return self.adapter.logits(h)

    # ------------------------------------------------------------------ prefill (eager, chunked)
    def _attn_chunk(self, e, h, c0, loop, is_tail):
        T = h.shape[0]
        pos = torch.arange(c0, c0 + T, device=self.dev)
        q, k, v, g = self._qkvg(e, h, pos)
        ent = self.cache[e["idx"]]
        S = ent["S"]
        swa = e["kind"] == "sliding_attention"
        slot = pos % S
        ent["k"][:, slot] = k.transpose(0, 1)
        ent["v"][:, slot] = v.transpose(0, 1)
        lo = max(0, c0 - (self.sliding_window - 1)) if swa else 0
        kpos = torch.arange(lo, c0 + T, device=self.dev)
        if swa or S < self.max_len:
            kk, vv = ent["k"][:, kpos % S], ent["v"][:, kpos % S]
        else:
            kk, vv = ent["k"][:, lo : c0 + T], ent["v"][:, lo : c0 + T]
        if e["block"] == "rec" and is_tail and self.K > 1 and c0 > self.prompt_boundary:
            # Gather by absolute position before applying the query-specific near mask.
            rk = ent["rk"][:, loop * ent["Rs"] + kpos % ent["Rc"]]
            rv = ent["rv"][:, loop * ent["Rs"] + kpos % ent["Rc"]]
            # Current-chunk keys are already correct in the final buffer; the ring
            # can have wrapped for long chunks, so only replace previous positions.
            near = (kpos >= self.P0) & (kpos < c0) & (kpos >= c0 - self.R + 1)
            kk = torch.where(near[None, :, None], rk, kk)
            vv = torch.where(near[None, :, None], rv, vv)
        if e["block"] == "rec" and is_tail and self.K > 1:
            # Write this chunk's ring entries only after the previous positions have been gathered:
            # a long chunk wraps the ring and would otherwise overwrite them with later positions.
            keep = max(
                0, T - (ent["Rc"] - self.W - 8)
            )  # only the last positions (within the near window) go to the ring
            sr = loop * ent["Rs"] + pos[keep:] % ent["Rc"]
            ent["rk"][:, sr] = k[keep:].transpose(0, 1)
            ent["rv"][:, sr] = v[keep:].transpose(0, 1)
        qq = q.transpose(0, 1)[None]
        kk, vv = kk[None], vv[None]
        rep = self.w.H // self.w.KVH
        if not swa and c0 > 0 and self.cuda:
            # past keys: all visible, no mask; GQA without copies by folding the query heads of a kv head into rows
            KVH, D = self.w.KVH, self.w.D
            qg = qq.reshape(1, KVH, rep * T, D)
            o1, l1 = attn_lse(qg, kk[:, :, : c0 - lo], vv[:, :, : c0 - lo], False, self.scale)
            o1, l1 = o1.reshape(1, self.w.H, T, D), l1.reshape(1, self.w.H, T)
            kc_, vc_ = (t[:, :, c0 - lo :].repeat_interleave(rep, 1).contiguous() for t in (kk, vv))
            o2, l2 = attn_lse(qq.contiguous(), kc_, vc_, True, self.scale)
            out = merge_lse(o1, l1, o2, l2)[0].transpose(0, 1)
            return self._attn_out(e, h, out, g)
        kk, vv = kk.repeat_interleave(rep, 1), vv.repeat_interleave(rep, 1)
        if swa:
            diff = pos[:, None] - kpos[None, :]
            mask = (diff >= 0) & (diff < self.sliding_window)
            out = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask[None, None], scale=self.scale)
        else:
            out = F.scaled_dot_product_attention(
                qq, kk, vv, attn_mask=causal_lower_right(T, kk.shape[2]), scale=self.scale
            )
        out = out[0].transpose(0, 1)
        return self._attn_out(e, h, out, g)

    def _block_chunk(self, block, h, c0, loop, is_tail):
        h = self._block_input(block, h)
        for e in self.blocks[block]:
            h = self._mlp(e, h) if e["kind"] == "mlp" else self._attn_chunk(e, h, c0, loop, is_tail)
        return h

    @torch.no_grad()
    def prefill(self, ids):
        """ids: list[int].  Context (all but the last `tail` tokens) at k_ctx loops in chunks, tail at K loops.
        Returns logits of the last position (V,)."""
        P = len(ids)
        tail = min(self.tail, P)
        P0 = 0 if self.k_ctx == self.K else P - tail
        self.prompt_boundary = P0
        self.P0.fill_(P0)
        idt = torch.tensor(ids, device=self.dev)
        segs = [(c0, min(c0 + self.chunk, P0), self.k_ctx, False) for c0 in range(0, P0, self.chunk)]
        if self.k_ctx == self.K:
            segs.extend((c0, min(c0 + self.chunk, P), self.K, True) for c0 in range(P0, P, self.chunk))
        else:
            segs.append((P0, P, self.K, True))
        for c0, c1, depth, is_tail in segs:
            x = self._embed(idt[c0:c1])
            x = self._block_chunk("in", x, c0, 0, is_tail)
            s = self._initial(x, torch.arange(c0, c1, device=self.dev))
            for j in range(depth):
                s = self._loop_output(self._block_chunk("rec", self._loop_input(s, x), c0, j, is_tail))
            hs = self._block_chunk("out", s, c0, 0, is_tail)
        return self._logits(hs[-1:])[0]

    # ------------------------------------------------------------------ decode steps
    def _pass(self):
        """Wavefront pass over the W slots (static inputs self.tok/pos/loopi/active)."""
        pos, loopi, active = self.pos, self.loopi, self.active
        isfinal = active & (loopi == self.K - 1)
        x = self._embed(self.tok)
        B = self._bundle(pos, loopi, active, isfinal)
        x = self._block_pass("in", x, pos, B, self.ras)
        s_prev = torch.where((loopi == 0)[:, None], self._initial(x, pos), self.s_buf)
        s = self._loop_output(self._block_pass("rec", self._loop_input(s_prev, x), pos, B, self.ras))
        self.s_buf.copy_(torch.where(active[:, None], s, self.s_buf))
        hs = self._block_pass("out", s, pos, B, self.ras)
        logits = self._logits(hs)
        self.pred = self._sample(logits, pos + 1)
        return self.pred

    def _sample(self, logits, pos_next):
        return sample_gumbel(logits, pos_next, self.seed_t, self.temperature, self.top_p)

    def _seq_step(self):
        """One standard decoding step for slot 0: input block, K loops, output block."""
        pos, active = self.pos[:1], self.active[:1]
        x = self._embed(self.tok[:1])
        lz = torch.zeros_like(pos)
        B0 = self._bundle(pos, lz, active, active)
        x = self._block_pass("in", x, pos, B0, self.ras1)
        s = self._initial(x, pos)
        for j in range(self.K):
            lj = torch.full_like(pos, j)
            Bj = self._bundle(pos, lj, active, active & (lj == self.K - 1))
            s = self._loop_output(self._block_pass("rec", self._loop_input(s, x), pos, Bj, self.ras1))
        hs = self._block_pass("out", s, pos, B0, self.ras1)
        logits = self._logits(hs)
        self.pred = self._sample(logits, pos + 1)
        return self.pred

    def _run(self, name, fn):
        if not self.use_graphs:
            return fn()
        if name not in self.graphs:
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(st)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = fn()
            self.graphs[name] = (g, out)
        g, out = self.graphs[name]
        g.replay()
        self.pred = out  # restore the selected graph's output when modes alternate
        return out

    def _set_inputs(self, entries):
        """entries: list of (slot, tok, pos, loopi)."""
        hi = self.host_in
        hi.zero_()
        for slot, token, position, loop in entries:
            hi[0, slot], hi[1, slot], hi[2, slot], hi[3, slot] = token, position, loop, 1
        dev = hi.to(self.dev, non_blocking=True)
        self.tok.copy_(dev[0])
        self.pos.copy_(dev[1])
        self.loopi.copy_(dev[2])
        self.active.copy_(dev[3].bool())

    def _fetch(self):
        if not self.cuda:
            return self.pred.tolist()
        self.host_out.copy_(self.pred, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return self.host_out.tolist()

    @torch.no_grad()
    def generate(self, ids, max_new, mode="wave", seed=0, eos=(), emit=None, stop=None):
        """Returns dict(ids, passes, prefill_s, decode_s).

        Optional stop(committed_ids) is checked after each committed token.
        """
        if mode not in ("seq", "wave"):
            raise ValueError("mode must be seq or wave")
        if not ids or len(ids) + max_new + (self.W if mode == "wave" else 0) > self.max_len:
            raise ValueError("empty prompt or max_len exceeded")
        if max_new <= 0:
            return dict(ids=[], passes=0, prefill_s=0.0, decode_s=0.0)
        self.init_seed_t.fill_(seed)
        self.seed_t.fill_(seed * 7919 + 17)
        if self.cuda:
            torch.cuda.synchronize(self.dev)
        t0 = time.perf_counter()
        last = self.prefill(ids)
        P = len(ids)
        first = int(self._sample(last[None], torch.full((1,), P, device=self.dev, dtype=torch.long))[0])
        if self.cuda:
            torch.cuda.synchronize(self.dev)
        t1 = time.perf_counter()
        out = [first]
        if emit is not None:
            emit(first)
        passes = 0
        if first in eos or (stop is not None and stop(out)) or max_new <= 1:
            return dict(ids=out, passes=0, prefill_s=t1 - t0, decode_s=0.0)
        W, K = self.W, self.K
        # Far KV is final-only. Keep every unfinished predecessor inside R;
        # otherwise a query could read final KV that has not been produced yet.
        active_window = min(W, self.R)
        if mode == "seq":
            L, cur = P, first
            while len(out) < max_new:
                self._set_inputs([(0, cur, L, 0)])
                self._run("seq", self._seq_step)
                passes += 1
                cur = self._fetch()[0]
                out.append(cur)
                if emit is not None:
                    emit(cur)
                L += 1
                if cur in eos or (stop is not None and stop(out)):
                    break
        else:
            L = P
            win = [[first, 0]]  # (token, loops done), positions L, L+1, ...
            done = False
            while not done:
                self._set_inputs([((L + i) % W, t, L + i, c) for i, (t, c) in enumerate(win)])
                self._run("wave", self._pass)
                passes += 1
                pv = self._fetch()
                pr = [pv[(L + i) % W] for i in range(len(win))]
                for it in win:
                    it[1] += 1
                for i in range(len(win) - 1):  # Jacobi consistency
                    if win[i + 1][0] != pr[i]:
                        win = win[: i + 1] + [[pr[i], 0]]
                        pr = pr[: i + 1] + [None]
                        break
                while win and win[0][1] == K:  # commit finished tokens
                    nxt = pr[0]
                    out.append(nxt)
                    if emit is not None:
                        emit(nxt)
                    win.pop(0)
                    pr.pop(0)
                    L += 1
                    if nxt in eos or (stop is not None and stop(out)) or len(out) >= max_new:
                        done = True
                        break
                    if not win:
                        win, pr = [[nxt, 0]], [None]
                if done:
                    break
                if (
                    len(win) < active_window and win[-1][1] >= self.draft_depth and pr[-1] is not None
                ):  # draft
                    win.append([pr[-1], 0])
                    pr.append(None)
        if self.cuda:
            torch.cuda.synchronize(self.dev)
        t2 = time.perf_counter()
        return dict(ids=out, passes=passes, prefill_s=t1 - t0, decode_s=t2 - t1)
