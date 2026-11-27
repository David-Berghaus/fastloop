"""MLX Dory inference with windowed caches and wavefront decoding."""

import math
import time

import mlx.core as mx

from ...models.checkpoint import weight_files
from .wave_attention import attend_rings, build_kernels

EPS = 1e-6
SWA_WIN = 1024
F32 = mx.float32
# Keep the original fp32 decode reductions on short spans, where bf16 SDPA
# changed a greedy CUDA-reference match on the M3.
MIN_FUSED_KEYS = 512
PREFILL_QUERY_TILE = 64
PREFILL_SCORE_LIMIT = 256 * 1024**2
METAL_SCRATCH_LIMIT = 256 * 1024**2


def jn(x):
    xf = x.astype(F32)
    return (xf * mx.rsqrt((xf * xf).sum(-1, keepdims=True) + EPS)).astype(x.dtype)


def nlerp(a, b, lr):
    ya, yb = jn(a).astype(F32), jn(b).astype(F32)
    return jn(ya + lr * (yb - ya)).astype(a.dtype)


def rope(x, cos, sin):  # x (T, h, D); cos/sin (T, 1, D/2)
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d].astype(F32), x[..., d:].astype(F32)
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).astype(x.dtype)


def cache_range(x, lo, hi):
    """Read a range in logical order, using a view unless the ring wraps."""
    capacity = x.shape[-2]
    if hi - lo > capacity:
        return x[..., mx.arange(lo, hi) % capacity, :]
    start = lo % capacity
    stop = start + hi - lo
    if stop <= capacity:
        return x[..., start:stop, :]
    return mx.concatenate((x[..., start:, :], x[..., : stop - capacity, :]), axis=-2)


def cache_write(x, start, values):
    """Write consecutive positions with slice updates, including ring wrap."""
    capacity = x.shape[-2]
    start %= capacity
    count = values.shape[-2]
    first = min(count, capacity - start)
    x[..., start : start + first, :] = values[..., :first, :]
    if first < count:
        x[..., : count - first, :] = values[..., first:, :]


def packed_wave_mask(far, near):
    n = near.shape[0]
    lanes = mx.arange(n)
    same_lane = lanes[:, None] == lanes[None, :]
    near = (same_lane[:, :, None] & near[:, None, :]).reshape(n, -1)
    return mx.concatenate((far, near), axis=-1)


def pack_wave_keys(near):
    n, kv_heads, length, dim = near.shape
    return near.transpose(1, 0, 2, 3).reshape(kv_heads, n * length, dim)


def mix_attention(h, out, g, gate_scale, weight, alpha):
    out = out.reshape(h.shape[0], -1).astype(h.dtype).astype(F32)
    out = (out * mx.sigmoid(g.astype(F32) * gate_scale)).astype(h.dtype)
    return nlerp(h, jn(out) @ weight.T, alpha)


def mix_mlp(h, gate_up, down, gate_scale, up_scale, alpha):
    f = down.shape[1]
    y = h @ gate_up.T
    g = y[:, :f].astype(F32) * gate_scale
    u = y[:, f:].astype(F32) * up_scale
    return nlerp(h, jn((g * mx.sigmoid(g) * u).astype(h.dtype)) @ down.T, alpha)


# Layer arithmetic has a fixed shape for each wave width. Leave cache ranges
# and scheduler decisions eager so a growing prefix does not trigger retracing.
decode_attention_output = mx.compile(mix_attention)
decode_mlp = mx.compile(mix_mlp)


def project_qkvg(h, weight, sqk, cos, sin, kv_heads):
    tokens = h.shape[0]
    heads, dim = sqk.shape
    y = h @ weight.T
    q_end = heads * dim
    k_end = q_end + kv_heads * dim
    v_end = k_end + kv_heads * dim
    q = y[:, :q_end].reshape(tokens, heads, dim)
    k = y[:, q_end:k_end].reshape(tokens, kv_heads, dim)
    v = y[:, k_end:v_end].reshape(tokens, kv_heads, dim)
    g = y[:, v_end:]
    q, k = rope(q, cos, sin), rope(k, cos, sin)
    q = (sqk * jn(q).astype(F32)).astype(h.dtype)
    return q, jn(k), v, g


decode_qkvg = mx.compile(project_qkvg)


class Weights:
    def __init__(self, path, c, dtype=mx.bfloat16):
        self.d, self.H, self.KVH, self.D = (
            c["hidden_size"],
            c["num_attention_heads"],
            c["num_key_value_heads"],
            c["head_dim"],
        )
        n_in, n_rec = c["n_input_layers"], c["n_recurrent_layers"]
        std = c["initializer_range"]
        sd = {}
        for file in weight_files(path):
            sd.update(mx.load(str(file)))
        self.dtype = dtype
        self.sliding_window = c.get("sliding_window", SWA_WIN)

        def cast(t):
            return t.astype(dtype)

        self.layers = []
        alpha_scale = c["ngpt_alpha_init"] / std
        for i, kind in enumerate(c["layer_types"]):
            p = f"backbone.layers.{i}."
            e = dict(kind=kind, idx=i, block="in" if i < n_in else ("rec" if i < n_in + n_rec else "out"))
            if kind == "mlp":
                e["w_gu"] = cast(
                    mx.concatenate(
                        [sd.pop(p + "mixer.gate_proj.weight"), sd.pop(p + "mixer.up_proj.weight")], 0
                    )
                )
                e["s_g"] = sd[p + "mixer.suv_gate"].astype(F32) * self.d**0.5
                e["s_u"] = sd[p + "mixer.suv_up"].astype(F32) * self.d**0.5
                e["w_down"] = cast(sd.pop(p + "mixer.down_proj.weight"))
                e["alpha"] = mx.abs(sd[p + "mlp_alpha"].astype(F32) * alpha_scale)
            else:
                e["w_qkvg"] = cast(mx.concatenate([sd.pop(p + f"mixer.{n}_proj.weight") for n in "qkvg"], 0))
                sqk_f = self.D**0.5 / std
                e["sqk2"] = mx.square(sd[p + "mixer.sqk"].astype(F32) * sqk_f).reshape(self.H, self.D)
                g0 = c.get("attention_output_gate_logit_scale_init") or self.d**0.5
                e["sgate"] = mx.square(sd[p + "mixer.s_gate"].astype(F32) * (g0**0.5 / std))
                e["w_o"] = cast(sd.pop(p + "mixer.o_proj.weight"))
                e["alpha"] = mx.abs(sd[p + "attn_alpha"].astype(F32) * alpha_scale)
            self.layers.append(e)
            # Bound the temporary memory when converting a bf16 checkpoint to fp32.
            mx.eval([v for v in e.values() if isinstance(v, mx.array)])
        self.emb = cast(sd["backbone.embeddings.weight"])
        self.head = cast(sd["lm_head.weight"])
        self.head_scale = sd["lm_head.logit_scale"].astype(F32) / std
        self.inv_freq = {}
        for kind in ("sliding_attention", "full_attention"):
            theta = c["rope_parameters"][kind]["rope_theta"]
            self.inv_freq[kind] = 1.0 / (theta ** (mx.arange(0, self.D, 2, dtype=F32) / self.D))
        mx.eval(self.emb, self.head, self.head_scale)
        del sd
        if mx.default_device() == mx.gpu:
            mx.clear_cache()


def gumbel_topp(logits, pos_next, seed, temperature, top_p):
    """logits (n, V) f32; pos_next: list of ints.  Deterministic per (seed, position)."""
    if temperature == 0:
        return mx.argmax(logits, -1)
    z = logits / temperature
    if top_p < 1.0:
        p = mx.softmax(z, -1)
        order = mx.argsort(-p, -1)
        sp = mx.take_along_axis(p, order, -1)
        keep_s = (mx.cumsum(sp, -1) - sp) < top_p
        keep = mx.zeros_like(keep_s)
        keep = mx.put_along_axis(keep, order, keep_s, -1)
        z = mx.where(keep, z, -mx.inf)
    g = mx.stack(
        [
            mx.random.gumbel(
                shape=(z.shape[-1],), key=mx.random.key((seed * 1_000_003 + int(pn)) % (1 << 64))
            )
            for pn in pos_next
        ]
    )
    return mx.argmax(z + g, -1)


class Runner:
    def __init__(
        self, w, K=4, R=64, max_len=32768, chunk=1024, tail=512, k_ctx=1, temperature=0.0, top_p=1.0
    ):
        self.w, self.K, self.R, self.max_len, self.chunk, self.tail, self.k_ctx = (
            w,
            K,
            R,
            max_len,
            chunk,
            tail,
            k_ctx,
        )
        self.full_depth_prefill = K > 1 and k_ctx == K
        if k_ctx > K or (self.full_depth_prefill and R < max_len):
            raise ValueError("Chunked full-depth prefill requires R >= max_len")
        # Wave width <= R: a younger query must never read the final KV of a predecessor that has not reached its last loop.
        self.W = max(1, min(K, R))
        self.temperature, self.top_p = temperature, top_p
        self.scale = 1.0 / math.sqrt(w.D)
        self.blocks = {name: [e for e in w.layers if e["block"] == name] for name in ("in", "rec", "out")}
        self.sliding_window = getattr(w, "sliding_window", SWA_WIN)
        self.S_full = max_len
        self.S_swa = self.sliding_window + max(chunk, tail, self.W) + 8
        self.cache = {}
        dt, KVH, D = w.dtype, w.KVH, w.D
        for e in w.layers:
            if e["kind"] == "mlp":
                continue
            S = self.S_swa if e["kind"] == "sliding_attention" else self.S_full
            ent = dict(S=S)
            if e["block"] != "rec" or not self.full_depth_prefill:
                ent["k"] = mx.zeros((KVH, S, D), dt)
                ent["v"] = mx.zeros((KVH, S, D), dt)
            self.cache[e["idx"]] = ent
        self.P0 = 0
        self.fused_decode = dt == mx.bfloat16 and w.D == 256 and mx.default_device() == mx.gpu
        # This path reproduces the pinned single-pass SDPA reduction on M3.
        direct_rings = (
            self.fused_decode
            and mx.__version__ == "0.32.4"
            and mx.device_info()["architecture"] == "applegpu_g15g"
        )
        self.ring_kernels = build_kernels() if direct_rings else None

    def _prepare_loop_cache(self):
        if self.K == 1:
            return
        # No position before P0 has loop-local KV. The entire run can therefore
        # use a smaller physical ring when fewer than R positions are reachable.
        limit = min(self.R, max(0, self.max_len - self.P0))
        w = self.w
        for e in self.blocks["rec"]:
            if e["kind"] == "mlp":
                continue
            if e["kind"] == "sliding_attention":
                capacity = min(limit, self.sliding_window) + self.W + 8
                if self.full_depth_prefill:
                    # A chunk writes all of its slots before its first query reads.
                    capacity += self.chunk
            else:
                capacity = limit + self.W + 8
            ent = self.cache[e["idx"]]
            if ent.get("Rc") != capacity:
                ent["Rc"] = capacity
                ent["rk"] = [mx.zeros((w.KVH, capacity, w.D), w.dtype) for _ in range(self.K)]
                ent["rv"] = [mx.zeros((w.KVH, capacity, w.D), w.dtype) for _ in range(self.K)]

    def _prepare_wave_prefix(self, enabled):
        # All queries in this generation will have the same final-depth prefix.
        # Reserve its suffix for lane-local KV in the same packed order as SDPA.
        if self.full_depth_prefill:
            return False
        w = self.w
        horizon = self.max_len - self.P0
        packed_slots = self.W * horizon
        # With multiple KV heads, the tail slice has a gap between heads.
        # Retaining it contiguously in _retain_wave_tail creates a distinct buffer.
        # On short contexts, skip reserving a suffix larger than the copy it saves.
        packed = (
            enabled
            and self.fused_decode
            and self.W > 1
            and w.KVH > 1
            and self.P0 >= max(MIN_FUSED_KEYS, packed_slots)
            and horizon <= self.R
        )
        for e in self.blocks["rec"]:
            if e["kind"] != "full_attention":
                continue
            ent = self.cache[e["idx"]]
            ent.pop("wave_tail", None)
            size = self.P0 + packed_slots if packed else ent["S"]
            if ent["k"].shape[-2] != size:
                ent["k"] = mx.zeros((w.KVH, size, w.D), w.dtype)
                ent["v"] = mx.zeros((w.KVH, size, w.D), w.dtype)
        return packed

    def _retain_wave_tail(self):
        # Keep the canonical final-depth entries beyond the prefix in separate
        # buffers, since the packed attention view reuses their former slots.
        for e in self.blocks["rec"]:
            if e["kind"] == "full_attention":
                ent = self.cache[e["idx"]]
                tail = {key: mx.contiguous(ent[key][:, self.P0 : ent["S"], :]) for key in ("k", "v")}
                mx.eval(list(tail.values()))
                ent["wave_tail"] = tail

    # ---------------------------------------------------------------- layers
    def _rotation(self, pos, kind):
        fr = pos[:, None] * self.w.inv_freq[kind]
        return mx.cos(fr)[:, None], mx.sin(fr)[:, None]

    def _decode_rotations(self, pos):
        positions = mx.array(pos, F32)
        return {kind: self._rotation(positions, kind) for kind in self.w.inv_freq}

    def _qkvg(self, e, h, cos, sin, compiled=False):
        project = decode_qkvg if compiled else project_qkvg
        return project(h, e["w_qkvg"], e["sqk2"], cos, sin, self.w.KVH)

    def _attn_out(self, e, h, out, g, compiled=False):
        mix = decode_attention_output if compiled else mix_attention
        return mix(h, out, g, e["sgate"], e["w_o"], e["alpha"])

    def _mlp(self, e, h, compiled=False):
        mix = decode_mlp if compiled else mix_mlp
        return mix(h, e["w_gu"], e["w_down"], e["s_g"], e["s_u"], e["alpha"])

    def _attend(self, q, groups, packed_mask=None):
        """q (n, H, D); groups: list of (K (n|1, KVH, L, D), V, mask (n, L) bool).  Softmax over the union of keys."""
        if self.fused_decode and sum(k.shape[2] for k, _, _ in groups) >= MIN_FUSED_KEYS:
            if len(groups) == 1 and groups[0][0].shape[0] == 1:
                k, v, mask = groups[0]
                out = mx.fast.scaled_dot_product_attention(
                    q.transpose(1, 0, 2)[None],
                    k,
                    v,
                    scale=self.scale,
                    mask=mask[None, None],
                )
                return out[0].transpose(1, 0, 2)
            if len(groups) == 1:
                k, v, mask = groups[0]
                out = mx.fast.scaled_dot_product_attention(
                    q[:, :, None],
                    k,
                    v,
                    scale=self.scale,
                    mask=mask[:, None, None],
                )
                return out[:, :, 0]

            # Share final-depth KV across the wave. Each lane sees only its
            # own segment of the packed loop-local keys.
            (kf, vf, mf), (kn, vn, mn) = groups
            k = mx.concatenate((kf, pack_wave_keys(kn)[None]), axis=2)
            v = mx.concatenate((vf, pack_wave_keys(vn)[None]), axis=2)
            mask = packed_wave_mask(mf, mn) if packed_mask is None else packed_mask
            out = mx.fast.scaled_dot_product_attention(
                q.transpose(1, 0, 2)[None],
                k,
                v,
                scale=self.scale,
                mask=mask[None, None],
            )
            return out[0].transpose(1, 0, 2)
        n, H, D = q.shape
        KVH = groups[0][0].shape[1]
        G = H // KVH
        qg = q.reshape(n, KVH, G, D).astype(F32)
        scores, vals = [], []
        for Kk, Vv, m in groups:
            s = mx.einsum("nkgd,nkld->nkgl", qg, mx.broadcast_to(Kk, (n,) + Kk.shape[1:]).astype(F32))
            s = s * self.scale
            s = mx.where(m[:, None, None, :], s, -mx.inf)
            scores.append(s)
            vals.append(Vv)
        s = mx.concatenate(scores, -1)
        mxs = mx.max(s, -1, keepdims=True)
        mxs = mx.where(mx.isinf(mxs), 0.0, mxs)
        p = mx.exp(s - mxs)
        p = p / mx.maximum(p.sum(-1, keepdims=True), 1e-30)
        out, off = 0, 0
        for Kk, Vv, m in groups:
            L = Kk.shape[2]
            out = out + mx.einsum(
                "nkgl,nkld->nkgd", p[..., off : off + L], mx.broadcast_to(Vv, (n,) + Vv.shape[1:]).astype(F32)
            )
            off += L
        return out.reshape(n, H, D)

    def _decode_layout(self, pos, active, swa, recurrent):
        """Build the bounds and masks shared by layers of one attention kind."""
        lo_w = [max(0, p - (self.sliding_window - 1)) if swa else 0 for p in pos]
        window = mx.array(lo_w)[:, None]
        enabled = mx.array(active)[:, None]
        lo = min(lo_w)
        if not recurrent:
            hi = max(pos) + 1
            keys = mx.arange(lo, hi)[None, :]
            mask = (keys >= window) & (keys <= mx.array(pos)[:, None]) & enabled
            return (lo, hi, mask), None, None

        near_lo = [max(self.P0, p - (self.R - 1), lw) for p, lw in zip(pos, lo_w)]
        span = max(1, max(p - start + 1 for p, start in zip(pos, near_lo)))
        starts = [p - span + 1 for p in pos]
        keys = mx.array(starts)[:, None] + mx.arange(span)[None, :]
        near_mask = (keys >= mx.array(near_lo)[:, None]) & enabled
        if self.full_depth_prefill:
            return None, (starts, near_mask), None

        stop = max(max(near_lo), lo + 1)
        keys = mx.arange(lo, stop)[None, :]
        far_mask = (keys >= window) & (keys < mx.array(near_lo)[:, None]) & enabled
        packed = None
        if self.fused_decode and stop - lo + span >= MIN_FUSED_KEYS:
            packed = packed_wave_mask(far_mask, near_mask)
        return (lo, stop, far_mask), (starts, near_mask), packed

    # ---- decode pass over n tokens with arbitrary (pos, loop) ---------------------------------------------------------
    def _attn_pass(self, e, h, pos, loopi, active, isfinal, rotations, layouts):
        q, k, v, g = self._qkvg(e, h, *rotations[e["kind"]], compiled=self.fused_decode)
        ent = self.cache[e["idx"]]
        S = ent["S"]
        swa = e["kind"] == "sliding_attention"
        recurrent = e["block"] == "rec" and self.K > 1
        layout_key = (swa, recurrent)
        if layout_key not in layouts:
            layouts[layout_key] = self._decode_layout(pos, active, swa, recurrent)
        shared, near, packed_mask = layouts[layout_key]
        if not recurrent:
            wr = [a and (f if e["block"] == "rec" else True) for a, f in zip(active, isfinal)]
            if all(wr) and all(right == left + 1 for left, right in zip(pos, pos[1:])):
                cache_write(ent["k"], pos[0], k.transpose(1, 0, 2))
                cache_write(ent["v"], pos[0], v.transpose(1, 0, 2))
            elif any(wr):
                idx = mx.array([p % S for p, x in zip(pos, wr) if x])
                sel = mx.array([i for i, x in enumerate(wr) if x])
                ent["k"][:, idx] = k[sel].transpose(1, 0, 2)
                ent["v"][:, idx] = v[sel].transpose(1, 0, 2)
            lo, hi, m = shared
            kk, vv = cache_range(ent["k"], lo, hi), cache_range(ent["v"], lo, hi)
            out = self._attend(q, [(kk[None], vv[None], m)])
        else:
            Rc = ent["Rc"]
            tail = ent.get("wave_tail")
            fidx = [(i, p % S) for i, (p, a, f) in enumerate(zip(pos, active, isfinal)) if a and f]
            if fidx and not self.full_depth_prefill:
                target, offset = (ent, 0) if tail is None else (tail, self.P0)
                if len(fidx) == 1:
                    i, slot = fidx[0]
                    target["k"][:, slot - offset] = k[i]
                    target["v"][:, slot - offset] = v[i]
                else:
                    idx = mx.array([s - offset for _, s in fidx])
                    sel = mx.array([i for i, _ in fidx])
                    target["k"][:, idx] = k[sel].transpose(1, 0, 2)
                    target["v"][:, idx] = v[sel].transpose(1, 0, 2)
            for i, (p, a, loop) in enumerate(zip(pos, active, loopi)):
                if a:
                    slot = p % Rc
                    ent["rk"][loop][:, slot] = k[i]
                    ent["rv"][loop][:, slot] = v[i]
            starts, near_mask = near
            if (
                self.ring_kernels is not None
                and tail is None
                and packed_mask is not None
                and 2 <= len(pos) <= 4
            ):
                lo, stop, far_mask = shared
                # At 4096 packed keys MLX changes from the one-pass to a
                # split-K kernel. Keep using MLX once the reduction changes.
                if packed_mask.shape[-1] < 4096 and stop - lo <= S and near_mask.shape[-1] <= Rc:
                    offsets = mx.array([lo % S, *(start % Rc for start in starts)], mx.uint32)
                    out = attend_rings(
                        self.ring_kernels,
                        q,
                        ent["k"],
                        ent["v"],
                        far_mask,
                        [ent["rk"][loop] for loop in loopi],
                        [ent["rv"][loop] for loop in loopi],
                        near_mask,
                        offsets,
                    )
                    return self._attn_out(e, h, out, g, compiled=self.fused_decode)
            groups = []
            if shared is not None and tail is None:
                lo, stop, mf = shared
                kk, vv = cache_range(ent["k"], lo, stop), cache_range(ent["v"], lo, stop)
                groups.append((kk[None], vv[None], mf))
            Kn, Vn = [], []
            for start, p, loop in zip(starts, pos, loopi):
                Kn.append(cache_range(ent["rk"][loop], start, p + 1))
                Vn.append(cache_range(ent["rv"][loop], start, p + 1))
            kn, vn = mx.stack(Kn), mx.stack(Vn)
            if tail is None:
                groups.append((kn, vn, near_mask))
                out = self._attend(q, groups, packed_mask=packed_mask)
            else:
                end = packed_mask.shape[-1]
                cache_write(ent["k"], self.P0, pack_wave_keys(kn))
                cache_write(ent["v"], self.P0, pack_wave_keys(vn))
                packed = (ent["k"][None, :, :end], ent["v"][None, :, :end], packed_mask)
                out = self._attend(q, [packed])
        return self._attn_out(e, h, out, g, compiled=self.fused_decode)

    def _block_pass(self, block, h, pos, loopi, active, isfinal, rotations, layouts):
        for e in self.blocks[block]:
            if e["kind"] == "mlp":
                h = self._mlp(e, h, compiled=self.fused_decode)
            else:
                h = self._attn_pass(e, h, pos, loopi, active, isfinal, rotations, layouts)
        return h

    def _logits(self, h):
        return (h @ self.w.head.T).astype(F32) * self.w.head_scale

    # ---------------------------------------------------------------- prefill
    def _prefill_layout(self, c0, count, kind):
        swa = kind == "sliding_attention"
        lo = max(0, c0 - (self.sliding_window - 1)) if swa else 0
        qp = mx.arange(c0, c0 + count)
        kp = mx.arange(lo, c0 + count)
        rotations = self._rotation(qp.astype(F32), kind)
        score_bytes = self.w.H * qp.size * kp.size * self.w.dtype.size
        if (
            self.fused_decode
            and not swa
            and count > PREFILL_QUERY_TILE
            and score_bytes >= PREFILL_SCORE_LIMIT
        ):
            # MLX's default full-attention path can materialize the scores at
            # this head dimension. Split queries and release each score tile
            # before queuing the next one. Each tile still sees every key.
            tiles = []
            for start in range(0, count - 8, PREFILL_QUERY_TILE):
                stop = min(start + PREFILL_QUERY_TILE, count)
                if count - stop <= 8:
                    stop = count
                mask = qp[start:stop, None] >= kp[None, :]
                tiles.append((start, stop, mask[None, None]))
            return lo, rotations, None, tiles

        mask = qp[:, None] >= kp[None, :]
        if swa:
            mask = mask & (kp[None, :] > (qp - self.sliding_window)[:, None])
        return lo, rotations, mask[None, None], ()

    def _prefill_attend(self, q, kk, vv, mask, tiles):
        q, kk, vv = q.transpose(1, 0, 2)[None], kk[None], vv[None]
        if tiles:
            out = []
            for start, stop, tile_mask in tiles:
                tile = mx.fast.scaled_dot_product_attention(
                    q[:, :, start:stop],
                    kk,
                    vv,
                    scale=self.scale,
                    mask=tile_mask,
                )
                mx.eval(tile)
                out.append(tile)
            return mx.concatenate(out, axis=2)
        return mx.fast.scaled_dot_product_attention(q, kk, vv, scale=self.scale, mask=mask)

    def _attn_chunk(self, e, h, c0, loop, is_tail, layouts):
        T = h.shape[0]
        kind = e["kind"]
        if kind not in layouts:
            layouts[kind] = self._prefill_layout(c0, T, kind)
        lo, rotations, mask, tiles = layouts[kind]
        q, k, v, g = self._qkvg(e, h, *rotations)
        ent = self.cache[e["idx"]]
        per_loop = e["block"] == "rec" and self.full_depth_prefill
        if not per_loop:
            cache_write(ent["k"], c0, k.transpose(1, 0, 2))
            cache_write(ent["v"], c0, v.transpose(1, 0, 2))
        if e["block"] == "rec" and (is_tail or per_loop) and self.K > 1:
            keep = max(0, T - (ent["Rc"] - self.W - 8))
            cache_write(ent["rk"][loop], c0 + keep, k[keep:].transpose(1, 0, 2))
            cache_write(ent["rv"][loop], c0 + keep, v[keep:].transpose(1, 0, 2))
        if per_loop:
            kk = cache_range(ent["rk"][loop], lo, c0 + T)
            vv = cache_range(ent["rv"][loop], lo, c0 + T)
        else:
            kk, vv = cache_range(ent["k"], lo, c0 + T), cache_range(ent["v"], lo, c0 + T)
        out = self._prefill_attend(q, kk, vv, mask, tiles)
        return self._attn_out(e, h, out[0].transpose(1, 0, 2), g)

    def _block_chunk(self, block, h, c0, loop, is_tail, layouts):
        bound_scratch = self.fused_decode and h.shape[0] >= 256
        for e in self.blocks[block]:
            if e["kind"] == "mlp":
                h = self._mlp(e, h)
            else:
                h = self._attn_chunk(e, h, c0, loop, is_tail, layouts)
                if bound_scratch:
                    # A full prefill graph can retain workspace across many
                    # layers. Release it before constructing the next one.
                    mx.eval(h)
                    if mx.get_cache_memory() > METAL_SCRATCH_LIMIT:
                        mx.clear_cache()
        return h

    def prefill(self, ids, *, wave_prefix=False):
        P = len(ids)
        tail = min(self.tail, P)
        self.P0 = 0 if self.full_depth_prefill else P - tail
        self._prepare_loop_cache()
        packed_prefix = self._prepare_wave_prefix(wave_prefix)
        if self.full_depth_prefill:
            segs = [(c0, min(c0 + self.chunk, P), self.K, False) for c0 in range(0, P, self.chunk)]
        else:
            segs = [
                (c0, min(c0 + self.chunk, self.P0), self.k_ctx, False) for c0 in range(0, self.P0, self.chunk)
            ]
            segs.append((self.P0, P, self.K, True))
        idt = mx.array(ids)
        for c0, c1, depth, is_tail in segs:
            layouts = {}
            x = self.w.emb[idt[c0:c1]]
            x = self._block_chunk("in", x, c0, 0, is_tail, layouts)
            s = x
            for j in range(depth):
                s = jn(self._block_chunk("rec", jn(s + x), c0, j, is_tail, layouts))
                if self.full_depth_prefill and self.fused_decode:
                    # This loop already depends on its entire KV plane.
                    # Bound the outstanding work before queuing the next loop.
                    mx.eval(s)
                elif is_tail and self.K > 1:
                    # The tail writes loop-local KV as well as final KV.
                    # Materialize each plane before queuing the next loop.
                    rings = [
                        self.cache[e["idx"]][key][j]
                        for e in self.blocks["rec"]
                        if e["kind"] != "mlp"
                        for key in ("rk", "rv")
                    ]
                    mx.eval(s, rings)
            hs = self._block_chunk("out", s, c0, 0, is_tail, layouts)
            if c1 == P:
                last = self._logits(hs[-1:])[0]
            mx.eval(hs)
        if packed_prefix:
            self._retain_wave_tail()
        if self.fused_decode:
            # Drop prefill's free scratch buffers before decode needs its own.
            mx.clear_cache()
        return last

    # ---------------------------------------------------------------- decoding
    def _pass(self, toks, pos, loopi, active, s_prev):
        """One wavefront pass; s_prev: list of states (None -> loop 0 uses x)."""
        isfinal = [a and loop == self.K - 1 for a, loop in zip(active, loopi)]
        rotations = self._decode_rotations(pos)
        layouts = {}
        x = self.w.emb[mx.array(toks)]
        x = self._block_pass("in", x, pos, loopi, active, isfinal, rotations, layouts)
        if self.fused_decode:
            # Submit completed blocks while the host builds the next block.
            # This also bounds how much of the decode graph is live at once.
            mx.async_eval(x)
        s0 = mx.stack([x[i] if sp is None else sp for i, sp in enumerate(s_prev)])
        s = jn(self._block_pass("rec", jn(s0 + x), pos, loopi, active, isfinal, rotations, layouts))
        if self.fused_decode:
            mx.async_eval(s)
        hs = self._block_pass("out", s, pos, loopi, active, isfinal, rotations, layouts)
        pred = gumbel_topp(self._logits(hs), [p + 1 for p in pos], self.seed, self.temperature, self.top_p)
        mx.eval(pred, s)
        if self.fused_decode and mx.get_cache_memory() > METAL_SCRATCH_LIMIT:
            mx.clear_cache()
        return pred.tolist(), s

    def _seq_pred(self, token, pos):
        x = self.w.emb[token]
        positions = [pos]
        rotations = self._decode_rotations(positions)
        layouts = {}
        x = self._block_pass("in", x, positions, [0], [True], [True], rotations, layouts)
        s = x
        for j in range(self.K):
            s = jn(
                self._block_pass(
                    "rec", jn(s + x), positions, [j], [True], [j == self.K - 1], rotations, layouts
                )
            )
        hs = self._block_pass("out", s, positions, [0], [True], [True], rotations, layouts)
        return gumbel_topp(self._logits(hs), [pos + 1], self.seed, self.temperature, self.top_p)

    def _seq_step(self, tok, pos):
        return self._seq_pred(mx.array([tok]), pos).item()

    def _seq_pipelined(self, out, pos, max_new):
        # An unbounded-by-EOS run can enqueue the next step immediately.
        # Feed it the device prediction while the host reads the current one.
        pred = self._seq_pred(mx.array([out[-1]]), pos)
        mx.async_eval(pred)
        while len(out) < max_new - 1:
            pos += 1
            next_pred = self._seq_pred(pred, pos)
            mx.async_eval(next_pred)
            out.append(pred.item())
            pred = next_pred
        out.append(pred.item())

    def generate(self, ids, max_new, mode="wave", seed=0, eos=(), emit=None, stop=None):
        if mode not in ("seq", "wave"):
            raise ValueError("mode must be seq or wave")
        if not ids or len(ids) + max_new + (self.W if mode == "wave" else 0) > self.max_len:
            raise ValueError("empty prompt or max_len exceeded")
        if max_new <= 0:
            return dict(ids=[], passes=0, prefill_s=0.0, decode_s=0.0)
        self.seed = seed
        t0 = time.perf_counter()
        P = len(ids)
        # Leave room for drafts queued before the last output is committed.
        wave_prefix = mode != "seq" and max_new > 1 and P + max_new + self.W <= self.max_len
        last = self.prefill(ids, wave_prefix=wave_prefix)
        first = int(gumbel_topp(last[None], [P], seed, self.temperature, self.top_p).tolist()[0])
        t1 = time.perf_counter()
        out, passes = [first], 0
        if emit is not None:
            emit(first)
        if first in eos or (stop is not None and stop(out)) or max_new <= 1:
            return dict(ids=out, passes=0, prefill_s=t1 - t0, decode_s=0.0)
        if mode == "seq" and self.fused_decode and not eos and emit is None and stop is None:
            self._seq_pipelined(out, P, max_new)
            passes = len(out) - 1
        elif mode == "seq":
            L, cur = P, first
            while len(out) < max_new:
                cur = self._seq_step(cur, L)
                passes += 1
                out.append(cur)
                if emit is not None:
                    emit(cur)
                L += 1
                if cur in eos or (stop is not None and stop(out)):
                    break
        else:
            K, W = self.K, self.W
            L = P
            win = [[first, 0, None]]  # token, loops done, state
            done = False
            while not done:
                n = len(win)
                pr, s = self._pass(
                    [t for t, _, _ in win],
                    [L + i for i in range(n)],
                    [c for _, c, _ in win],
                    [True] * n,
                    [st for _, _, st in win],
                )
                passes += 1
                for i, it in enumerate(win):
                    it[1] += 1
                    it[2] = s[i]
                for i in range(n - 1):  # Jacobi consistency
                    if win[i + 1][0] != pr[i]:
                        win = win[: i + 1] + [[pr[i], 0, None]]
                        pr = pr[: i + 1] + [None]
                        break
                while win and win[0][1] == K:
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
                        win, pr = [[nxt, 0, None]], [None]
                if done:
                    break
                if len(win) < W and win[-1][1] >= 1 and pr[-1] is not None:
                    win.append([pr[-1], 0, None])
                    pr.append(None)
        t2 = time.perf_counter()
        return dict(ids=out, passes=passes, prefill_s=t1 - t0, decode_s=t2 - t1)
