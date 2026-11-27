"""Two-range decode attention for the M3 single-pass SDPA regime."""

import mlx.core as mx

# Keep each key in the same modulo-32 stripe as the packed MLX vector kernel.
# Store fp32 stripe results and merge in the same order, without rounding the
# partials to bf16. Only the queries and the two ranges are read by the GPU.
_STRIPES = r"""
    const uint group = threadgroup_position_in_grid.x;
    const uint stripe = (group % 4) * 8 + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row = group / 4;
    const uint head = row % q_shape[1], token = row / q_shape[1];
    const uint key_head = head / (q_shape[1] / far_k_shape[0]);
    const uint element = lane * 8;
    const uint far_len = far_mask_shape[1], near_len = near_mask_shape[1];
    const uint far_cap = far_k_shape[1], near_cap = nk0_shape[1];
    float query[8], value[8] = {0};
    for (uint j = 0; j < 8; ++j) {
        query[j] = float(q[token*q_strides[0]+head*q_strides[1]+(element+j)*q_strides[2]]) * 0.0625f;
    }
    float m = -FLT_MAX, denom = 0.0f;

    #define UPDATE(K, V, BASE) \
        float score = 0.0f; \
        for (uint j = 0; j < 8; ++j) \
            score += query[j] * float(K[(BASE)+element+j]); \
        score = simd_sum(score); \
        float next = max(m, score); \
        float decay = fast::exp(m - next), gain = fast::exp(score - next); \
        m = next; \
        denom = denom * decay + gain; \
        for (uint j = 0; j < 8; ++j) \
            value[j] = value[j] * decay + gain * float(V[(BASE)+element+j]);

    for (uint p = stripe; p < far_len; p += 32) {
        if (far_mask[token*far_mask_strides[0]+p*far_mask_strides[1]]) {
            uint slot = offsets[0] + p;
            if (slot >= far_cap) slot -= far_cap;
            UPDATE(far_k, far_v, (key_head*far_cap + slot)*256)
        }
    }
    const uint start = (stripe + 32 - (far_len + token*near_len) % 32) % 32;
    const device bfloat16_t* near_k = token == 0 ? nk0 : token == 1 ? nk1 : token == 2 ? nk2 : nk3;
    const device bfloat16_t* near_v = token == 0 ? nv0 : token == 1 ? nv1 : token == 2 ? nv2 : nv3;
    for (uint p = start; p < near_len; p += 32) {
        if (near_mask[token*near_mask_strides[0]+p*near_mask_strides[1]]) {
            uint slot = offsets[token+1] + p;
            if (slot >= near_cap) slot -= near_cap;
            UPDATE(near_k, near_v, (key_head*near_cap + slot)*256)
        }
    }
    #undef UPDATE

    if (lane == 0) {
        stats[(row*2)*32+stripe] = m;
        stats[(row*2+1)*32+stripe] = denom;
    }
    for (uint j = 0; j < 8; ++j)
        partial[(row*256+element+j)*32+stripe] = value[j];
"""

_MERGE = r"""
    const uint row = threadgroup_position_in_grid.x;
    const uint stripe = thread_index_in_simdgroup;
    const uint feature = simdgroup_index_in_threadgroup;
    const float m = stats[(row*2)*32+stripe];
    const float weight = fast::exp(m - simd_max(m));
    const float denom = simd_sum(stats[(row*2+1)*32+stripe] * weight);
    for (uint i = feature; i < 256; i += 8) {
        const float acc = simd_sum(partial[(row*256+i)*32+stripe] * weight);
        if (stripe == 0)
            out[row*256+i] = bfloat16_t(denom == 0.0f ? acc : acc / denom);
    }
"""


def build_kernels():
    stripes = mx.fast.metal_kernel(
        name="dory_wave_ring_stripes",
        input_names=[
            "q",
            "far_k",
            "far_v",
            "far_mask",
            "nk0",
            "nk1",
            "nk2",
            "nk3",
            "nv0",
            "nv1",
            "nv2",
            "nv3",
            "near_mask",
            "offsets",
        ],
        output_names=["partial", "stats"],
        source=_STRIPES,
        ensure_row_contiguous=False,
        compile_options={"math_mode": "safe"},
    )
    merge = mx.fast.metal_kernel(
        name="dory_wave_ring_merge",
        input_names=["partial", "stats"],
        output_names=["out"],
        source=_MERGE,
        compile_options={"math_mode": "safe"},
    )
    return stripes, merge


def attend_rings(kernels, q, far_k, far_v, far_mask, ring_k, ring_v, near_mask, offsets):
    """Read unpadded contiguous ring storage for two to four active queries."""
    stripes, merge = kernels
    n, heads, dim = q.shape
    rows = n * heads
    ks = ring_k + [ring_k[0]] * (4 - n)
    vs = ring_v + [ring_v[0]] * (4 - n)
    partial, stats = stripes(
        inputs=[q, far_k, far_v, far_mask, *ks, *vs, near_mask, offsets],
        grid=(1024 * rows, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, dim, 32), (rows, 2, 32)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return merge(
        inputs=[partial, stats],
        grid=(256 * rows, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
