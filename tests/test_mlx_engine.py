"""Small regressions for the MLX engine, also runnable on MLX CPU."""

import math
import unittest
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)

from fastloop.backends.mlx.engine import Runner, gumbel_topp  # noqa: E402


def tiny_weights():
    mx.random.seed(42)
    d, H, KVH, D, f = 8, 2, 1, 4, 12

    def rand(shape):
        return mx.random.normal(shape) * 0.3

    layers = []
    for block in ("in", "rec", "out"):
        for kind in ("full_attention", "sliding_attention", "mlp"):
            e = dict(block=block, kind=kind, idx=len(layers), alpha=mx.full((d,), 0.4))
            if kind == "mlp":
                e.update(w_gu=rand((2 * f, d)), s_g=mx.ones((f,)), s_u=mx.ones((f,)), w_down=rand((d, f)))
            else:
                e.update(
                    w_qkvg=rand((2 * H * D + 2 * KVH * D, d)),
                    sqk2=mx.full((H, D), 3.0),
                    sgate=mx.ones((H * D,)),
                    w_o=rand((d, H * D)),
                )
            layers.append(e)
    return SimpleNamespace(
        d=d,
        H=H,
        KVH=KVH,
        D=D,
        dtype=mx.float32,
        layers=layers,
        emb=rand((23, d)),
        head=rand((23, d)),
        head_scale=mx.full((23,), 10.0),
        inv_freq={kind: mx.array([1.0, 0.01]) for kind in ("full_attention", "sliding_attention")},
    )


class MLXEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = mx.default_device()
        cls.addClassCleanup(mx.set_default_device, previous)
        mx.set_default_device(mx.cpu)
        cls.w = tiny_weights()
        mx.eval(
            cls.w.emb, cls.w.head, [v for e in cls.w.layers for v in e.values() if isinstance(v, mx.array)]
        )

    def test_decode_attention_scale_and_group_union(self):
        run = Runner(self.w, K=1, max_len=128)
        q = mx.array([[[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]])
        k = mx.array([[[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]]])
        v = mx.array([[[[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]]]])
        groups = [
            (k[:, :, :1], v[:, :, :1], mx.array([[True]])),
            (k[:, :, 1:], v[:, :, 1:], mx.array([[True]])),
        ]
        expected = mx.fast.scaled_dot_product_attention(
            q.transpose(1, 0, 2)[None], k, v, scale=1 / math.sqrt(4)
        )
        actual = run._attend(q, groups)
        self.assertLess(float(mx.abs(actual - expected[0].transpose(1, 0, 2)).max()), 1e-6)

    def test_sampling_is_position_coupled(self):
        z = mx.arange(69, dtype=mx.float32).reshape(3, 23) / 10
        batch = gumbel_topp(z, [11, 12, 13], 7, 1.0, 0.95).tolist()
        singles = [int(gumbel_topp(z[i : i + 1], [11 + i], 7, 1.0, 0.95).item()) for i in range(3)]
        self.assertEqual(batch, singles)

    def test_decode_matches_full_per_loop_prefill(self):
        for K in (1, 4):
            with self.subTest(K=K):
                run = Runner(self.w, K=K, R=64, tail=64, max_len=128)
                prompt = [1, 3, 5, 7, 9]
                run.prefill(prompt)
                run.seed = 0
                original = run._logits
                recorded = []

                def capture(h):
                    logits = original(h)
                    recorded.append(logits)
                    return logits

                run._logits = capture
                for token in (11, 13, 15):
                    run._seq_step(token, len(prompt))
                    step_logits = recorded[-1][0]
                    prompt.append(token)
                    full_logits = run.prefill(prompt)
                    self.assertLess(float(mx.abs(step_logits - full_logits).max()), 2e-5)

    def test_wave_equals_seq_with_context_and_ring_wrap(self):
        for temperature in (0.0, 1.0):
            with self.subTest(temperature=temperature):
                run = Runner(
                    self.w, K=4, R=4, tail=5, chunk=3, max_len=128, temperature=temperature, top_p=0.95
                )
                prompt = [1, 3, 5, 7, 9, 11, 13, 15, 17]
                seq = run.generate(prompt, 64, mode="seq", eos=(), seed=19)
                wave = run.generate(prompt, 64, mode="wave", eos=(), seed=19)
                self.assertEqual(seq["ids"], wave["ids"])

    def test_full_depth_prefill_preserves_old_per_loop_keys_across_chunks(self):
        prompt = [i % 23 for i in range(1061)]
        one_chunk = Runner(self.w, K=4, R=1100, tail=1061, max_len=1100)
        split = Runner(self.w, K=4, R=1100, tail=512, chunk=256, k_ctx=4, max_len=1100)
        full_logits = one_chunk.prefill(prompt)
        split_logits = split.prefill(prompt)
        self.assertLess(float(mx.abs(full_logits - split_logits).max()), 2e-5)
        whole = one_chunk.generate(prompt, 5, mode="seq", eos=())
        chunked = split.generate(prompt, 5, mode="seq", eos=())
        self.assertEqual(whole["ids"], chunked["ids"])
