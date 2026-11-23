import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa.dsa_indexer import (
    Indexer,
    _make_eager_idle_topk_result,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_INDEXER = "sglang.srt.layers.attention.dsa.dsa_indexer"


class TestDSAIndexerIdle(unittest.TestCase):
    def test_sm89_sink_decode_reuses_all_keys_only_for_short_context(self):
        indexer = SimpleNamespace(index_topk=2048)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            seq_lens_cpu=torch.tensor([2048]),
        )
        with (
            patch(f"{_INDEXER}._is_hip", False),
            patch(f"{_INDEXER}.dsa_shards_index_k", return_value=False),
            patch(f"{_INDEXER}.get_is_capture_mode", return_value=False),
            patch(
                f"{_INDEXER}.get_attn_backend",
                return_value=SimpleNamespace(triton_sink_sm89=True),
            ),
        ):
            self.assertTrue(Indexer._should_skip_logits_computation(indexer, batch))
            batch.seq_lens_cpu = torch.tensor([2049])
            self.assertFalse(Indexer._should_skip_logits_computation(indexer, batch))
        batch.seq_lens_cpu = torch.tensor([1])
        with (
            patch(f"{_INDEXER}._is_hip", False),
            patch(f"{_INDEXER}.dsa_shards_index_k", return_value=False),
            patch(f"{_INDEXER}.get_is_capture_mode", return_value=False),
            patch(
                f"{_INDEXER}.get_attn_backend",
                return_value=SimpleNamespace(triton_sink_sm89=False),
            ),
        ):
            self.assertFalse(Indexer._should_skip_logits_computation(indexer, batch))

    def test_sm89_sink_decode_graphs_capture_only_the_dense_variant(self):
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
        from sglang.srt.layers.attention.graph_variants import DSA_DENSE

        variants = DeepseekSparseAttnBackend.get_decode_graph_variants
        backend = SimpleNamespace(
            triton_sink_sm89=True, max_context_len=2048, dsa_index_topk=2048
        )
        policy = variants(backend, ForwardMode.DECODE, 1)
        self.assertEqual(policy.capture_labels, (DSA_DENSE,))
        long_batch = SimpleNamespace(seq_lens_cpu=torch.tensor([2048]))
        self.assertEqual(policy.select(long_batch), DSA_DENSE)

        backend.max_context_len = 2049
        with self.assertRaisesRegex(ValueError, "context-length <= index_topk=2048"):
            variants(backend, ForwardMode.DECODE, 1)
        backend.triton_sink_sm89 = False
        self.assertIsNone(variants(backend, ForwardMode.DECODE, 1))

    def test_builds_invalid_topk_rows_for_padded_idle_tokens(self):
        result = _make_eager_idle_topk_result(
            torch.empty((8, 16)),
            index_topk=4,
            return_indices=True,
        )

        self.assertEqual(result.shape, (8, 4))
        self.assertEqual(result.dtype, torch.int32)
        self.assertTrue(torch.all(result == -1))

    def test_returns_none_when_indices_are_not_consumed(self):
        self.assertIsNone(
            _make_eager_idle_topk_result(
                torch.empty((8, 16)),
                index_topk=4,
                return_indices=False,
            )
        )

    def test_eager_idle_short_circuits_before_paged_mqa(self):
        indexer = SimpleNamespace(index_topk=4)
        batch = SimpleNamespace(forward_mode=ForwardMode.IDLE)

        with (
            patch(f"{_INDEXER}._is_cuda", True),
            patch(f"{_INDEXER}.get_is_capture_mode", return_value=False),
            patch(
                f"{_INDEXER}._broadcast_indexer_topk_from_rank0",
                side_effect=lambda result: result,
            ),
            patch(
                f"{_INDEXER}.maybe_capture_indexer_topk",
                side_effect=lambda _layer_id, result: result,
            ),
        ):
            result = Indexer.forward_cuda(
                indexer,
                x=torch.empty((8, 16)),
                q_lora=torch.empty((8, 16)),
                positions=torch.empty((8,), dtype=torch.int64),
                forward_batch=batch,
                layer_id=3,
            )

        self.assertEqual(result.shape, (8, 4))
        self.assertTrue(torch.all(result == -1))


if __name__ == "__main__":
    unittest.main()
