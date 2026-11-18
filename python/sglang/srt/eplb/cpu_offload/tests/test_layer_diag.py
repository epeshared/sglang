"""Per-layer error diagnostic must accumulate across real CUDA graph replays."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.eplb.cpu_offload import layer_hooks

EMPTY = 0x7FFF


class _Ctx:
    def __init__(self, slot):
        self._cpu_slot_bufs = {3: slot}


def _expected(topk, slot, mixed, masked, full):
    hit = (topk == slot).any(-1)
    f, m, k = full.double()[hit], mixed.double()[hit], masked.double()[hit]
    rel = ((m - f).norm(dim=-1) / f.norm(dim=-1)).max() if hit.any() else torch.tensor(0.0)
    return [float((m - f).pow(2).sum()), float((k - f).pow(2).sum()), float(f.pow(2).sum()),
            float(hit.sum()), float(rel)]


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestLayerDiagGraph(unittest.TestCase):
    def test_accumulates_over_replays_with_dynamic_slot(self):
        dev = "cuda"
        g = torch.Generator(device=dev).manual_seed(0)
        topk = torch.tensor([[1, 5], [2, 7], [5, 0], [3, 4]], device=dev)
        full = torch.randn(4, 16, device=dev, generator=g, dtype=torch.bfloat16)
        mixed = full + 0.01 * torch.randn(4, 16, device=dev, generator=g, dtype=torch.bfloat16)
        masked = full * 0.5
        slot = torch.tensor(EMPTY, device=dev, dtype=torch.int32)
        layer_hooks._diag_acc.clear()
        with patch(
            "sglang.srt.eplb.cpu_offload.cuda_graph_offload.get_cuda_graph_offload_ctx",
            return_value=_Ctx(slot),
        ), self.assertRaises(RuntimeError):
            layer_hooks.record_layer_err(layer_id=3, topk_ids=topk, mixed=mixed, masked=masked, full=full)
        layer_hooks.diag_prepare(3)
        before = layer_hooks._diag_acc[3].data_ptr()
        with patch(
            "sglang.srt.eplb.cpu_offload.cuda_graph_offload.get_cuda_graph_offload_ctx",
            return_value=_Ctx(slot),
        ):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                layer_hooks.record_layer_err(layer_id=3, topk_ids=topk, mixed=mixed, masked=masked, full=full)
            torch.cuda.current_stream().wait_stream(stream)
        self.assertEqual(layer_hooks._diag_acc[3].data_ptr(), before)

        layer_hooks.diag_reset()
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(layer_hooks.diag_readout()[3], [0.0] * 5)

        slot.fill_(5)
        graph.replay()
        graph.replay()
        torch.cuda.synchronize()
        want = _expected(topk, 5, mixed, masked, full)
        got = layer_hooks.diag_readout()[3]
        self.assertEqual(got[3], 4.0)  # two hit rows, two replays
        for i in (0, 1, 2):
            self.assertAlmostEqual(got[i], 2 * want[i], places=6)
        self.assertAlmostEqual(got[4], want[4], places=6)
        self.assertGreater(got[1], 100 * got[0])

        layer_hooks.diag_reset()
        slot.fill_(4)
        graph.replay()
        torch.cuda.synchronize()
        want = _expected(topk, 4, mixed, masked, full)
        got = layer_hooks.diag_readout()[3]
        self.assertEqual(got[3], 1.0)
        self.assertAlmostEqual(got[0], want[0], places=6)


if __name__ == "__main__":
    unittest.main()
