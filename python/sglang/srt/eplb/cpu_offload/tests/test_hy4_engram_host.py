"""Hy4-Flash Engram lookup reading a registered host table must match the device table."""

from __future__ import annotations

import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestHostEngramLookup(unittest.TestCase):
    def test_host_table_matches_device_table_eager_and_in_graph(self):
        from sglang.kernels.ops.embeddings.hy4_flash_engram import (
            hy4_flash_engram_lookup,
        )
        from sglang.srt.arg_groups.engram_config import EngramReplication
        from sglang.srt.layers.engram import _HostTable
        from sglang.srt.models.hunyuan_v4_flash import _HostTensorRef

        torch.manual_seed(0)
        rows, dim, heads, vocab_start, head_start = 4096, 96, 3, 1000, 2
        table = torch.randn(rows, dim, dtype=torch.bfloat16)
        nbytes = rows * dim * 2
        host = _HostTable(EngramReplication.NONE, nbytes, "unit_hy4_engram", None)
        host_weight = host.bytes[:nbytes].view(torch.bfloat16).view(rows, dim)
        host_weight.copy_(table)
        ref = _HostTensorRef(host_weight, host.device_ptr)

        gamma = torch.randn(heads, dim, dtype=torch.bfloat16, device="cuda")
        hashes = torch.randint(
            vocab_start - 5, vocab_start + rows + 5, (64, 8), device="cuda"
        )
        hashes[0, head_start] = -1
        args = dict(head_start=head_start, heads=heads, vocab_start=vocab_start)
        device_out = hy4_flash_engram_lookup(
            hashes, table=table.cuda(), table_scale=None, gamma=gamma, **args
        )
        host_out = hy4_flash_engram_lookup(
            hashes, table=ref, table_scale=None, gamma=gamma, **args
        )
        self.assertTrue(torch.equal(device_out, host_out))
        self.assertEqual(device_out[0, :dim].abs().sum().item(), 0.0)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = hy4_flash_engram_lookup(
                hashes, table=ref, table_scale=None, gamma=gamma, **args
            )
        hashes.copy_(torch.flip(hashes, dims=[0]))
        graph.replay()
        expected = hy4_flash_engram_lookup(
            hashes, table=table.cuda(), table_scale=None, gamma=gamma, **args
        )
        self.assertTrue(torch.equal(graph_out, expected))


if __name__ == "__main__":
    unittest.main()
