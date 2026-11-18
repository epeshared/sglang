"""The timing-only hot-expert mask must be inert unless asked, and drop exactly one local expert."""

import os
import unittest
from unittest import mock

import torch

from sglang.srt.eplb.cpu_offload.timing_mask import drop_hottest_local_expert, read_mode


def _ids(rows):
    return torch.tensor(rows, dtype=torch.int32)


class ReadModeTest(unittest.TestCase):
    def test_default_is_off(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(read_mode(), "off")

    def test_rejects_unknown_mode(self):
        with mock.patch.dict(os.environ, {"CPU_OFFLOAD_TIMING_HOT_MASK": "on"}):
            with self.assertRaises(ValueError):
                read_mode()


class DropHottestTest(unittest.TestCase):
    # Rank owns global experts 48..95.
    LO, N = 48, 48

    def _run(self, rows, drop):
        return drop_hottest_local_expert(
            _ids(rows), local_lo=self.LO, num_local=self.N, drop=drop
        )

    def test_select_keeps_every_value(self):
        torch.manual_seed(0)
        ids = torch.randint(-1, 384, (32, 6), dtype=torch.int32)
        out = drop_hottest_local_expert(ids, local_lo=self.LO, num_local=self.N, drop=False)
        self.assertTrue(torch.equal(out, ids))
        self.assertEqual(out.dtype, ids.dtype)

    def test_mask_drops_only_hottest_owned(self):
        # 50 appears 3 times, 60 twice; foreign 7 appears 4 times and must be ignored.
        rows = [[50, 60, 7, -1], [50, 7, 7, 61], [50, 60, 7, 100]]
        out = self._run(rows, drop=True)
        want = _ids([[-1, 60, 7, -1], [-1, 7, 7, 61], [-1, 60, 7, 100]])
        self.assertTrue(torch.equal(out, want))

    def test_no_owned_traffic_is_noop(self):
        rows = [[1, 2, -1], [200, 3, 4]]
        self.assertTrue(torch.equal(self._run(rows, drop=True), _ids(rows)))

    def test_range_edges_are_owned(self):
        lo_edge = self._run([[48, 48, 95]], drop=True)
        hi_edge = self._run([[95, 95, 48]], drop=True)
        self.assertTrue(torch.equal(lo_edge, _ids([[-1, -1, 95]])))
        self.assertTrue(torch.equal(hi_edge, _ids([[-1, -1, 48]])))

    def test_neighbours_outside_range_not_owned(self):
        rows = [[47, 47, 47, 96, 96, 96, 70]]
        self.assertTrue(torch.equal(self._run(rows, drop=True), _ids([[47, 47, 47, 96, 96, 96, -1]])))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class GraphCaptureTest(unittest.TestCase):
    def test_capture_then_replay_with_new_ids(self):
        ids = torch.full((4, 6), -1, dtype=torch.int32, device="cuda")
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            drop_hottest_local_expert(ids, local_lo=48, num_local=48, drop=True)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = drop_hottest_local_expert(ids, local_lo=48, num_local=48, drop=True)
        ids.copy_(_ids([[50, 51, 1, 2, 3, 4]] * 4).cuda())
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out.cpu(), _ids([[-1, 51, 1, 2, 3, 4]] * 4)))


if __name__ == "__main__":
    unittest.main()
