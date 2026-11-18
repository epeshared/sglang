"""With top_m > 1 the fast loop must still pick the hottest owned expert, not the M-th."""

import unittest

import torch

from sglang.srt.eplb.cpu_offload.fast_loop import pick_hottest_local_expert


def _pick(counts_list, local_set):
    counts = torch.tensor(counts_list, dtype=torch.float32)
    order = counts.argsort(descending=True).tolist()
    return pick_hottest_local_expert(order, counts, local_set)


class PickHottestLocalExpertTest(unittest.TestCase):
    def test_picks_hottest_owned_not_mth(self):
        counts = [100, 50, 10, 70, 0]
        self.assertEqual(_pick(counts, {1, 2, 3}), 3)

    def test_skips_foreign_hotter_expert(self):
        self.assertEqual(_pick([100, 50, 10], {1, 2}), 1)

    def test_zero_traffic_gives_no_slot(self):
        self.assertEqual(_pick([100, 0, 0], {1, 2}), -1)

    def test_empty_local_set_gives_no_slot(self):
        self.assertEqual(_pick([5, 4, 3], set()), -1)

    def test_returns_python_int(self):
        self.assertIsInstance(_pick([1, 9], {0, 1}), int)


if __name__ == "__main__":
    unittest.main()
