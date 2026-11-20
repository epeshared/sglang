import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.srt.arg_groups.arg_utils import add_cli_args_from_dataclass
from sglang.srt.arg_groups.fields.cpu_experts import CpuOffloadFields
from sglang.srt.eplb.cpu_offload.static_cold_map import ExpertPartition, StaticColdMap
from sglang.srt.eplb.cpu_offload.static_cold_weights import compact_gpu_weights


class TestStaticColdMap(unittest.TestCase):
    def example(self, cold):
        return {
            "schema_version": 1,
            "num_experts": 8,
            "topk": 2,
            "ep_size": 2,
            "experts_per_rank": 4,
            "cold_per_rank": 1,
            "kept_per_rank": 3,
            "num_layers": 1,
            "layers": [
                {
                    "layer_id": 0,
                    "ranks": {
                        "0": {
                            "cold_global_experts": [1],
                            "kept_global_experts": [0, 2, 3],
                        },
                        "1": {
                            "cold_global_experts": cold,
                            "kept_global_experts": [4, 5, 7],
                        },
                    },
                }
            ],
        }

    def load(self, data):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cold.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return StaticColdMap.load(str(path))

    def test_cli_defaults_to_disabled(self):
        parser = argparse.ArgumentParser()
        add_cli_args_from_dataclass(parser, CpuOffloadFields)
        self.assertIsNone(parser.parse_args([]).cpu_offload_static_cold_map)
        parsed = parser.parse_args(["--cpu-offload-static-cold-map", "cold.json"])
        self.assertEqual(parsed.cpu_offload_static_cold_map, "cold.json")

    def test_invalid_ownership_and_duplicate(self):
        self.assertEqual(self.load(self.example([6])).layers[0][1].cold, (6,))
        for cold in ([2], [5], [True], [6, 6]):
            with (
                self.subTest(cold=cold),
                self.assertRaisesRegex(ValueError, "专家分配"),
            ):
                self.load(self.example(cold))

    def test_gpu_and_cpu_slots_follow_their_own_order(self):
        dispatcher = SimpleNamespace(num_experts=8, local_expert_mapping=None)
        layer = SimpleNamespace(dispatcher=dispatcher)
        data = torch.arange(8, dtype=torch.uint8).reshape(4, 2)
        scale = torch.nn.Parameter(data.view(torch.float8_e8m0fnu), requires_grad=False)
        partition = ExpertPartition((6, 4), (7, 5))
        lut = compact_gpu_weights(layer, partition, 4, (scale,))

        self.assertEqual(lut.tolist(), [-1, -1, -1, -1, 1, -1, 0, -1])
        self.assertEqual(
            dispatcher.local_expert_mapping.tolist(), [-1, -1, -1, -1, -1, 1, -1, 0]
        )
        self.assertEqual(scale.data.view(torch.uint8).tolist(), [[6, 7], [2, 3]])

    def test_zero_cold_keeps_existing_weights(self):
        dispatcher = SimpleNamespace(num_experts=8, local_expert_mapping=None)
        layer = SimpleNamespace(dispatcher=dispatcher)
        weights = torch.nn.Parameter(torch.ones(4, 2), requires_grad=False)
        before = weights.data_ptr()
        lut = compact_gpu_weights(
            layer, ExpertPartition((), (4, 5, 6, 7)), 4, (weights,)
        )
        self.assertIsNone(dispatcher.local_expert_mapping)
        self.assertEqual(lut.tolist(), [-1] * 8)
        self.assertEqual(weights.data_ptr(), before)
