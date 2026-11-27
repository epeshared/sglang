"""Static cold-expert offload for raw BF16 MoE layers (Hy4-Flash)."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.eplb.cpu_offload.config import CpuOffloadConfig
from sglang.srt.eplb.cpu_offload.engine import LayerSpec


def _daemon_backend(captured):
    from sglang.srt.eplb.cpu_offload.engine_daemon import DaemonBackend

    cfg = CpuOffloadConfig(
        enable_cpu_offload_fast_loop=True,
        cpu_active_ranks=[0, 4],
        cpu_offload_num_workers_per_numa=1,
        cpu_offload_shm_prefix="/dev/shm/unit_bf16",
    )
    backend = DaemonBackend(cfg, host_rank=4, world_size=8, num_numa_nodes=2)
    backend._initialized = True
    backend._slot_id = 0
    backend._slot_handle = 99

    class FakeRemoteMOE:
        def __init__(self, **kwargs):
            captured["init"] = kwargs
            self._weights_loaded = False

        def set_bf16_weights(self, *args):
            captured["set_args"] = args

        def enable_kernel_path(self):
            captured["kernel_enabled"] = True

    backend._remote_moe_cls = FakeRemoteMOE
    return backend


class TestDaemonBackendRegisterBf16Layer(unittest.TestCase):
    def _spec(self, num_experts):
        return LayerSpec(
            layer_id=5,
            num_experts=num_experts,
            num_experts_per_tok=16,
            hidden_size=64,
            intermediate_size=32,
        )

    def test_uploads_raw_bf16_weights(self):
        captured: dict = {}
        backend = _daemon_backend(captured)
        gate_up = torch.zeros((4, 64, 64), dtype=torch.bfloat16)
        down = torch.zeros((4, 64, 32), dtype=torch.bfloat16)
        backend.register_bf16_layer(
            self._spec(4), gate_up=gate_up, down=down, swiglu_limit=7.0
        )
        self.assertIs(captured["set_args"][0], gate_up)
        self.assertIs(captured["set_args"][1], down)
        self.assertEqual(captured["set_args"][2], 7.0)
        self.assertEqual(captured["init"]["expert_num"], 4)
        self.assertEqual(captured["init"]["num_experts_per_tok"], 16)
        self.assertTrue(captured["kernel_enabled"])
        self.assertIn(5, backend._layers)

    def test_zero_cold_experts_registers_without_upload(self):
        captured: dict = {}
        backend = _daemon_backend(captured)
        empty = torch.zeros((0, 64, 64), dtype=torch.bfloat16)
        backend.register_bf16_layer(
            self._spec(0), gate_up=empty, down=empty, swiglu_limit=7.0
        )
        self.assertNotIn("set_args", captured)
        self.assertTrue(backend._layers[5]._weights_loaded)


def _moe_layer(factor, fused):
    return SimpleNamespace(
        moe_runner_config=SimpleNamespace(routed_scaling_factor=factor),
        should_fuse_routed_scaling_factor_in_topk=fused,
    )


class TestCpuRoutingWeights(unittest.TestCase):
    def test_factor_applied_only_when_runner_scales_inside(self):
        from sglang.srt.eplb.cpu_offload.layer_hooks import _cpu_routing_weights

        w = torch.tensor([[0.25, 0.5]])
        scaled = _cpu_routing_weights(_moe_layer(3.998, False), w)
        self.assertTrue(torch.allclose(scaled, torch.tensor([[0.9995, 1.999]])))
        for layer in (_moe_layer(3.998, True), _moe_layer(None, False), _moe_layer(1.0, False)):
            self.assertIs(_cpu_routing_weights(layer, w), w)


class TestBf16ColdReference(unittest.TestCase):
    def test_dense_reference_matches_hand_computed_expert(self):
        from sglang.srt.eplb.cpu_offload.static_cold_reference import bf16_cold_experts

        # Expert 1: gate row = x0, up row = x1, down = 1 -> silu(min(x0, 2)) * clamp(x1).
        gate_up = torch.zeros((2, 2, 2), dtype=torch.bfloat16)
        gate_up[1, 0, 0] = 1
        gate_up[1, 1, 1] = 1
        down = torch.ones((2, 2, 1), dtype=torch.bfloat16)
        hidden = torch.tensor([[1.0, 3.0], [5.0, -1.0]], dtype=torch.bfloat16)
        ids = torch.tensor([[1, -1], [-1, 1]], dtype=torch.int32)
        weights = torch.tensor([[0.5, 9.0], [9.0, 2.0]])
        ref = SimpleNamespace(gate_up=gate_up, down=down, swiglu_limit=2.0)
        out = bf16_cold_experts(hidden, ref, ids, weights).float()
        silu = torch.nn.functional.silu
        row0 = float(silu(torch.tensor(1.0)) * 2.0 * 0.5)
        row1 = float(silu(torch.tensor(2.0)) * -1.0 * 2.0)
        expected = torch.tensor([[row0, row0], [row1, row1]])
        self.assertTrue(torch.allclose(out, expected, rtol=2e-2), out)


class TestBf16StaticColdHook(unittest.TestCase):
    def _setup(self, cold, kept):
        from sglang.srt.eplb.cpu_offload.static_cold_map import (
            ExpertPartition,
            StaticColdMap,
        )

        e, h, i = 4, 8, 4
        # rank 1 owns global experts 4..7; expert k's weights are all equal to k.
        base = torch.arange(4, 8, dtype=torch.bfloat16)[:, None, None]
        layer = SimpleNamespace(
            layer_id=0,
            is_draft=False,
            num_local_experts=e,
            moe_ep_rank=1,
            num_fused_shared_experts=0,
            hidden_size=h,
            intermediate_size_per_partition=i,
            moe_runner_config=SimpleNamespace(
                top_k=2, swiglu_limit=7.0, activation="silu", gemm1_alpha=None
            ),
            dispatcher=SimpleNamespace(num_experts=8, local_expert_mapping=None),
            w13_weight=torch.nn.Parameter(base.expand(e, 2 * i, h).clone(), requires_grad=False),
            w2_weight=torch.nn.Parameter(base.expand(e, h, i).clone(), requires_grad=False),
        )
        parts = (ExpertPartition((0,), (1, 2, 3)), ExpertPartition(cold, kept))
        cold_map = StaticColdMap(8, 2, 2, (parts,))
        uploads = []
        engine = SimpleNamespace(
            init_runtime=lambda: None,
            register_bf16_layer=lambda spec, **kw: uploads.append((spec, kw)),
            has_layer=lambda _: True,
        )
        runtime = SimpleNamespace(
            static_cold_map=cold_map,
            is_active_locally=lambda: True,
            local_rank=1,
            engine=engine,
            static_cold_luts={},
        )
        return layer, runtime, uploads

    def _run(self, layer, runtime):
        from sglang.srt.eplb.cpu_offload import static_cold_bf16

        with (
            patch("sglang.srt.eplb.cpu_offload.get_cpu_offload_runtime", return_value=runtime),
            patch(
                "sglang.srt.eplb.cpu_offload.model_load_hook._assert_expert_block_sources_agree"
            ),
        ):
            return static_cold_bf16.maybe_offload_bf16_static_cold(layer)

    def test_cold_experts_go_to_cpu_in_map_order_and_gpu_keeps_hot(self):
        layer, runtime, uploads = self._setup(cold=(6, 4), kept=(5, 7))
        self.assertTrue(self._run(layer, runtime))
        spec, kw = uploads[0]
        self.assertEqual((spec.num_experts, spec.num_experts_per_tok, spec.expert_id_offset), (2, 2, 0))
        self.assertEqual(kw["swiglu_limit"], 7.0)
        self.assertEqual(kw["gate_up"][:, 0, 0].tolist(), [6.0, 4.0])
        self.assertEqual(kw["down"].device.type, "cpu")
        self.assertEqual(layer.w13_weight[:, 0, 0].tolist(), [5.0, 7.0])
        self.assertEqual(layer.w2_weight.shape[0], 2)
        cold_lut = runtime.static_cold_luts[0].tolist()
        self.assertEqual(cold_lut, [-1, -1, -1, -1, 1, -1, 0, -1])
        gpu_lut = layer.dispatcher.local_expert_mapping.tolist()
        self.assertEqual(gpu_lut, [-1, -1, -1, -1, -1, 0, -1, 1])
        self.assertTrue(layer._cpu_offload_preregistered)

    def test_layout_mismatch_rejected_before_upload(self):
        layer, runtime, uploads = self._setup(cold=(6,), kept=(4, 5, 7))
        layer.moe_ep_rank = 0
        with self.assertRaisesRegex(ValueError, "冷表不一致"):
            self._run(layer, runtime)
        self.assertEqual(uploads, [])

    def test_unbounded_swiglu_rejected(self):
        layer, runtime, uploads = self._setup(cold=(6,), kept=(4, 5, 7))
        layer.moe_runner_config.swiglu_limit = None
        with self.assertRaisesRegex(ValueError, "swiglu_limit"):
            self._run(layer, runtime)
        self.assertEqual(uploads, [])


class TestBf16Transport(unittest.TestCase):
    def test_int8_activation_paths_rejected(self):
        from sglang.srt.eplb.cpu_offload.runner_hooks import (
            _validate_bf16_static_cold_transport as check,
        )

        with patch.dict(
            os.environ,
            {"CPU_OFFLOAD_RAW_BF16_INT8": "0", "CPU_OFFLOAD_GPU_QUANT": "0", "CPU_OFFLOAD_DIRECT_IN": "0"},
        ):
            check()
        with patch.dict(os.environ, {"CPU_OFFLOAD_RAW_BF16_INT8": "0", "CPU_OFFLOAD_GPU_QUANT": "1"}):
            with self.assertRaisesRegex(ValueError, "GPU_QUANT=0"):
                check()
        env = {"CPU_OFFLOAD_RAW_BF16_INT8": "0", "CPU_OFFLOAD_GPU_QUANT": "0", "CPU_OFFLOAD_DIRECT_IN": "1"}
        with patch.dict(os.environ, env):
            with self.assertRaisesRegex(ValueError, "DIRECT_IN"):
                check()
        os.environ.pop("CPU_OFFLOAD_GPU_QUANT", None)
        with patch.dict(os.environ, {"CPU_OFFLOAD_RAW_BF16_INT8": "0"}, clear=False):
            with self.assertRaisesRegex(ValueError, "GPU_QUANT=0"):
                check()
        with patch.dict(
            os.environ,
            {"CPU_OFFLOAD_RAW_BF16_INT8": "1", "CPU_OFFLOAD_GPU_QUANT": "1", "CPU_OFFLOAD_DIRECT_IN": "1"},
        ):
            check()


if __name__ == "__main__":
    unittest.main()
