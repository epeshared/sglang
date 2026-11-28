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

    def test_variable_m_across_layers_on_one_rank(self):
        from sglang.srt.eplb.cpu_offload.static_cold_map import (
            ExpertPartition,
            StaticColdMap,
        )

        # Schema v2: rank 1 has m=1 on layer 0 and m=3 on layer 1 (equal rank sum=4).
        cold_map = StaticColdMap(
            8,
            2,
            2,
            (
                (ExpertPartition((0, 1, 2), (3,)), ExpertPartition((6,), (4, 5, 7))),
                (ExpertPartition((1,), (0, 2, 3)), ExpertPartition((7, 4, 5), (6,))),
            ),
            schema_version=2,
        )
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
        e, h, i = 4, 8, 4
        for layer_id, exp_cold, exp_kept in (
            (0, [6.0], [4.0, 5.0, 7.0]),
            (1, [7.0, 4.0, 5.0], [6.0]),
        ):
            base = (torch.arange(4, 8, dtype=torch.bfloat16) + layer_id * 10)[:, None, None]
            layer = SimpleNamespace(
                layer_id=layer_id,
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
                w13_weight=torch.nn.Parameter(
                    base.expand(e, 2 * i, h).clone(), requires_grad=False
                ),
                w2_weight=torch.nn.Parameter(
                    base.expand(e, h, i).clone(), requires_grad=False
                ),
            )
            self.assertTrue(self._run(layer, runtime))
            spec, kw = uploads[-1]
            self.assertEqual(spec.layer_id, layer_id)
            self.assertEqual(spec.num_experts, len(exp_cold))
            self.assertEqual(
                kw["gate_up"][:, 0, 0].tolist(),
                [v + layer_id * 10 for v in exp_cold],
            )
            self.assertEqual(
                layer.w13_weight[:, 0, 0].tolist(),
                [v + layer_id * 10 for v in exp_kept],
            )
            self.assertEqual(layer.w2_weight.shape[0], len(exp_kept))


class _FakePrepruneMoELayer(torch.nn.Module):
    """Minimal FusedMoE double exposing the weight_loader contract."""

    def __init__(self, *, layer_id: int, ep_rank: int, num_local: int, hidden: int, inter: int):
        super().__init__()
        self.layer_id = layer_id
        self.is_draft = False
        self.moe_ep_rank = ep_rank
        self.num_local_experts = num_local
        self.num_fused_shared_experts = 0
        self.use_flashinfer_trtllm_moe = False
        self.hidden_size = hidden
        self.intermediate_size_per_partition = inter
        self.moe_runner_config = SimpleNamespace(
            num_experts=num_local * 2,
            num_local_experts=num_local,
            top_k=2,
            swiglu_limit=7.0,
            activation="silu",
            gemm1_alpha=None,
            is_gated=True,
        )
        self.dispatcher = SimpleNamespace(
            num_experts=num_local * 2, local_expert_mapping=None
        )

    def _weight_loader_expert_ids(self, param, expert_id):
        start = self.moe_ep_rank * self.num_local_experts
        if start <= expert_id < start + self.num_local_experts:
            yield expert_id - start

    def _weight_loader_impl(self, param, loaded_weight, weight_name, shard_id, expert_id):
        expert_data = param.data[expert_id]
        if shard_id == "w1":
            half = expert_data.shape[0] // 2
            expert_data[:half].copy_(loaded_weight)
        elif shard_id == "w3":
            half = expert_data.shape[0] // 2
            expert_data[half:].copy_(loaded_weight)
        elif shard_id == "w2":
            expert_data.copy_(loaded_weight)
        else:
            raise ValueError(f"unexpected shard_id {shard_id}")

    def weight_loader(self, param, loaded_weight, weight_name, shard_id, expert_id):
        for local_id in self._weight_loader_expert_ids(param, expert_id):
            self._weight_loader_impl(param, loaded_weight, weight_name, shard_id, local_id)

    def weight_loader_fused(self, param, loaded_weight, weight_name, shard_id):
        raise AssertionError("fused loader should not be pre-pruned")


class TestBf16PreprunedWeightLoad(unittest.TestCase):
    def _make_runtime(self, cold_map, rank=1):
        uploads = []
        engine = SimpleNamespace(
            init_runtime=lambda: None,
            register_bf16_layer=lambda spec, **kw: uploads.append((spec, kw)),
            has_layer=lambda _: True,
        )
        runtime = SimpleNamespace(
            static_cold_map=cold_map,
            is_active_locally=lambda: True,
            local_rank=rank,
            engine=engine,
            static_cold_luts={},
        )
        return runtime, uploads

    def test_prepruned_load_matches_full_weights_bit_for_bit_and_frees_staging(self):
        import gc
        import weakref

        from sglang.srt.eplb.cpu_offload import static_cold_bf16
        from sglang.srt.eplb.cpu_offload.static_cold_map import (
            ExpertPartition,
            StaticColdMap,
        )

        # Variable m across layers on rank 1 with non-sorted cold/kept order.
        cold_map = StaticColdMap(
            8,
            2,
            2,
            (
                (ExpertPartition((0, 1), (2, 3)), ExpertPartition((6, 4), (7, 5))),
                (ExpertPartition((0, 2, 3), (1,)), ExpertPartition((5,), (4, 6, 7))),
            ),
            schema_version=2,
        )
        runtime, uploads = self._make_runtime(cold_map, rank=1)
        hidden, inter = 8, 4

        gen = torch.Generator().manual_seed(42)
        for layer_id in (0, 1):
            partition = cold_map.layers[layer_id][1]
            full_w13 = torch.randn(
                (8, 2 * inter, hidden), generator=gen, dtype=torch.bfloat16
            )
            full_w2 = torch.randn(
                (8, hidden, inter), generator=gen, dtype=torch.bfloat16
            )
            layer = _FakePrepruneMoELayer(
                layer_id=layer_id, ep_rank=1, num_local=4, hidden=hidden, inter=inter
            )

            with patch(
                "sglang.srt.eplb.cpu_offload.get_cpu_offload_runtime",
                return_value=runtime,
            ):
                created = static_cold_bf16.maybe_create_prepruned_bf16_weights(
                    layer,
                    num_experts=4,
                    hidden_size=hidden,
                    intermediate_size_per_partition=inter,
                    params_dtype=torch.bfloat16,
                    extra_weight_attrs={"weight_loader": layer.weight_loader},
                )
            self.assertTrue(created)
            # GPU weights are created directly at [len(kept), ...], never [num_local, ...].
            self.assertEqual(
                tuple(layer.w13_weight.shape), (len(partition.kept), 2 * inter, hidden)
            )
            self.assertEqual(
                tuple(layer.w2_weight.shape), (len(partition.kept), hidden, inter)
            )
            # CPU staging tensors stay outside module parameters / state_dict.
            self.assertEqual(set(layer.state_dict()), {"w13_weight", "w2_weight"})
            self.assertEqual(layer._static_cold_preprune.cpu_w13_param.device.type, "cpu")
            self.assertEqual(layer._static_cold_preprune.cpu_w2_param.device.type, "cpu")
            w13_ptr_before = layer.w13_weight.data_ptr()
            w2_ptr_before = layer.w2_weight.data_ptr()
            cpu_w13_ref = weakref.ref(layer._static_cold_preprune.cpu_w13_param.data)
            cpu_w2_ref = weakref.ref(layer._static_cold_preprune.cpu_w2_param.data)

            # Simulate DeepSeek stacked expert loader across all 8 global experts.
            for expert_id in range(8):
                gate, up = full_w13[expert_id].chunk(2, dim=0)
                layer.w13_weight.weight_loader(
                    layer.w13_weight,
                    gate,
                    f"model.layers.{layer_id}.mlp.experts.w13_weight",
                    shard_id="w1",
                    expert_id=expert_id,
                )
                layer.w13_weight.weight_loader(
                    layer.w13_weight,
                    up,
                    f"model.layers.{layer_id}.mlp.experts.w13_weight",
                    shard_id="w3",
                    expert_id=expert_id,
                )
                layer.w2_weight.weight_loader(
                    layer.w2_weight,
                    full_w2[expert_id],
                    f"model.layers.{layer_id}.mlp.experts.w2_weight",
                    shard_id="w2",
                    expert_id=expert_id,
                )

            with (
                patch(
                    "sglang.srt.eplb.cpu_offload.get_cpu_offload_runtime",
                    return_value=runtime,
                ),
                patch(
                    "sglang.srt.eplb.cpu_offload.model_load_hook._assert_expert_block_sources_agree"
                ),
            ):
                self.assertTrue(static_cold_bf16.maybe_offload_bf16_static_cold(layer))

            # Zero GPU reallocation during post-load hook.
            self.assertEqual(layer.w13_weight.data_ptr(), w13_ptr_before)
            self.assertEqual(layer.w2_weight.data_ptr(), w2_ptr_before)
            self.assertFalse(hasattr(layer, "_static_cold_preprune"))

            # Bit-for-bit equality for GPU hot weights and CPU cold weights.
            spec, kw = uploads[-1]
            self.assertEqual(spec.num_experts, len(partition.cold))
            expected_gpu_w13 = full_w13[list(partition.kept)]
            expected_gpu_w2 = full_w2[list(partition.kept)]
            expected_cpu_w13 = full_w13[list(partition.cold)]
            expected_cpu_w2 = full_w2[list(partition.cold)]
            self.assertTrue(torch.equal(layer.w13_weight.data, expected_gpu_w13))
            self.assertTrue(torch.equal(layer.w2_weight.data, expected_gpu_w2))
            self.assertTrue(torch.equal(kw["gate_up"], expected_cpu_w13))
            self.assertTrue(torch.equal(kw["down"], expected_cpu_w2))

            # Verify exact LUTs in partition order.
            expected_cold_lut = [-1] * 8
            for idx, e in enumerate(partition.cold):
                expected_cold_lut[e] = idx
            expected_gpu_lut = [-1] * 8
            for idx, e in enumerate(partition.kept):
                expected_gpu_lut[e] = idx
            self.assertEqual(runtime.static_cold_luts[layer_id].tolist(), expected_cold_lut)
            self.assertEqual(
                layer.dispatcher.local_expert_mapping.tolist(), expected_gpu_lut
            )

            # Confirm staging RAM is genuinely collectable (no closure leak).
            uploads.clear()
            del kw, spec
            gc.collect()
            self.assertIsNone(cpu_w13_ref())
            self.assertIsNone(cpu_w2_ref())

            # Reloading after staging release fails loudly.
            with self.assertRaisesRegex(RuntimeError, "already released"):
                layer.w2_weight.weight_loader(
                    layer.w2_weight,
                    full_w2[4],
                    "w2_weight",
                    shard_id="w2",
                    expert_id=4,
                )

    def test_prepruned_skips_when_zero_cold_or_ineligible_or_opt_out(self):
        from sglang.srt.eplb.cpu_offload import static_cold_bf16
        from sglang.srt.eplb.cpu_offload.static_cold_map import (
            ExpertPartition,
            StaticColdMap,
        )

        zero_map = StaticColdMap(
            8, 2, 2, ((ExpertPartition((), (0, 1, 2, 3)), ExpertPartition((), (4, 5, 6, 7))),)
        )
        non_zero_map = StaticColdMap(
            8, 2, 2, ((ExpertPartition((0,), (1, 2, 3)), ExpertPartition((6,), (4, 5, 7))),)
        )
        rt_zero, _ = self._make_runtime(zero_map, rank=1)
        rt_active, _ = self._make_runtime(non_zero_map, rank=1)

        def _call(layer, runtime, *, dtype=torch.bfloat16, loader=None, env=None):
            attrs = {"weight_loader": loader or layer.weight_loader}
            with (
                patch(
                    "sglang.srt.eplb.cpu_offload.get_cpu_offload_runtime",
                    return_value=runtime,
                ),
                patch.dict(os.environ, env or {}, clear=False),
            ):
                return static_cold_bf16.maybe_create_prepruned_bf16_weights(
                    layer,
                    num_experts=4,
                    hidden_size=8,
                    intermediate_size_per_partition=4,
                    params_dtype=dtype,
                    extra_weight_attrs=attrs,
                )

        # m=0 stays untouched.
        layer = _FakePrepruneMoELayer(layer_id=0, ep_rank=1, num_local=4, hidden=8, inter=4)
        self.assertFalse(_call(layer, rt_zero))
        self.assertFalse(hasattr(layer, "_static_cold_preprune"))

        # --no-offload (runtime is None) stays untouched.
        self.assertFalse(_call(layer, None))

        # Non-BF16, fused loader, draft, and env opt-out all decline pre-pruning.
        self.assertFalse(_call(layer, rt_active, dtype=torch.float16))
        self.assertFalse(_call(layer, rt_active, loader=layer.weight_loader_fused))
        self.assertFalse(
            _call(layer, rt_active, env={"CPU_OFFLOAD_PREPRUNE_BF16": "0"})
        )
        layer.is_draft = True
        self.assertFalse(_call(layer, rt_active))

    def test_prepruned_diag_layer_err_retains_reference_and_frees_staging(self):
        from sglang.srt.eplb.cpu_offload import static_cold_bf16
        from sglang.srt.eplb.cpu_offload.static_cold_map import (
            ExpertPartition,
            StaticColdMap,
        )

        cold_map = StaticColdMap(
            8, 2, 2, ((ExpertPartition((0,), (1, 2, 3)), ExpertPartition((6, 4), (5, 7))),)
        )
        runtime, uploads = self._make_runtime(cold_map, rank=1)
        layer = _FakePrepruneMoELayer(layer_id=0, ep_rank=1, num_local=4, hidden=8, inter=4)

        with patch(
            "sglang.srt.eplb.cpu_offload.get_cpu_offload_runtime", return_value=runtime
        ):
            self.assertTrue(
                static_cold_bf16.maybe_create_prepruned_bf16_weights(
                    layer,
                    num_experts=4,
                    hidden_size=8,
                    intermediate_size_per_partition=4,
                    params_dtype=torch.bfloat16,
                    extra_weight_attrs={"weight_loader": layer.weight_loader},
                )
            )
        full_w13 = torch.arange(8 * 8 * 8, dtype=torch.bfloat16).reshape(8, 8, 8)
        full_w2 = torch.arange(8 * 8 * 4, dtype=torch.bfloat16).reshape(8, 8, 4)
        for e in range(8):
            g, u = full_w13[e].chunk(2, dim=0)
            layer.w13_weight.weight_loader(layer.w13_weight, g, "w13_weight", "w1", e)
            layer.w13_weight.weight_loader(layer.w13_weight, u, "w13_weight", "w3", e)
            layer.w2_weight.weight_loader(layer.w2_weight, full_w2[e], "w2_weight", "w2", e)

        with (
            patch(
                "sglang.srt.eplb.cpu_offload.get_cpu_offload_runtime",
                return_value=runtime,
            ),
            patch(
                "sglang.srt.eplb.cpu_offload.model_load_hook._assert_expert_block_sources_agree"
            ),
            patch("sglang.srt.eplb.cpu_offload.layer_hooks.DIAG_LAYER_ERR", True),
        ):
            self.assertTrue(static_cold_bf16.maybe_offload_bf16_static_cold(layer))

        self.assertFalse(hasattr(layer, "_static_cold_preprune"))
        self.assertTrue(
            torch.equal(layer._cpu_offload_cold_reference.gate_up, full_w13[[6, 4]])
        )
        self.assertTrue(
            torch.equal(layer._cpu_offload_cold_reference.down, full_w2[[6, 4]])
        )
        self.assertTrue(torch.equal(uploads[0][1]["gate_up"], full_w13[[6, 4]]))

    def test_unquant_create_weights_hook_preprunes_and_falls_back(self):
        from sglang.srt.eplb.cpu_offload.static_cold_map import (
            ExpertPartition,
            StaticColdMap,
        )
        from sglang.srt.layers.quantization import unquant

        cold_map = StaticColdMap(
            8, 2, 2, ((ExpertPartition((0,), (1, 2, 3)), ExpertPartition((6, 4), (5, 7))),)
        )
        runtime, _ = self._make_runtime(cold_map, rank=1)
        method = unquant.UnquantizedFusedMoEMethod.__new__(
            unquant.UnquantizedFusedMoEMethod
        )

        # 1) Static cold map configured -> UnquantizedFusedMoEMethod.create_weights pre-prunes.
        layer_pre = _FakePrepruneMoELayer(
            layer_id=0, ep_rank=1, num_local=4, hidden=8, inter=4
        )
        with (
            patch(
                "sglang.srt.layers.quantization.unquant._use_xpu_moe_ld_padding",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.quantization.unquant.get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(cpu_offload_static_cold_map="cold.json")
                ),
            ),
            patch(
                "sglang.srt.eplb.cpu_offload.get_cpu_offload_runtime",
                return_value=runtime,
            ),
        ):
            method.create_weights(
                layer=layer_pre,
                num_experts=4,
                hidden_size=8,
                intermediate_size_per_partition=4,
                params_dtype=torch.bfloat16,
                with_bias=False,
                weight_loader=layer_pre.weight_loader,
            )
        self.assertEqual(tuple(layer_pre.w13_weight.shape), (2, 8, 8))
        self.assertEqual(tuple(layer_pre.w2_weight.shape), (2, 8, 4))
        self.assertTrue(hasattr(layer_pre, "_static_cold_preprune"))

        # 2) --no-offload (cpu_offload_static_cold_map is None) -> full [4, ...] weights.
        layer_full = _FakePrepruneMoELayer(
            layer_id=0, ep_rank=1, num_local=4, hidden=8, inter=4
        )
        with (
            patch(
                "sglang.srt.layers.quantization.unquant._use_xpu_moe_ld_padding",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.quantization.unquant.get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(cpu_offload_static_cold_map=None)
                ),
            ),
        ):
            method.create_weights(
                layer=layer_full,
                num_experts=4,
                hidden_size=8,
                intermediate_size_per_partition=4,
                params_dtype=torch.bfloat16,
                with_bias=False,
                weight_loader=layer_full.weight_loader,
            )
        self.assertEqual(tuple(layer_full.w13_weight.shape), (4, 8, 8))
        self.assertEqual(tuple(layer_full.w2_weight.shape), (4, 8, 4))
        self.assertFalse(hasattr(layer_full, "_static_cold_preprune"))
        self.assertEqual(layer_full.w13_weight.weight_loader, layer_full.weight_loader)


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
