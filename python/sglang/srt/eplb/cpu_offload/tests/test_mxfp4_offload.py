"""验证 DeepSeek-V4.1 MXFP4 专家在动态双环路 CPU offload 下的配置放行、流式导出与协议 v3 打包。"""

from __future__ import annotations

import importlib.util
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.eplb.cpu_offload import model_load_hook, runner_hooks
from sglang.srt.eplb.cpu_offload.config import CpuOffloadConfig
from sglang.srt.eplb.cpu_offload.engine import CpuOffloadEngine, LayerSpec


def _load_mxfp4_protocol_module():
    ext_dir = (
        Path(__file__).resolve().parents[7]
        / "moe-cpu-engine"
        / "ext"
        / "mxfp4_weight_protocol.py"
    )
    spec = importlib.util.spec_from_file_location("mxfp4_weight_protocol", ext_dir)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestDsv41RunnerValidation(unittest.TestCase):
    def setUp(self):
        self.runner = SimpleNamespace(
            server_args=SimpleNamespace(
                enable_cpu_offload_fast_loop=True,
                enable_ep_moe_heto=False,
                cpu_offload_max_spin=50_000_000,
                cpu_offload_max_hits=0,
            ),
            is_draft_worker=False,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    quantization_config={
                        "quant_method": "fp8",
                        "activation_scheme": "dynamic",
                        "weight_block_size": [32, 32],
                        "scale_fmt": "ue8m0",
                        "expert_dtype": "fp4",
                    }
                ),
                hf_text_config=SimpleNamespace(
                    hidden_size=5120,
                    num_experts_per_tok=6,
                    n_routed_experts=384,
                ),
            ),
        )
        from sglang.srt import runtime_context

        self.graphs = SimpleNamespace(
            decode=SimpleNamespace(backend="full", max_bs=64, bs=[1, 8, 64]),
            prefill=SimpleNamespace(backend="disabled"),
        )
        self.ctx = patch.multiple(
            runtime_context,
            get_parallel=lambda: SimpleNamespace(
                pp_size=1, moe_ep_size=8, tp_size=8, tp_rank=3
            ),
            get_exec=lambda: SimpleNamespace(
                moe=SimpleNamespace(moe_a2a_backend="none"),
                graph=SimpleNamespace(cuda_graph_config=self.graphs),
            ),
            get_spec=lambda: SimpleNamespace(speculative_algorithm=None),
        )
        self.ctx.start()
        self.addCleanup(self.ctx.stop)

    def test_dsv41_mxfp4_quant_config_is_accepted(self):
        self.assertTrue(runner_hooks.validate_runner(self.runner))

    def test_standalone_mxfp4_quant_method_is_accepted(self):
        self.runner.model_config.hf_config.quantization_config = {
            "quant_method": "mxfp4"
        }
        self.assertTrue(runner_hooks.validate_runner(self.runner))

    def test_32x32_fp8_without_ue8m0_fp4_experts_is_rejected(self):
        self.runner.model_config.hf_config.quantization_config = {
            "quant_method": "fp8",
            "weight_block_size": [32, 32],
        }
        with self.assertRaisesRegex(ValueError, "MXFP4"):
            runner_hooks.validate_runner(self.runner)

    def test_graph_init_reads_nested_hf_text_config_and_n_routed_experts(self):
        self.runner.model = None
        view = runner_hooks.RunnerView(self.runner)
        assigned: dict[int, int] = {}
        state = SimpleNamespace(
            active=True,
            assign_slot=lambda lid, eid: assigned.__setitem__(lid, eid),
        )
        daemon = SimpleNamespace(_layers={0: object()})
        spec = LayerSpec(
            layer_id=0,
            num_experts=48,
            num_experts_per_tok=6,
            hidden_size=5120,
            intermediate_size=2304,
            expert_id_offset=3 * 48,
        )
        engine = SimpleNamespace(
            initialized=True,
            _daemon=daemon,
            registered_layers=lambda: [0],
            layer_spec=lambda lid: spec,
        )
        rt = SimpleNamespace(
            is_active_locally=lambda: True,
            engine=engine,
            local_cpu_slot=lambda lid: assigned.get(lid, -1),
            registry=SimpleNamespace(local_state=lambda: state),
        )
        captured_init: dict[str, int] = {}
        gctx = SimpleNamespace(
            register_layer_from_daemon=lambda lid, rm, spec=None: True,
            update_slot=lambda lid, slot: None,
        )

        def _fake_init_gctx(**kwargs):
            captured_init.update(kwargs)
            return gctx

        with (
            patch(
                "sglang.srt.eplb.cpu_offload.get_cpu_offload_runtime",
                return_value=rt,
            ),
            patch(
                "sglang.srt.eplb.cpu_offload.cuda_graph_offload.init_cuda_graph_offload",
                side_effect=_fake_init_gctx,
            ),
            patch.object(
                runner_hooks, "get_global_expert_location_metadata", return_value=None
            ),
            patch.object(runner_hooks, "_model_moe_hidden_size", return_value=5120),
        ):
            view._init_cuda_graph_offload()

        self.assertEqual(captured_init["hidden_size"], 5120)
        self.assertEqual(captured_init["topk"], 6)
        # rank 3 在 EP8 (384 专家，每卡 48 专家) 下的块末专家为 (3 + 1) * 48 - 1 = 191
        self.assertEqual(assigned[0], 191)


class TestMarlinPreRepackStreamingHook(unittest.TestCase):
    def _make_fake_mxfp4_layer(
        self,
        *,
        layer_id: int = 2,
        num_local_experts: int = 4,
        moe_ep_rank: int = 1,
        hidden_size: int = 64,
        hidden_alloc: int = 96,
        intermediate: int = 64,
        swiglu_limit: float | None = 10.0,
    ):
        w13 = torch.arange(
            num_local_experts * (2 * intermediate) * (hidden_alloc // 2),
            dtype=torch.uint8,
        ).view(torch.int8).reshape(
            num_local_experts, 2 * intermediate, hidden_alloc // 2
        )
        w2 = torch.arange(
            num_local_experts * hidden_alloc * (intermediate // 2),
            dtype=torch.uint8,
        ).view(torch.int8).reshape(num_local_experts, hidden_alloc, intermediate // 2)
        s13 = torch.full(
            (num_local_experts, 2 * intermediate, hidden_alloc // 32),
            127,
            dtype=torch.uint8,
        ).view(torch.float8_e8m0fnu)
        s2 = torch.full(
            (num_local_experts, hidden_alloc, intermediate // 32),
            126,
            dtype=torch.uint8,
        ).view(torch.float8_e8m0fnu)
        return SimpleNamespace(
            layer_id=layer_id,
            is_draft=False,
            num_fused_shared_experts=0,
            num_local_experts=num_local_experts,
            num_experts=num_local_experts * 8,
            moe_ep_rank=moe_ep_rank,
            top_k=6,
            hidden_size=hidden_alloc,
            hidden_size_unpadded=hidden_size,
            intermediate_size_per_partition=intermediate,
            moe_runner_config=SimpleNamespace(
                layer_id=layer_id, top_k=6, swiglu_limit=swiglu_limit
            ),
            w13_weight=torch.nn.Parameter(w13, requires_grad=False),
            w2_weight=torch.nn.Parameter(w2, requires_grad=False),
            w13_weight_scale_inv=torch.nn.Parameter(s13, requires_grad=False),
            w2_weight_scale_inv=torch.nn.Parameter(s2, requires_grad=False),
        )

    def test_inactive_rank_is_a_zero_copy_noop(self):
        layer = self._make_fake_mxfp4_layer()
        rt = SimpleNamespace(is_active_locally=lambda: False)
        with patch(
            "sglang.srt.eplb.cpu_offload.get_cpu_offload_runtime", return_value=rt
        ):
            ok = model_load_hook.maybe_register_mxfp4_moe_layer_before_marlin(layer)
        self.assertFalse(ok)
        self.assertFalse(getattr(layer, "_cpu_offload_preregistered", False))

    def test_active_rank_streams_unpadded_slices_and_skips_post_marlin_reupload(self):
        layer = self._make_fake_mxfp4_layer(
            layer_id=5,
            num_local_experts=4,
            moe_ep_rank=2,
            hidden_size=64,
            hidden_alloc=96,  # 模拟 create_weights 的 K 维填充
            intermediate=64,
            swiglu_limit=10.0,
        )
        calls: list[dict] = []
        registered_set: set[int] = set()

        class FakeEngine:
            def init_runtime(self):
                pass

            def registered_layers(self):
                return sorted(registered_set)

            def has_layer(self, lid: int) -> bool:
                return lid in registered_set

            def register_mxfp4_layer(self, spec: LayerSpec, **kwargs):
                calls.append({"spec": spec, **kwargs})
                registered_set.add(spec.layer_id)

            def register_layer(self, *args, **kwargs):
                raise AssertionError("预注册过的 MXFP4 层不应再次走 FP8 register_layer")

        cfg = CpuOffloadConfig(enable_cpu_offload_fast_loop=True, cpu_active_ranks=[2])
        rt = SimpleNamespace(
            config=cfg,
            local_rank=2,
            is_active_locally=lambda: True,
            engine=FakeEngine(),
        )

        with (
            patch(
                "sglang.srt.eplb.cpu_offload.get_cpu_offload_runtime", return_value=rt
            ),
            patch.object(
                model_load_hook, "_assert_expert_block_sources_agree"
            ) as check_owner,
        ):
            ok = model_load_hook.maybe_register_mxfp4_moe_layer_before_marlin(layer)
            self.assertTrue(ok)
            self.assertTrue(layer._cpu_offload_preregistered)
            self.assertEqual(len(calls), 1)
            spec = calls[0]["spec"]
            self.assertEqual(spec.layer_id, 5)
            self.assertEqual(spec.num_experts, 4)
            self.assertEqual(spec.num_experts_per_tok, 6)
            self.assertEqual(spec.hidden_size, 64)
            self.assertEqual(spec.intermediate_size, 64)
            self.assertEqual(spec.expert_id_offset, 8)
            self.assertEqual(calls[0]["swiglu_limit"], 10.0)
            self.assertEqual(tuple(calls[0]["gate_up_packed"].shape), (4, 128, 32))
            self.assertEqual(tuple(calls[0]["down_packed"].shape), (4, 64, 32))
            self.assertEqual(tuple(calls[0]["gate_up_scale"].shape), (4, 128, 2))
            self.assertEqual(tuple(calls[0]["down_scale"].shape), (4, 64, 2))
            check_owner.assert_called_once_with(layer, 2, 5)

            # 模拟 Marlin 原地重排把 w13_weight 变形并删除 *_scale_inv
            layer.w13_weight = torch.nn.Parameter(
                torch.zeros(4, 16, 256, dtype=torch.int32), requires_grad=False
            )
            del layer.w13_weight_scale_inv
            del layer.w2_weight_scale_inv

            class FakeModel:
                def modules(self_inner):
                    return [SimpleNamespace(layer_id=5, experts=layer)]

            count = model_load_hook.register_model_moe_layers(FakeModel(), rt)
            self.assertEqual(count, 1)


class TestMxfp4WeightProtocolV3(unittest.TestCase):
    def test_upload_writes_v3_header_and_unlinks_temp_shm_even_on_error(self):
        proto = _load_mxfp4_protocol_module()
        with tempfile.TemporaryDirectory() as tmp:
            prefix = os.path.join(tmp, "shm_test")
            captured: dict = {}

            def _send_request(*, handle, opcode, params):
                shm_file = f"{prefix}.socket0.slot0.layer3.weights"
                self.assertTrue(os.path.exists(shm_file))
                data = Path(shm_file).read_bytes()
                hdr = struct.unpack_from("<IIiiiiiiiiiiiQQQQQQ", data, 0)
                captured["opcode"] = opcode
                captured["params"] = params
                captured["hdr"] = hdr
                captured["total_len"] = len(data)
                return 42

            fake_engine = ModuleType("moe_cpu_engine")
            fake_engine.cpu_client_slot_info = lambda h: {
                "error_code": 0,
                "done_seq": 42,
            }
            fake_engine.cpu_client_send_request = _send_request
            fake_engine.cpu_client_wait_completion = (
                lambda *, handle, expected_seq, timeout_us: 0
            )

            fake_remote_mod = ModuleType("cpu_offload_remote_moe")
            fake_remote_mod._WEIGHT_HDR_FMT = "<IIiiiiiiiiiiiQQQQQQ"
            fake_remote_mod._WEIGHT_MAGIC = 0x57454947
            fake_remote_mod._engine = fake_engine

            remote = SimpleNamespace(
                _handle=1,
                _shm_prefix=prefix,
                _socket_id=0,
                _slot_id=0,
                _weights_loaded=False,
                _cfg=SimpleNamespace(
                    layer_id=3,
                    expert_num=2,
                    num_experts_per_tok=2,
                    hidden_size=64,
                    intermediate_size=32,
                    norm_topk_prob=True,
                    n_group=1,
                    topk_group=1,
                ),
            )
            gu = torch.full((2, 64, 32), 0x21, dtype=torch.uint8)
            dn = torch.full((2, 64, 16), 0x43, dtype=torch.uint8)
            gus = torch.full((2, 64, 2), 127, dtype=torch.uint8)
            dns = torch.full((2, 64, 1), 126, dtype=torch.uint8)

            with patch.dict(
                sys.modules, {"cpu_offload_remote_moe": fake_remote_mod}
            ):
                proto.upload(remote, gu, dn, gus, dns, swiglu_limit=10.0)

            self.assertTrue(remote._weights_loaded)
            self.assertEqual(captured["opcode"], 5)
            hdr = captured["hdr"]
            self.assertEqual(hdr[0], 0x57454947)
            self.assertEqual(hdr[1], 3)  # version = 3
            bits_f32 = struct.unpack("<f", struct.pack("<i", hdr[12]))[0]
            self.assertTrue(math.isclose(bits_f32, 10.0, rel_tol=0.0, abs_tol=1e-6))
            self.assertFalse(
                os.path.exists(f"{prefix}.socket0.slot0.layer3.weights")
            )

            # 异常分支：发送请求报错时，finally 仍必须删除临时 .weights 文件
            remote._weights_loaded = False

            def _boom(**kwargs):
                self.assertTrue(
                    os.path.exists(f"{prefix}.socket0.slot0.layer3.weights")
                )
                raise RuntimeError("模拟守护进程通信异常")

            fake_engine.cpu_client_send_request = _boom
            with (
                patch.dict(
                    sys.modules, {"cpu_offload_remote_moe": fake_remote_mod}
                ),
                self.assertRaisesRegex(RuntimeError, "模拟守护进程通信异常"),
            ):
                proto.upload(remote, gu, dn, gus, dns, swiglu_limit=10.0)
            self.assertFalse(
                os.path.exists(f"{prefix}.socket0.slot0.layer3.weights")
            )


class TestDaemonBackendRegisterMxfp4Layer(unittest.TestCase):
    def test_daemon_backend_registers_mxfp4_layer_without_retaining_host_copy(self):
        from sglang.srt.eplb.cpu_offload.engine_daemon import DaemonBackend

        cfg = CpuOffloadConfig(
            enable_cpu_offload_fast_loop=True,
            cpu_active_ranks=[0, 4],
            cpu_offload_num_workers_per_numa=1,
            cpu_offload_shm_prefix="/dev/shm/unit_mxfp4",
        )
        backend = DaemonBackend(
            cfg,
            host_rank=4,
            world_size=8,
            num_numa_nodes=2,
        )
        backend._initialized = True
        backend._slot_id = 0
        backend._slot_handle = 99
        captured: dict = {}

        class FakeRemoteMOE:
            def __init__(self, **kwargs):
                captured["init"] = kwargs

            def set_mxfp4_weights(self, *args, **kwargs):
                captured["set_args"] = args
                captured["set_kwargs"] = kwargs

            def enable_kernel_path(self):
                captured["kernel_enabled"] = True

        backend._remote_moe_cls = FakeRemoteMOE
        spec = LayerSpec(
            layer_id=7,
            num_experts=48,
            num_experts_per_tok=6,
            hidden_size=64,
            intermediate_size=32,
            expert_id_offset=192,
        )
        gu = torch.zeros((48, 64, 32), dtype=torch.int8)
        dn = torch.zeros((48, 64, 16), dtype=torch.int8)
        gus = torch.zeros((48, 64, 2), dtype=torch.uint8)
        dns = torch.zeros((48, 64, 1), dtype=torch.uint8)

        backend.register_mxfp4_layer(
            spec,
            gate_up_packed=gu,
            down_packed=dn,
            gate_up_scale=gus,
            down_scale=dns,
            swiglu_limit=10.0,
        )
        self.assertIn(7, backend._layers)
        self.assertTrue(captured.get("kernel_enabled"))
        self.assertEqual(captured["set_args"][4], 10.0)
        self.assertNotIn(7, backend._weight_retain)


class TestTimingSkipWeights(unittest.TestCase):
    def _backend(self, host_rank=1):
        from sglang.srt.eplb.cpu_offload.engine_daemon import DaemonBackend

        cfg = CpuOffloadConfig(
            enable_cpu_offload_fast_loop=True,
            cpu_active_ranks=list(range(8)),
            cpu_offload_num_workers_per_numa=5,
            cpu_offload_rank_to_numa_map={r: (0 if r < 5 else 1) for r in range(8)},
            cpu_offload_shm_prefix="/dev/shm/unit_skip",
        )
        backend = DaemonBackend(cfg, host_rank=host_rank, world_size=8, num_numa_nodes=2)
        backend._initialized = True
        backend._slot_id = 1
        backend._slot_handle = 7
        calls = []

        class FakeRemoteMOE:
            def __init__(self, **kwargs):
                self._weights_loaded = False

            def set_mxfp4_weights(self, *args, **kwargs):
                calls.append("set")

            def enable_kernel_path(self):
                calls.append("kernel")

        backend._remote_moe_cls = FakeRemoteMOE
        return backend, calls

    def _register(self, backend):
        spec = LayerSpec(layer_id=3, num_experts=48, num_experts_per_tok=6,
                         hidden_size=64, intermediate_size=32, expert_id_offset=48)
        t = torch.zeros((48, 64, 32), dtype=torch.int8)
        backend.register_mxfp4_layer(spec, gate_up_packed=t, down_packed=t,
                                     gate_up_scale=t, down_scale=t, swiglu_limit=10.0)

    def test_skip_registers_layer_without_upload_on_shared_daemon(self):
        backend, calls = self._backend()
        env = {"CPU_OFFLOAD_FORCE_NO_SLOT": "1", "CPU_OFFLOAD_TIMING_SKIP_WEIGHTS": "1"}
        with patch.dict(os.environ, env):
            self._register(backend)
        self.assertEqual(calls, ["kernel"])
        self.assertTrue(backend._layers[3]._weights_loaded)

    def test_shared_daemon_still_rejected_when_uploading(self):
        backend, calls = self._backend()
        with patch.dict(os.environ, {"CPU_OFFLOAD_TIMING_SKIP_WEIGHTS": ""}):
            with self.assertRaisesRegex(RuntimeError, "不能共享"):
                self._register(backend)
        self.assertEqual(calls, [])

    def test_skip_requires_no_slot(self):
        from sglang.srt.eplb.cpu_offload.config import skip_weight_upload

        env = {"CPU_OFFLOAD_FORCE_NO_SLOT": "", "CPU_OFFLOAD_TIMING_SKIP_WEIGHTS": "1"}
        with patch.dict(os.environ, env):
            with self.assertRaisesRegex(ValueError, "FORCE_NO_SLOT"):
                skip_weight_upload()


if __name__ == "__main__":
    unittest.main()
