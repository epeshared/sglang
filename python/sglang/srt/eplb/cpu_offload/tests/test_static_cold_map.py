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

    def test_prefill_uses_wide_rows_and_restores_decode_rows(self):
        from unittest.mock import patch

        from sglang.srt.eplb.cpu_offload.static_cold_dispatch import (
            begin_static_cold,
            commit_static_cold,
        )

        events = []

        class _Counter:
            def item(self):
                return 0

        class _WideGctx:
            def __init__(self, fail_commit=False):
                self.initialized = True
                self._static_cold_luts = {0: True}
                self.decode_max_tokens = 4
                self.max_tokens = 4
                self.has_wide_rows = True
                self._combine_fail_counter = _Counter()
                self._status_buf = _Counter()
                self.fail_commit = fail_commit

            def select_rows(self, wide):
                events.append(("rows", wide))
                self.max_tokens = 8 if wide else 4

            def begin_offload(self, layer_id, hidden, *a, **kw):
                events.append(("begin", hidden.shape[0], self.max_tokens))
                return {"layer_id": layer_id}

            def commit_offload(self, ctx, out):
                events.append(("commit", out.shape[0]))
                if self.fail_commit:
                    raise RuntimeError("boom")
                return out

        rt = SimpleNamespace(
            static_cold_map=SimpleNamespace(experts_per_rank=4), local_rank=0
        )
        hidden = torch.zeros(10, 2)
        ids = torch.zeros(10, 2, dtype=torch.int32)
        weights = torch.ones(10, 2)
        patches = lambda g: (
            patch(
                "sglang.srt.eplb.cpu_offload.static_cold_dispatch.get_cuda_graph_offload_ctx",
                return_value=g,
            ),
            patch("torch.cuda.current_stream", return_value=SimpleNamespace(cuda_stream=0)),
        )
        gctx = _WideGctx()
        p1, p2 = patches(gctx)
        with p1, p2:
            ctx = begin_static_cold(rt, 0, hidden, ids, weights, capturing=False)
            commit_static_cold(ctx, torch.zeros(10, 2))
        # Chunks follow the wide row count; decode rows come back after the layer.
        self.assertEqual(
            events,
            [("rows", True), ("begin", 8, 8), ("commit", 8), ("begin", 2, 8),
             ("commit", 2), ("rows", False)],
        )
        self.assertEqual(gctx.max_tokens, 4)

        # Within the wide capacity: one request, still restored.
        events.clear()
        p1, p2 = patches(gctx)
        with p1, p2:
            ctx = begin_static_cold(rt, 0, hidden[:6], ids[:6], weights[:6], capturing=False)
            commit_static_cold(ctx, torch.zeros(6, 2))
        self.assertEqual(
            events, [("rows", True), ("begin", 6, 8), ("commit", 6), ("rows", False)]
        )

        # Decode-sized batches never switch rows.
        events.clear()
        p1, p2 = patches(gctx)
        with p1, p2:
            ctx = begin_static_cold(rt, 0, hidden[:3], ids[:3], weights[:3], capturing=False)
            commit_static_cold(ctx, torch.zeros(3, 2))
        self.assertEqual(events, [("begin", 3, 4), ("commit", 3)])

        # A failing commit still restores the decode rows.
        events.clear()
        bad = _WideGctx(fail_commit=True)
        p1, p2 = patches(bad)
        with p1, p2:
            ctx = begin_static_cold(rt, 0, hidden, ids, weights, capturing=False)
            with self.assertRaises(RuntimeError):
                commit_static_cold(ctx, torch.zeros(10, 2))
        self.assertEqual(events[-1], ("rows", False))
        self.assertEqual(bad.max_tokens, 4)

    def test_wide_rows_mirror_decode_buffers(self):
        from sglang.srt.eplb.cpu_offload.cuda_graph_offload import (
            CudaGraphOffloadContext,
        )

        ctx = CudaGraphOffloadContext(hidden_size=3, topk=2, max_tokens=4, max_hits=4)
        ctx._initialized = True
        ctx._cpu_topk_ids_buf = torch.full((4, 2), -1, dtype=torch.int32)
        ctx._cpu_topk_w_buf = torch.zeros(4, 2)
        ctx._cpu_output_buf = torch.zeros(4, 3, dtype=torch.bfloat16)
        ctx._token_mask_f = torch.zeros(4, 1, dtype=torch.bfloat16)
        ctx._token_mask_i_buf = torch.zeros(4, dtype=torch.int32)
        ctx._hit_indices_buf = torch.full((4,), -1, dtype=torch.int32)
        ctx._compact_input_buf = torch.zeros(4, 3, dtype=torch.bfloat16)
        ctx._compact_output_buf = torch.zeros(4, 3, dtype=torch.bfloat16)
        ctx._compact_ids_buf = torch.full((4, 2), -1, dtype=torch.int32)
        ctx._compact_weights_buf = torch.zeros(4, 2)
        narrow_ids = ctx._compact_ids_buf

        ctx.enable_wide_rows(16)
        self.assertEqual((ctx.max_tokens, ctx.max_hits), (4, 4))
        ctx.select_rows(True)
        self.assertEqual((ctx.max_tokens, ctx.max_hits, ctx.decode_max_tokens), (16, 16, 4))
        self.assertEqual(tuple(ctx._cpu_output_buf.shape), (16, 3))
        self.assertEqual(ctx._cpu_output_buf.dtype, torch.bfloat16)
        self.assertEqual(tuple(ctx._compact_ids_buf.shape), (16, 2))
        self.assertTrue(bool((ctx._compact_ids_buf == -1).all()))
        self.assertTrue(bool((ctx._hit_indices_buf == -1).all()))
        self.assertTrue(bool((ctx._compact_weights_buf == 0).all()))
        self.assertIsNone(ctx._slot_weight_buf)
        ctx.select_rows(False)
        self.assertIs(ctx._compact_ids_buf, narrow_ids)
        self.assertEqual((ctx.max_tokens, ctx.max_hits), (4, 4))

        small = CudaGraphOffloadContext(hidden_size=3, topk=2, max_tokens=4, max_hits=4)
        small._initialized = True
        small.enable_wide_rows(4)
        self.assertFalse(small.has_wide_rows)
        small.select_rows(False)
        with self.assertRaises(RuntimeError):
            small.select_rows(True)

    def test_prefill_overlaps_first_chunk_and_checks_fail_once(self):
        from unittest.mock import patch

        from sglang.srt.eplb.cpu_offload.static_cold_dispatch import (
            begin_static_cold,
            commit_static_cold,
        )

        events = []

        class _FakeCounter:
            def __init__(self, value=0):
                self.value = value
                self.reads = 0

            def item(self):
                self.reads += 1
                return self.value

        class _FakeGctx:
            def __init__(self, fail_on_chunk=None):
                self.initialized = True
                self._static_cold_luts = {0: True}
                self.max_tokens = 4
                self.decode_max_tokens = 4
                self.has_wide_rows = False
                self._combine_fail_counter = _FakeCounter(0)
                self._status_buf = _FakeCounter(0)
                self.fail_on_chunk = fail_on_chunk
                self.chunk_idx = 0

            def begin_offload(self, layer_id, hidden, ids, weights, *a, **kw):
                idx = self.chunk_idx
                self.chunk_idx += 1
                events.append(("begin", idx, hidden.shape[0]))
                return {"chunk": idx, "layer_id": layer_id}

            def commit_offload(self, ctx, out):
                events.append(("commit", ctx["chunk"], out.shape[0]))
                if self.fail_on_chunk == ctx["chunk"]:
                    self._combine_fail_counter.value += 1
                out.add_(ctx["chunk"] + 1)
                return out

        rt = SimpleNamespace(
            static_cold_map=SimpleNamespace(experts_per_rank=4), local_rank=0
        )
        hidden = torch.zeros(10, 2)
        ids = torch.zeros(10, 2, dtype=torch.int32)
        weights = torch.ones(10, 2)
        out = torch.zeros(10, 2)

        gctx = _FakeGctx()
        with (
            patch(
                "sglang.srt.eplb.cpu_offload.static_cold_dispatch.get_cuda_graph_offload_ctx",
                return_value=gctx,
            ),
            patch("torch.cuda.current_stream", return_value=SimpleNamespace(cuda_stream=0)),
        ):
            ctx = begin_static_cold(rt, 0, hidden, ids, weights, capturing=False)
            # 第 0 块在 begin 阶段已提前提交，与 GPU 热专家重叠
            self.assertEqual(events, [("begin", 0, 4)])
            self.assertIs(ctx["masked_topk_ids"], ids)
            commit_static_cold(ctx, out)
            self.assertEqual(
                events,
                [
                    ("begin", 0, 4),
                    ("commit", 0, 4),
                    ("begin", 1, 4),
                    ("commit", 1, 4),
                    ("begin", 2, 2),
                    ("commit", 2, 2),
                ],
            )
            # 整层只做 1 次主机同步检查
            self.assertEqual(gctx._combine_fail_counter.reads, 1)
            self.assertEqual(out[:, 0].tolist(), [1, 1, 1, 1, 2, 2, 2, 2, 3, 3])

            # 中间块失败也必须被末尾检查捕获
            bad_gctx = _FakeGctx(fail_on_chunk=1)
        with (
            patch(
                "sglang.srt.eplb.cpu_offload.static_cold_dispatch.get_cuda_graph_offload_ctx",
                return_value=bad_gctx,
            ),
            patch("torch.cuda.current_stream", return_value=SimpleNamespace(cuda_stream=0)),
        ):
            bad_ctx = begin_static_cold(rt, 0, hidden, ids, weights, capturing=False)
            with self.assertRaisesRegex(RuntimeError, "预填充分块等待失败"):
                commit_static_cold(bad_ctx, torch.zeros(10, 2))

    def test_prefill_compact_filters_before_chunking_and_scatters_back(self):
        from unittest.mock import patch

        from sglang.srt.eplb.cpu_offload.static_cold_dispatch import (
            begin_static_cold,
            commit_static_cold,
        )

        # Cold experts: global id 1 -> compact 0, global id 5 -> compact 1; others -1.
        lut = torch.tensor([-1, 0, -1, -1, -1, 1, -1, -1], dtype=torch.int32)
        events = []

        class _Counter:
            def __init__(self, value=0):
                self.value = value

            def item(self):
                return self.value

        class _CompactGctx:
            def __init__(self, wide_cap=4, fail_on_chunk=None):
                self.initialized = True
                self._static_cold_luts = {0: lut}
                self.decode_max_tokens = 2
                self.max_tokens = 2
                self.has_wide_rows = True
                self.wide_cap = wide_cap
                self._combine_fail_counter = _Counter(0)
                self._status_buf = _Counter(0)
                self.fail_on_chunk = fail_on_chunk
                self.chunk_idx = 0

            def select_rows(self, wide):
                self.max_tokens = self.wide_cap if wide else self.decode_max_tokens

            def begin_offload(self, layer_id, hidden, ids, weights, *a, **kw):
                idx = self.chunk_idx
                self.chunk_idx += 1
                events.append(("begin", idx, hidden.shape[0], kw.get("max_hits_override")))
                return {"chunk": idx, "layer_id": layer_id, "h": hidden.clone()}

            def commit_offload(self, ctx, out):
                events.append(("commit", ctx["chunk"], out.shape[0]))
                if self.fail_on_chunk == ctx["chunk"]:
                    self._combine_fail_counter.value += 1
                # Deterministic contribution: 2 * hidden
                out.add_(ctx["h"] * 2.0)
                return out

        rt = SimpleNamespace(
            static_cold_map=SimpleNamespace(experts_per_rank=4), local_rank=0
        )
        # 10 rows (> wide_cap=4), only 3 hit rows (rows 2, 5, 9); includes -1 padding id.
        hidden = torch.arange(20, dtype=torch.bfloat16).reshape(10, 2)
        ids = torch.full((10, 2), 0, dtype=torch.int32)
        ids[0, 1] = -1
        ids[2, 0] = 1
        ids[5, 1] = 5
        ids[9, 0] = 1
        ids[9, 1] = 5
        weights = torch.ones(10, 2)

        gctx = _CompactGctx(wide_cap=4)
        with (
            patch("sglang.srt.eplb.cpu_offload.static_cold_dispatch._PREFILL_COMPACT", True),
            patch(
                "sglang.srt.eplb.cpu_offload.static_cold_dispatch.get_cuda_graph_offload_ctx",
                return_value=gctx,
            ),
            patch("torch.cuda.current_stream", return_value=SimpleNamespace(cuda_stream=0)),
        ):
            # 1) Sparse: 3 hit rows out of 10 -> 1 single overlapped chunk, max_hits_override=3!
            xh = hidden.clone()
            out = torch.ones_like(hidden)
            ctx = begin_static_cold(rt, 0, xh, ids, weights, capturing=False)
            self.assertEqual(events, [("begin", 0, 3, 3)])
            # Simulate Triton hot-expert inplace overwrite between begin and commit.
            xh.fill_(-99)
            commit_static_cold(ctx, out)
            self.assertEqual(events, [("begin", 0, 3, 3), ("commit", 0, 3)])
            self.assertEqual(gctx.max_tokens, 2)
            for r in range(10):
                want = (1 + hidden[r] * 2) if r in (2, 5, 9) else torch.ones(2, dtype=torch.bfloat16)
                self.assertTrue(torch.equal(out[r], want))

            # 2) Zero hits -> 0 chunks submitted, output untouched.
            events.clear()
            ids_zero = torch.zeros((10, 2), dtype=torch.int32)
            out0 = torch.full_like(hidden, 3)
            ctx0 = begin_static_cold(rt, 0, hidden.clone(), ids_zero, weights, capturing=False)
            commit_static_cold(ctx0, out0)
            self.assertEqual(events, [])
            self.assertTrue(torch.equal(out0, torch.full_like(hidden, 3)))

            # 3) Dense (> wide_cap=2): 3 hit rows split as 2 + 1 with exact max_hits_override.
            events.clear()
            gctx2 = _CompactGctx(wide_cap=2)
            with patch(
                "sglang.srt.eplb.cpu_offload.static_cold_dispatch.get_cuda_graph_offload_ctx",
                return_value=gctx2,
            ):
                xh2 = hidden.clone()
                out2 = torch.ones_like(hidden)
                ctx2 = begin_static_cold(rt, 0, xh2, ids, weights, capturing=False)
                self.assertEqual(events, [("begin", 0, 2, 2)])
                xh2.fill_(-99)
                commit_static_cold(ctx2, out2)
                self.assertEqual(
                    events,
                    [("begin", 0, 2, 2), ("commit", 0, 2), ("begin", 1, 1, 1), ("commit", 1, 1)],
                )
                for r in range(10):
                    want = (1 + hidden[r] * 2) if r in (2, 5, 9) else torch.ones(2, dtype=torch.bfloat16)
                    self.assertTrue(torch.equal(out2[r], want))

            # 4) Failure in second compacted chunk is caught at end of layer.
            bad_gctx2 = _CompactGctx(wide_cap=2, fail_on_chunk=1)
            with patch(
                "sglang.srt.eplb.cpu_offload.static_cold_dispatch.get_cuda_graph_offload_ctx",
                return_value=bad_gctx2,
            ):
                bad_ctx2 = begin_static_cold(rt, 0, hidden.clone(), ids, weights, capturing=False)
                with self.assertRaisesRegex(RuntimeError, "预填充分块等待失败"):
                    commit_static_cold(bad_ctx2, torch.zeros_like(hidden))

    def test_static_prefill_rows_defaults_by_precision(self):
        import os
        from unittest.mock import patch

        from sglang.srt.eplb.cpu_offload.runner_hooks import _static_prefill_rows

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_static_prefill_rows(), 1024)
        with patch.dict(os.environ, {"CPU_OFFLOAD_RAW_BF16_INT8": "1"}, clear=True):
            self.assertEqual(_static_prefill_rows(), 3072)
        with patch.dict(
            os.environ,
            {"CPU_OFFLOAD_RAW_BF16_INT8": "1", "CPU_OFFLOAD_STATIC_PREFILL_ROWS": "512"},
            clear=True,
        ):
            self.assertEqual(_static_prefill_rows(), 512)

    def test_triton_prepare_keeps_uncompacted_num_experts_for_config(self):
        from unittest.mock import patch

        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
            _prepare_fused_moe_run,
        )

        align_calls = []

        def fake_align(topk_ids, block_size, num_experts):
            align_calls.append((block_size, num_experts))
            return None, None, None

        for compacted_e in (60, 56, 48, 32):
            hidden = torch.zeros((64, 64), dtype=torch.bfloat16)
            w1 = torch.zeros((compacted_e, 128, 64), dtype=torch.bfloat16)
            w2 = torch.zeros((compacted_e, 64, 64), dtype=torch.bfloat16)
            topk_ids = torch.zeros((64, 16), dtype=torch.int32)
            with (
                patch(
                    "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config.get_moe_configs",
                    return_value=None,
                ),
                patch(
                    "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config.get_exec",
                    return_value=SimpleNamespace(
                        deterministic=SimpleNamespace(enable_deterministic_inference=False)
                    ),
                ),
                patch(
                    "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe.moe_align_block_size",
                    side_effect=fake_align,
                ),
                patch(
                    "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe._moe_support_tma",
                    return_value=False,
                ),
            ):
                align_calls.clear()
                cfg_fixed, *_ = _prepare_fused_moe_run(
                    hidden,
                    w1,
                    w2,
                    topk_ids,
                    use_fp8_w8a8=False,
                    use_int8_w8a8=False,
                    use_int8_w8a16=False,
                    use_int4_w4a16=False,
                    per_channel_quant=False,
                    block_shape=None,
                    config_num_experts=64,
                )
                # M=64 <= config_E=64 stays on the small-M decode tile while
                # alignment still uses the compacted physical expert count.
                self.assertEqual(cfg_fixed["BLOCK_SIZE_M"], 16)
                self.assertEqual(align_calls, [(16, compacted_e)])

                align_calls.clear()
                cfg_unfixed, *_ = _prepare_fused_moe_run(
                    hidden,
                    w1,
                    w2,
                    topk_ids,
                    use_fp8_w8a8=False,
                    use_int8_w8a8=False,
                    use_int8_w8a16=False,
                    use_int4_w4a16=False,
                    per_channel_quant=False,
                    block_shape=None,
                )
                self.assertEqual(cfg_unfixed["BLOCK_SIZE_M"], 64)
                self.assertEqual(align_calls, [(64, compacted_e)])

    def test_hyv4_flash_allows_fake_pd_and_rejects_real_pd(self):
        from sglang.srt.arg_groups.model_overrides.deepseek_v2 import (
            _reject_unsupported_hyv4_flash,
        )

        def _cfg(mode, backend):
            return SimpleNamespace(
                speculative_algorithm=None,
                enable_dp_attention=False,
                attn_dp_size=1,
                dp_size=1,
                ep_join_mode=None,
                moe_a2a_backend="none",
                enable_waterfill=False,
                enable_hierarchical_cache=False,
                enable_hisparse=False,
                enable_two_batch_overlap=False,
                enable_single_batch_overlap=False,
                disaggregation_mode=mode,
                disaggregation_transfer_backend=backend,
            )

        _reject_unsupported_hyv4_flash(_cfg("decode", "fake"))
        with self.assertRaisesRegex(ValueError, "PD disaggregation"):
            _reject_unsupported_hyv4_flash(_cfg("decode", "mooncake"))

    def _example_v2(self):
        return {
            "schema_version": 2,
            "source": "joint:test",
            "num_experts": 8,
            "topk": 2,
            "ep_size": 2,
            "experts_per_rank": 4,
            "num_layers": 3,
            "total_cold_per_rank": 6,
            "cold_per_rank_avg": 2.0,
            "cold_per_rank_min": 1,
            "cold_per_rank_max": 3,
            "layers": [
                {
                    "layer_id": 0,
                    "ranks": {
                        "0": {
                            "cold_global_experts": [0, 1],
                            "kept_global_experts": [2, 3],
                        },
                        "1": {
                            "cold_global_experts": [4, 5],
                            "kept_global_experts": [6, 7],
                        },
                    },
                },
                {
                    "layer_id": 1,
                    "ranks": {
                        "0": {
                            "cold_global_experts": [2],
                            "kept_global_experts": [0, 1, 3],
                        },
                        "1": {
                            "cold_global_experts": [4, 6, 7],
                            "kept_global_experts": [5],
                        },
                    },
                },
                {
                    "layer_id": 2,
                    "ranks": {
                        "0": {
                            "cold_global_experts": [0, 2, 3],
                            "kept_global_experts": [1],
                        },
                        "1": {
                            "cold_global_experts": [5],
                            "kept_global_experts": [4, 6, 7],
                        },
                    },
                },
            ],
        }

    def test_schema_v2_variable_m_loads_and_reorders_layers(self):
        data = self._example_v2()
        data["layers"] = list(reversed(data["layers"]))
        cold_map = self.load(data)
        self.assertEqual(cold_map.schema_version, 2)
        self.assertEqual(cold_map.num_layers, 3)
        self.assertEqual(cold_map.experts_per_rank, 4)
        self.assertEqual(cold_map.total_cold_for_rank(0), 6)
        self.assertEqual(cold_map.total_cold_for_rank(1), 6)
        self.assertEqual(cold_map.layers[1][0].cold, (2,))
        self.assertEqual(cold_map.layers[1][1].cold, (4, 6, 7))
        self.assertEqual(cold_map.layers[2][0].cold, (0, 2, 3))
        self.assertEqual(cold_map.layers[2][1].cold, (5,))

        # Optional summary metadata keys may be omitted cleanly.
        minimal = self._example_v2()
        for key in ("source", "cold_per_rank_avg", "cold_per_rank_min", "cold_per_rank_max"):
            minimal.pop(key)
        loaded_min = self.load(minimal)
        self.assertEqual(loaded_min.schema_version, 2)
        self.assertEqual(loaded_min.total_cold_for_rank(1), 6)

    def test_schema_v2_rejects_unbalanced_or_invalid_partitions(self):
        # 1) Unbalanced rank sums (rank 1 sums to 5 while rank 0 sums to 6).
        bad_balance = self._example_v2()
        bad_balance["layers"][1]["ranks"]["1"] = {
            "cold_global_experts": [4, 6],
            "kept_global_experts": [5, 7],
        }
        with self.assertRaisesRegex(ValueError, "total_cold_per_rank"):
            self.load(bad_balance)

        # 2) m = 0 or kept = 0 on a layer.
        for cold, kept in (([], [0, 1, 2, 3]), ([0, 1, 2, 3], [])):
            bad_bounds = self._example_v2()
            bad_bounds["layers"][0]["ranks"]["0"] = {
                "cold_global_experts": cold,
                "kept_global_experts": kept,
            }
            with self.subTest(cold=cold, kept=kept), self.assertRaises(ValueError):
                self.load(bad_bounds)

        # 3) Duplicate, cross-rank ownership, or bool expert IDs.
        for cold, kept in (
            ([0, 0], [1, 2]),
            ([4, 1], [2, 3]),
            ([True, 1], [2, 3]),
        ):
            bad_ids = self._example_v2()
            bad_ids["layers"][0]["ranks"]["0"] = {
                "cold_global_experts": cold,
                "kept_global_experts": kept,
            }
            with self.subTest(cold=cold), self.assertRaises(ValueError):
                self.load(bad_ids)

        # 4) Summary metadata mismatch.
        for key, bad_val in (
            ("cold_per_rank_min", 2),
            ("cold_per_rank_max", 2),
            ("cold_per_rank_avg", 2.5),
        ):
            bad_meta = self._example_v2()
            bad_meta[key] = bad_val
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load(bad_meta)

        # 5) Invalid schema_version values including bool True.
        for bad_ver in (0, 3, True, "2"):
            bad_sv = self._example_v2()
            bad_sv["schema_version"] = bad_ver
            with self.subTest(schema_version=bad_ver), self.assertRaises(ValueError):
                self.load(bad_sv)
