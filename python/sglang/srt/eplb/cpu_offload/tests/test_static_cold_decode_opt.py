"""Unit tests for Wave A static-cold decode wrapper opts, overlap_fn, and Tier 1B KV seeding."""

from __future__ import annotations

import ctypes
import os
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


def _view(ptr: int, n: int, dtype: torch.dtype) -> torch.Tensor:
    ctype_map = {
        torch.int32: ctypes.c_int32,
        torch.int64: ctypes.c_int64,
        torch.float32: ctypes.c_float,
    }
    if n == 0:
        return torch.empty(0, dtype=dtype)
    return torch.frombuffer((ctype_map[dtype] * n).from_address(ptr), dtype=dtype)


class _NewFakeEngine:
    """Mock moe_cpu_engine exposing Wave A fused prepare, folded wait, and 0-hit scatter."""

    def __init__(self):
        self.calls: list[tuple] = []

    def module(self) -> types.ModuleType:
        m = types.ModuleType("moe_cpu_engine")
        m.cpu_client_cuda_fused_prepare_lut = self.fused_prepare_lut
        m.cpu_client_cuda_gather_submit_int8_lut = self.gather_submit_int8_lut
        m.cpu_client_cuda_gather_compact_lut = self.gather_compact_lut
        m.cpu_client_cuda_launch_wait_from_dev = self.launch_wait_from_dev
        m.cpu_client_cuda_accumulate_wait_status = self.accumulate_wait_status
        m.cpu_client_cuda_scatter_add_host_status = self.scatter_add_host_status
        return m

    def fused_prepare_lut(
        self,
        stream,
        topk_ids_dev,
        topk_w_dev,
        cold_lut_dev,
        lut_size,
        expert_count_dev,
        E,
        pair_counter_dev,
        masked_ids_dev,
        row_cold_ids_dev,
        row_cold_w_dev,
        has_hit_dev,
        hit_indices_dev,
        N,
        K,
        max_hits,
        dma_stage_dev=0,
        req_seq_dev=0,
        opcode_hit=0,
        params=(),
        gpu_lut_dev=0,
        out_local_topk_ids_dev=0,
        routed_scaling_factor=1.0,
        out_scaled_weights_dev=0,
        max_hits_override=0,
    ):
        eff_max_hits = min(max_hits, max_hits_override) if max_hits_override > 0 else max_hits
        self.calls.append(
            (
                "fused_prepare_lut",
                {
                    "N": N,
                    "K": K,
                    "max_hits": max_hits,
                    "max_hits_override": max_hits_override,
                    "gpu_lut_dev": gpu_lut_dev,
                    "routed_scaling_factor": routed_scaling_factor,
                },
            )
        )
        ids = _view(topk_ids_dev, N * K, torch.int32).view(N, K).clone()
        ws = _view(topk_w_dev, N * K, torch.float32).view(N, K).clone()
        cold_lut = _view(cold_lut_dev, lut_size, torch.int32)
        gpu_lut = _view(gpu_lut_dev, lut_size, torch.int32) if gpu_lut_dev else None
        out_masked = _view(masked_ids_dev, N * K, torch.int32).view(N, K)
        out_cids = _view(row_cold_ids_dev, N * K, torch.int32).view(N, K)
        out_cw = _view(row_cold_w_dev, N * K, torch.float32).view(N, K)
        hits = []
        for i in range(N):
            cnt = 0
            for k in range(K):
                eid = int(ids[i, k].item())
                cid = int(cold_lut[eid].item()) if 0 <= eid < lut_size else -1
                if cid >= 0:
                    out_masked[i, k] = -1
                    out_cids[i, cnt] = cid
                    out_cw[i, cnt] = float(ws[i, k].item()) * float(routed_scaling_factor)
                    cnt += 1
                else:
                    if gpu_lut is not None:
                        out_masked[i, k] = (
                            int(gpu_lut[eid].item()) if 0 <= eid < lut_size else -1
                        )
                    else:
                        out_masked[i, k] = eid
            for k in range(cnt, K):
                out_cids[i, k] = -1
                out_cw[i, k] = 0.0
            if cnt > 0:
                hits.append(i)
        _view(has_hit_dev, 1, torch.int32).fill_(1 if hits else 0)
        hit_buf = _view(hit_indices_dev, eff_max_hits, torch.int32)
        hit_buf.fill_(-1)
        for j, r in enumerate(hits[:eff_max_hits]):
            hit_buf[j] = r
        return 0

    def gather_submit_int8_lut(self, **kw):
        self.calls.append(("gather_submit_int8_lut", kw))
        return 0

    def gather_compact_lut(self, **kw):
        self.calls.append(("gather_compact_lut", kw))
        return 0

    def launch_wait_from_dev(
        self,
        stream,
        hdr_dev,
        expected_seq_dev,
        max_spins,
        backoff_ns,
        status_dev=0,
        check_daemon_error=True,
        has_hit_dev=0,
        ok_counter_dev=0,
        fail_counter_dev=0,
        wait_status_accum_dev=0,
    ):
        self.calls.append(("launch_wait_from_dev", ok_counter_dev, fail_counter_dev))
        return 0

    def accumulate_wait_status(self, *args, **kw):
        self.calls.append(("accumulate_wait_status", args))
        return 0

    def scatter_add_host_status(
        self,
        stream,
        src,
        dst,
        hit_indices_dev,
        status_dev,
        max_hits,
        H,
        has_hit_dev=0,
    ):
        self.calls.append(
            ("scatter_add_host_status", {"max_hits": max_hits, "has_hit_dev": has_hit_dev})
        )
        return 0


class _LegacyFakeEngine(_NewFakeEngine):
    """Mock legacy moe_cpu_engine without Wave A optional kwargs."""

    def module(self) -> types.ModuleType:
        m = types.ModuleType("moe_cpu_engine")
        m.cpu_client_cuda_fused_prepare_lut = self.legacy_fused_prepare_lut
        m.cpu_client_cuda_gather_compact_lut = self.gather_compact_lut
        m.cpu_client_cuda_launch_wait_from_dev = self.legacy_launch_wait_from_dev
        m.cpu_client_cuda_accumulate_wait_status = self.accumulate_wait_status
        m.cpu_client_cuda_scatter_add_host_status = self.legacy_scatter_add_host_status
        return m

    def legacy_fused_prepare_lut(
        self,
        stream,
        topk_ids_dev,
        topk_w_dev,
        cold_lut_dev,
        lut_size,
        expert_count_dev,
        E,
        pair_counter_dev,
        masked_ids_dev,
        row_cold_ids_dev,
        row_cold_w_dev,
        has_hit_dev,
        hit_indices_dev,
        N,
        K,
        max_hits,
        dma_stage_dev=0,
        req_seq_dev=0,
        opcode_hit=0,
        params=(),
    ):
        return self.fused_prepare_lut(
            stream,
            topk_ids_dev,
            topk_w_dev,
            cold_lut_dev,
            lut_size,
            expert_count_dev,
            E,
            pair_counter_dev,
            masked_ids_dev,
            row_cold_ids_dev,
            row_cold_w_dev,
            has_hit_dev,
            hit_indices_dev,
            N,
            K,
            max_hits,
            dma_stage_dev=dma_stage_dev,
            req_seq_dev=req_seq_dev,
            opcode_hit=opcode_hit,
            params=params,
        )

    def legacy_launch_wait_from_dev(
        self,
        stream,
        hdr_dev,
        expected_seq_dev,
        max_spins,
        backoff_ns,
        status_dev=0,
        check_daemon_error=True,
        has_hit_dev=0,
    ):
        self.calls.append(("legacy_launch_wait_from_dev",))
        return 0

    def legacy_scatter_add_host_status(
        self, stream, src, dst, hit_indices_dev, status_dev, max_hits, H
    ):
        self.calls.append(("legacy_scatter_add_host_status", {"max_hits": max_hits}))
        return 0


class TestOverlapFnAndLocalMappedGuard(unittest.TestCase):
    def test_fused_moe_overlap_fn_order_and_local_mapped_forwarding(self):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        events: list = []

        class _FakeDispatcher:
            def dispatch(self, hidden_states, topk_output, local_mapped=False):
                events.append(("dispatch", local_mapped, topk_output.topk_ids.tolist()))
                return SimpleNamespace(
                    hidden_states=hidden_states,
                    hidden_states_scale=None,
                    topk_output=topk_output,
                    format=SimpleNamespace(is_standard=lambda: True),
                )

            def combine(self, combine_input):
                events.append(("combine",))
                return combine_input

        moe = FusedMoE.__new__(FusedMoE)
        moe.quant_method = SimpleNamespace(
            apply=lambda layer, dispatch_output: (
                events.append(("run_moe_core",)) or dispatch_output.hidden_states.clone()
            )
        )
        moe._cpu_offload_observe = True
        moe._timing_hot_mask_mode = "off"
        moe._dwdp_bound = False
        moe.reduce_results = False
        moe.moe_tp_size = 1
        moe.moe_ep_size = 1
        moe.layer_id = 3
        moe.dispatcher = _FakeDispatcher()

        topk = SimpleNamespace(
            topk_ids=torch.tensor([[4, 5]], dtype=torch.int32),
            topk_weights=torch.tensor([[0.6, 0.4]], dtype=torch.float32),
            _replace=lambda **kw: SimpleNamespace(
                topk_ids=kw.get("topk_ids", torch.tensor([[4, 5]], dtype=torch.int32)),
                topk_weights=torch.tensor([[0.6, 0.4]], dtype=torch.float32),
            ),
        )
        hidden = torch.ones((1, 8), dtype=torch.bfloat16)

        def fake_begin(layer, h, t):
            events.append(("begin_layer",))
            ctx = {"masked_topk_ids": torch.tensor([[0, -1]], dtype=torch.int32), "local_mapped": True}
            return ctx, t._replace(topk_ids=ctx["masked_topk_ids"]), "step3"

        def fake_combine_cpu(ctx, out):
            events.append(("combine_cpu",))
            return out + 1.0

        with (
            patch("sglang.srt.eplb.cpu_offload.layer_hooks.begin_layer", side_effect=fake_begin),
            patch(
                "sglang.srt.eplb.cpu_offload.layer_hooks.dispatch_done",
                side_effect=lambda s, d: events.append(("dispatch_done",)),
            ),
            patch(
                "sglang.srt.eplb.cpu_offload.layer_hooks.compute_done",
                side_effect=lambda s: events.append(("compute_done",)),
            ),
            patch(
                "sglang.srt.eplb.cpu_offload.layer_hooks.combine_cpu",
                side_effect=fake_combine_cpu,
            ),
            patch(
                "sglang.srt.eplb.cpu_offload.layer_hooks.end_layer",
                side_effect=lambda s: events.append(("end_layer",)),
            ),
            patch("sglang.srt.layers.moe.fused_moe_triton.layer.is_allocation_symmetric", return_value=False),
            patch("sglang.srt.layers.moe.fused_moe_triton.layer.get_parallel", return_value=SimpleNamespace(tp_group=None)),
        ):
            out = moe.forward_impl(
                hidden,
                topk,
                overlap_fn=lambda: events.append(("overlap_fn",)),
            )

        self.assertTrue(torch.equal(out, torch.full((1, 8), 2.0, dtype=torch.bfloat16)))
        self.assertEqual(
            events,
            [
                ("begin_layer",),
                ("dispatch", True, [[0, -1]]),
                ("dispatch_done",),
                ("run_moe_core",),
                ("compute_done",),
                ("combine",),
                ("overlap_fn",),
                ("combine_cpu",),
                ("end_layer",),
            ],
        )

        # Non-offload path must still invoke overlap_fn exactly once.
        events.clear()
        moe._cpu_offload_observe = False
        with (
            patch("sglang.srt.layers.moe.fused_moe_triton.layer.is_allocation_symmetric", return_value=False),
            patch("sglang.srt.layers.moe.fused_moe_triton.layer.get_parallel", return_value=SimpleNamespace(tp_group=None)),
        ):
            moe.forward_impl(
                hidden,
                topk,
                overlap_fn=lambda: events.append(("overlap_fn",)),
            )
        self.assertEqual(events.count(("overlap_fn",)), 1)
        self.assertIn(("dispatch", False, [[4, 5]]), events)

    def test_standard_dispatcher_skips_remap_only_when_local_mapped(self):
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        disp = StandardDispatcher.__new__(StandardDispatcher)
        disp.moe_ep_size = 2
        disp.skip_local_expert_mapping = False
        disp.use_aiter_moe_runner = False
        disp.enable_flashinfer_cutlass_moe = False
        disp.local_expert_mapping = torch.tensor([-1, -1, 0, 1], dtype=torch.int32)
        disp.quant_config = {}

        hidden = torch.zeros((2, 4), dtype=torch.bfloat16)
        local_ids = torch.tensor([[0, -1], [1, 0]], dtype=torch.int32)
        global_ids = torch.tensor([[2, 1], [3, 2]], dtype=torch.int32)
        w = torch.ones((2, 2), dtype=torch.float32)

        with (
            patch(
                "sglang.srt.layers.moe.token_dispatcher.standard.should_use_flashinfer_cutlass_moe_fp4_allgather",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.standard._map_topk_ids_to_local_experts",
                wraps=__import__(
                    "sglang.srt.layers.moe.token_dispatcher.standard",
                    fromlist=["_map_topk_ids_to_local_experts"],
                )._map_topk_ids_to_local_experts,
            ) as mock_map,
        ):
            # Per-call local_mapped=True skips _map_topk_ids_to_local_experts.
            out_local = disp.dispatch(
                hidden, StandardTopKOutput(w, local_ids, None), local_mapped=True
            )
            self.assertEqual(mock_map.call_count, 0)
            self.assertTrue(torch.equal(out_local.topk_output.topk_ids, local_ids))

            # Next call with local_mapped=False (e.g. compacted prefill) still remaps!
            out_global = disp.dispatch(
                hidden, StandardTopKOutput(w, global_ids, None), local_mapped=False
            )
            self.assertEqual(mock_map.call_count, 1)
            self.assertEqual(out_global.topk_output.topk_ids.tolist(), [[0, -1], [1, 0]])


class TestStaticColdFusedPrepareAndCommit(unittest.TestCase):
    def _make_gctx(self, max_tokens=64, max_hits=64, H=16, K=4, cold_lut=None, new_rm=True):
        from sglang.srt.eplb.cpu_offload.cuda_graph_offload import (
            CudaGraphOffloadContext,
        )

        ctx = CudaGraphOffloadContext(
            hidden_size=H, topk=K, max_tokens=max_tokens, max_hits=max_hits
        )
        ctx._initialized = True
        ctx._gpu_quant = False
        ctx._metrics_detail = False
        ctx._prefetch_enabled = False
        ctx._offload_stream = None
        ctx._status_buf = torch.zeros(1, dtype=torch.int32)
        ctx._status_dev = int(ctx._status_buf.data_ptr())
        ctx._combine_ok_counter = torch.zeros(1, dtype=torch.int64)
        ctx._combine_fail_counter = torch.zeros(1, dtype=torch.int64)
        ctx._has_any_hit_buf = torch.zeros(1, dtype=torch.int32)
        ctx._hit_indices_buf = torch.full((max_hits,), -1, dtype=torch.int32)
        ctx._cpu_topk_ids_buf = torch.full((max_tokens, K), -1, dtype=torch.int32)
        ctx._cpu_topk_w_buf = torch.zeros((max_tokens, K), dtype=torch.float32)
        ctx._compact_input_buf = torch.zeros((max_hits, H), dtype=torch.bfloat16)
        ctx._compact_output_buf = torch.zeros((max_hits, H), dtype=torch.bfloat16)
        ctx._compact_ids_buf = torch.full((max_hits, K), -1, dtype=torch.int32)
        ctx._compact_weights_buf = torch.zeros((max_hits, K), dtype=torch.float32)
        ctx._cpu_slot_bufs[0] = torch.tensor([0x7FFF], dtype=torch.int32)
        ctx._expert_count_accs[0] = torch.zeros(8, dtype=torch.int64)
        ctx._static_cold_luts[0] = (
            cold_lut
            if cold_lut is not None
            else torch.tensor([-1, -1, -1, -1, 0, -1, 1, -1], dtype=torch.int32)
        )

        rm_calls: list = []
        if new_rm:
            class _NewRM:
                _kernel_path_ready = True

                def launch_submit(self, **kw):
                    rm_calls.append(("launch_submit", kw))

                def launch_wait_and_copyout(
                    self,
                    stream_ptr,
                    output_ptr,
                    ntokens,
                    max_spins=100,
                    direct_out=False,
                    ok_counter_dev=0,
                    fail_counter_dev=0,
                    wait_status_accum=None,
                ):
                    rm_calls.append(
                        (
                            "launch_wait_and_copyout",
                            {
                                "ntokens": ntokens,
                                "ok_counter_dev": ok_counter_dev,
                                "fail_counter_dev": fail_counter_dev,
                            },
                        )
                    )

                def direct_out_src(self):
                    return 0x1000

            rm = _NewRM()
        else:
            class _LegacyRM:
                _kernel_path_ready = True

                def launch_submit(self, **kw):
                    rm_calls.append(("launch_submit", kw))

                def launch_wait_and_copyout(
                    self, stream_ptr, output_ptr, ntokens, max_spins=100, direct_out=False
                ):
                    rm_calls.append(("legacy_wait_and_copyout", {"ntokens": ntokens}))

                def direct_out_src(self):
                    return 0x1000

            rm = _LegacyRM()

        ctx._layers[0] = rm
        return ctx, rm_calls

    def test_decode_clamps_max_hits_fuses_gpu_lut_scale_and_folds_wait(self):
        from sglang.srt.eplb.cpu_offload import cuda_graph_offload as cgo
        from sglang.srt.eplb.cpu_offload.static_cold_dispatch import (
            begin_static_cold,
            commit_static_cold,
        )

        # Rank 1 owns global 4..7: cold = (4->0, 6->1), kept = (5->0, 7->1).
        cold_lut = torch.tensor([-1, -1, -1, -1, 0, -1, 1, -1], dtype=torch.int32)
        gpu_lut = torch.tensor([-1, -1, -1, -1, -1, 0, -1, 1], dtype=torch.int32)
        gctx, rm_calls = self._make_gctx(
            max_tokens=64, max_hits=64, H=16, K=4, cold_lut=cold_lut, new_rm=True
        )
        eng = _NewFakeEngine()
        rt = SimpleNamespace(
            static_cold_map=SimpleNamespace(experts_per_rank=4), local_rank=1
        )
        hidden = torch.ones((1, 16), dtype=torch.bfloat16)
        ids = torch.tensor([[5, 4, 7, 1]], dtype=torch.int32)
        weights = torch.tensor([[0.25, 0.5, 0.125, 0.125]], dtype=torch.float32)

        with (
            patch.dict("sys.modules", {"moe_cpu_engine": eng.module()}),
            patch.object(cgo, "_DMA_SUBMIT", False),
            patch.object(cgo, "_DIRECT_OUT", True),
            patch(
                "sglang.srt.eplb.cpu_offload.static_cold_dispatch.get_cuda_graph_offload_ctx",
                return_value=gctx,
            ),
            patch(
                "torch.cuda.current_stream",
                return_value=SimpleNamespace(cuda_stream=0),
            ),
        ):
            ctx = begin_static_cold(
                rt,
                0,
                hidden,
                ids,
                weights,
                capturing=True,
                gpu_lut=gpu_lut,
                routing_scale=3.998,
            )
            # 1) max_hits clamped to bs=1 (not 64!)
            self.assertEqual(ctx["active_max_hits"], 1)
            prep_call = [c for c in eng.calls if c[0] == "fused_prepare_lut"][0][1]
            self.assertEqual(prep_call["max_hits"], 1)
            self.assertEqual(prep_call["max_hits_override"], 1)
            self.assertEqual(prep_call["gpu_lut_dev"], gpu_lut.data_ptr())
            self.assertAlmostEqual(prep_call["routed_scaling_factor"], 3.998, places=5)
            # 2) masked_topk_ids already local-mapped: 5->0, 4(cold)->-1, 7->1, 1(other rank)->-1
            self.assertTrue(ctx["local_mapped"])
            self.assertEqual(ctx["masked_topk_ids"].tolist(), [[0, -1, 1, -1]])
            # 3) cold weights scaled in-kernel without mutating input weights
            self.assertEqual(gctx._cpu_topk_ids_buf[0].tolist(), [0, -1, -1, -1])
            self.assertAlmostEqual(float(gctx._cpu_topk_w_buf[0, 0].item()), 0.5 * 3.998, places=5)
            self.assertAlmostEqual(float(weights[0, 1].item()), 0.5, places=6)

            # 4) commit_offload folds wait status accum and passes has_hit_dev to scatter_add
            out = torch.zeros((1, 16), dtype=torch.bfloat16)
            commit_static_cold(ctx, out)
            wait_call = [c for c in rm_calls if c[0] == "launch_wait_and_copyout"][0][1]
            self.assertEqual(wait_call["ntokens"], 1)
            self.assertEqual(wait_call["ok_counter_dev"], gctx._combine_ok_counter.data_ptr())
            self.assertEqual(wait_call["fail_counter_dev"], gctx._combine_fail_counter.data_ptr())
            # Separate accumulate_wait_status MUST NOT be called when folded!
            self.assertFalse(any(c[0] == "accumulate_wait_status" for c in eng.calls))
            scatter_call = [c for c in eng.calls if c[0] == "scatter_add_host_status"][0][1]
            self.assertEqual(scatter_call["max_hits"], 1)
            self.assertEqual(scatter_call["has_hit_dev"], gctx._has_any_hit_buf.data_ptr())

    def test_legacy_engine_fallback_scales_in_pytorch_and_keeps_local_mapped_false(self):
        from sglang.srt.eplb.cpu_offload import cuda_graph_offload as cgo
        from sglang.srt.eplb.cpu_offload.static_cold_dispatch import (
            begin_static_cold,
            commit_static_cold,
        )

        cold_lut = torch.tensor([-1, -1, -1, -1, 0, -1, 1, -1], dtype=torch.int32)
        gpu_lut = torch.tensor([-1, -1, -1, -1, -1, 0, -1, 1], dtype=torch.int32)
        gctx, _ = self._make_gctx(
            max_tokens=16, max_hits=16, H=16, K=4, cold_lut=cold_lut, new_rm=False
        )
        eng = _LegacyFakeEngine()
        rt = SimpleNamespace(
            static_cold_map=SimpleNamespace(experts_per_rank=4), local_rank=1
        )
        hidden = torch.ones((2, 16), dtype=torch.bfloat16)
        ids = torch.tensor([[5, 4, 7, 1], [5, 7, -1, -1]], dtype=torch.int32)
        weights = torch.tensor([[0.25, 0.5, 0.1, 0.1], [0.5, 0.5, 0.0, 0.0]], dtype=torch.float32)

        with (
            patch.dict("sys.modules", {"moe_cpu_engine": eng.module()}),
            patch.object(cgo, "_DMA_SUBMIT", False),
            patch.object(cgo, "_DIRECT_OUT", True),
            patch(
                "sglang.srt.eplb.cpu_offload.static_cold_dispatch.get_cuda_graph_offload_ctx",
                return_value=gctx,
            ),
            patch(
                "torch.cuda.current_stream",
                return_value=SimpleNamespace(cuda_stream=0),
            ),
        ):
            ctx = begin_static_cold(
                rt, 0, hidden, ids, weights, capturing=True, gpu_lut=gpu_lut, routing_scale=4.0
            )
            self.assertFalse(ctx["local_mapped"])
            self.assertEqual(ctx["masked_topk_ids"].tolist(), [[5, -1, 7, 1], [5, 7, -1, -1]])
            self.assertAlmostEqual(float(gctx._cpu_topk_w_buf[0, 0].item()), 2.0, places=5)
            commit_static_cold(ctx, torch.zeros((2, 16), dtype=torch.bfloat16))
            self.assertTrue(any(c[0] == "accumulate_wait_status" for c in eng.calls))
            self.assertTrue(any(c[0] == "legacy_scatter_add_host_status" for c in eng.calls))

    def test_compacted_prefill_keeps_local_mapped_false_and_scales_all_chunks(self):
        from sglang.srt.eplb.cpu_offload.static_cold_dispatch import (
            begin_static_cold,
            commit_static_cold,
        )

        lut = torch.tensor([-1, 0, -1, -1], dtype=torch.int32)
        seen_scales: list[float] = []

        class _Counter:
            def item(self):
                return 0

        class _Gctx:
            initialized = True
            decode_max_tokens = 2
            max_tokens = 2
            has_wide_rows = True
            _static_cold_luts = {0: lut}
            _combine_fail_counter = _Counter()
            _status_buf = _Counter()

            def select_rows(self, wide):
                self.max_tokens = 2

            def begin_offload(self, layer_id, hidden, ids, weights, *a, **kw):
                seen_scales.append(kw.get("routing_scale", 1.0))
                self.assert_no_gpu_lut = kw.get("gpu_lut")
                return {"layer_id": layer_id}

            def commit_offload(self, ctx, out):
                return out

        gctx = _Gctx()
        rt = SimpleNamespace(
            static_cold_map=SimpleNamespace(experts_per_rank=2), local_rank=0
        )
        hidden = torch.zeros((6, 4), dtype=torch.bfloat16)
        ids = torch.tensor(
            [[1, 0], [0, 0], [1, 0], [1, 0], [0, 0], [0, 0]], dtype=torch.int32
        )
        weights = torch.ones((6, 2), dtype=torch.float32)
        gpu_lut = torch.tensor([0, -1, -1, -1], dtype=torch.int32)

        with (
            patch("sglang.srt.eplb.cpu_offload.static_cold_dispatch._PREFILL_COMPACT", True),
            patch(
                "sglang.srt.eplb.cpu_offload.static_cold_dispatch.get_cuda_graph_offload_ctx",
                return_value=gctx,
            ),
            patch(
                "torch.cuda.current_stream",
                return_value=SimpleNamespace(cuda_stream=0),
            ),
        ):
            ctx = begin_static_cold(
                rt, 0, hidden, ids, weights, capturing=False, gpu_lut=gpu_lut, routing_scale=3.998
            )
            self.assertFalse(ctx.get("local_mapped", False))
            self.assertIs(ctx["masked_topk_ids"], ids)
            commit_static_cold(ctx, torch.zeros_like(hidden))
        # 3 hit rows split as 2 + 1 chunks: both chunks must receive routing_scale=3.998!
        self.assertEqual(seen_scales, [3.998, 3.998])
        self.assertIsNone(gctx.assert_no_gpu_lut)


class TestRunnerHooksMaxHitsAndRealKvSeed(unittest.TestCase):
    def test_runner_hooks_static_cold_max_hits_covers_large_max_tokens(self):
        from sglang.srt.eplb.cpu_offload import runner_hooks

        captured = {}

        def fake_init_cgo(**kw):
            captured.update(kw)
            return SimpleNamespace(
                enable_wide_rows=lambda rows: None,
                register_layer_from_daemon=lambda *a, **k: True,
            )

        runner = SimpleNamespace(
            server_args=SimpleNamespace(
                cpu_offload_static_cold_map="m12.json",
                enable_cpu_offload_fast_loop=False,
                cpu_offload_max_hits=0,
                cpu_offload_max_spin=100,
            ),
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(num_experts_per_tok=16)
            ),
            model=SimpleNamespace(modules=lambda: []),
        )
        view = runner_hooks.RunnerView.__new__(runner_hooks.RunnerView)
        view.runner = runner
        view.server_args = runner.server_args

        rt = SimpleNamespace(
            is_active_locally=lambda: True,
            static_cold_luts={1: torch.zeros(8, dtype=torch.int32)},
            engine=SimpleNamespace(
                initialized=True,
                registered_layers=lambda: [1],
                layer_spec=lambda lid: None,
                _daemon=SimpleNamespace(_layers={1: object()}),
            ),
        )
        with (
            patch("sglang.srt.eplb.cpu_offload.runner_hooks.decode_graph_capacity", return_value=160),
            patch("sglang.srt.eplb.cpu_offload.runner_hooks._model_moe_hidden_size", return_value=1536),
            patch("sglang.srt.eplb.cpu_offload.get_cpu_offload_runtime", return_value=rt),
            patch(
                "sglang.srt.eplb.cpu_offload.cuda_graph_offload.init_cuda_graph_offload",
                side_effect=fake_init_cgo,
            ),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(tp_rank=0, tp_size=8),
            ),
        ):
            view._init_cuda_graph_offload()
        self.assertEqual(captured["max_tokens"], 160)
        self.assertEqual(captured["max_hits"], 160)

    def test_real_kv_seed_dump_and_fake_pd_exact_contiguous_bucket_roundtrip(self):
        from sglang.srt.disaggregation import decode as disagg_decode
        from sglang.srt.eplb.cpu_offload import runner_hooks

        page_size = 64
        kv_bytes = 656
        idx_bytes = page_size * 132
        n_full_layers = 2
        n_swa_layers = 3
        swa_win = 128

        # Build mock SWAKVPool for dumping 4 sequential docs across 2 length buckets:
        #   - 2 long non-64-aligned docs: prompt_len=288 (256+32 -> 4 full + 1 partial page, rem=32, like 100K!)
        #   - 2 short 64-aligned docs: prompt_len=128 (2 full pages, rem=0, like 1K!)
        full_pages_cap = 32
        swa_slots_cap = 900
        full_kv_bufs = [
            torch.zeros((full_pages_cap * page_size, 1, kv_bytes), dtype=torch.uint8)
            for _ in range(n_full_layers)
        ]
        full_idx_bufs = [
            torch.zeros((full_pages_cap, idx_bytes), dtype=torch.uint8)
            for _ in range(n_full_layers)
        ]
        swa_kv_bufs = [
            torch.zeros((swa_slots_cap, 1, kv_bytes), dtype=torch.uint8)
            for _ in range(n_swa_layers)
        ]
        full_to_swa = torch.zeros((full_pages_cap * page_size,), dtype=torch.int64)
        req_to_token = torch.zeros((8, 512), dtype=torch.int32)

        def populate_doc(ridx, page_start, swa_start, tag, prompt_len):
            slen = prompt_len + 1
            n_pages = (prompt_len + page_size - 1) // page_size
            slots = torch.arange(
                page_start * page_size, page_start * page_size + slen, dtype=torch.int32
            )
            req_to_token[ridx, :slen] = slots
            for p_rel in range(n_pages):
                p_abs = page_start + p_rel
                valid_in_page = min(page_size, prompt_len - p_rel * page_size)
                for l in range(n_full_layers):
                    full_kv_bufs[l][
                        p_abs * page_size : p_abs * page_size + valid_in_page
                    ] = (tag * 10 + p_rel + l) % 250 + 1
                    full_idx_bufs[l][p_abs] = (tag * 20 + p_rel + l) % 250 + 1
            # Prompt tail [prompt_len - swa_win : prompt_len] + decode slot are live in SWA;
            # older positions are evicted (0).
            full_to_swa[slots[: max(0, prompt_len - swa_win)].long()] = 0
            live_len = min(slen, swa_win + 1)
            live_slots = slots[slen - live_len : slen].long()
            swa_targets = torch.arange(swa_start, swa_start + live_len, dtype=torch.int64)
            full_to_swa[live_slots] = swa_targets
            for l in range(n_swa_layers):
                for pos in range(live_len):
                    swa_kv_bufs[l][swa_start + pos] = (tag * 30 + l + (pos % 17)) % 250 + 1

        kv_pool = SimpleNamespace(
            page_size=page_size,
            dtype=torch.float8_e4m3fn,
            full_kv_pool=SimpleNamespace(
                kv_buffer=full_kv_bufs,
                index_key_cache=SimpleNamespace(buffer=full_idx_bufs),
            ),
            swa_kv_pool=SimpleNamespace(kv_buffer=swa_kv_bufs),
            full_to_swa_index_mapping=full_to_swa,
        )
        runner = SimpleNamespace(
            is_draft_worker=False,
            eplb_manager=None,
            tp_rank=0,
            token_to_kv_pool=kv_pool,
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        )

        mode_ext = SimpleNamespace(is_extend=lambda: True, is_decode=lambda: False)
        mode_dec = SimpleNamespace(is_extend=lambda: False, is_decode=lambda: True)

        with tempfile.TemporaryDirectory() as tmpdir:
            seed_file = str(Path(tmpdir) / "seed_fp8_v2.pt")
            runner_hooks._REAL_KV_SEED_DUMPER.reset()
            env = {
                "SGLANG_DUMP_REAL_KV_SEED_PATH": seed_file,
                "SGLANG_DUMP_REAL_KV_SEED_DOCS": "4",
                "SGLANG_DUMP_REAL_KV_SEED_MIN_LEN": "128",
                "SGLANG_DUMP_REAL_KV_SEED_SWA_WINDOW": str(swa_win),
            }
            doc_specs = [
                # (page_start, swa_start, tag, prompt_len, chunks, start_tok, gen_tok)
                (1, 10, 1, 288, (160, 128), 1000, 2001),
                (7, 160, 2, 288, (288,), 3000, 4001),
                (13, 310, 3, 128, (128,), 5000, 6001),
                (17, 460, 4, 128, (128,), 7000, 8001),
            ]
            with patch.dict(os.environ, env, clear=False):
                for p0, s0, tag, plen_tot, chunks, tok0, gen_tok in doc_specs:
                    populate_doc(0, page_start=p0, swa_start=s0, tag=tag, prompt_len=plen_tot)
                    prefix = 0
                    for clen in chunks:
                        fb = SimpleNamespace(
                            forward_mode=mode_ext,
                            req_pool_indices=torch.tensor([0]),
                            extend_seq_lens=torch.tensor([clen]),
                            extend_prefix_lens=torch.tensor([prefix]),
                            input_ids=torch.arange(
                                tok0 + prefix, tok0 + prefix + clen, dtype=torch.int64
                            ),
                        )
                        with runner_hooks.forward_scope(fb):
                            pass
                        runner_hooks.finish_forward(runner)
                        prefix += clen
                    for step_idx, dt in enumerate((gen_tok, gen_tok + 1)):
                        fb = SimpleNamespace(
                            forward_mode=mode_dec,
                            req_pool_indices=torch.tensor([0]),
                            seq_lens=torch.tensor([plen_tot + 1 + step_idx]),
                            input_ids=torch.tensor([dt], dtype=torch.int64),
                        )
                        with runner_hooks.forward_scope(fb):
                            pass
                        runner_hooks.finish_forward(runner)
                self.assertTrue(os.path.exists(seed_file))

            saved = torch.load(seed_file, map_location="cpu", weights_only=True)
            self.assertEqual(saved["schema_version"], 2)
            self.assertEqual(saved["doc_lens"], [288, 288, 128, 128])
            # 288 -> ceil(288/64)=5 pages (4 full + 32 rem); 128 -> 2 pages. Total = 14 pages.
            self.assertEqual(saved["doc_pages"], [5, 5, 2, 2])
            self.assertEqual(tuple(saved["full_kv"].shape), (n_full_layers, 14, page_size, kv_bytes))
            self.assertEqual(tuple(saved["full_index_k"].shape), (n_full_layers, 14, idx_bytes))
            self.assertEqual(tuple(saved["swa_kv"].shape), (n_swa_layers, 4, swa_win, kv_bytes))
            self.assertEqual(tuple(saved["doc_tail_token_ids"].shape), (4, 64))
            # Verify partial tail page of doc 0 (index 4): [:32] non-zero, [32:64] zero-padded.
            self.assertTrue(torch.all(saved["full_kv"][:, 4, :32] > 0))
            self.assertTrue(torch.all(saved["full_kv"][:, 4, 32:] == 0))
            # Verify SWA captured exact prompt tail [prompt_len - swa_win : prompt_len] (delta=0).
            self.assertTrue(
                torch.equal(saved["swa_kv"][0, 0], swa_kv_bufs[0][10 : 10 + swa_win, 0])
            )
            self.assertEqual(int(saved["doc_tail_token_ids"][0, -1].item()), 2001)
            self.assertEqual(int(saved["doc_tail_token_ids"][2, -1].item()), 6001)

            # Verify stale schema_version=1 file is rejected cleanly.
            v1_file = str(Path(tmpdir) / "stale_v1.pt")
            torch.save({**saved, "schema_version": 1}, v1_file)
            disagg_decode._REAL_KV_SEED_CACHE.clear()
            with self.assertRaises(ValueError):
                disagg_decode._load_real_kv_seed(v1_file)

            # Test Fake-PD contiguous zero-shift bucketed scatter onto 5 requests:
            # 3 long (288 -> docs 0, 1, 0) + 2 short (128 -> docs 2, 3).
            dst_full_pages = 40
            dst_swa_slots = 900
            dst_full_kv = [
                torch.zeros((dst_full_pages * page_size, 1, kv_bytes), dtype=torch.uint8)
                for _ in range(n_full_layers)
            ]
            dst_full_idx = [
                torch.zeros((dst_full_pages, idx_bytes), dtype=torch.uint8)
                for _ in range(n_full_layers)
            ]
            dst_swa_kv = [
                torch.zeros((dst_swa_slots, 1, kv_bytes), dtype=torch.uint8)
                for _ in range(n_swa_layers)
            ]
            dst_f2s = torch.full((dst_full_pages * page_size,), -1, dtype=torch.int64)
            dst_req_to_tok = torch.zeros((8, 512), dtype=torch.int32)

            reqs = []
            # (ridx, seq_len, dst_page0, dst_swa0, expected_doc_id, expected_doc_offset)
            specs = [
                (0, 288, 1, 10, 0, 0),
                (1, 288, 7, 150, 1, 5),
                (2, 128, 13, 300, 2, 10),
                (3, 288, 16, 450, 0, 0),
                (4, 128, 22, 600, 3, 12),
            ]
            for ridx, slen, p0, s0, _, _ in specs:
                slots = torch.arange(p0 * page_size, p0 * page_size + slen, dtype=torch.int32)
                dst_req_to_tok[ridx, :slen] = slots
                tail_s = slots[-100:].long()
                dst_f2s[tail_s] = torch.arange(s0, s0 + 100, dtype=torch.int64)
                reqs.append(
                    SimpleNamespace(
                        kv=SimpleNamespace(req_pool_idx=ridx),
                        fill_ids=[0] * slen,
                        output_ids=[99],
                        bootstrap_host=None,
                    )
                )

            reset_calls = []
            engram_hist = torch.zeros((8, 2), dtype=torch.int64)
            rope_buf = torch.zeros((dst_full_pages * page_size, 3), dtype=torch.int32)
            fake_model = SimpleNamespace(
                reset_indexpool_tail_keys=lambda idxs: reset_calls.append(idxs.tolist()),
                model=SimpleNamespace(
                    engram_hasher=SimpleNamespace(
                        max_ngram_size=3,
                        history=engram_hist,
                        _ensure_history=lambda dev: engram_hist,
                    ),
                    rope_store=SimpleNamespace(buffer=rope_buf),
                ),
            )
            dst_kv_pool = SimpleNamespace(
                page_size=page_size,
                dtype=torch.float8_e4m3fn,
                full_kv_pool=SimpleNamespace(
                    kv_buffer=dst_full_kv,
                    index_key_cache=SimpleNamespace(buffer=dst_full_idx),
                ),
                swa_kv_pool=SimpleNamespace(kv_buffer=dst_swa_kv),
                full_to_swa_index_mapping=dst_f2s,
            )
            scheduler = SimpleNamespace(
                token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: dst_kv_pool),
                req_to_token_pool=SimpleNamespace(req_to_token=dst_req_to_tok),
                tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=fake_model)),
                server_args=SimpleNamespace(disaggregation_transfer_backend="fake"),
            )
            new_batch = SimpleNamespace(
                reqs=reqs,
                req_pool_indices=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64),
            )

            disagg_decode._REAL_KV_SEED_CACHE.clear()
            with (
                patch.dict(os.environ, {"SGLANG_FAKE_PD_SEED_KV_PATH": seed_file}, clear=False),
                patch.object(
                    disagg_decode,
                    "pre_alloc_fill_len",
                    side_effect=lambda r: len(r.fill_ids),
                ),
                patch.object(disagg_decode, "_is_fake_transfer", return_value=True),
            ):
                disagg_decode._reset_prebuilt_indexpool_tail_keys(scheduler, new_batch)
                disagg_decode._maybe_seed_fake_pd_prebuilt_batch(scheduler, new_batch)

            self.assertEqual(reset_calls, [[0, 1, 2, 3, 4]])
            self.assertEqual(scheduler._fake_pd_seed_counter, 5)

            # Verify EXACT contiguous page copy (shift == 0) from matched length bucket.
            for idx_req, (ridx, slen, p0, s0, doc_id, doc_off) in enumerate(specs):
                n_full = slen // page_size
                rem = slen % page_size
                for j in range(n_full):
                    src_p = doc_off + j
                    tgt_p = p0 + j
                    for l in range(n_full_layers):
                        self.assertTrue(
                            torch.equal(
                                dst_full_kv[l][tgt_p * page_size : (tgt_p + 1) * page_size, 0],
                                saved["full_kv"][l, src_p],
                            )
                        )
                        self.assertTrue(
                            torch.equal(dst_full_idx[l][tgt_p], saved["full_index_k"][l, src_p])
                        )
                if rem > 0:
                    tail_src_p = doc_off + n_full
                    rem_start = (p0 + n_full) * page_size
                    for l in range(n_full_layers):
                        self.assertTrue(
                            torch.equal(
                                dst_full_kv[l][rem_start : rem_start + rem, 0],
                                saved["full_kv"][l, tail_src_p, :rem],
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                dst_full_idx[l][p0 + n_full],
                                saved["full_index_k"][l, tail_src_p],
                            )
                        )
                for l in range(n_swa_layers):
                    self.assertTrue(
                        torch.equal(
                            dst_swa_kv[l][s0 : s0 + 100, 0],
                            saved["swa_kv"][l, doc_id, swa_win - 100 :],
                        )
                    )
                    self.assertTrue(torch.all(dst_swa_kv[l][0] == 0))
                self.assertEqual(int(rope_buf[p0 * page_size + slen - 1, 0].item()), slen - 1)
                # Exact step-0 continuation token and Engram history matching doc_id tail.
                self.assertEqual(
                    reqs[idx_req].output_ids[-1], int(saved["doc_tail_token_ids"][doc_id, -1].item())
                )
                self.assertEqual(
                    engram_hist[ridx].tolist(),
                    saved["doc_tail_token_ids"][doc_id, -3:-1].tolist(),
                )

    def test_real_kv_seed_dump_non_64_aligned_slen_uses_live_swa_window(self):
        from sglang.srt.eplb.cpu_offload import runner_hooks

        page_size = 64
        kv_bytes = 656
        idx_bytes = page_size * 132
        n_full_layers = 2
        n_swa_layers = 2
        swa_win = 128
        # Non-64-aligned prompt length: 289 prompt + 1 decode = slen 290.
        # n_pages = ceil(289 / 64) = 5 (4 full + 33 rem).
        # Prompt SWA tail covers positions [161, 289); positions [0, 161) are evicted (mapping == 0).
        prompt_len = 289
        slen = prompt_len + 1
        full_pages_cap = 10
        swa_slots_cap = 300

        full_kv_bufs = [
            torch.zeros((full_pages_cap * page_size, 1, kv_bytes), dtype=torch.uint8)
            for _ in range(n_full_layers)
        ]
        full_idx_bufs = [
            torch.zeros((full_pages_cap, idx_bytes), dtype=torch.uint8)
            for _ in range(n_full_layers)
        ]
        swa_kv_bufs = [
            torch.zeros((swa_slots_cap, 1, kv_bytes), dtype=torch.uint8)
            for _ in range(n_swa_layers)
        ]
        full_to_swa = torch.zeros((full_pages_cap * page_size,), dtype=torch.int64)
        req_to_token = torch.zeros((4, 512), dtype=torch.int32)

        slots = torch.arange(page_size, page_size + slen, dtype=torch.int32)
        req_to_token[0, :slen] = slots
        for p_rel in range(5):
            p_abs = 1 + p_rel
            valid_in_page = min(page_size, prompt_len - p_rel * page_size)
            for l in range(n_full_layers):
                full_kv_bufs[l][
                    p_abs * page_size : p_abs * page_size + valid_in_page
                ] = 10 + p_rel + l
                full_idx_bufs[l][p_abs] = 20 + p_rel + l

        # Positions [prompt_len - swa_win : slen] are live in SWA; evicted slots map to 0.
        swa_start = 20
        live_slots = slots[prompt_len - swa_win : slen].long()
        swa_targets = torch.arange(swa_start, swa_start + swa_win + 1, dtype=torch.int64)
        full_to_swa[live_slots] = swa_targets
        expected_swa = torch.zeros((n_swa_layers, swa_win, kv_bytes), dtype=torch.uint8)
        for l in range(n_swa_layers):
            for pos in range(swa_win + 1):
                val = ((l + 1) * 40 + pos) % 250 + 1
                swa_kv_bufs[l][swa_start + pos] = val
                if pos < swa_win:
                    expected_swa[l, pos] = val

        kv_pool = SimpleNamespace(
            page_size=page_size,
            dtype=torch.float8_e4m3fn,
            full_kv_pool=SimpleNamespace(
                kv_buffer=full_kv_bufs,
                index_key_cache=SimpleNamespace(buffer=full_idx_bufs),
            ),
            swa_kv_pool=SimpleNamespace(kv_buffer=swa_kv_bufs),
            full_to_swa_index_mapping=full_to_swa,
        )
        runner = SimpleNamespace(
            is_draft_worker=False,
            eplb_manager=None,
            tp_rank=0,
            token_to_kv_pool=kv_pool,
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        )
        mode_ext = SimpleNamespace(is_extend=lambda: True, is_decode=lambda: False)
        mode_dec = SimpleNamespace(is_extend=lambda: False, is_decode=lambda: True)

        with tempfile.TemporaryDirectory() as tmpdir:
            seed_file = str(Path(tmpdir) / "seed_unaligned.pt")
            runner_hooks._REAL_KV_SEED_DUMPER.reset()
            env = {
                "SGLANG_DUMP_REAL_KV_SEED_PATH": seed_file,
                "SGLANG_DUMP_REAL_KV_SEED_DOCS": "1",
                "SGLANG_DUMP_REAL_KV_SEED_MIN_LEN": "256",
                "SGLANG_DUMP_REAL_KV_SEED_SWA_WINDOW": str(swa_win),
            }
            with patch.dict(os.environ, env, clear=False):
                fb_ext = SimpleNamespace(
                    forward_mode=mode_ext,
                    req_pool_indices=torch.tensor([0]),
                    extend_seq_lens=torch.tensor([prompt_len]),
                    extend_prefix_lens=torch.tensor([0]),
                    input_ids=torch.arange(5000, 5000 + prompt_len, dtype=torch.int64),
                )
                with runner_hooks.forward_scope(fb_ext):
                    pass
                runner_hooks.finish_forward(runner)

                fb_dec = SimpleNamespace(
                    forward_mode=mode_dec,
                    req_pool_indices=torch.tensor([0]),
                    seq_lens=torch.tensor([slen]),
                    input_ids=torch.tensor([9999], dtype=torch.int64),
                )
                with runner_hooks.forward_scope(fb_dec):
                    pass
                runner_hooks.finish_forward(runner)

            saved = torch.load(seed_file, map_location="cpu", weights_only=True)
            self.assertEqual(saved["schema_version"], 2)
            self.assertEqual(saved["doc_lens"], [prompt_len])
            self.assertEqual(saved["doc_pages"], [5])
            self.assertEqual(saved["swa_window"], swa_win)
            # Partial tail page (index 4): [:33] real bytes, [33:64] zeros.
            self.assertTrue(torch.all(saved["full_kv"][:, 4, :33] > 0))
            self.assertTrue(torch.all(saved["full_kv"][:, 4, 33:] == 0))
            # Captured SWA matches exact prompt tail [161, 289) with zero evicted rows.
            self.assertTrue(torch.equal(saved["swa_kv"][:, 0], expected_swa))
            self.assertTrue(torch.all(saved["swa_kv"] > 0))


if __name__ == "__main__":
    unittest.main()
