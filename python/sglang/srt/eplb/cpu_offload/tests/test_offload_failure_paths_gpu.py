"""Failure paths of the CPU expert offload, exercised through real CUDA graphs.

The daemon is played from Python through a pinned SlotHeader-sized block, so
the real wait kernel, status accumulation and combine kernels run under
capture and replay; only the daemon's compute is replaced.  The fake remote
mirrors the RemoteMOE signatures of the paired moe-cpu-engine build, which
take no trace_events.
"""

from __future__ import annotations

import inspect
import os
import sys
import unittest
from unittest.mock import patch

import torch

from sglang.srt.eplb.cpu_offload import cuda_graph_offload as cgo
from sglang.srt.eplb.cpu_offload import step_trace
from sglang.srt.eplb.cpu_offload.engine import LayerSpec
from sglang.srt.eplb.cpu_offload.step_trace import CpuGpuEvents

H, K, T, LAYER, SLOT = 128, 2, 4, 0, 3
OFF_DONE_SEQ, OFF_ERROR_CODE = 192, 200
IDS = [[3, 0], [2, 1], [0, 1], [3, 2]]  # slot 3 hits tokens 0 and 3
REASON = "remote_moe_trace_events_unsupported"


def _real_remote_moe():
    try:
        import moe_cpu_engine
    except ImportError:
        return None
    sys.path.insert(0, os.path.dirname(moe_cpu_engine.__file__))
    try:
        from cpu_offload_remote_moe import RemoteMOE
    except ImportError:
        return None
    return RemoteMOE


class _GraphRemote:
    """Daemon side of one slot: pinned header plus pinned compact output."""

    _kernel_path_ready = True

    def __init__(self, ctx, *, fail_submit=False, fail_wait=False):
        self.ctx = ctx
        self.fail_submit, self.fail_wait = fail_submit, fail_wait
        self.hdr = torch.zeros(4096, dtype=torch.uint8, pin_memory=True)
        self.expected = torch.ones(1, dtype=torch.int64, device="cuda")
        self.out_host = torch.zeros((ctx.max_hits, H), dtype=torch.bfloat16).pin_memory()

    def answer(self, *, error_code, rows):
        self.hdr.view(torch.int64)[OFF_DONE_SEQ // 8] = 1
        self.hdr[OFF_ERROR_CODE : OFF_ERROR_CODE + 4].view(torch.int32)[0] = error_code
        self.out_host.zero_()
        for i, v in enumerate(rows):
            self.out_host[i].fill_(v)

    def launch_submit(
        self,
        stream_ptr: int,
        input_ptr: int,
        topk_ids_ptr: int,
        topk_weights_ptr: int,
        ntokens: int,
        has_hit_dev: int = 0,
        input_scale_ptr: int = 0,
        input_is_int8: bool = False,
    ) -> None:
        if self.fail_submit:
            raise RuntimeError("submit failed")

    def launch_wait_and_copyout(
        self,
        stream_ptr: int,
        output_ptr: int,
        ntokens: int,
        *,
        max_spins: int = 50_000_000,
        backoff_ns: int = 200,
    ) -> None:
        import moe_cpu_engine

        if self.fail_wait:
            raise RuntimeError("wait failed")
        rc = moe_cpu_engine.cpu_client_cuda_launch_wait_from_dev(
            stream=stream_ptr,
            hdr_dev=self.hdr.data_ptr(),
            expected_seq_dev=self.expected.data_ptr(),
            max_spins=max_spins,
            backoff_ns=backoff_ns,
            status_dev=self.ctx._status_dev,
            check_daemon_error=True,
            has_hit_dev=self.ctx._has_any_hit_buf.data_ptr(),
        )
        assert rc == 0
        out = self.ctx._compact_output_buf
        assert out.data_ptr() == output_ptr
        with torch.cuda.stream(torch.cuda.ExternalStream(stream_ptr)):
            out[:ntokens].copy_(self.out_host[:ntokens], non_blocking=True)


class _SlowSubmitRemote(_GraphRemote):
    """Submit sleeps on the side stream, then sets a marker the main stream can read."""

    SLEEP_CYCLES = 20_000_000  # ~10 ms on an L20; arbitrary, just far longer than the main-stream copy

    def __init__(self, ctx):
        super().__init__(ctx)
        self.marker = torch.zeros(1, dtype=torch.int32, device="cuda")

    def launch_submit(self, stream_ptr: int, *args, **kwargs) -> None:
        with torch.cuda.stream(torch.cuda.ExternalStream(stream_ptr)):
            torch.cuda._sleep(self.SLEEP_CYCLES)
            self.marker.fill_(1)


def _make_ctx(remote_cls=None, **remote_kw):
    ctx = cgo.CudaGraphOffloadContext(hidden_size=H, topk=K, max_tokens=T, max_hits=T)
    assert ctx.initialize()
    ctx._prefetch_enabled = False
    remote = (remote_cls or _GraphRemote)(ctx, **remote_kw)
    ctx.register_layer_from_daemon(LAYER, remote, spec=LayerSpec(LAYER, 4, K, H, H))
    ctx.update_slot(LAYER, SLOT)
    return ctx, remote


class _Layer:
    """Static buffers of one captured MoE layer: begin, local experts, commit."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.ids = torch.tensor(IDS, device="cuda", dtype=torch.int32)
        self.weights = torch.full((T, K), 0.5, device="cuda")
        self.hidden = torch.ones((T, H), device="cuda", dtype=torch.bfloat16)
        self.base = torch.arange(T, device="cuda", dtype=torch.bfloat16)[:, None].expand(T, H).contiguous()
        self.final = torch.zeros((T, H), device="cuda", dtype=torch.bfloat16)

    def forward(self):
        stream = torch.cuda.current_stream().cuda_stream
        res = self.ctx.begin_offload(LAYER, self.hidden, self.ids, self.weights, SLOT, stream)
        self.final.copy_(self.base)
        self.ctx.commit_offload(res, self.final)

    def capture(self):
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            self.forward()
        torch.cuda.current_stream().wait_stream(warmup)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.forward()
        return graph


class _OrderLayer(_Layer):
    """Reads the submit marker where the local experts would start."""

    def __init__(self, ctx, marker):
        super().__init__(ctx)
        self.marker = marker
        self.seen = torch.zeros_like(marker)

    def forward(self):
        stream = torch.cuda.current_stream().cuda_stream
        res = self.ctx.begin_offload(LAYER, self.hidden, self.ids, self.weights, SLOT, stream)
        self.seen.copy_(self.marker)
        self.final.copy_(self.base)
        self.ctx.commit_offload(res, self.final)


def _seen_per_replay(main_waits, replays=3):
    with patch.object(cgo, "_MAIN_WAITS_SUBMIT", main_waits):
        ctx, remote = _make_ctx(remote_cls=_SlowSubmitRemote)
        layer = _OrderLayer(ctx, remote.marker)
        graph = layer.capture()
    seen = []
    for _ in range(replays):
        remote.marker.zero_()
        layer.seen.fill_(-1)
        remote.answer(error_code=0, rows=[0.0, 0.0])
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        seen.append(int(layer.seen.item()))
    return seen


def _trace_on(events):
    no_op = lambda *a, **k: None  # noqa: E731
    return [
        patch.object(cgo, "_STEP_TRACE_ENABLED", True),
        patch.object(step_trace, "begin_cpu_gpu_task", lambda layer_id: events),
        patch.object(step_trace, "record_cpu_business_branches", no_op),
        patch.object(step_trace, "record_visible_wait_start", no_op),
        patch.object(step_trace, "record_visible_wait_end", no_op),
        patch.object(step_trace, "record_wait_status", no_op),
    ]


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA and moe_cpu_engine")
class GraphReplayTests(unittest.TestCase):
    def test_fake_remote_matches_paired_remote_moe(self):
        RemoteMOE = _real_remote_moe()
        if RemoteMOE is None:
            self.skipTest("cpu_offload_remote_moe not importable")
        for name in ("launch_submit", "launch_wait_and_copyout"):
            self.assertEqual(
                inspect.signature(getattr(RemoteMOE, name)),
                inspect.signature(getattr(_GraphRemote, name)),
            )

    def _replay(self, graph, layer, remote, *, error_code):
        remote.answer(error_code=error_code, rows=[10.0, 20.0])
        graph.replay()
        torch.cuda.synchronize()
        return layer.final.float()

    def _check_replays(self, ctx, remote, layer, graph):
        ctx._combine_ok_counter.zero_()
        ctx._combine_fail_counter.zero_()
        ok = self._replay(graph, layer, remote, error_code=0)
        expected = layer.base.float().clone()
        expected[0] += 10.0
        expected[3] += 20.0
        self.assertTrue(torch.equal(ok, expected))
        failed = self._replay(graph, layer, remote, error_code=-5)
        self.assertTrue(torch.equal(failed, layer.base.float()))
        self.assertEqual(int(ctx._status_buf.item()), 3)
        self.assertEqual(
            (int(ctx._combine_ok_counter.item()), int(ctx._combine_fail_counter.item())),
            (1, 1),
        )

    def test_trace_on_with_remote_without_trace_events(self):
        events = CpuGpuEvents(LAYER, *([None] * 8))
        ctx, remote = _make_ctx()
        layer = _Layer(ctx)
        remote.answer(error_code=0, rows=[0.0, 0.0])
        patches = _trace_on(events)
        for p in patches:
            p.start()
        try:
            graph = layer.capture()
        finally:
            for p in patches:
                p.stop()
        self.assertIn(REASON, events.unsupported_reasons)
        self._check_replays(ctx, remote, layer, graph)

    def test_trace_off_replay(self):
        ctx, remote = _make_ctx()
        layer = _Layer(ctx)
        remote.answer(error_code=0, rows=[0.0, 0.0])
        self._check_replays(ctx, remote, layer, layer.capture())

    def test_high_priority_side_stream_replay(self):
        with patch.object(cgo, "_SIDE_STREAM_HIGH_PRIORITY", True):
            ctx, remote = _make_ctx()
        self.assertEqual(ctx._offload_stream.priority, torch.cuda.Stream.priority_range()[1])
        self.assertLess(ctx._offload_stream.priority, 0)
        layer = _Layer(ctx)
        remote.answer(error_code=0, rows=[0.0, 0.0])
        self._check_replays(ctx, remote, layer, layer.capture())

    def test_default_side_stream_priority(self):
        ctx, _ = _make_ctx()
        self.assertEqual(ctx._offload_stream.priority, 0)

    def test_main_waits_submit_orders_local_experts_after_submit(self):
        self.assertEqual(_seen_per_replay(main_waits=True), [1, 1, 1])

    def test_default_main_stream_runs_ahead_of_submit(self):
        # Shows the ordering test can fail: without the wait, the main stream reads the marker first.
        self.assertEqual(_seen_per_replay(main_waits=False), [0, 0, 0])


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA and moe_cpu_engine")
class CaptureFailureTests(unittest.TestCase):
    def _capture_raises(self, pattern, ctx):
        layer = _Layer(ctx)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with self.assertRaisesRegex(RuntimeError, pattern):
            with torch.cuda.graph(graph):
                layer.forward()
        torch.cuda.synchronize()

    def test_wait_failure_aborts_capture(self):
        ctx, _ = _make_ctx(fail_wait=True)
        self._capture_raises("launch_wait_and_copyout failed", ctx)

    def test_submit_failure_aborts_capture(self):
        ctx, _ = _make_ctx(fail_submit=True)
        self._capture_raises("launch_submit failed", ctx)

    def test_status_accumulation_failure_aborts_capture(self):
        import moe_cpu_engine

        ctx, _ = _make_ctx()

        def boom(*a):
            raise RuntimeError("accumulate failed")

        with patch.object(moe_cpu_engine, "cpu_client_cuda_accumulate_wait_status", boom):
            self._capture_raises("wait-status accumulation failed", ctx)

    def test_good_capture_still_works_after_a_failed_one(self):
        bad, _ = _make_ctx(fail_wait=True)
        self._capture_raises("launch_wait_and_copyout failed", bad)
        ctx, remote = _make_ctx()
        layer = _Layer(ctx)
        remote.answer(error_code=0, rows=[0.0, 0.0])
        graph = layer.capture()
        remote.answer(error_code=0, rows=[1.0, 1.0])
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(float(layer.final[0, 0]), 1.0)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA and moe_cpu_engine")
class DaemonBackendGraphTests(unittest.TestCase):
    def test_trace_events_dropped_for_remote_without_them(self):
        from sglang.srt.eplb.cpu_offload.config import CpuOffloadConfig
        from sglang.srt.eplb.cpu_offload.engine_daemon import DaemonBackend

        ctx, remote = _make_ctx()
        cfg = CpuOffloadConfig(
            enable_cpu_offload_fast_loop=True,
            cpu_active_ranks=[0],
            cpu_offload_backend="daemon",
            cpu_offload_daemon_launcher="",
        )
        be = DaemonBackend(cfg, host_rank=0, world_size=1, num_numa_nodes=1)
        be._initialized = True
        be._layers[LAYER] = remote
        be._layer_specs[LAYER] = LayerSpec(LAYER, 4, K, H, H)
        dev = torch.zeros((T, H), device="cuda", dtype=torch.bfloat16)
        ids = torch.tensor(IDS, device="cuda", dtype=torch.int32)
        w = torch.full((T, K), 0.5, device="cuda")
        out = ctx._compact_output_buf
        trace = {"d2h_start": None, "d2h_end": None}
        ctx._has_any_hit_buf.fill_(1)
        remote.answer(error_code=0, rows=[0.0] * T)

        def step():
            s = torch.cuda.current_stream().cuda_stream
            be.launch_submit(
                LAYER, dev_input=dev, dev_topk_ids=ids, dev_topk_weights=w,
                n_tokens=T, cuda_stream=s, trace_events=trace,
            )
            be.launch_wait_and_copyout(
                LAYER, dev_output=out, n_tokens=T, cuda_stream=s, trace_events=trace,
            )

        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            step()
        torch.cuda.current_stream().wait_stream(warmup)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        for v, code, status in ((4.0, 0, 0), (6.0, -5, 3)):
            remote.answer(error_code=code, rows=[v] * T)
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(int(ctx._status_buf.item()), status)
            self.assertTrue(bool((out[:T].float() == v).all()))


if __name__ == "__main__":
    unittest.main()
