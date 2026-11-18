"""Graph offload must not silently drop the CPU expert contribution.

A failed submit, wait, status accumulation or scatter at capture time raises
instead of capturing a graph that never adds the CPU rows; a RemoteMOE build
without per-phase trace hooks is recorded in the trace instead of raising;
a max_hits below max_tokens is refused unless explicitly opted in.
"""

from __future__ import annotations

import contextlib
import io
import os
import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.eplb.cpu_offload import cuda_graph_offload as cgo
from sglang.srt.eplb.cpu_offload.step_trace import CpuGpuEvents
from sglang.srt.eplb.cpu_offload.tests.test_fused_prepare import (
    LAYER,
    MH,
    H,
    T,
    _FakeEngine,
    _inputs,
    _make_ctx,
)


def _events() -> CpuGpuEvents:
    return CpuGpuEvents(LAYER, *([None] * 8))


class TraceKwargsTests(unittest.TestCase):
    def test_method_without_trace_events_is_recorded_not_passed(self):
        def launch(stream_ptr, ntokens, has_hit_dev=0):
            pass

        ev = _events()
        self.assertEqual(cgo._remote_trace_kwargs(launch, ev, {"a": 1}), {})
        self.assertEqual(ev.unsupported_reasons, ["remote_moe_trace_events_unsupported"])

    def test_method_with_trace_events_gets_them(self):
        def named(stream_ptr, *, trace_events=None):
            pass

        def var_kw(**kw):
            pass

        for fn in (named, var_kw):
            ev = _events()
            self.assertEqual(
                cgo._remote_trace_kwargs(fn, ev, {"a": 1}), {"trace_events": {"a": 1}}
            )
            self.assertEqual(ev.unsupported_reasons, [])

    def test_no_events_passes_nothing(self):
        self.assertEqual(cgo._remote_trace_kwargs(lambda: None, None, {}), {})


class HitCapacityTests(unittest.TestCase):
    def test_enough_hits_is_accepted(self):
        cgo._check_hit_capacity(max_tokens=32, max_hits=32)
        cgo._check_hit_capacity(max_tokens=32, max_hits=128)

    def test_too_few_hits_is_refused(self):
        with patch.dict(os.environ, {"CPU_OFFLOAD_ALLOW_HIT_DROP": "0"}):
            with self.assertRaisesRegex(ValueError, "max_hits=128 < max_tokens=256"):
                cgo._check_hit_capacity(max_tokens=256, max_hits=128)

    def test_opt_in_allows_drops(self):
        with patch.dict(os.environ, {"CPU_OFFLOAD_ALLOW_HIT_DROP": "1"}):
            cgo._check_hit_capacity(max_tokens=256, max_hits=128)

    def test_init_entry_checks_before_initialize(self):
        with (
            patch.dict(os.environ, {"CPU_OFFLOAD_ALLOW_HIT_DROP": "0"}),
            patch.object(cgo, "_ctx", None),
            patch.object(cgo.CudaGraphOffloadContext, "initialize") as init,
        ):
            with self.assertRaises(ValueError):
                cgo.init_cuda_graph_offload(hidden_size=H, topk=8, max_tokens=256)
            init.assert_not_called()


class _Raise:
    def __init__(self, name):
        self.name = name

    def __call__(self, *a, **kw):
        raise RuntimeError(f"boom from {self.name}")


class _WaitRemoteMOE:
    _kernel_path_ready = True

    def __init__(self, wait_fails: bool):
        self.wait_fails = wait_fails

    def launch_wait_and_copyout(self, stream_ptr, output_ptr, ntokens, *, max_spins):
        if self.wait_fails:
            raise RuntimeError("wait failed")


def _commit_ctx(*, wait_fails=False):
    ctx = _make_ctx(None)
    ctx._layers[LAYER] = _WaitRemoteMOE(wait_fails)
    ctx._compact_output_buf = torch.zeros((MH, H), dtype=torch.bfloat16)
    ctx._cpu_output_buf = torch.zeros((T, H), dtype=torch.bfloat16)
    ctx._status_buf = torch.zeros(1, dtype=torch.int32)
    ctx._status_dev = 0
    ctx._combine_ok_counter = torch.zeros(1, dtype=torch.int64)
    ctx._combine_fail_counter = torch.zeros(1, dtype=torch.int64)
    return ctx


def _engine(**fns) -> types.ModuleType:
    mod = types.ModuleType("moe_cpu_engine")
    mod.cpu_client_cuda_accumulate_wait_status = lambda *a: 0
    for k, v in fns.items():
        setattr(mod, k, v)
    return mod


def _commit(ctx, mod):
    final = torch.zeros((4, H), dtype=torch.bfloat16)
    gctx = {"layer_id": LAYER, "stream": 0, "num_tokens": 4}
    with patch.dict("sys.modules", {"moe_cpu_engine": mod}):
        return ctx.commit_offload(gctx, final)


class CommitFailureTests(unittest.TestCase):
    def test_wait_failure_raises(self):
        with self.assertRaisesRegex(RuntimeError, "launch_wait_and_copyout failed"):
            _commit(_commit_ctx(wait_fails=True), _engine())

    def test_status_accumulation_failure_raises(self):
        mod = _engine(cpu_client_cuda_accumulate_wait_status=_Raise("accumulate"))
        with self.assertRaisesRegex(RuntimeError, "wait-status accumulation failed"):
            _commit(_commit_ctx(), mod)

    def test_scatter_failure_raises(self):
        mod = _engine(cpu_client_cuda_scatter_compact_status=_Raise("scatter"))
        with self.assertRaisesRegex(RuntimeError, "scatter_compact failed"):
            _commit(_commit_ctx(), mod)

    def test_fused_add_failure_still_falls_back_to_path_b(self):
        calls = []
        mod = _engine(
            cpu_client_cuda_scatter_add_compact_status=_Raise("fused add"),
            cpu_client_cuda_scatter_compact_status=lambda *a: calls.append(a),
        )
        with contextlib.redirect_stderr(io.StringIO()):
            _commit(_commit_ctx(), mod)
        self.assertEqual(len(calls), 1)


class SubmitFailureTests(unittest.TestCase):
    def test_submit_failure_raises(self):
        mod = _FakeEngine().module()
        ctx = _make_ctx(None)

        class _FailingSubmit:
            _kernel_path_ready = True

            def launch_submit(self, **kw):
                raise RuntimeError("submit failed")

        ctx._layers[LAYER] = _FailingSubmit()
        ids, w = _inputs(T, slot=7, seed=0)
        ctx._cpu_slot_bufs[LAYER][0] = 7
        hidden = torch.zeros((T, H), dtype=torch.bfloat16)
        with (
            patch.dict("sys.modules", {"moe_cpu_engine": mod}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "launch_submit failed"):
                ctx.begin_offload(
                    LAYER, hidden, ids, w, 7, 0, local_expert_lo=0, local_expert_hi=63
                )


if __name__ == "__main__":
    unittest.main()
