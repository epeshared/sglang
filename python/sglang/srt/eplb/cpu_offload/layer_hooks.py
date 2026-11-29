"""把原来的专家分流、CPU 结果合并和追踪接到新版 MoE 层。"""

from __future__ import annotations

import os

import torch

from sglang.srt.eplb.cpu_offload import get_cpu_offload_runtime, step_trace, trace

MOE_TRACE = trace.ENABLED
STEP_TRACE = step_trace.ENABLED
# Diagnostic: also run the unmasked GPU MoE on the same input and accumulate,
# per layer, how far the mixed (GPU + CPU) and masked outputs are from it.
DIAG_LAYER_ERR = os.environ.get("CPU_OFFLOAD_DIAG_LAYER_ERR", "0") == "1"
# Per layer, float64 on device:
# [sum sq(mixed - full), sum sq(masked - full), sum sq(full), hit rows, max row rel(mixed)],
# all over rows routed to the CPU slot.
DIAG_FIELDS = ("mixed_sq", "masked_sq", "full_sq", "hit_rows", "max_row_rel")
_diag_acc: dict[int, torch.Tensor] = {}
_facts_seen = set()


def begin_layer(layer, hidden_states, topk_output, *, site="moe.fused"):
    """先交给 CPU，再从 GPU 路由里去掉这些分支，防止重复计算。"""
    step = step_trace.begin_layer(layer.layer_id) if STEP_TRACE else None
    if MOE_TRACE:
        trace.hit(site + ".forward")
        if id(layer) not in _facts_seen:
            trace.record_moe_layer_facts(layer)
            _facts_seen.add(id(layer))
        trace.hit(site + ".begin")
    runtime = get_cpu_offload_runtime()
    if runtime is None or not runtime.is_active_locally():
        if MOE_TRACE:
            trace.hit(site + ".begin_passthrough")
        return None, topk_output, step

    from sglang.srt.layers.moe.topk import TopKOutputChecker

    if not TopKOutputChecker.format_is_standard(topk_output):
        raise RuntimeError("CPU 专家分流需要显式专家编号，请使用 Triton MoE 路径")
    from sglang.srt.eplb.cpu_offload.dispatch_hook import begin_cpu_offload

    if getattr(runtime, "static_cold_map", None) is not None:
        context = begin_cpu_offload(
            layer_id=layer.layer_id,
            hidden_states=hidden_states,
            topk_ids=topk_output.topk_ids,
            topk_weights=topk_output.topk_weights,
            gpu_lut=_static_cold_gpu_lut(layer),
            routing_scale=_cpu_routing_scale(layer),
            ep_rank=int(getattr(layer, "moe_ep_rank", runtime.local_rank)),
        )
    else:
        context = begin_cpu_offload(
            layer_id=layer.layer_id,
            hidden_states=hidden_states,
            topk_ids=topk_output.topk_ids,
            topk_weights=_cpu_routing_weights(layer, topk_output.topk_weights),
        )
    if context is None:
        if MOE_TRACE:
            trace.hit(site + ".begin_passthrough")
        return None, topk_output, step
    if MOE_TRACE:
        trace.hit(site + ".begin_armed")
    return context, topk_output._replace(topk_ids=context["masked_topk_ids"]), step


def _cpu_routing_scale(layer) -> float:
    """Return the routing scale factor to fold into CPU cold weights."""
    factor = layer.moe_runner_config.routed_scaling_factor
    if factor is None or factor == 1.0 or layer.should_fuse_routed_scaling_factor_in_topk:
        return 1.0
    return float(factor)


def _static_cold_gpu_lut(layer):
    """Return the layer's global->local GPU LUT when safe to fuse in prepare."""
    if getattr(layer, "_timing_hot_mask_mode", "off") != "off":
        return None
    dispatcher = getattr(layer, "dispatcher", None)
    if dispatcher is None or dispatcher.__class__.__name__ != "StandardDispatcher":
        return None
    if getattr(dispatcher, "skip_local_expert_mapping", False) or getattr(
        dispatcher, "use_aiter_moe_runner", False
    ):
        return None
    return getattr(dispatcher, "local_expert_mapping", None)


def _cpu_routing_weights(layer, topk_weights):
    """Fold routed_scaling_factor in when the GPU runner applies it inside the kernel.

    The CPU result is added after combine, so it must carry the same factor.
    """
    factor = _cpu_routing_scale(layer)
    if factor == 1.0:
        return topk_weights
    return topk_weights * factor


def dispatch_done(step, dispatch_output):
    if STEP_TRACE:
        ids = getattr(dispatch_output, "topk_ids", None)
        if ids is None:
            ids = getattr(
                getattr(dispatch_output, "topk_output", None), "topk_ids", None
            )
        step_trace.record_branches_received(step, ids)
        step_trace.mark_dispatch_done(step)


def compute_done(step):
    if STEP_TRACE:
        step_trace.mark_local_moe_done(step)


def combine_cpu(context, output):
    """必须在跨卡求和之前加入 CPU 结果。"""
    if context is not None:
        from sglang.srt.eplb.cpu_offload.dispatch_hook import commit_cpu_offload

        if MOE_TRACE:
            trace.hit("moe.fused.commit")
        return commit_cpu_offload(context, output)
    return output


def end_layer(step):
    if STEP_TRACE:
        step_trace.mark_layer_done(step)


def record_layer_err(*, layer_id, topk_ids, mixed, masked, full, hit=None):
    """Graph-capturable: the slot is read from its device buffer on every replay."""
    from sglang.srt.eplb.cpu_offload.cuda_graph_offload import (
        get_cuda_graph_offload_ctx,
    )

    acc = _diag_acc.get(layer_id)
    if acc is None:
        # Allocating here would land in the graph's private pool, which other graphs reuse.
        raise RuntimeError(f"diag accumulator for layer {layer_id} not prepared before capture")
    if hit is None:
        slot = get_cuda_graph_offload_ctx()._cpu_slot_bufs[layer_id]
        hit = (topk_ids == slot.to(topk_ids.dtype)).any(dim=-1)
    w = hit.to(torch.float64).unsqueeze(-1)
    f = full.double()
    d_mix = mixed.double() - f
    d_mask = masked.double() - f
    sums = torch.stack(
        [
            (d_mix * w).pow(2).sum(),
            (d_mask * w).pow(2).sum(),
            (f * w).pow(2).sum(),
            hit.to(torch.float64).sum(),
        ]
    )
    acc[:4].add_(sums)
    row_rel = d_mix.norm(dim=-1) / f.norm(dim=-1).clamp_min(1e-30) * w.squeeze(-1)
    acc[4:5].copy_(torch.maximum(acc[4:5], row_rel.max().reshape(1)))


def diag_prepare(layer_id: int) -> None:
    """Allocate the layer's accumulator; must run outside graph capture."""
    if layer_id not in _diag_acc:
        _diag_acc[layer_id] = torch.zeros(len(DIAG_FIELDS), dtype=torch.float64, device="cuda")


def diag_readout() -> dict[int, list[float]]:
    return {l: acc.cpu().tolist() for l, acc in sorted(_diag_acc.items())}


def diag_reset() -> None:
    for acc in _diag_acc.values():
        acc.zero_()
