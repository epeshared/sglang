"""逐层诊断用的冷专家 GPU 对照，与实际 offload 使用同一份输入和路由。"""

from types import SimpleNamespace

from sglang.srt.layers.moe.token_dispatcher.standard import (
    _map_topk_ids_to_local_experts,
)
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    prepare_moe_mxfp4_layer_for_marlin,
)


def prepare_reference(layer, packed, lookup):
    """仅诊断时单独重排冷专家权重，热专家维持正式的紧凑 GPU 布局。"""
    w13, w2, w13_scale, w2_scale = packed
    reference = SimpleNamespace(
        w13_weight=w13,
        w2_weight=w2,
        w13_weight_scale_inv=w13_scale,
        w2_weight_scale_inv=w2_scale,
        dispatcher=SimpleNamespace(local_expert_mapping=lookup),
        moe_runner_config=layer.moe_runner_config,
        orig_dtype=layer.params_dtype,
    )
    prepare_moe_mxfp4_layer_for_marlin(reference)
    return reference


def same_input_reference(layer, dispatch_output, topk_output, masked):
    """用实际的 GPU 热专家输出，加上 GPU 算的那份冷专家作为参考。"""
    reference = getattr(layer, "_cpu_offload_cold_reference", None)
    if reference is None:
        lookup = layer._cpu_offload_cold_lookup
        ids = _map_topk_ids_to_local_experts(topk_output.topk_ids, lookup)
        return masked, (ids >= 0).any(dim=-1)
    lookup = reference.dispatcher.local_expert_mapping
    ids = _map_topk_ids_to_local_experts(topk_output.topk_ids, lookup)
    if getattr(reference, "bf16", False):
        from sglang.srt.eplb.cpu_offload.layer_hooks import _cpu_routing_weights

        weights = _cpu_routing_weights(layer, topk_output.topk_weights)
        cold = bf16_cold_experts(
            dispatch_output.hidden_states, reference, ids, weights
        )
        return masked + cold[..., : masked.size(-1)], (ids >= 0).any(dim=-1)
    cold_dispatch = dispatch_output._replace(
        topk_output=topk_output._replace(topk_ids=ids)
    )
    cold = layer.quant_method.apply(reference, cold_dispatch).hidden_states
    return masked + cold[..., : masked.size(-1)], (ids >= 0).any(dim=-1)


def bf16_cold_experts(hidden, reference, ids, weights):
    """Dense per-expert BF16 SwiGLU over every row, so CUDA graph capture stays static."""
    import torch
    import torch.nn.functional as F

    limit = reference.swiglu_limit
    out = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
    for expert in range(reference.gate_up.shape[0]):
        # A row routes to each expert at most once, so the sum picks its weight or 0.
        row_weight = torch.where(ids == expert, weights.float(), 0.0).sum(-1)
        gate, up = F.linear(hidden, reference.gate_up[expert]).float().chunk(2, -1)
        act = (F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)).to(hidden.dtype)
        out += F.linear(act, reference.down[expert]).float() * row_weight[:, None]
    return out.to(hidden.dtype)
