"""Move one raw BF16 MoE layer's static cold experts to the CPU daemon."""

from __future__ import annotations

import logging
import math
import os
from types import SimpleNamespace

import torch

logger = logging.getLogger(__name__)

# Diagnostic: log this device's allocated/reserved bytes around the GPU compaction.
_DIAG_MEM = os.environ.get("CPU_OFFLOAD_DIAG_MEM", "0") == "1"


def _log_device_memory(layer_id: int, rank: int, stage: str) -> None:
    if not _DIAG_MEM or rank != 0:
        return
    gib = 1 << 30
    logger.info(
        "cpu offload diag mem: layer=%d stage=%s allocated=%.3f GiB reserved=%.3f GiB",
        layer_id,
        stage,
        torch.cuda.memory_allocated() / gib,
        torch.cuda.memory_reserved() / gib,
    )


def maybe_offload_bf16_static_cold(layer) -> bool:
    """Upload this rank's cold experts, then keep only the hot ones on the GPU.

    Must run before any backend-specific repack: w13 is still the checkpoint's
    [E, 2I, H] with gate rows first, w2 is [E, H, I].
    """
    from sglang.srt.eplb.cpu_offload import get_cpu_offload_runtime

    runtime = get_cpu_offload_runtime()
    if runtime is None or runtime.static_cold_map is None:
        return False
    if not runtime.is_active_locally() or getattr(layer, "is_draft", False):
        return False
    layer_id = layer.layer_id
    if not isinstance(layer_id, int) or layer_id < 0:
        raise RuntimeError("静态冷专家的 BF16 层缺少有效层号")

    from sglang.srt.eplb.cpu_offload.config import skip_weight_upload
    from sglang.srt.eplb.cpu_offload.engine import LayerSpec
    from sglang.srt.eplb.cpu_offload.model_load_hook import (
        _assert_expert_block_sources_agree,
    )
    from sglang.srt.eplb.cpu_offload.static_cold_weights import (
        compact_gpu_weights,
        select_experts,
    )

    cold_map = runtime.static_cold_map
    rank = runtime.local_rank
    num_experts = int(layer.num_local_experts)
    offset = int(layer.moe_ep_rank) * num_experts
    mrc = layer.moe_runner_config
    if (
        num_experts != cold_map.experts_per_rank
        or int(mrc.top_k) != cold_map.topk
        or layer.dispatcher.num_experts != cold_map.num_experts
        or offset != rank * num_experts
        or not 0 <= layer_id < len(cold_map.layers)
    ):
        raise ValueError(f"第 {layer_id} 层 rank {rank} 的权重布局与冷表不一致")
    if int(layer.num_fused_shared_experts) > 0:
        raise ValueError(f"第 {layer_id} 层含融合共享专家，静态冷专家不支持")
    limit = mrc.swiglu_limit
    if limit is None or not math.isfinite(float(limit)) or float(limit) <= 0:
        raise ValueError("BF16 静态冷专家要求有限的正 swiglu_limit")
    if mrc.activation != "silu" or mrc.gemm1_alpha is not None:
        raise ValueError("BF16 静态冷专家只支持带上限的 SiLU 门控")

    w13, w2 = layer.w13_weight, layer.w2_weight
    hidden = int(layer.hidden_size)
    inter = int(layer.intermediate_size_per_partition)
    if w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        raise ValueError(f"第 {layer_id} 层专家权重不是 BF16")
    if tuple(w13.shape) != (num_experts, 2 * inter, hidden) or tuple(w2.shape) != (
        num_experts,
        hidden,
        inter,
    ):
        raise ValueError(f"第 {layer_id} 层专家权重形状与 [E, 2I, H]、[E, H, I] 不符")

    partition = cold_map.layers[layer_id][rank]
    if partition.cold and skip_weight_upload():
        raise ValueError("静态冷专家必须上传权重至 CPU")
    slots = torch.tensor(
        [expert - offset for expert in partition.cold], dtype=torch.long, device=w13.device
    )
    cold_w13 = select_experts(w13.data, slots)
    cold_w2 = select_experts(w2.data, slots)

    engine = runtime.engine
    engine.init_runtime()
    _assert_expert_block_sources_agree(layer, rank, layer_id)
    spec = LayerSpec(
        layer_id=layer_id,
        num_experts=len(partition.cold),
        num_experts_per_tok=cold_map.topk,
        hidden_size=hidden,
        intermediate_size=inter,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        expert_id_offset=0,
    )
    engine.register_bf16_layer(
        spec,
        gate_up=cold_w13.cpu().contiguous(),
        down=cold_w2.cpu().contiguous(),
        swiglu_limit=float(limit),
    )
    if not engine.has_layer(layer_id):
        raise RuntimeError(f"静态冷专家第 {layer_id} 层还未在 CPU 登记")
    _log_device_memory(layer_id, rank, "before_compact")
    lookup = compact_gpu_weights(layer, partition, offset, (w13, w2))
    _log_device_memory(layer_id, rank, "after_compact")
    runtime.static_cold_luts[layer_id] = lookup

    from sglang.srt.eplb.cpu_offload.layer_hooks import DIAG_LAYER_ERR

    if DIAG_LAYER_ERR:
        layer._cpu_offload_cold_lookup = lookup
        if partition.cold:
            # Diagnostics only: the cold experts stay on the GPU as a reference.
            layer._cpu_offload_cold_reference = SimpleNamespace(
                bf16=True,
                gate_up=cold_w13,
                down=cold_w2,
                swiglu_limit=float(limit),
                dispatcher=SimpleNamespace(local_expert_mapping=lookup),
            )
    del cold_w13, cold_w2
    # The allocator would otherwise split the freed full-size blocks for later
    # layers' compacted copies, so the pruned experts' memory is never returned.
    torch.cuda.empty_cache()
    _log_device_memory(layer_id, rank, "after_release")
    layer._cpu_offload_preregistered = True
    logger.info(
        "[cpu_offload] layer %d: %d BF16 cold experts on CPU, %d kept on GPU",
        layer_id,
        len(partition.cold),
        len(partition.kept),
    )
    return True
