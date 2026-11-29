"""Move one raw BF16 MoE layer's static cold experts to the CPU daemon."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable, Optional

import torch

from sglang.srt.eplb.cpu_offload.static_cold_map import ExpertPartition

logger = logging.getLogger(__name__)

# Diagnostic: log this device's allocated/reserved bytes around the GPU compaction.
_DIAG_MEM = os.environ.get("CPU_OFFLOAD_DIAG_MEM", "0") == "1"


@dataclass
class _PreprunedBf16State:
    """Transient CPU staging held on a MoE layer between create_weights and upload."""

    layer_id: int
    rank: int
    offset: int
    partition: ExpertPartition
    kept_slot_of_global: dict[int, int]
    cold_slot_of_global: dict[int, int]
    cpu_w13_param: torch.nn.Parameter
    cpu_w2_param: torch.nn.Parameter


def _default_set_weight_attrs(
    weight: torch.Tensor, weight_attrs: Optional[dict]
) -> None:
    if weight_attrs is None:
        return
    for key, value in weight_attrs.items():
        setattr(weight, key, value)


def maybe_create_prepruned_bf16_weights(
    layer,
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    params_dtype: torch.dtype,
    extra_weight_attrs: dict,
    set_weight_attrs_fn: Optional[Callable[[torch.Tensor, Optional[dict]], None]] = None,
) -> bool:
    """Allocate GPU weights strictly for kept experts and stage cold ones on CPU.

    Returns True if pre-pruned weights were registered on ``layer``; returns False
    when the layer is ineligible so the caller allocates full-size weights as usual.
    """
    if os.environ.get("CPU_OFFLOAD_PREPRUNE_BF16", "1") == "0":
        return False
    if params_dtype != torch.bfloat16:
        return False
    if getattr(layer, "is_draft", False):
        return False
    if int(getattr(layer, "num_fused_shared_experts", 0) or 0) > 0:
        return False
    if getattr(layer, "use_flashinfer_trtllm_moe", False):
        return False
    if extra_weight_attrs.get("_sglang_require_global_experts", False):
        return False

    mrc = getattr(layer, "moe_runner_config", None)
    if mrc is None or not getattr(mrc, "is_gated", True):
        return False

    layer_weight_loader = getattr(layer, "weight_loader", None)
    if (
        layer_weight_loader is None
        or extra_weight_attrs.get("weight_loader") != layer_weight_loader
    ):
        return False

    from sglang.srt.eplb.cpu_offload import get_cpu_offload_runtime

    runtime = get_cpu_offload_runtime()
    if runtime is None or runtime.static_cold_map is None:
        return False
    if not runtime.is_active_locally():
        return False

    cold_map = runtime.static_cold_map
    rank = runtime.local_rank
    expected_ep_rank = 0 if cold_map.ep_size == 1 else rank
    layer_id = getattr(layer, "layer_id", None)
    moe_ep_rank = getattr(layer, "moe_ep_rank", None)
    if (
        not isinstance(layer_id, int)
        or not 0 <= layer_id < len(cold_map.layers)
        or moe_ep_rank is None
        or not 0 <= expected_ep_rank < cold_map.ep_size
        or int(moe_ep_rank) != expected_ep_rank
        or num_experts != cold_map.experts_per_rank
        or int(mrc.num_experts) != cold_map.num_experts
        or int(mrc.top_k) != cold_map.topk
    ):
        return False

    ep_rank = int(moe_ep_rank)
    partition = cold_map.layers[layer_id][ep_rank]
    if not partition.cold or not partition.kept:
        return False

    n_kept = len(partition.kept)
    n_cold = len(partition.cold)
    w13_up_dim = 2 * intermediate_size_per_partition
    offset = ep_rank * num_experts

    w13_weight = torch.nn.Parameter(
        torch.empty(n_kept, w13_up_dim, hidden_size, dtype=params_dtype),
        requires_grad=False,
    )
    w2_weight = torch.nn.Parameter(
        torch.empty(
            n_kept, hidden_size, intermediate_size_per_partition, dtype=params_dtype
        ),
        requires_grad=False,
    )
    # Explicit device="cpu": model construction runs inside torch.device("cuda:rank").
    # Zero-filled pages avoid uninitialized values under --load-format dummy.
    cpu_w13_param = torch.nn.Parameter(
        torch.zeros(n_cold, w13_up_dim, hidden_size, dtype=params_dtype, device="cpu"),
        requires_grad=False,
    )
    cpu_w2_param = torch.nn.Parameter(
        torch.zeros(
            n_cold,
            hidden_size,
            intermediate_size_per_partition,
            dtype=params_dtype,
            device="cpu",
        ),
        requires_grad=False,
    )

    apply_attrs = set_weight_attrs_fn or _default_set_weight_attrs
    cpu_weight_attrs = {
        k: v for k, v in extra_weight_attrs.items() if k != "weight_loader"
    }
    apply_attrs(cpu_w13_param, cpu_weight_attrs)
    apply_attrs(cpu_w2_param, cpu_weight_attrs)

    # Keep staging only on layer._static_cold_preprune (never captured in the
    # weight_loader closure) so deleting that attribute immediately frees RAM.
    layer._static_cold_preprune = _PreprunedBf16State(
        layer_id=layer_id,
        rank=rank,
        offset=offset,
        partition=partition,
        kept_slot_of_global={e: idx for idx, e in enumerate(partition.kept)},
        cold_slot_of_global={e: idx for idx, e in enumerate(partition.cold)},
        cpu_w13_param=cpu_w13_param,
        cpu_w2_param=cpu_w2_param,
    )

    def _prepruned_weight_loader(
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: Optional[int],
    ) -> None:
        state = getattr(layer, "_static_cold_preprune", None)
        if state is None:
            raise RuntimeError(
                f"Layer {layer_id} pre-pruned BF16 staging was already released; "
                "online weight reload is not supported with static cold offload"
            )
        if expert_id is None:
            raise ValueError(
                "Pre-pruned BF16 static cold weight loader requires per-expert expert_id"
            )
        if param is layer.w13_weight:
            cpu_target = state.cpu_w13_param
        elif param is layer.w2_weight:
            cpu_target = state.cpu_w2_param
        else:
            raise ValueError(
                f"Pre-pruned BF16 weight loader received unexpected parameter {weight_name}"
            )
        for local_expert_id in layer._weight_loader_expert_ids(param, expert_id):
            global_id = state.offset + local_expert_id
            kept_slot = state.kept_slot_of_global.get(global_id)
            if kept_slot is not None:
                layer._weight_loader_impl(
                    param=param,
                    loaded_weight=loaded_weight,
                    weight_name=weight_name,
                    shard_id=shard_id,
                    expert_id=kept_slot,
                )
                continue
            cold_slot = state.cold_slot_of_global.get(global_id)
            if cold_slot is not None:
                layer._weight_loader_impl(
                    param=cpu_target,
                    loaded_weight=loaded_weight,
                    weight_name=weight_name,
                    shard_id=shard_id,
                    expert_id=cold_slot,
                )
                continue
            raise ValueError(
                f"Global expert {global_id} (local {local_expert_id}) missing from "
                f"static cold partition for layer {state.layer_id} rank {state.rank}"
            )

    gpu_weight_attrs = dict(extra_weight_attrs)
    gpu_weight_attrs["weight_loader"] = _prepruned_weight_loader
    layer.register_parameter("w13_weight", w13_weight)
    apply_attrs(w13_weight, gpu_weight_attrs)
    layer.register_parameter("w2_weight", w2_weight)
    apply_attrs(w2_weight, gpu_weight_attrs)
    return True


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
        install_static_cold_luts,
        select_experts,
    )

    cold_map = runtime.static_cold_map
    rank = runtime.local_rank
    expected_ep_rank = 0 if cold_map.ep_size == 1 else rank
    ep_rank = int(layer.moe_ep_rank)
    num_experts = int(layer.num_local_experts)
    offset = ep_rank * num_experts
    mrc = layer.moe_runner_config
    if (
        num_experts != cold_map.experts_per_rank
        or int(mrc.top_k) != cold_map.topk
        or layer.dispatcher.num_experts != cold_map.num_experts
        or ep_rank != expected_ep_rank
        or not 0 <= ep_rank < cold_map.ep_size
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

    partition = cold_map.layers[layer_id][ep_rank]
    if partition.cold and skip_weight_upload():
        raise ValueError("Static cold offload requires uploading cold weights to CPU")

    preprune = getattr(layer, "_static_cold_preprune", None)
    if preprune is not None:
        if (
            preprune.layer_id != layer_id
            or preprune.rank != rank
            or preprune.partition != partition
        ):
            raise ValueError(
                f"Layer {layer_id} rank {rank} pre-pruned staging does not match cold map"
            )
        if tuple(w13.shape) != (len(partition.kept), 2 * inter, hidden) or tuple(
            w2.shape
        ) != (len(partition.kept), hidden, inter):
            raise ValueError(
                f"Layer {layer_id} pre-pruned GPU weight shape mismatch: "
                f"w13={tuple(w13.shape)} w2={tuple(w2.shape)}"
            )
        cpu_w13 = preprune.cpu_w13_param.data
        cpu_w2 = preprune.cpu_w2_param.data
        if (
            cpu_w13.dtype != torch.bfloat16
            or cpu_w2.dtype != torch.bfloat16
            or cpu_w13.device.type != "cpu"
            or cpu_w2.device.type != "cpu"
            or tuple(cpu_w13.shape) != (len(partition.cold), 2 * inter, hidden)
            or tuple(cpu_w2.shape) != (len(partition.cold), hidden, inter)
        ):
            raise ValueError(
                f"Layer {layer_id} pre-pruned CPU staging shape or device mismatch"
            )

        engine = runtime.engine
        engine.init_runtime()
        _assert_expert_block_sources_agree(layer, rank, layer_id, use_ep_rank=True)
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
        _log_device_memory(layer_id, rank, "before_prepruned_upload")
        engine.register_bf16_layer(
            spec,
            gate_up=cpu_w13.contiguous(),
            down=cpu_w2.contiguous(),
            swiglu_limit=float(limit),
        )
        if not engine.has_layer(layer_id):
            raise RuntimeError(
                f"Static cold layer {layer_id} was not registered on CPU daemon"
            )
        lookup = install_static_cold_luts(layer, partition, w13.device)
        runtime.static_cold_luts[layer_id] = lookup

        from sglang.srt.eplb.cpu_offload.layer_hooks import DIAG_LAYER_ERR

        if DIAG_LAYER_ERR:
            layer._cpu_offload_cold_lookup = lookup
            if partition.cold:
                # Diagnostics only: copy staged cold experts to the layer's device.
                layer._cpu_offload_cold_reference = SimpleNamespace(
                    bf16=True,
                    gate_up=cpu_w13.to(device=w13.device),
                    down=cpu_w2.to(device=w2.device),
                    swiglu_limit=float(limit),
                    dispatcher=SimpleNamespace(local_expert_mapping=lookup),
                )

        del layer._static_cold_preprune, preprune, cpu_w13, cpu_w2
        _log_device_memory(layer_id, rank, "after_prepruned_upload")
        layer._cpu_offload_preregistered = True
        logger.info(
            "[cpu_offload] layer %d: %d BF16 cold experts on CPU, %d kept on GPU (pre-pruned)",
            layer_id,
            len(partition.cold),
            len(partition.kept),
        )
        return True

    if tuple(w13.shape) != (num_experts, 2 * inter, hidden) or tuple(w2.shape) != (
        num_experts,
        hidden,
        inter,
    ):
        raise ValueError(f"第 {layer_id} 层专家权重形状与 [E, 2I, H]、[E, H, I] 不符")
    slots = torch.tensor(
        [expert - offset for expert in partition.cold], dtype=torch.long, device=w13.device
    )
    cold_w13 = select_experts(w13.data, slots)
    cold_w2 = select_experts(w2.data, slots)

    engine = runtime.engine
    engine.init_runtime()
    _assert_expert_block_sources_agree(layer, rank, layer_id, use_ep_rank=True)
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
