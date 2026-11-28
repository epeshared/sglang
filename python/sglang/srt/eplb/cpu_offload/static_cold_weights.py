"""在 Marlin 重排前重建 GPU 专家张量与 CPU、GPU 的槽位映射。"""

import torch

from sglang.srt.eplb.cpu_offload.static_cold_map import ExpertPartition


def select_experts(tensor: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """按首维取专家，逐字节保留 4 位打包权重与 E8M0 缩放。"""
    if tensor.element_size() == 1:
        return tensor.view(torch.uint8).index_select(0, slots).view(tensor.dtype)
    return tensor.index_select(0, slots)


def compact_gpu_weights(
    layer, partition: ExpertPartition, offset: int, weights: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    device = weights[0].device
    n_experts = layer.dispatcher.num_experts
    cold_lut = torch.full((n_experts,), -1, dtype=torch.int32, device=device)
    if not partition.cold:
        return cold_lut

    kept_ids = torch.tensor(partition.kept, dtype=torch.long, device=device)
    kept_slots = kept_ids - offset
    for param in weights:
        param.data = select_experts(param.data, kept_slots)
    for name in ("w13_weight_bias", "w13_bias", "w2_weight_bias", "w2_bias"):
        bias = getattr(layer, name, None)
        if bias is not None:
            raise ValueError("当前静态冷专家仅支持无偏置的专家")

    gpu_lut = torch.full_like(cold_lut, -1)
    gpu_lut[kept_ids] = torch.arange(
        len(partition.kept), dtype=torch.int32, device=device
    )
    layer.dispatcher.local_expert_mapping = gpu_lut
    cold_ids = torch.tensor(partition.cold, dtype=torch.long, device=device)
    cold_lut[cold_ids] = torch.arange(
        len(partition.cold), dtype=torch.int32, device=device
    )
    return cold_lut


def install_static_cold_luts(
    layer, partition: ExpertPartition, device: torch.device
) -> torch.Tensor:
    """Install GPU hot-expert slot mapping on the dispatcher and return CPU cold LUT."""
    n_experts = layer.dispatcher.num_experts
    cold_lut = torch.full((n_experts,), -1, dtype=torch.int32, device=device)
    if not partition.cold:
        return cold_lut
    for name in ("w13_weight_bias", "w13_bias", "w2_weight_bias", "w2_bias"):
        if getattr(layer, name, None) is not None:
            raise ValueError("Static cold offload only supports bias-free MoE experts")

    kept_ids = torch.tensor(partition.kept, dtype=torch.long, device=device)
    gpu_lut = torch.full_like(cold_lut, -1)
    gpu_lut[kept_ids] = torch.arange(
        len(partition.kept), dtype=torch.int32, device=device
    )
    layer.dispatcher.local_expert_mapping = gpu_lut
    cold_ids = torch.tensor(partition.cold, dtype=torch.long, device=device)
    cold_lut[cold_ids] = torch.arange(
        len(partition.cold), dtype=torch.int32, device=device
    )
    return cold_lut
