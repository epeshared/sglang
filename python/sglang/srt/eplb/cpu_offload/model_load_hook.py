"""Post-weight-load hook: register every MoE layer with the CPU offload engine.

Without this hook the dual-loop daemon backend is a no-op: the
``cpu_expertd`` slots stay attached but no weight-SHM file is ever
populated, so ``begin_cpu_offload`` falls through (``has_layer == False``)
and every token runs on the GPU.

Called once from ``ModelRunner.load_model()`` right after the model
finishes loading and ``process_weights_after_loading`` has run, on every
GPU rank that is in ``cfg.cpu_active_ranks``. Each call:

  1. Walks ``model.modules()`` and picks every MoE module that carries
     a numeric ``layer_id`` plus an ``experts`` submodule whose
     ``w13_weight`` / ``w2_weight`` parameters are materialized.
  2. Builds a ``LayerSpec`` (per-rank EP shard counts) and a
     ``LayerWeights`` bundle (CPU + contiguous copies of the expert
     tensors plus their FP8 scales) and hands them to
     ``runtime.engine.register_layer``.

The first ``register_layer`` triggers ``DaemonBackend.init_runtime``
(attach + open one slot per local NUMA). Weights are bulk-memcpy'd into
the per-(socket, slot, layer) SHM file the daemon mmaps read-only.

Failure of one layer is **fatal** — silently skipping would resurrect
exactly the bug this hook was written to fix (CPU offload appears live
but does nothing).
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)


def _gather_layer_weights(experts) -> Optional[dict]:
    """Extract the four required FP8 tensors + optional bias from ``experts``.

    Returns ``None`` if the module does not have the expected fields, in
    which case the layer is silently skipped (treated as "not a MoE
    block we know how to offload"). Anything else raises.
    """
    w13 = getattr(experts, "w13_weight", None)
    w2 = getattr(experts, "w2_weight", None)
    if w13 is None or w2 is None:
        return None

    # FP8 block-quant uses ``*_scale_inv``; channel-quant uses ``*_scale``.
    w13_scale = getattr(experts, "w13_weight_scale_inv", None)
    if w13_scale is None:
        w13_scale = getattr(experts, "w13_weight_scale", None)
    w2_scale = getattr(experts, "w2_weight_scale_inv", None)
    if w2_scale is None:
        w2_scale = getattr(experts, "w2_weight_scale", None)
    if w13_scale is None or w2_scale is None:
        raise RuntimeError(
            "cpu_offload: MoE module has w13/w2 but no FP8 scales — "
            "dual-loop daemon backend only supports FP8 quantized MoE"
        )

    bias = getattr(experts, "e_score_correction_bias", None)
    if bias is None:
        bias = getattr(experts, "correction_bias", None)
    return {
        "w13": w13,
        "w2": w2,
        "w13_scale": w13_scale,
        "w2_scale": w2_scale,
        "bias": bias,
    }


def _to_cpu_uint8_contig(t) -> torch.Tensor:
    """将 GPU/CPU 上的 1 字节打包权重或 E8M0 缩放张量转为连续 CPU uint8 视图。"""
    if isinstance(t, torch.nn.Parameter):
        t = t.data
    t = t.detach()
    if t.element_size() != 1:
        raise ValueError(
            f"MXFP4 权重或缩放张量元素宽度必须为 1 字节，实际 dtype={t.dtype}"
        )
    t_u8 = t.view(torch.uint8)
    if t_u8.device.type != "cpu":
        t_u8 = t_u8.to("cpu", non_blocking=False)
    return t_u8.contiguous()


def maybe_register_mxfp4_moe_layer_before_marlin(layer) -> bool:
    """在 Marlin 原地瓦片重排前，将活跃 rank 的本地 MXFP4 专家流式上传至 cpu_expertd。

    必须在 ``deinterleave_moe_mxfp4_w13_for_marlin``（若有）之后、
    ``prepare_moe_mxfp4_layer_for_marlin`` 之前调用，此时 ``w13_weight`` /
    ``w2_weight`` 仍保持线性行主序 ``[w1; w3]`` 与 ``w2``，缩放仍为原始 E8M0 字节。
    未启用双环路或非活跃 rank 直接返回 ``False``，零额外内存开销。
    """
    from sglang.srt.eplb.cpu_offload import get_cpu_offload_runtime
    from sglang.srt.eplb.cpu_offload.engine import (
        LayerSpec,
        daemon_loads_weights_from_disk,
    )

    runtime = get_cpu_offload_runtime()
    if runtime is None or not runtime.is_active_locally():
        return False
    if getattr(layer, "is_draft", False):
        return False

    layer_id = getattr(layer, "layer_id", None)
    if not isinstance(layer_id, int) or layer_id < 0:
        mrc = getattr(layer, "moe_runner_config", None)
        layer_id = getattr(mrc, "layer_id", None) if mrc is not None else None
    if not isinstance(layer_id, int) or layer_id < 0:
        return False

    if daemon_loads_weights_from_disk():
        raise RuntimeError(
            "cpu_offload: MXFP4 Marlin 专家暂不支持 CPU_OFFLOAD_DAEMON_LOADS_WEIGHTS=1"
        )
    if int(getattr(layer, "num_fused_shared_experts", 0) or 0) > 0:
        raise RuntimeError(
            f"cpu_offload: layer {layer_id} 含融合共享专家，MXFP4 流式导出不支持"
        )

    num_experts = int(
        getattr(layer, "num_local_experts", None)
        or getattr(layer, "num_experts", 0)
    )
    if num_experts <= 0:
        raise RuntimeError(
            f"cpu_offload: MXFP4 layer {layer_id} 缺少有效的本地专家数量"
        )

    mrc = getattr(layer, "moe_runner_config", None)
    top_k = int(getattr(layer, "top_k", 0) or 0)
    if top_k <= 0 and mrc is not None:
        top_k = int(getattr(mrc, "top_k", 0) or 0)
    if top_k <= 0:
        raise RuntimeError(f"cpu_offload: MXFP4 layer {layer_id} 缺少有效的 top_k")

    hidden_size = int(
        getattr(layer, "hidden_size_unpadded", 0)
        or getattr(layer, "hidden_size", 0)
    )
    intermediate = int(
        getattr(layer, "intermediate_size_per_partition", 0)
        or getattr(layer, "intermediate_size", 0)
    )
    if hidden_size <= 0 or intermediate <= 0 or hidden_size % 32 != 0 or intermediate % 32 != 0:
        raise RuntimeError(
            f"cpu_offload: MXFP4 layer {layer_id} 逻辑尺寸非法 H={hidden_size} I={intermediate}"
        )

    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    w13_scale = getattr(layer, "w13_weight_scale_inv", None)
    if w13_scale is None:
        w13_scale = getattr(layer, "w13_weight_scale", None)
    w2_scale = getattr(layer, "w2_weight_scale_inv", None)
    if w2_scale is None:
        w2_scale = getattr(layer, "w2_weight_scale", None)
    if w13 is None or w2 is None or w13_scale is None or w2_scale is None:
        raise RuntimeError(
            f"cpu_offload: MXFP4 layer {layer_id} 缺少重排前的原始权重或 E8M0 缩放张量"
        )

    raw_limit = getattr(mrc, "swiglu_limit", None) if mrc is not None else None
    if raw_limit is None:
        raw_limit = getattr(layer, "swiglu_clamp_limit", None)
    swiglu_limit = float("inf") if raw_limit is None else float(raw_limit)

    engine = runtime.engine
    engine.init_runtime()
    _assert_expert_block_sources_agree(layer, runtime.local_rank, layer_id)

    # 若 create_weights 对齐填充了尾部列/行，仅截取真实逻辑维度切片后拷至 CPU。
    packed = (
        w13[:, : 2 * intermediate, : hidden_size // 2],
        w2[:, :hidden_size, : intermediate // 2],
        w13_scale[:, : 2 * intermediate, : hidden_size // 32],
        w2_scale[:, :hidden_size, : intermediate // 32],
    )
    offset = int(getattr(layer, "moe_ep_rank", 0)) * num_experts
    cold_map = getattr(runtime, "static_cold_map", None)
    partition = None
    if cold_map is not None:
        from sglang.srt.eplb.cpu_offload.config import skip_weight_upload
        from sglang.srt.eplb.cpu_offload.static_cold_weights import select_experts

        rank = runtime.local_rank
        if (
            num_experts != cold_map.experts_per_rank
            or top_k != cold_map.topk
            or layer.dispatcher.num_experts != cold_map.num_experts
            or offset != rank * num_experts
            or not 0 <= layer_id < len(cold_map.layers)
        ):
            raise ValueError(f"第 {layer_id} 层 rank {rank} 的权重布局与冷表不一致")
        partition = cold_map.layers[layer_id][rank]
        if partition.cold and skip_weight_upload():
            raise ValueError("静态冷专家必须上传权重至 CPU")
        cold_slots = torch.tensor(
            [expert - offset for expert in partition.cold],
            dtype=torch.long,
            device=w13.device,
        )
        packed = tuple(select_experts(t, cold_slots) for t in packed)

    gu_u8, dn_u8, gus_u8, dns_u8 = map(_to_cpu_uint8_contig, packed)

    spec = LayerSpec(
        layer_id=layer_id,
        num_experts=len(partition.cold) if partition is not None else num_experts,
        num_experts_per_tok=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate,
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        expert_id_offset=0 if partition is not None else offset,
    )
    engine.register_mxfp4_layer(
        spec,
        gate_up_packed=gu_u8,
        down_packed=dn_u8,
        gate_up_scale=gus_u8,
        down_scale=dns_u8,
        swiglu_limit=swiglu_limit,
    )
    if partition is not None:
        from sglang.srt.eplb.cpu_offload.static_cold_weights import compact_gpu_weights

        if not engine.has_layer(layer_id):
            raise RuntimeError(f"静态冷专家第 {layer_id} 层还未在 CPU 登记")
        lookup = compact_gpu_weights(
            layer, partition, offset, (w13, w2, w13_scale, w2_scale)
        )
        runtime.static_cold_luts[layer_id] = lookup
        from sglang.srt.eplb.cpu_offload.layer_hooks import DIAG_LAYER_ERR

        if DIAG_LAYER_ERR:
            layer._cpu_offload_cold_lookup = lookup
            if partition.cold:
                from sglang.srt.eplb.cpu_offload.static_cold_reference import (
                    prepare_reference,
                )

                layer._cpu_offload_cold_reference = prepare_reference(
                    layer, packed, lookup
                )
    layer._cpu_offload_preregistered = True

    done_count = len(engine.registered_layers())
    if done_count == 1 or done_count % 8 == 0:
        logger.info(
            "[cpu_offload] streamed MXFP4 layer %d to daemon before Marlin repack "
            "(E_local=%d K=%d H=%d I=%d swiglu_limit=%s, registered=%d)",
            layer_id,
            spec.num_experts,
            top_k,
            hidden_size,
            intermediate,
            swiglu_limit,
            done_count,
        )
    return True


def _to_cpu_contig(t) -> torch.Tensor:
    """Detach, move to CPU, force contiguous. Cheap if already CPU."""
    if isinstance(t, torch.nn.Parameter):
        t = t.data
    if t.device.type != "cpu":
        t = t.detach().to("cpu", non_blocking=False)
    else:
        t = t.detach()
    return t.contiguous()


def _assert_expert_block_sources_agree(
    module, local_rank: int, layer_id: int, *, use_ep_rank: bool = False
) -> None:
    """Fail loudly if the two "which experts are mine" answers disagree.

    Two different expressions are in play and only one of them decides what
    the GPU computes:

      * AUTHORITATIVE -- ``moe_ep_rank * num_local_experts``, used by
        ``FusedMoE._map_global_expert_id_to_local_expert_id`` (which expert's
        weights land in which local slot) and by
        ``StandardDispatcher.dispatch`` (which builds ``local_expert_mapping``
        and sends everything outside the block to -1).
      * DERIVED -- ``rank * num_local_physical_experts`` mapped through the
        EPLB ``physical_to_logical_map``, which is what the fast loop's
        candidate filter (``runtime._build_local_expert_set_fn``) and
        ``cuda_graph_offload``'s ``local_expert_lo/hi`` actually read.

    They coincide only while the map is identity, the two expert counts are
    equal, and ``moe_ep_rank == tp_rank``. EPLB rebalancing, expert
    replication, or TP != EP breaks any of those. If they diverge, the fast
    loop restricts cpu_slot to the WRONG set of experts and every offloaded
    token is silently counted twice after the TP all-reduce -- there is no
    symptom other than wrong numbers, which is why this is checked here at
    startup instead of being left to be discovered later.
    """
    try:
        ep_rank = int(getattr(module, "moe_ep_rank"))
        n_local = int(getattr(module, "num_local_experts"))
    except Exception:
        return  # not a module that carries the block parameters
    if n_local <= 0:
        return
    lo, hi = ep_rank * n_local, (ep_rank + 1) * n_local
    authoritative = set(range(lo, hi))

    try:
        from sglang.srt.eplb.expert_location import (
            get_global_expert_location_metadata,
        )

    except ImportError:
        return
    meta = get_global_expert_location_metadata()
    if meta is None:
        return
    n_phys = int(meta.num_local_physical_experts)
    phys = meta.physical_to_logical_map
    if not 0 <= layer_id < phys.shape[0]:
        raise RuntimeError(f"CPU offload 专家映射缺少第 {layer_id} 层")
    slice_rank = ep_rank if use_ep_rank else local_rank
    row = phys[layer_id, slice_rank * n_phys : (slice_rank + 1) * n_phys]
    derived = {int(x) for x in row.tolist() if int(x) >= 0}

    if derived == authoritative:
        return
    raise RuntimeError(
        "cpu_offload: GPU-expert ownership sources DISAGREE on rank "
        f"{local_rank}, layer {layer_id}.\n"
        f"  authoritative (weight loader + StandardDispatcher): "
        f"moe_ep_rank={ep_rank} num_local_experts={n_local} -> [{lo}, {hi})\n"
        f"  derived (read by fast_loop's candidate filter and "
        f"cuda_graph_offload's local_expert_lo/hi):\n"
        f"    num_local_physical_experts={n_phys}, layer-{layer_id} slice -> "
        f"{sorted(derived)[:8]}{'...' if len(derived) > 8 else ''}\n"
        "  The fast loop would restrict cpu_slot to the wrong expert set, so "
        "every offloaded token\n"
        "  would be computed on BOTH this rank's CPU and the owning rank's "
        "GPU and counted twice\n"
        "  after the TP all-reduce, with no symptom other than wrong output. "
        "This happens when the\n"
        "  physical->logical map is not identity (EPLB rebalancing), the two "
        "expert counts differ\n"
        "  (expert replication), or moe_ep_rank != tp_rank (TP != EP). Fix "
        "the placement or teach\n"
        "  runtime._build_local_expert_set_fn to read the authoritative "
        "block before re-enabling."
    )


def register_model_moe_layers(model, runtime) -> int:
    """Iterate the model and upload every MoE layer's weights to the daemon.

    Returns the number of layers successfully registered. Raises on the
    first failure once a candidate layer has been identified.
    """
    if runtime is None:
        return 0

    cfg = runtime.config
    local_rank = runtime.local_rank
    if not cfg.rank_is_active(local_rank):
        logger.info(
            "[cpu_offload] rank %d not in cpu_active_ranks=%s; skipping "
            "model-load weight registration",
            local_rank,
            list(cfg.cpu_active_ranks or ()),
        )
        return 0

    from sglang.srt.eplb.cpu_offload.engine import (
        LayerSpec,
        LayerWeights,
        daemon_loads_weights_from_disk,
    )

    daemon_loads = daemon_loads_weights_from_disk()
    if daemon_loads:
        logger.info(
            "[cpu_offload] CPU_OFFLOAD_DAEMON_LOADS_WEIGHTS=1: skipping "
            "per-rank weight upload; daemon must load full E from disk"
        )

    engine = runtime.engine
    # Ensure the per-NUMA daemon backend is attached + a slot is opened
    # for this rank BEFORE the first register_layer call. ``runtime.py``
    # intentionally defers init_runtime() to first-use; the model-load
    # hook is exactly that first use, so we trigger it here. Idempotent.
    engine.init_runtime()

    registered = 0
    skipped_no_layer_id = 0
    for module in model.modules():
        experts = getattr(module, "experts", None)
        layer_id = getattr(module, "layer_id", None)
        if experts is None:
            continue
        if not isinstance(layer_id, int):
            # MoE block without explicit layer_id — best-effort skip.
            skipped_no_layer_id += 1
            continue

        if getattr(experts, "_cpu_offload_preregistered", False):
            if not engine.has_layer(layer_id):
                raise RuntimeError(
                    f"cpu_offload: layer {layer_id} 标记为已在重排前预注册，但引擎未持有该层"
                )
            _assert_expert_block_sources_agree(experts, local_rank, layer_id)
            registered += 1
            continue

        bundle = _gather_layer_weights(experts)
        if bundle is None:
            continue

        # Per-rank EP shard counts. For TP=EP=N, ``num_local_experts`` is
        # E/N (e.g. 16 for Qwen3-235B E=128 on EP8). FusedMoE without EP
        # exposes only ``num_experts``.
        num_experts = int(
            getattr(experts, "num_local_experts", None)
            or getattr(experts, "num_experts", 0)
        )
        if num_experts <= 0:
            raise RuntimeError(
                f"cpu_offload: layer {layer_id} experts has no usable expert count"
            )
        # In Phase-2 (daemon-loads-from-disk) the CPU slot is a dynamic
        # damper that may host ANY of the E global experts, not just this
        # rank's E/EP shard. We need the FULL expert count for the daemon
        # layer spec.
        if daemon_loads:
            global_experts = int(
                getattr(experts, "num_experts", 0)
                or getattr(experts, "global_num_experts", 0)
                or num_experts
            )
            if global_experts < num_experts:
                global_experts = num_experts
            spec_num_experts = global_experts
        else:
            spec_num_experts = num_experts
        top_k = int(getattr(experts, "top_k", 0))
        if top_k <= 0:
            # Some MoE wrappers stash it under moe_runner_config.
            mrc = getattr(experts, "moe_runner_config", None)
            top_k = int(getattr(mrc, "top_k", 0)) if mrc is not None else 0
        hidden_size = int(getattr(experts, "hidden_size", 0))
        if hidden_size <= 0:
            hidden_size = int(bundle["w13"].shape[-1])
        intermediate = int(
            getattr(experts, "intermediate_size_per_partition", 0)
            or getattr(experts, "intermediate_size", 0)
        )
        if intermediate <= 0:
            # w13 is [E, 2*I, H], so I = shape[1] // 2.
            intermediate = int(bundle["w13"].shape[1]) // 2

        spec = LayerSpec(
            layer_id=layer_id,
            num_experts=spec_num_experts,
            num_experts_per_tok=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate,
            norm_topk_prob=True,
            n_group=1,
            topk_group=1,
            expert_id_offset=(
                0
                if daemon_loads
                else int(getattr(experts, "moe_ep_rank", 0)) * num_experts
            ),
        )

        if daemon_loads:
            # Metadata-only registration: don't move GPU tensors to CPU,
            # don't materialize anything. Daemon owns the weight bytes.
            weights = LayerWeights()
        else:
            weights = LayerWeights(
                gate_up_weights=_to_cpu_contig(bundle["w13"]),
                down_weights=_to_cpu_contig(bundle["w2"]),
                gate_up_scales=_to_cpu_contig(bundle["w13_scale"]),
                down_scales=_to_cpu_contig(bundle["w2_scale"]),
                e_score_correction_bias=(
                    _to_cpu_contig(bundle["bias"])
                    if bundle["bias"] is not None
                    else None
                ),
            )

        _assert_expert_block_sources_agree(experts, local_rank, layer_id)

        engine.register_layer(spec, weights)
        registered += 1
        if registered == 1 or registered % 16 == 0:
            logger.info(
                "[cpu_offload] uploaded layer %d to daemon "
                "(E_local=%d K=%d H=%d I=%d, total registered so far=%d)",
                layer_id,
                num_experts,
                top_k,
                hidden_size,
                intermediate,
                registered,
            )

    logger.info(
        "[cpu_offload] model-load weight upload complete: rank=%d "
        "layers_registered=%d skipped_no_layer_id=%d",
        local_rank,
        registered,
        skipped_no_layer_id,
    )
    if registered == 0:
        raise RuntimeError(
            "cpu_offload: feature flag is on but ZERO MoE layers were "
            "registered with the daemon. The dual-loop CPU offload "
            "would silently do nothing. Likely causes: (a) the model "
            "isn't MoE, (b) MoE submodules don't expose w13_weight, "
            "(c) layer_id isn't set on the SparseMoeBlock. Fix the "
            "model adapter or disable --enable-cpu-offload-fast-loop."
        )
    return registered
