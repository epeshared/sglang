"""把多冷专家查表核接到现有的图缓冲和共享内存提交。"""

import torch


def prepare_static_cold(ctx, lookup, ids, weights, stream, dma_args, max_hits=None):
    import moe_cpu_engine as engine

    if ids.ndim != 2 or weights.shape != ids.shape or ids.shape[1] != ctx.topk:
        raise ValueError("静态冷专家路由维度与该层 top-k 配置不一致")
    active_max_hits = ctx.max_hits if max_hits is None else int(max_hits)
    ids = ids.to(torch.int32).contiguous()
    weights = weights.to(torch.float32).contiguous()
    masked = torch.empty_like(ids)
    pair_counter = ctx._cpu_true_demand_counter if ctx._metrics_detail else None
    rc = engine.cpu_client_cuda_fused_prepare_lut(
        stream,
        ids.data_ptr(),
        weights.data_ptr(),
        lookup.data_ptr(),
        lookup.numel(),
        0,
        0,
        pair_counter.data_ptr() if pair_counter is not None else 0,
        masked.data_ptr(),
        ctx._cpu_topk_ids_buf.data_ptr(),
        ctx._cpu_topk_w_buf.data_ptr(),
        ctx._has_any_hit_buf.data_ptr(),
        ctx._hit_indices_buf.data_ptr(),
        ids.shape[0],
        ctx.topk,
        active_max_hits,
        **(dma_args or {}),
    )
    if rc != 0:
        raise RuntimeError(f"静态冷专家查表内核失败，CUDA 错误码 {rc}")
    return masked


def gather_static_cold(ctx, rm, hidden, stream, direct_in, max_hits=None):
    import moe_cpu_engine as engine

    active_max_hits = ctx.max_hits if max_hits is None else int(max_hits)
    args = dict(
        stream=stream,
        src_h=hidden.data_ptr(),
        row_cold_ids_dev=ctx._cpu_topk_ids_buf.data_ptr(),
        row_cold_w_dev=ctx._cpu_topk_w_buf.data_ptr(),
        hit_indices_dev=ctx._hit_indices_buf.data_ptr(),
        max_hits=active_max_hits,
        H=ctx.hidden_size,
        K=ctx.topk,
    )
    if direct_in:
        rc = engine.cpu_client_cuda_gather_submit_int8_lut(
            **args,
            has_hit_dev=ctx._has_any_hit_buf.data_ptr(),
            **rm.direct_in_args(ntokens=active_max_hits),
        )
    else:
        args.update(
            dst_ids=ctx._compact_ids_buf.data_ptr(),
            dst_w=ctx._compact_weights_buf.data_ptr(),
        )
        if ctx._gpu_quant:
            rc = engine.cpu_client_cuda_gather_compact_int8_lut(
                **args,
                dst_q=ctx._compact_q_buf.data_ptr(),
                dst_scale=ctx._compact_scale_buf.data_ptr(),
            )
        else:
            rc = engine.cpu_client_cuda_gather_compact_lut(
                **args, dst_h=ctx._compact_input_buf.data_ptr()
            )
    if rc != 0:
        raise RuntimeError(f"静态冷专家压紧内核失败，CUDA 错误码 {rc}")
