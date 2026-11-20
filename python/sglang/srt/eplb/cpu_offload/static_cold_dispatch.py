"""静态冷专家使用同一套设备提交内核处理解码和分块预填充。"""

import torch

from sglang.srt.eplb.cpu_offload.cuda_graph_offload import get_cuda_graph_offload_ctx


def _enqueue(gctx, layer_id, hidden, ids, weights, local_lo, local_hi):
    context = gctx.begin_offload(
        layer_id,
        hidden,
        ids,
        weights,
        -1,
        torch.cuda.current_stream().cuda_stream,
        local_expert_lo=local_lo,
        local_expert_hi=local_hi,
    )
    if context is None:
        raise RuntimeError(f"静态冷专家提交失败，layer={layer_id}")
    return context


def begin_static_cold(runtime, layer_id, hidden, ids, weights, capturing):
    if hidden.shape[0] == 0:
        return None
    gctx = get_cuda_graph_offload_ctx()
    if gctx is None or not gctx.initialized or layer_id not in gctx._static_cold_luts:
        raise RuntimeError(f"静态冷专家 CUDA 路径未登记第 {layer_id} 层")
    local = runtime.static_cold_map.experts_per_rank
    lo = runtime.local_rank * local
    hi = lo + local - 1
    if hidden.shape[0] > gctx.max_tokens:
        if capturing:
            raise ValueError("静态冷专家的解码批量超出了图缓冲容量")
        # GPU 先算整批热专家。合并时逐块走相同的 CUDA 提交和等待。
        # GPU 侧的专家映射已屏蔽冷专家，可直接保留原路由。
        return {
            "static_cold": True,
            "gctx": gctx,
            "layer_id": layer_id,
            "masked_topk_ids": ids,
            "prefill_batches": (hidden, ids, weights, lo, hi),
        }
    context = _enqueue(gctx, layer_id, hidden, ids, weights, lo, hi)
    context.update(gctx=gctx, capturing=capturing)
    return context


def _check_wait(gctx, layer_id):
    status = int(gctx._status_buf.item())
    if status != 0:
        raise RuntimeError(f"静态冷专家等待失败，layer={layer_id}，状态={status}")


def commit_static_cold(context, output):
    gctx = context["gctx"]
    layer_id = context["layer_id"]
    batches = context.get("prefill_batches")
    if batches is None:
        output = gctx.commit_offload(context, output)
        if not context["capturing"]:
            _check_wait(gctx, layer_id)
        return output

    hidden, ids, weights, lo, hi = batches
    for start in range(0, hidden.shape[0], gctx.max_tokens):
        rows = slice(start, start + gctx.max_tokens)
        chunk = _enqueue(gctx, layer_id, hidden[rows], ids[rows], weights[rows], lo, hi)
        gctx.commit_offload(chunk, output[rows])
        _check_wait(gctx, layer_id)
    return output
