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
    # Eager prefill beyond the decode graph rows uses the wide buffers, so each
    # chunk rereads the cold expert weights far fewer times per layer.
    wide = not capturing and hidden.shape[0] > gctx.decode_max_tokens and gctx.has_wide_rows
    if wide:
        gctx.select_rows(True)
    elif gctx.has_wide_rows and gctx.max_tokens != gctx.decode_max_tokens:
        # A forward that raised between begin and commit left the wide rows on.
        gctx.select_rows(False)
    try:
        return _begin_rows(gctx, layer_id, hidden, ids, weights, lo, hi, capturing, wide)
    except BaseException:
        if wide:
            gctx.select_rows(False)
        raise


def _begin_rows(gctx, layer_id, hidden, ids, weights, lo, hi, capturing, wide):
    if hidden.shape[0] > gctx.max_tokens:
        if capturing:
            raise ValueError("静态冷专家的解码批量超出了图缓冲容量")
        # 提前把第 0 块提交到副流，与整批 GPU 热专家并行计算；
        # GPU 侧的专家映射已屏蔽冷专家，可直接保留原路由。
        first_rows = slice(0, gctx.max_tokens)
        first_chunk = _enqueue(
            gctx, layer_id, hidden[first_rows], ids[first_rows], weights[first_rows], lo, hi
        )
        # The remaining chunks are only sent at commit time, after the GPU hot
        # experts ran; the triton fused kernel writes its output into `hidden`
        # in place (inplace=True), so snapshot their inputs now.
        rest = slice(gctx.max_tokens, None)
        return {
            "static_cold": True,
            "gctx": gctx,
            "layer_id": layer_id,
            "masked_topk_ids": ids,
            "first_chunk": first_chunk,
            "prefill_batches": (
                hidden[rest].clone(), ids[rest].clone(), weights[rest].clone(), lo, hi
            ),
            "wide_rows": wide,
        }
    context = _enqueue(gctx, layer_id, hidden, ids, weights, lo, hi)
    context.update(gctx=gctx, capturing=capturing, wide_rows=wide)
    return context


def _check_wait(gctx, layer_id):
    status = int(gctx._status_buf.item())
    if status != 0:
        raise RuntimeError(f"静态冷专家等待失败，layer={layer_id}，状态={status}")


def _check_prefill_waits(gctx, layer_id):
    fail_counter = getattr(gctx, "_combine_fail_counter", None)
    if fail_counter is not None:
        fails = int(fail_counter.item())
        checked = int(getattr(gctx, "_static_checked_fails", 0))
        if fails != checked:
            gctx._static_checked_fails = fails
            raise RuntimeError(
                f"静态冷专家预填充分块等待失败，layer={layer_id}，新增失败={fails - checked}"
            )
        return
    _check_wait(gctx, layer_id)


def commit_static_cold(context, output):
    try:
        return _commit_rows(context, output)
    finally:
        if context.get("wide_rows"):
            context["gctx"].select_rows(False)


def _commit_rows(context, output):
    gctx = context["gctx"]
    layer_id = context["layer_id"]
    batches = context.get("prefill_batches")
    if batches is None:
        output = gctx.commit_offload(context, output)
        if not context["capturing"]:
            _check_wait(gctx, layer_id)
        return output

    hidden, ids, weights, lo, hi = batches
    first_rows = slice(0, gctx.max_tokens)
    gctx.commit_offload(context["first_chunk"], output[first_rows])
    # 每块 commit_offload 内部已将副流 join 回主流并在主流完成 scatter-add，
    # 下一块的 _enqueue 排在主流其后，因此无需在块间做主机同步；整层末尾核对一次失败计数。
    # `batches` holds only the rows after the first chunk (copied in begin).
    for start in range(0, hidden.shape[0], gctx.max_tokens):
        rows = slice(start, start + gctx.max_tokens)
        out_rows = slice(gctx.max_tokens + start, gctx.max_tokens + start + gctx.max_tokens)
        chunk = _enqueue(gctx, layer_id, hidden[rows], ids[rows], weights[rows], lo, hi)
        gctx.commit_offload(chunk, output[out_rows])
    _check_prefill_waits(gctx, layer_id)
    return output
