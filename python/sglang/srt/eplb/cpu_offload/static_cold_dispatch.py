"""Static cold-expert dispatch sharing the device submit kernels for decode and prefill."""

import json
import os
import time
from pathlib import Path

import torch

from sglang.srt.eplb.cpu_offload.cuda_graph_offload import get_cuda_graph_offload_ctx

# Opt-in CUDA-event breakdown for eager prefill chunks (default off, zero cost).
_PREFILL_TRACE = os.environ.get("CPU_OFFLOAD_PREFILL_TRACE", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# Full-batch LUT compaction for eager prefill: filter hit rows across the
# whole chunk before splitting so sparse cold hits overlap with GPU hot experts
# in a single CPU round-trip instead of N/chunk_rows serial chunks. Default on
# (set CPU_OFFLOAD_PREFILL_COMPACT=0 to opt out).
_PREFILL_COMPACT = os.environ.get("CPU_OFFLOAD_PREFILL_COMPACT", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
    "",
)
_PREFILL_TRACE_FHS: dict[int, object] = {}
_COMPACT_LOGGED_RANKS: set[int] = set()


def _prefill_trace_fh(rank: int):
    fh = _PREFILL_TRACE_FHS.get(rank)
    if fh is not None:
        return fh
    out_dir = Path(
        os.environ.get("CPU_OFFLOAD_PREFILL_TRACE_DIR")
        or os.environ.get("SGLANG_MOE_STEP_TRACE_DIR")
        or "/tmp/sglang-moe-step-trace"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = (out_dir / f"prefill_trace_rank_{rank}.jsonl").open("a", encoding="utf-8")
    _PREFILL_TRACE_FHS[rank] = fh
    return fh


def _ev():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def _enqueue(
    gctx,
    layer_id,
    hidden,
    ids,
    weights,
    local_lo,
    local_hi,
    max_hits_override=None,
    gpu_lut=None,
    routing_scale: float = 1.0,
):
    kwargs = {}
    if max_hits_override is not None:
        kwargs["max_hits_override"] = int(max_hits_override)
    if gpu_lut is not None:
        kwargs["gpu_lut"] = gpu_lut
    if routing_scale != 1.0:
        kwargs["routing_scale"] = float(routing_scale)
    context = gctx.begin_offload(
        layer_id,
        hidden,
        ids,
        weights,
        -1,
        torch.cuda.current_stream().cuda_stream,
        local_expert_lo=local_lo,
        local_expert_hi=local_hi,
        **kwargs,
    )
    if context is None:
        raise RuntimeError(f"静态冷专家提交失败，layer={layer_id}")
    return context


def begin_static_cold(
    runtime,
    layer_id,
    hidden,
    ids,
    weights,
    capturing,
    gpu_lut=None,
    routing_scale: float = 1.0,
    ep_rank=None,
):
    if hidden.shape[0] == 0:
        return None
    gctx = get_cuda_graph_offload_ctx()
    if gctx is None or not gctx.initialized or layer_id not in gctx._static_cold_luts:
        raise RuntimeError(f"静态冷专家 CUDA 路径未登记第 {layer_id} 层")
    local = runtime.static_cold_map.experts_per_rank
    eff_ep_rank = runtime.local_rank if ep_rank is None else int(ep_rank)
    lo = eff_ep_rank * local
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
        return _begin_rows(
            gctx,
            layer_id,
            hidden,
            ids,
            weights,
            lo,
            hi,
            capturing,
            wide,
            runtime.local_rank,
            gpu_lut=gpu_lut,
            routing_scale=routing_scale,
        )
    except BaseException:
        if wide:
            gctx.select_rows(False)
        raise


def _begin_compacted_prefill(
    gctx,
    layer_id,
    hidden,
    ids,
    weights,
    lo,
    hi,
    wide,
    rank,
    trace,
    t_begin,
    routing_scale: float = 1.0,
):
    if int(rank) not in _COMPACT_LOGGED_RANKS:
        _COMPACT_LOGGED_RANKS.add(int(rank))
        print(
            f"[static_cold_dispatch] prefill_compact=ON (rank={int(rank)}, chunk_cap={int(gctx.max_tokens)})",
            flush=True,
        )
    cold_lut = gctx._static_cold_luts[layer_id]
    lut_size = int(cold_lut.shape[0])
    safe_ids = ids.to(torch.int64).clamp(min=0, max=lut_size - 1)
    valid = (ids >= 0) & (ids < lut_size)
    has_cold = (valid & (cold_lut[safe_ids] >= 0)).any(dim=-1)
    hit_rows = has_cold.nonzero(as_tuple=False).squeeze(-1)
    n_hits = int(hit_rows.shape[0])
    if n_hits == 0:
        t_skip = _ev() if trace else None
        ctx = {
            "static_cold": True,
            "gctx": gctx,
            "layer_id": layer_id,
            "masked_topk_ids": ids,
            "skip_empty": True,
            "wide_rows": wide,
        }
        if trace:
            ctx["prefill_trace"] = {
                "rank": int(rank),
                "num_tokens": int(hidden.shape[0]),
                "hit_rows": 0,
                "chunk_rows": int(gctx.max_tokens),
                "t_begin": t_begin,
                "t_enq0": t_skip,
                "t_clone": t_skip,
            }
        return ctx

    # Gather only hit rows into contiguous tensors: protects inputs from the GPU
    # hot-expert in-place write and removes empty padding rows before CPU submit.
    c_hidden = hidden.index_select(0, hit_rows).contiguous()
    c_ids = ids.index_select(0, hit_rows).contiguous()
    c_weights = weights.index_select(0, hit_rows).contiguous()
    t_gather = _ev() if trace else None

    chunk_cap = int(gctx.max_tokens)
    first_n = min(n_hits, chunk_cap)
    first_chunk = _enqueue(
        gctx,
        layer_id,
        c_hidden[:first_n],
        c_ids[:first_n],
        c_weights[:first_n],
        lo,
        hi,
        max_hits_override=first_n,
        routing_scale=routing_scale,
    )
    t_enq0 = _ev() if trace else None
    rest = (c_hidden[first_n:], c_ids[first_n:], c_weights[first_n:], lo, hi) if n_hits > first_n else None
    # Note: masked_topk_ids stays global here (local_mapped is intentionally False)
    # so StandardDispatcher remaps all prefill rows through local_expert_mapping.
    ctx = {
        "static_cold": True,
        "gctx": gctx,
        "layer_id": layer_id,
        "masked_topk_ids": ids,
        "first_chunk": first_chunk,
        "compact_prefill": (hit_rows, c_hidden, first_n, rest),
        "wide_rows": wide,
        "routing_scale": routing_scale,
    }
    if trace:
        ctx["prefill_trace"] = {
            "rank": int(rank),
            "num_tokens": int(hidden.shape[0]),
            "hit_rows": n_hits,
            "chunk_rows": chunk_cap,
            "t_begin": t_begin,
            "t_enq0": t_gather,
            "t_clone": t_enq0,
        }
    return ctx


def _begin_rows(
    gctx,
    layer_id,
    hidden,
    ids,
    weights,
    lo,
    hi,
    capturing,
    wide,
    rank=0,
    gpu_lut=None,
    routing_scale: float = 1.0,
):
    trace = _PREFILL_TRACE and not capturing
    t_begin = _ev() if trace else None
    if (
        _PREFILL_COMPACT
        and not capturing
        and hidden.shape[0] > gctx.decode_max_tokens
        and isinstance(gctx._static_cold_luts.get(layer_id), torch.Tensor)
    ):
        return _begin_compacted_prefill(
            gctx,
            layer_id,
            hidden,
            ids,
            weights,
            lo,
            hi,
            wide,
            rank,
            trace,
            t_begin,
            routing_scale=routing_scale,
        )
    if hidden.shape[0] > gctx.max_tokens:
        if capturing:
            raise ValueError("静态冷专家的解码批量超出了图缓冲容量")
        # Overlap chunk 0 on the side stream while GPU hot experts process the
        # full batch; masked_topk_ids stays global (local_mapped=False).
        first_rows = slice(0, gctx.max_tokens)
        first_chunk = _enqueue(
            gctx,
            layer_id,
            hidden[first_rows],
            ids[first_rows],
            weights[first_rows],
            lo,
            hi,
            max_hits_override=gctx.max_tokens,
            routing_scale=routing_scale,
        )
        t_enq0 = _ev() if trace else None
        # The remaining chunks are only sent at commit time, after the GPU hot
        # experts ran; the triton fused kernel writes its output into `hidden`
        # in place (inplace=True), so snapshot their inputs now.
        rest = slice(gctx.max_tokens, None)
        prefill_batches = (
            hidden[rest].clone(), ids[rest].clone(), weights[rest].clone(), lo, hi
        )
        t_clone = _ev() if trace else None
        ctx = {
            "static_cold": True,
            "gctx": gctx,
            "layer_id": layer_id,
            "masked_topk_ids": ids,
            "first_chunk": first_chunk,
            "prefill_batches": prefill_batches,
            "wide_rows": wide,
            "routing_scale": routing_scale,
        }
        if trace:
            ctx["prefill_trace"] = {
                "rank": int(rank),
                "num_tokens": int(hidden.shape[0]),
                "chunk_rows": int(gctx.max_tokens),
                "t_begin": t_begin,
                "t_enq0": t_enq0,
                "t_clone": t_clone,
            }
        return ctx
    # Single-chunk decode / CUDA-graph path: clamp active max_hits to batch size
    # (so bs=1 graphs launch 1 block instead of max_bs blocks and skip empty PCIe
    # writes) and fuse gpu_lut + routing_scale inside fused_prepare_lut.
    context = _enqueue(
        gctx,
        layer_id,
        hidden,
        ids,
        weights,
        lo,
        hi,
        max_hits_override=hidden.shape[0],
        gpu_lut=gpu_lut,
        routing_scale=routing_scale,
    )
    context.update(gctx=gctx, capturing=capturing, wide_rows=wide)
    if trace:
        t_enq0 = _ev()
        context["prefill_trace"] = {
            "rank": int(rank),
            "num_tokens": int(hidden.shape[0]),
            "chunk_rows": int(gctx.max_tokens),
            "t_begin": t_begin,
            "t_enq0": t_enq0,
            "t_clone": t_enq0,
        }
    return context


def _flush_prefill_trace(pt, layer_id, t_commit_start, t_c0_end, rest_events, n_chunks_override=None):
    rest_enq_us = 0.0
    rest_commit_us = 0.0
    prev = t_c0_end
    for t_enq, t_end in rest_events:
        rest_enq_us += float(prev.elapsed_time(t_enq)) * 1000.0
        rest_commit_us += float(t_enq.elapsed_time(t_end)) * 1000.0
        prev = t_end
    t_begin = pt["t_begin"]
    t_enq0 = pt["t_enq0"]
    t_clone = pt["t_clone"]
    rec = {
        "kind": "prefill_layer",
        "ts_wall": time.time(),
        "rank_id": pt["rank"],
        "layer_id": int(layer_id),
        "num_tokens": pt["num_tokens"],
        "chunk_rows": pt["chunk_rows"],
        "n_chunks": (1 + len(rest_events)) if n_chunks_override is None else int(n_chunks_override),
        "chunk0_enqueue_us": float(t_begin.elapsed_time(t_enq0)) * 1000.0,
        "clone_us": float(t_enq0.elapsed_time(t_clone)) * 1000.0,
        "gpu_hot_us": float(t_clone.elapsed_time(t_commit_start)) * 1000.0,
        "chunk0_commit_us": float(t_commit_start.elapsed_time(t_c0_end)) * 1000.0,
        "rest_enqueue_us": rest_enq_us,
        "rest_commit_us": rest_commit_us,
        "rest_chunks_us": rest_enq_us + rest_commit_us,
        "total_us": float(t_begin.elapsed_time(prev)) * 1000.0,
    }
    if "hit_rows" in pt:
        rec["hit_rows"] = pt["hit_rows"]
    fh = _prefill_trace_fh(pt["rank"])
    fh.write(json.dumps(rec) + "\n")
    fh.flush()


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
    pt = context.get("prefill_trace")
    t_commit_start = _ev() if pt is not None else None
    if context.get("skip_empty"):
        if pt is not None:
            torch.cuda.current_stream().synchronize()
            _flush_prefill_trace(pt, layer_id, t_commit_start, t_commit_start, [], n_chunks_override=0)
        return output

    routing_scale = float(context.get("routing_scale", 1.0))
    compact = context.get("compact_prefill")
    if compact is not None:
        hit_rows, c_hidden, first_n, rest = compact
        c_out = torch.zeros_like(c_hidden)
        gctx.commit_offload(context["first_chunk"], c_out[:first_n])
        t_c0_end = _ev() if pt is not None else None
        rest_events = []
        if rest is not None:
            r_hidden, r_ids, r_weights, lo, hi = rest
            chunk_cap = int(gctx.max_tokens)
            for start in range(0, r_hidden.shape[0], chunk_cap):
                end = min(start + chunk_cap, r_hidden.shape[0])
                chunk_len = end - start
                chunk = _enqueue(
                    gctx,
                    layer_id,
                    r_hidden[start:end],
                    r_ids[start:end],
                    r_weights[start:end],
                    lo,
                    hi,
                    max_hits_override=chunk_len,
                    routing_scale=routing_scale,
                )
                t_enq = _ev() if pt is not None else None
                gctx.commit_offload(chunk, c_out[first_n + start : first_n + end])
                if pt is not None:
                    rest_events.append((t_enq, _ev()))
        output.index_add_(0, hit_rows, c_out)
        if rest is None:
            _check_wait(gctx, layer_id)
        else:
            _check_prefill_waits(gctx, layer_id)
        if pt is not None:
            _flush_prefill_trace(pt, layer_id, t_commit_start, t_c0_end, rest_events)
        return output

    batches = context.get("prefill_batches")
    if batches is None:
        output = gctx.commit_offload(context, output)
        t_c0_end = _ev() if pt is not None else None
        if not context["capturing"]:
            _check_wait(gctx, layer_id)
            if pt is not None:
                _flush_prefill_trace(pt, layer_id, t_commit_start, t_c0_end, [])
        return output

    hidden, ids, weights, lo, hi = batches
    first_rows = slice(0, gctx.max_tokens)
    gctx.commit_offload(context["first_chunk"], output[first_rows])
    t_c0_end = _ev() if pt is not None else None
    rest_events = []
    # Each chunk commit joins the side stream onto main stream before scatter-add,
    # so subsequent _enqueue calls serialize cleanly without per-chunk host sync;
    # validate the cumulative fail counter once at the end of the layer.
    # `batches` holds only the rows after the first chunk (copied in begin).
    for start in range(0, hidden.shape[0], gctx.max_tokens):
        rows = slice(start, start + gctx.max_tokens)
        out_rows = slice(gctx.max_tokens + start, gctx.max_tokens + start + gctx.max_tokens)
        chunk_hidden = hidden[rows]
        chunk = _enqueue(
            gctx,
            layer_id,
            chunk_hidden,
            ids[rows],
            weights[rows],
            lo,
            hi,
            max_hits_override=chunk_hidden.shape[0],
            routing_scale=routing_scale,
        )
        t_enq = _ev() if pt is not None else None
        gctx.commit_offload(chunk, output[out_rows])
        if pt is not None:
            rest_events.append((t_enq, _ev()))
    _check_prefill_waits(gctx, layer_id)
    if pt is not None:
        _flush_prefill_trace(pt, layer_id, t_commit_start, t_c0_end, rest_events)
    return output
