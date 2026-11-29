"""把已验证的 CPU 初始化过程接到新版 ModelRunner 生命周期。"""

from __future__ import annotations

import glob
import logging
import os
from contextlib import contextmanager

from sglang.srt.eplb.cpu_offload import step_trace
from sglang.srt.eplb.cpu_offload.config import force_no_slot

logger = logging.getLogger(__name__)


def get_global_expert_location_metadata():
    from sglang.srt.eplb.expert_location import (
        get_global_expert_location_metadata as get_metadata,
    )

    return get_metadata()


def _static_prefill_rows() -> int:
    # INT8 GPU-quant payloads are ~4.85 KB/row (3072 rows = 14.56 MiB < 16 MiB),
    # whereas raw BF16 is ~6.40 KB/row and stays at 1024 to fit the 16 MiB slot
    # payload checked by RemoteMOE._submit_layout.
    raw = os.environ.get("CPU_OFFLOAD_STATIC_PREFILL_ROWS")
    if raw is not None:
        return int(raw)
    if os.environ.get("CPU_OFFLOAD_RAW_BF16_INT8", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return 3072
    return 1024


def decode_graph_capacity():
    """读取新版已解析的捕获批量，不能用旧字段缺失时的 256 代替。"""
    from sglang.srt.runtime_context import get_exec

    config = get_exec().graph.cuda_graph_config.decode
    if config.backend == "disabled":
        return 0
    capacity = max(config.bs) if config.bs else config.max_bs
    if capacity is None or capacity <= 0:
        raise ValueError("CPU 图捕获需要已解析的 decode 批量配置")
    return capacity


class RunnerView:
    """为原初始化过程提供旧版 rank 属性，其余属性仍读取当前 runner。"""

    def __init__(self, runner):
        from sglang.srt.arg_groups.model_override_base import resolved_view

        self.runner = runner
        self.server_args = resolved_view(runner.server_args)

    def __getattr__(self, name):
        return getattr(self.runner, name)

    @property
    def tp_rank(self):
        from sglang.srt.runtime_context import get_parallel

        return get_parallel().tp_rank

    @property
    def tp_size(self):
        from sglang.srt.runtime_context import get_parallel

        return get_parallel().tp_size

    def _init_cuda_graph_offload(self):
        """Initialize CUDA-graph-compatible CPU offload context (方案 B).

        Must be called after register_model_moe_layers() and before
        init_device_graphs() so that SHM kernel-path ops are recorded
        into the CUDA graph during capture.

        Uses the same SHM kernel path (cpu_offload_kernels.cu) as the eager
        daemon backend — all ops are pure GPU kernels, no host callbacks,
        fully CUDA-Graph capturable.
        """
        static = getattr(self.server_args, "cpu_offload_static_cold_map", None)
        if not static and not getattr(
            self.server_args, "enable_cpu_offload_fast_loop", False
        ):
            logger.info(
                "[cuda_graph_offload] skipped: enable_cpu_offload_fast_loop not set"
            )
            return
        max_tokens = decode_graph_capacity()
        if not max_tokens:
            logger.info("[cuda_graph_offload] decode 图捕获已关闭，使用 eager 路径")
            return

        from sglang.srt.eplb.cpu_offload import get_cpu_offload_runtime
        from sglang.srt.eplb.cpu_offload.cuda_graph_offload import (
            init_cuda_graph_offload,
        )

        rt = get_cpu_offload_runtime()
        if rt is None:
            raise RuntimeError("CPU offload 已启用，但运行时未初始化")
        if not rt.is_active_locally():
            return

        logger.info(
            "[cuda_graph_offload] starting init on rank %d, "
            "engine.initialized=%s, daemon=%s",
            self.tp_rank,
            getattr(rt.engine, "initialized", "?"),
            "present" if getattr(rt.engine, "_daemon", None) else "absent",
        )

        # Get model parameters for buffer sizing (兼容 V4.1 等嵌套在 hf_text_config 下的多模态外壳)
        hf_cfg = (
            getattr(self.model_config, "hf_text_config", None)
            or self.model_config.hf_config
        )
        hidden_size = _model_moe_hidden_size(self.model)
        topk = getattr(hf_cfg, "num_experts_per_tok", 8)
        _raw_max_hits = getattr(self.server_args, "cpu_offload_max_hits", 0)
        max_hits = (
            _raw_max_hits
            if _raw_max_hits > 0
            else (max_tokens if static else None)
        )
        gctx = init_cuda_graph_offload(
            hidden_size=hidden_size,
            topk=topk,
            max_tokens=max_tokens,
            max_spins=getattr(self.server_args, "cpu_offload_max_spin", 50_000_000),
            max_hits=max_hits,
        )
        if gctx is None:
            raise RuntimeError("CPU 图 offload 上下文初始化失败")
        if static:
            gctx.enable_wide_rows(_static_prefill_rows())

        # Register layers with the graph offload context by borrowing
        # the RemoteMOE instances from DaemonBackend.
        engine = rt.engine
        if not getattr(engine, "initialized", False):
            raise RuntimeError("CPU 图 offload 的计算后端未初始化")

        daemon = getattr(engine, "_daemon", None)
        if daemon is None:
            raise RuntimeError("CPU 图 offload 未连接守护进程")

        n_registered = 0
        keep_empty = force_no_slot()
        for layer_id in engine.registered_layers():
            # Get the RemoteMOE instance from DaemonBackend
            rm = daemon._layers.get(layer_id)
            if rm is None or not gctx.register_layer_from_daemon(
                layer_id,
                rm,
                spec=engine.layer_spec(layer_id),
                **({"cold_lut": rt.static_cold_luts[layer_id]} if static else {}),
            ):
                raise RuntimeError(f"CPU 图 offload 层登记失败：layer={layer_id}")
            n_registered += 1
            if static:
                continue

            # 图读取设备槽位，空槽位同样能捕获并在回放前更新。
            if keep_empty:
                rt.registry.local_state().clear_slot(layer_id)
            elif rt.local_cpu_slot(layer_id) < 0:
                try:
                    state = rt.registry.local_state()
                    if state is not None and state.active:
                        # Derive the per-rank initial slot from the expert
                        # location metadata that was already built during
                        # ModelRunner.__init__ (set_global_expert_location_
                        # metadata is called before init_cuda_graph_offload).
                        # We use the LAST local expert of this rank, which:
                        #   (a) belongs to this rank's physical range, so
                        #       masking it to -1 does not alias with any
                        #       other rank's local computation, and
                        #   (b) is a stable choice that survives across
                        #       EPLB rebalances (it stays in the rank's pool).
                        initial_slot = -1
                        try:
                            meta = get_global_expert_location_metadata()
                            if meta is not None:
                                num_local = int(meta.num_local_physical_experts)
                                phys = meta.physical_to_logical_map
                                # physical_to_logical_map: (num_layers, num_phys)
                                # rank r owns physical indices [r*num_local, (r+1)*num_local).
                                # Use this layer's own row (per-layer mapping
                                # can differ after EPLB rebalancing).
                                num_layers_meta = phys.shape[0]
                                row_idx = layer_id if layer_id < num_layers_meta else 0
                                layer_row = phys[row_idx].tolist()
                                phys_idx = self.tp_rank * num_local + (num_local - 1)
                                if 0 <= phys_idx < len(layer_row):
                                    eid = int(layer_row[phys_idx])
                                    # Detect block-initialized (identity) EPLB map:
                                    # if phys[row, phys_idx] == phys_idx, the map is still
                                    # at its default block layout.  The actual model uses
                                    # stride routing so this would point to the WRONG rank's
                                    # GPU expert.  Fall through to the stride formula below.
                                    if eid >= 0 and eid != phys_idx:
                                        initial_slot = eid
                        except Exception:
                            pass

                        if initial_slot < 0:
                            # Metadata unavailable OR block-initialized map — use the
                            # CONTIGUOUS BLOCK layout, which is what actually decides
                            # ownership: rank r owns global expert ids
                            # [r*s_gpu, (r+1)*s_gpu), so its last one is
                            # (r+1)*s_gpu - 1. Both
                            # FusedMoE._map_global_expert_id_to_local_expert_id
                            # (weight placement) and StandardDispatcher.dispatch
                            # (routing) compute exactly this range.
                            #
                            # This previously used the INTERLEAVED formula
                            # ``tp_rank + (s_gpu-1)*ws`` on the belief that expert e
                            # lives on rank e % world_size. That put EVERY rank's
                            # cpu_slot inside the LAST rank's block, so masking it was
                            # a no-op locally while the owning rank still ran it on
                            # GPU -- every offloaded token counted twice after the TP
                            # all-reduce. The block value also equals the ``phys_idx``
                            # the metadata branch above computes, so both branches now
                            # agree instead of contradicting each other.
                            try:
                                ne = (
                                    getattr(hf_cfg, "num_experts", 0)
                                    or getattr(hf_cfg, "n_routed_experts", 0)
                                    or 0
                                )
                                ws = self.tp_size or 1
                                s_gpu = ne // ws if (ne > 0 and ws > 0) else 0
                                if s_gpu > 0:
                                    initial_slot = (self.tp_rank + 1) * s_gpu - 1
                            except Exception:
                                pass

                        if initial_slot < 0:
                            raise RuntimeError(
                                f"无法确定 CPU 专家初始槽位：layer={layer_id}"
                            )

                        state.assign_slot(layer_id, initial_slot)
                        logger.info(
                            "[cuda_graph_offload] pre-assigned initial "
                            "cpu_slot=%d for graph capture (rank=%d, layer=%d)",
                            initial_slot,
                            self.tp_rank,
                            layer_id,
                        )
                except Exception as exc:
                    raise RuntimeError(
                        f"CPU 初始槽位分配失败：layer={layer_id}"
                    ) from exc

            gctx.update_slot(layer_id, rt.local_cpu_slot(layer_id))

        if n_registered == 0:
            raise RuntimeError("CPU 图 offload 没有成功登记的专家层")
        logger.info(
            "[cuda_graph_offload] registered %d layer(s) for "
            "CUDA-graph-capturable CPU offload on rank %d",
            n_registered,
            self.tp_rank,
        )


def validate_runner(runner):
    """移植范围外的组合必须报错，避免看起来启用了 CPU、实际没有参与。"""
    args = runner.server_args
    enabled = bool(getattr(args, "enable_cpu_offload_fast_loop", False))
    static = getattr(args, "cpu_offload_static_cold_map", None)
    if enabled and static:
        raise ValueError("动态热专家与静态冷专家 offload 只能启用一种")
    if getattr(args, "enable_ep_moe_heto", False) and not enabled:
        raise ValueError(
            "新版基线尚未接入旧静态 Heto 布局；本次迁移的是动态 CPU 专家路径"
        )
    if not (enabled or static) or runner.is_draft_worker:
        return False
    from sglang.srt.runtime_context import get_exec, get_parallel, get_spec

    parallel = get_parallel()
    ep_ok = parallel.moe_ep_size == parallel.tp_size or (
        static and parallel.moe_ep_size == 1
    )
    if parallel.pp_size != 1 or not ep_ok:
        raise ValueError("动态 CPU 专家要求 PP=1，且专家并行数与张量并行数相同")
    if get_exec().moe.moe_a2a_backend != "none":
        raise ValueError(
            "当前移植保留已测过的无 all-to-all 路径，请设置 --moe-a2a-backend none"
        )
    if get_spec().speculative_algorithm is not None:
        raise ValueError("动态 CPU 专家尚未验证投机解码，请先关闭该功能")
    graphs = get_exec().graph.cuda_graph_config
    if graphs.prefill.backend != "disabled":
        raise ValueError(
            "当前 CPU 图捕获仅接入 decode，请设置 --cuda-graph-backend-prefill disabled"
        )
    if graphs.decode.backend not in ("full", "disabled"):
        raise ValueError("动态 CPU 专家的 decode 图捕获仅支持 full 或 disabled")
    quant = getattr(runner.model_config.hf_config, "quantization_config", None) or {}
    raw_bf16 = not quant
    if static:
        moe = get_exec().moe
        backend = "triton" if raw_bf16 else "marlin"
        if graphs.decode.backend != "full" or moe.moe_runner_backend != backend:
            raise ValueError(
                f"静态冷专家要求 --moe-runner-backend {backend} 和完整的解码 CUDA 图"
            )
        if (
            moe.enable_eplb
            or moe.ep_num_redundant_experts
            or moe.init_expert_location != "trivial"
        ):
            raise ValueError("静态冷专家要求固定的连续专家分布")
        if raw_bf16:
            _validate_bf16_static_cold_transport()
            return True
    if not _is_supported_cpu_offload_quant(quant):
        raise ValueError(
            "动态 CPU 专家当前仅支持 128×128 分块 FP8 或 E8M0 分块 MXFP4 专家权重；"
            f"当前 quantization_config={quant!r} 未接入（Hy4 BF16 只接了静态冷专家）"
        )
    return True


def _validate_bf16_static_cold_transport() -> None:
    """Reject int8 activations for raw BF16 layers unless the daemon converts weights to INT8."""
    from sglang.srt.eplb.cpu_offload.cuda_graph_offload import _env_bool

    if _env_bool("CPU_OFFLOAD_RAW_BF16_INT8", False):
        return
    if os.environ.get("CPU_OFFLOAD_GPU_QUANT", "1") not in ("0", "false", "no", ""):
        raise ValueError("BF16 静态冷专家要求 CPU_OFFLOAD_GPU_QUANT=0，CPU 端只收 BF16 激活")
    if _env_bool("CPU_OFFLOAD_DIRECT_IN", False):
        raise ValueError("BF16 静态冷专家不支持 CPU_OFFLOAD_DIRECT_IN，直写只传 int8 激活")


def _is_supported_cpu_offload_quant(quant: dict) -> bool:
    """判定模型量化格式是否已接通动态双环路 CPU 专家权重加载。"""
    method = quant.get("quant_method")
    if method == "fp8" and quant.get("weight_block_size") == [128, 128]:
        return True
    # DeepSeek-V4 / V4.1：外层标记 quant_method="fp8"，专家为 32 元素 E8M0 缩放的 MXFP4。
    if (
        method == "fp8"
        and quant.get("expert_dtype") == "fp4"
        and quant.get("scale_fmt") == "ue8m0"
    ):
        return True
    if method == "mxfp4":
        return True
    return False


def prepare_runner(runner):
    view = RunnerView(runner)
    runner._cpu_offload_view = view
    if not validate_runner(runner):
        return
    from sglang.srt.eplb.cpu_offload import init_cpu_offload_runtime

    numa_ids = os.environ.get("CPU_NUMA_NODE_IDS", "").strip()
    if numa_ids:
        count = len([part for part in numa_ids.split(",") if part.strip()])
    else:
        count = (
            int(os.environ.get("SGLANG_NUM_NUMA_NODES", "0"))
            or len(glob.glob("/sys/devices/system/node/node*"))
            or 2
        )
        if (
            os.environ.get("CPU_OFFLOAD_USE_PHYSICAL_SOCKET_SUBNUMA") == "1"
            and count > 2
        ):
            count = 2
    init_cpu_offload_runtime(
        view.server_args,
        local_rank=view.tp_rank,
        world_size=view.tp_size,
        num_numa_nodes=count,
        model_runner=view,
    )


def _model_moe_layer_ids(model) -> set[int]:
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    return {m.layer_id for m in model.modules() if isinstance(m, FusedMoE)}


def _model_moe_hidden_size(model) -> int:
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    # Experts may run on a latent narrower than the model width (Hy4-Flash).
    widths = {m.hidden_size for m in model.modules() if isinstance(m, FusedMoE)}
    if len(widths) != 1:
        raise ValueError(f"CPU offload needs one MoE input width; got {sorted(widths)}")
    return widths.pop()


def register_runner_model(runner):
    if runner.is_draft_worker:
        return
    from sglang.srt.eplb.cpu_offload import get_cpu_offload_runtime
    from sglang.srt.eplb.cpu_offload.model_load_hook import register_model_moe_layers

    runtime = get_cpu_offload_runtime()
    if runtime is not None:
        if getattr(runner, "startup_weight_load", None) is not None:
            raise RuntimeError("CPU 专家登记需要完整权重，请关闭启动时的权重加载重叠")
        if getattr(runtime, "static_cold_map", None) is not None:
            # Dense layers keep a map row (layer ids are contiguous) but have no experts.
            expected = _model_moe_layer_ids(runner.model)
            registered = set(runtime.static_cold_luts)
            if (
                registered != expected
                or set(runtime.engine.registered_layers()) != expected
            ):
                raise RuntimeError(
                    f"静态冷专家权重未完整登记，缺少层 {sorted(expected - registered)}"
                )
            registered = len(registered)
        else:
            registered = register_model_moe_layers(runner.model, runtime)
        if runtime.is_active_locally() and not registered:
            raise RuntimeError("已启用 CPU 专家，但模型中没有成功登记的专家层")
    if step_trace.ENABLED and not _dump_real_kv_seed_path():
        step_trace.init_step_trace(runner._cpu_offload_view)


def prepare_graphs(runner):
    if not runner.is_draft_worker:
        runner._cpu_offload_view._init_cuda_graph_offload()


def finish_initialization(runner):
    """pinned 通信沿用原入口的逐 rank 启动线程核验。"""
    if os.environ.get("CPU_OFFLOAD_TRANSPORT") in ("pinned", "anonymous"):
        from sglang.srt.eplb.cpu_offload.transport_threads import record_rank_startup

        record_rank_startup(runner._cpu_offload_view.tp_rank)


_TAIL_TOKENS_LEN = 64


def _dump_real_kv_seed_path() -> str:
    return os.environ.get("SGLANG_DUMP_REAL_KV_SEED_PATH", "").strip()


class _RealKvSeedDumper:
    """Opt-in rank-0 dumper capturing real SWA+FP8 KV snapshots for Tier 1B Fake-PD."""

    def __init__(self):
        self.pending_tail_tokens: dict[int, list[int]] = {}
        self.docs: list[dict] = []
        self.saved_path: str | None = None
        self._last_batch = None

    def reset(self):
        self.pending_tail_tokens.clear()
        self.docs.clear()
        self.saved_path = None
        self._last_batch = None

    def on_forward_begin(self, forward_batch):
        self._last_batch = forward_batch
        mode = getattr(forward_batch, "forward_mode", None)
        if mode is None or not mode.is_extend():
            return
        input_ids = getattr(forward_batch, "input_ids", None)
        req_indices = getattr(forward_batch, "req_pool_indices", None)
        ext_lens = getattr(forward_batch, "extend_seq_lens", None)
        if input_ids is None or req_indices is None or ext_lens is None:
            return
        prefix_lens = getattr(forward_batch, "extend_prefix_lens", None)
        ridxs = req_indices.tolist()
        elens = ext_lens.tolist()
        plens = prefix_lens.tolist() if prefix_lens is not None else [0] * len(ridxs)
        offset = 0
        for ridx, elen, plen in zip(ridxs, elens, plens):
            ridx = int(ridx)
            elen = int(elen)
            if int(plen) == 0:
                self.pending_tail_tokens[ridx] = []
            buf = self.pending_tail_tokens.setdefault(ridx, [])
            if elen > 0:
                take = min(_TAIL_TOKENS_LEN, elen)
                chunk = input_ids[offset + elen - take : offset + elen].tolist()
                buf.extend(int(t) for t in chunk)
                if len(buf) > _TAIL_TOKENS_LEN:
                    del buf[:-_TAIL_TOKENS_LEN]
            offset += elen

    def on_forward_end(self, runner, dump_path: str):
        fb = self._last_batch
        self._last_batch = None
        if self.saved_path == dump_path or fb is None:
            return
        view = getattr(runner, "_cpu_offload_view", None)
        tp_rank = int(view.tp_rank) if view is not None else int(getattr(runner, "tp_rank", 0))
        if tp_rank != 0:
            return
        mode = getattr(fb, "forward_mode", None)
        if mode is None or not mode.is_decode():
            return
        req_indices = getattr(fb, "req_pool_indices", None)
        seq_lens = getattr(fb, "seq_lens", None)
        if req_indices is None or seq_lens is None:
            return

        target_docs = max(1, int(os.environ.get("SGLANG_DUMP_REAL_KV_SEED_DOCS", "4")))
        min_len = max(64, int(os.environ.get("SGLANG_DUMP_REAL_KV_SEED_MIN_LEN", "16384")))
        swa_window_cfg = max(1, int(os.environ.get("SGLANG_DUMP_REAL_KV_SEED_SWA_WINDOW", "512")))
        kv_pool = getattr(runner, "token_to_kv_pool", None)
        req_pool = getattr(runner, "req_to_token_pool", None)
        if (
            kv_pool is None
            or req_pool is None
            or not hasattr(kv_pool, "full_kv_pool")
            or not hasattr(kv_pool, "swa_kv_pool")
        ):
            return

        import torch

        ridxs = req_indices.tolist()
        slens = seq_lens.tolist()
        input_ids = getattr(fb, "input_ids", None)
        page_size = int(kv_pool.page_size)
        full_kv_pool = kv_pool.full_kv_pool
        swa_kv_pool = kv_pool.swa_kv_pool
        full_to_swa = kv_pool.full_to_swa_index_mapping
        req_to_token = req_pool.req_to_token

        synced = False
        for i, (ridx, slen) in enumerate(zip(ridxs, slens)):
            ridx = int(ridx)
            slen = int(slen)
            prompt_len = slen - 1
            if ridx not in self.pending_tail_tokens or prompt_len < min_len:
                continue
            tail = self.pending_tail_tokens.pop(ridx)
            if input_ids is not None and i < int(input_ids.shape[0]):
                tail.append(int(input_ids[i].item()))
            if not tail:
                tail = [1] * _TAIL_TOKENS_LEN
            elif len(tail) < _TAIL_TOKENS_LEN:
                tail = [tail[0]] * (_TAIL_TOKENS_LEN - len(tail)) + tail
            else:
                tail = tail[-_TAIL_TOKENS_LEN:]

            n_full = prompt_len // page_size
            rem = prompt_len % page_size
            n_pages = n_full + (1 if rem > 0 else 0)
            if n_pages <= 0:
                continue
            if not synced and req_to_token.is_cuda:
                torch.cuda.synchronize()
                synced = True

            live_full_slots = req_to_token[ridx, :slen].to(torch.int64)
            prompt_slots = live_full_slots[:prompt_len]
            full_pages = (
                (prompt_slots[: n_full * page_size : page_size] // page_size).to(
                    torch.int64
                )
                if n_full > 0
                else None
            )
            rem_slots = prompt_slots[n_full * page_size : prompt_len] if rem > 0 else None
            tail_page_idx = (
                (rem_slots[0] // page_size).to(torch.int64).reshape(1)
                if rem > 0
                else None
            )

            full_kv_layers = []
            kv_bytes = 0
            for buf in full_kv_pool.kv_buffer:
                raw = buf.view(torch.uint8)
                kv_bytes = int(raw.shape[-1])
                parts = []
                if n_full > 0:
                    num_buf_pages = int(raw.shape[0]) // page_size
                    raw_pages = raw[: num_buf_pages * page_size].reshape(
                        num_buf_pages, page_size, kv_bytes
                    )
                    parts.append(raw_pages[full_pages].cpu())
                if rem > 0:
                    raw_flat = raw.reshape(int(raw.shape[0]), -1)
                    tail_page = torch.zeros((1, page_size, kv_bytes), dtype=torch.uint8)
                    tail_page[0, :rem] = raw_flat[rem_slots].cpu()
                    parts.append(tail_page)
                full_kv_layers.append(
                    torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
                )
            full_kv = torch.stack(full_kv_layers, dim=0)

            if n_full > 0 and rem > 0:
                all_pages = torch.cat([full_pages, tail_page_idx], dim=0)
            elif rem > 0:
                all_pages = tail_page_idx
            else:
                all_pages = full_pages
            idx_layers = []
            index_page_bytes = 0
            for ibuf in full_kv_pool.index_key_cache.buffer:
                iraw = ibuf.view(torch.uint8)
                index_page_bytes = int(iraw.shape[-1])
                idx_layers.append(iraw[all_pages].cpu())
            full_index_k = torch.stack(idx_layers, dim=0)

            swa_window = min(swa_window_cfg, prompt_len)
            tail_full_slots = prompt_slots[prompt_len - swa_window : prompt_len]
            swa_slots = full_to_swa[tail_full_slots].to(torch.int64)
            if bool((swa_slots <= 0).any().item()) and slen >= swa_window:
                logger.warning(
                    "[real_kv_seed] prompt SWA tail had %d non-positive slots at "
                    "prompt_len=%d; falling back to live [:slen] window",
                    int((swa_slots <= 0).sum().item()),
                    prompt_len,
                )
                tail_full_slots = live_full_slots[slen - swa_window : slen]
                swa_slots = full_to_swa[tail_full_slots].to(torch.int64)
            swa_slots = swa_slots.clamp(min=0)
            swa_layers = []
            for sbuf in swa_kv_pool.kv_buffer:
                sraw = sbuf.view(torch.uint8).reshape(int(sbuf.shape[0]), -1)
                swa_layers.append(sraw[swa_slots].cpu())
            swa_kv = torch.stack(swa_layers, dim=0)

            self.docs.append(
                {
                    "doc_len": prompt_len,
                    "n_pages": n_pages,
                    "full_kv": full_kv,
                    "full_index_k": full_index_k,
                    "swa_kv": swa_kv,
                    "tail_token_ids": torch.tensor(tail, dtype=torch.int64),
                    "kv_bytes": kv_bytes,
                    "index_page_bytes": index_page_bytes,
                    "swa_window": swa_window,
                }
            )
            logger.info(
                "[real_kv_seed] captured doc %d/%d (req_pool_idx=%d, doc_len=%d, n_pages=%d, rem=%d)",
                len(self.docs),
                target_docs,
                ridx,
                prompt_len,
                n_pages,
                rem,
            )
            if len(self.docs) >= target_docs:
                self._flush_to_disk(dump_path, page_size, kv_pool)
                break

    def _flush_to_disk(self, dump_path: str, page_size: int, kv_pool):
        import torch

        d0 = self.docs[0]
        payload = {
            "schema_version": 2,
            "page_size": int(page_size),
            "kv_bytes_per_tok": int(d0["kv_bytes"]),
            "index_page_bytes": int(d0["index_page_bytes"]),
            "swa_window": int(d0["swa_window"]),
            "num_full_layers": int(d0["full_kv"].shape[0]),
            "num_swa_layers": int(d0["swa_kv"].shape[0]),
            "kv_dtype": str(getattr(kv_pool, "dtype", "")),
            "doc_lens": [int(d["doc_len"]) for d in self.docs],
            "doc_pages": [int(d["n_pages"]) for d in self.docs],
            "full_kv": torch.cat([d["full_kv"] for d in self.docs], dim=1).contiguous(),
            "full_index_k": torch.cat(
                [d["full_index_k"] for d in self.docs], dim=1
            ).contiguous(),
            "swa_kv": torch.stack([d["swa_kv"] for d in self.docs], dim=1).contiguous(),
            "doc_tail_token_ids": torch.stack(
                [d["tail_token_ids"] for d in self.docs], dim=0
            ).contiguous(),
        }
        parent = os.path.dirname(os.path.abspath(dump_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{dump_path}.tmp.{os.getpid()}"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, dump_path)
        self.saved_path = dump_path
        self.docs.clear()
        logger.info(
            "[real_kv_seed] saved %s (schema=v2, docs=%d, doc_lens=%s, total_pages=%d, kv_dtype=%s)",
            dump_path,
            len(payload["doc_pages"]),
            payload["doc_lens"],
            sum(payload["doc_pages"]),
            payload["kv_dtype"],
        )


_REAL_KV_SEED_DUMPER = _RealKvSeedDumper()


@contextmanager
def forward_scope(forward_batch):
    dump_path = _dump_real_kv_seed_path()
    if dump_path:
        _REAL_KV_SEED_DUMPER.on_forward_begin(forward_batch)
    step = None
    if step_trace.ENABLED and not dump_path and forward_batch.forward_mode.is_decode():
        step = step_trace.begin_step(forward_batch)
    try:
        yield
    except BaseException:
        if step is not None:
            step_trace.end_step(step, failed=True)
        raise
    else:
        if step is not None:
            step_trace.end_step(step)


def finish_forward(runner):
    if runner.is_draft_worker:
        return
    dump_path = _dump_real_kv_seed_path()
    if dump_path:
        _REAL_KV_SEED_DUMPER.on_forward_end(runner, dump_path)
    if runner.eplb_manager is not None:
        return
    from sglang.srt.eplb.cpu_offload import get_cpu_offload_runtime

    runtime = get_cpu_offload_runtime()
    if runtime is not None:
        runtime.tick_fast_loop()
