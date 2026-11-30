# SPDX-License-Identifier: Apache-2.0
"""Intel DSA + IAA v2.0 accelerated Host DRAM L3 storage backend for SGLang HiCache.

Key design principles tailored to Hy4-flash (FP8 MLA + 12 Full DSA + 30 SWA):
  - Process-shared unpinned L3 DRAM arena: TP rank 0 writes one deduplicated
    copy (when ``storage_config.is_rank_replicated`` is True) and all TP ranks
    attach and read concurrently via NUMA-local Intel DSA / IAA queues.
  - Entropy-aware selective compression:
      * ``PoolName.KV`` (FP8 full_kv, ~7.12 bit/byte, ~1.145x Deflate) -> raw
        passthrough via Intel DSA batch copy (zero compression overhead).
      * ``PoolName.INDEXER`` (sparse full_index_k, ~2.40 bit/byte, ~4.77x) ->
        compressed on async rank-0 backup and decompressed on critical Prefill
        read via Intel IAA v2.0 hardware queues (~1 ms / 100K).
      * ``PoolName.SWA`` (trailing 512-token window, ~10 MB/100K) -> raw
        passthrough via Intel DSA batch copy.
  - Full HiCacheStorage v1 + v2 contract including ``PoolHitPolicy.ALL_PAGES``
    and ``PoolHitPolicy.TRAILING_PAGES`` (``restorable_prefix_pages``).
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Sequence

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    l3_page_span,
)
from sglang.srt.mem_cache.storage.intel_accel.intel_accel_native import IntelAccelArena

if TYPE_CHECKING:
    from sglang.srt.mem_cache.pool_host import HostKVCache

logger = logging.getLogger(__name__)

_DIRECT_IO_LAYOUTS = frozenset({"page_first", "page_first_direct"})
_DEFAULT_CAPACITY_GB = 64.0
_DEFAULT_COMPRESS_POOLS = (str(PoolName.INDEXER),)

_WELL_KNOWN_POOL_IDS: dict[str, int] = {
    str(PoolName.KV): 0,
    str(PoolName.INDEXER): 1,
    str(PoolName.SWA): 2,
    str(PoolName.INDEXER_SCALE): 3,
    str(PoolName.MAMBA): 4,
    str(PoolName.DRAFT): 5,
    str(PoolName.DRAFT_INDEXER): 6,
    str(PoolName.DRAFT_SWA): 7,
}


def _detect_numa_node_count() -> int:
    node_dir = Path("/sys/devices/system/node")
    if not node_dir.is_dir():
        return 1
    count = sum(
        1
        for entry in node_dir.iterdir()
        if entry.name.startswith("node") and entry.name[4:].isdigit()
    )
    return max(1, count)


def _infer_rank_numa(storage_config: HiCacheStorageConfig, extra_config: dict) -> int:
    if "numa_node" in extra_config:
        return int(extra_config["numa_node"])
    rank_to_numa = extra_config.get("rank_to_numa")
    if isinstance(rank_to_numa, dict):
        key_str = str(storage_config.tp_rank)
        if key_str in rank_to_numa:
            return int(rank_to_numa[key_str])
        if storage_config.tp_rank in rank_to_numa:
            return int(rank_to_numa[storage_config.tp_rank])
    num_nodes = _detect_numa_node_count()
    if num_nodes <= 1 or storage_config.tp_size <= 1:
        return 0
    ranks_per_node = max(1, (storage_config.tp_size + num_nodes - 1) // num_nodes)
    return min(num_nodes - 1, storage_config.tp_rank // ranks_per_node)


def _pool_id_for_name(pool_name: str) -> int:
    name = str(pool_name)
    if name in _WELL_KNOWN_POOL_IDS:
        return _WELL_KNOWN_POOL_IDS[name]
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=4).digest()
    return 100 + (int.from_bytes(digest, "little") & 0x00FFFFFF)


def _flatten_page_meta(
    ptr_list: Sequence[Any], size_list: Sequence[Any], expected_pages: int
) -> tuple[list[int], list[int]] | None:
    """Validate 1-contiguous-buffer-per-page metadata returned by get_page_buffer_meta."""
    if len(ptr_list) != expected_pages or len(size_list) != expected_pages:
        return None
    flat_ptrs: list[int] = []
    flat_sizes: list[int] = []
    for p, s in zip(ptr_list, size_list):
        if isinstance(p, (list, tuple)):
            if len(p) != 1 or not isinstance(s, (list, tuple)) or len(s) != 1:
                return None
            flat_ptrs.append(int(p[0]))
            flat_sizes.append(int(s[0]))
        else:
            flat_ptrs.append(int(p))
            flat_sizes.append(int(s))
    return flat_ptrs, flat_sizes


class HiCacheIntelAccel(HiCacheStorage):
    """Host DRAM L3 prefix cache backed by shared memory, Intel DSA, and Intel IAA v2.0."""

    def __init__(
        self,
        storage_config: HiCacheStorageConfig,
        mem_pool_host: Optional[HostKVCache] = None,
    ) -> None:
        self.storage_config = storage_config
        self.mem_pool_host = mem_pool_host
        extra = dict(storage_config.extra_config or {})

        self.enable_storage_metrics = bool(storage_config.enable_storage_metrics)
        self._is_rank_replicated = bool(storage_config.is_rank_replicated)
        self._is_writer = bool(storage_config.is_storage_writer)
        self._numa_node = _infer_rank_numa(storage_config, extra)

        capacity_gb = float(extra.get("capacity_gb", _DEFAULT_CAPACITY_GB))
        capacity_bytes = int(extra.get("capacity_bytes", int(capacity_gb * (1024**3))))
        if capacity_bytes < 64 * 1024:
            raise ValueError(
                f"HiCacheIntelAccel capacity_bytes must be >= 65536, got {capacity_bytes}"
            )
        default_max_entries = max(4096, min(4_000_000, capacity_bytes // (128 * 1024)))
        max_entries = int(extra.get("max_entries", default_max_entries))

        compress_pools_cfg = extra.get("compress_pools", _DEFAULT_COMPRESS_POOLS)
        self._compress_pools = frozenset(str(p) for p in compress_pools_cfg)

        shm_name = extra.get("shm_name")
        if not shm_name:
            tag_src = (
                f"{storage_config.model_name or 'model'}:"
                f"pp{storage_config.pp_rank}:dp{storage_config.dp_rank}:"
                f"dcp{storage_config.dcp_rank}"
            )
            if not self._is_rank_replicated:
                tag_src += f":tp{storage_config.tp_rank}"
            tag = hashlib.sha256(tag_src.encode("utf-8")).hexdigest()[:10]
            shm_name = f"/sglang_ia_{os.getppid()}_{tag}"
        elif not self._is_rank_replicated and extra.get("append_rank_suffix", True):
            shm_name = f"{shm_name}_tp{storage_config.tp_rank}"

        is_creator = (
            bool(extra["is_creator"])
            if "is_creator" in extra
            else (self._is_writer or not self._is_rank_replicated)
        )
        unlink_on_close = bool(extra.get("unlink_on_close", is_creator))

        self.arena = IntelAccelArena(
            shm_name=shm_name,
            capacity_bytes=capacity_bytes,
            max_entries=max_entries,
            is_creator=is_creator,
            unlink_on_close=unlink_on_close,
            numa_node=self._numa_node,
            enable_dsa=bool(extra.get("enable_dsa", True)),
            enable_iaa=bool(extra.get("enable_iaa", True)),
            prefault=bool(extra.get("prefault", True)),
            cpu_threads=int(extra.get("cpu_threads", 4)),
        )

        self.registered_pools: dict[str, Any] = {}
        self._pool_direct_io: dict[str, bool] = {}
        if mem_pool_host is not None:
            self.register_mem_host_pool_v2(mem_pool_host, PoolName.KV)

        self._metrics_lock = threading.Lock()
        self._prefetch_pgs: list[int] = []
        self._backup_pgs: list[int] = []
        self._prefetch_bandwidth: list[float] = []
        self._backup_bandwidth: list[float] = []

        stats = self.arena.get_stats()
        logger.info(
            "HiCacheIntelAccel ready: shm=%s tp=%d/%d writer=%s replicated=%s "
            "numa=%d cap=%.2f GiB dsa_wqs=%d iaa_wqs=%d compress_pools=%s",
            self.arena.shm_name,
            storage_config.tp_rank,
            storage_config.tp_size,
            self._is_writer,
            self._is_rank_replicated,
            self._numa_node,
            capacity_bytes / (1024**3),
            stats.get("dsa_wq_count", 0),
            stats.get("iaa_wq_count", 0),
            sorted(self._compress_pools),
        )

    def register_mem_pool_host(self, mem_pool_host: HostKVCache) -> None:
        self.mem_pool_host = mem_pool_host
        self.register_mem_host_pool_v2(mem_pool_host, PoolName.KV)

    def register_mem_host_pool_v2(
        self, host_pool: HostKVCache, pool_name: str = PoolName.KV
    ) -> None:
        name = str(pool_name)
        self.registered_pools[name] = host_pool
        if name == str(PoolName.KV):
            self.mem_pool_host = host_pool
        layout = getattr(host_pool, "layout", "")
        has_meta = callable(getattr(host_pool, "get_page_buffer_meta", None))
        self._pool_direct_io[name] = (layout in _DIRECT_IO_LAYOUTS) and has_meta

    def _should_compress(self, pool_name: str) -> bool:
        return str(pool_name) in self._compress_pools

    def _record_io_metrics(
        self, *, prefetch: bool, pages: int, num_bytes: int, elapsed_s: float
    ) -> None:
        if not self.enable_storage_metrics or pages == 0:
            return
        bw_gbps = num_bytes / 1e9 / max(elapsed_s, 1e-9)
        with self._metrics_lock:
            if prefetch:
                self._prefetch_pgs.append(pages)
                self._prefetch_bandwidth.append(bw_gbps)
            else:
                self._backup_pgs.append(pages)
                self._backup_bandwidth.append(bw_gbps)

    def _transfer_pool_pages(
        self,
        pool_name: str,
        host_pool: Any,
        keys: Sequence[str],
        host_indices: Optional[torch.Tensor],
        *,
        read: bool,
    ) -> tuple[list[bool], int, int]:
        n = len(keys)
        if n == 0:
            return [], 0, 0
        page_span = l3_page_span(host_pool)
        expected = n * page_span
        if host_indices is None or host_indices.numel() != expected:
            logger.error(
                "HiCacheIntelAccel %s indices mismatch for pool=%s: expected %d, got %d",
                "get" if read else "set",
                pool_name,
                expected,
                host_indices.numel() if host_indices is not None else 0,
            )
            return [False] * n, 0, 0

        pid = _pool_id_for_name(pool_name)
        compress = self._should_compress(pool_name)

        # Fast zero-copy path for page_first / page_first_direct host pools.
        if self._pool_direct_io.get(str(pool_name), False):
            ptr_list, size_list = host_pool.get_page_buffer_meta(host_indices)
            flattened = _flatten_page_meta(ptr_list, size_list, n)
            if flattened is not None:
                ptrs, sizes = flattened
                if read:
                    results = self.arena.batch_get(pid, keys, ptrs, sizes)
                else:
                    results = self.arena.batch_put(
                        pid, keys, ptrs, sizes, compress=compress
                    )
                moved_bytes = sum(s for ok, s in zip(results, sizes) if ok)
                return results, sum(results), moved_bytes

        # Staged fallback for layer_first or non-contiguous host pool layouts.
        offsets = [int(host_indices[i * page_span].item()) for i in range(n)]
        if read:
            staging = [host_pool.get_dummy_flat_data_page().contiguous() for _ in range(n)]
            ptrs = [t.data_ptr() for t in staging]
            sizes = [t.numel() * t.element_size() for t in staging]
            results = self.arena.batch_get(pid, keys, ptrs, sizes)
            for ok, offset, buf in zip(results, offsets, staging):
                if ok:
                    host_pool.set_from_flat_data_page(offset, buf)
            moved_bytes = sum(s for ok, s in zip(results, sizes) if ok)
            return results, sum(results), moved_bytes

        pages = [host_pool.get_data_page(offset, flat=True).contiguous() for offset in offsets]
        ptrs = [t.data_ptr() for t in pages]
        sizes = [t.numel() * t.element_size() for t in pages]
        results = self.arena.batch_put(pid, keys, ptrs, sizes, compress=compress)
        moved_bytes = sum(s for ok, s in zip(results, sizes) if ok)
        return results, sum(results), moved_bytes

    # ----- Legacy single/batch tensor interface ------------------------------

    def get(
        self,
        key: str,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> torch.Tensor | None:
        if target_location is None:
            return None
        buf = target_location.contiguous()
        ok = self.arena.batch_get(
            _pool_id_for_name(PoolName.KV),
            [key],
            [buf.data_ptr()],
            [buf.numel() * buf.element_size()],
        )[0]
        if not ok:
            return None
        if buf is not target_location:
            target_location.copy_(buf)
        return target_location

    def batch_get(
        self,
        keys: List[str],
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> List[torch.Tensor | None]:
        if not keys or target_locations is None:
            return [None] * len(keys)
        bufs = [t.contiguous() for t in target_locations]
        ptrs = [t.data_ptr() for t in bufs]
        sizes = [t.numel() * t.element_size() for t in bufs]
        hits = self.arena.batch_get(_pool_id_for_name(PoolName.KV), keys, ptrs, sizes)
        out: list[torch.Tensor | None] = []
        for ok, orig, buf in zip(hits, target_locations, bufs):
            if not ok:
                out.append(None)
            else:
                if buf is not orig:
                    orig.copy_(buf)
                out.append(orig)
        return out

    def set(
        self,
        key: str,
        value: Optional[Any] = None,
        target_location: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        if value is None:
            return False
        buf = value.contiguous()
        return self.arena.batch_put(
            _pool_id_for_name(PoolName.KV),
            [key],
            [buf.data_ptr()],
            [buf.numel() * buf.element_size()],
            compress=self._should_compress(PoolName.KV),
        )[0]

    def batch_set(
        self,
        keys: List[str],
        values: Optional[Any] = None,
        target_locations: Optional[Any] = None,
        target_sizes: Optional[Any] = None,
    ) -> bool:
        if not keys or values is None:
            return True
        bufs = [t.contiguous() for t in values]
        ptrs = [t.data_ptr() for t in bufs]
        sizes = [t.numel() * t.element_size() for t in bufs]
        res = self.arena.batch_put(
            _pool_id_for_name(PoolName.KV),
            keys,
            ptrs,
            sizes,
            compress=self._should_compress(PoolName.KV),
        )
        return all(res)

    def exists(self, key: str) -> bool:
        return self.arena.batch_exists(_pool_id_for_name(PoolName.KV), [key])[0]

    def batch_exists(
        self,
        keys: List[str],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> int:
        if not keys:
            return 0
        present = self.arena.batch_exists(_pool_id_for_name(PoolName.KV), keys)
        for i, ok in enumerate(present):
            if not ok:
                return i
        return len(keys)

    # ----- Zero-copy v1 / v2 HiCacheStorage interface ------------------------

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> PoolTransferResult:
        if not keys:
            return PoolTransferResult.empty()

        kv_present = self.arena.batch_exists(_pool_id_for_name(PoolName.KV), keys)
        kv_pages = next((i for i, ok in enumerate(kv_present) if not ok), len(keys))
        if kv_pages == 0:
            return PoolTransferResult.empty()

        hit_count: dict[str, int] = {PoolName.KV: kv_pages}
        restorable = list(range(1, kv_pages + 1))
        prefix_keys = keys[:kv_pages]

        for transfer in pool_transfers or []:
            if not restorable:
                break
            name = transfer.name
            present = self.arena.batch_exists(_pool_id_for_name(name), prefix_keys)
            if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
                boundary = next(
                    (i for i, ok in enumerate(present) if not ok), kv_pages
                )
                pool_restorable = set(range(1, boundary + 1))
            elif transfer.hit_policy == PoolHitPolicy.TRAILING_PAGES:
                trailing = max(1, len(transfer.keys) if transfer.keys else 1)
                pool_restorable = set()
                for prefix_len in range(1, kv_pages + 1):
                    start = max(0, prefix_len - trailing)
                    if all(present[i] for i in range(start, prefix_len)):
                        pool_restorable.add(prefix_len)
                boundary = max(pool_restorable, default=0)
            elif transfer.hit_policy == PoolHitPolicy.BLOCK_GROUPS:
                block_pages = max(1, transfer.block_pages)
                group_pages = max(1, transfer.group_pages)
                full_groups = 0
                for g in range(kv_pages // group_pages):
                    if all(
                        present[i]
                        for i in range(g * group_pages, (g + 1) * group_pages)
                    ):
                        full_groups += 1
                    else:
                        break
                boundary = full_groups * block_pages
                if boundary:
                    hit_count[name] = boundary
                continue
            else:
                raise ValueError(f"Unsupported pool hit policy: {transfer.hit_policy}")

            if boundary:
                hit_count[name] = boundary
            restorable = [p for p in restorable if p in pool_restorable]

        final_pages = restorable[-1] if restorable else 0
        return PoolTransferResult(final_pages, hit_count, restorable)

    def batch_get_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        start = time.perf_counter()
        results, pages, num_bytes = self._transfer_pool_pages(
            PoolName.KV, self.mem_pool_host, keys, host_indices, read=True
        )
        self._record_io_metrics(
            prefetch=True,
            pages=pages,
            num_bytes=num_bytes,
            elapsed_s=time.perf_counter() - start,
        )
        return results

    def batch_set_v1(
        self,
        keys: List[str],
        host_indices: torch.Tensor,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> List[bool]:
        start = time.perf_counter()
        results, pages, num_bytes = self._transfer_pool_pages(
            PoolName.KV, self.mem_pool_host, keys, host_indices, read=False
        )
        self._record_io_metrics(
            prefetch=False,
            pages=pages,
            num_bytes=num_bytes,
            elapsed_s=time.perf_counter() - start,
        )
        return results

    def _batch_io_v2(
        self, transfers: List[PoolTransfer], *, read: bool
    ) -> dict[str, List[bool]]:
        start = time.perf_counter()
        results: dict[str, List[bool]] = {}
        pages = 0
        num_bytes = 0
        for transfer in transfers:
            pool_name = str(transfer.name)
            host_pool = self.registered_pools.get(pool_name)
            keys = transfer.keys or []
            if host_pool is None:
                logger.error("HiCacheIntelAccel pool %s not registered", pool_name)
                results[transfer.name] = [False] * len(keys)
                continue
            tr_res, tr_pages, tr_bytes = self._transfer_pool_pages(
                pool_name,
                host_pool,
                keys,
                transfer.host_indices,
                read=read,
            )
            results[transfer.name] = tr_res
            pages = max(pages, tr_pages)
            num_bytes += tr_bytes
        self._record_io_metrics(
            prefetch=read,
            pages=pages,
            num_bytes=num_bytes,
            elapsed_s=time.perf_counter() - start,
        )
        return results

    def batch_get_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        return self._batch_io_v2(transfers, read=True)

    def batch_set_v2(
        self,
        transfers: List[PoolTransfer],
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
    ) -> dict[str, List[bool]]:
        return self._batch_io_v2(transfers, read=False)

    def clear(self) -> bool:
        return self.arena.clear()

    def get_accel_stats(self) -> dict[str, int | float]:
        return self.arena.get_stats()

    def get_stats(self):
        if not self.enable_storage_metrics:
            return None
        from sglang.srt.observability.metrics_collector import StorageMetrics

        with self._metrics_lock:
            metrics = StorageMetrics(
                prefetch_pgs=self._prefetch_pgs,
                backup_pgs=self._backup_pgs,
                prefetch_bandwidth=self._prefetch_bandwidth,
                backup_bandwidth=self._backup_bandwidth,
            )
            self._prefetch_pgs = []
            self._backup_pgs = []
            self._prefetch_bandwidth = []
            self._backup_bandwidth = []
        return metrics

    def close(self) -> None:
        try:
            stats = self.arena.get_stats()
            if stats:
                logger.info(
                    "HiCacheIntelAccel closing (tp=%d): put_pages=%d get_hits=%d "
                    "get_misses=%d evictions=%d raw=%.1fMB stored=%.1fMB "
                    "idx_ratio=%.2fx iaa_comp=%d/%d iaa_decomp=%d/%d "
                    "iaa_err=0x%x/0x%x dsa_ops=%d dsa_fb=%d",
                    self.storage_config.tp_rank,
                    stats.get("put_pages", 0),
                    stats.get("get_hits", 0),
                    stats.get("get_misses", 0),
                    stats.get("evictions", 0),
                    stats.get("raw_bytes_written", 0) / 1e6,
                    stats.get("stored_bytes_written", 0) / 1e6,
                    stats.get("indexer_compression_ratio", 1.0),
                    stats.get("iaa_compress_ops", 0),
                    stats.get("iaa_compress_fallback_ops", 0),
                    stats.get("iaa_decompress_ops", 0),
                    stats.get("iaa_fallback_ops", 0),
                    stats.get("iaa_last_comp_status", 0),
                    stats.get("iaa_last_decomp_status", 0),
                    stats.get("dsa_ops", 0),
                    stats.get("dsa_fallback_ops", 0),
                )
        except Exception:
            pass
        self.arena.close()
