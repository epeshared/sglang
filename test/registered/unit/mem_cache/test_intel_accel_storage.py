# SPDX-License-Identifier: Apache-2.0
"""Unit tests for HiCacheIntelAccel, native SHM/DSA/IAA engine, and Hy4-flash SWA+DSA wiring."""

from __future__ import annotations

import multiprocessing
import os
import sys
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache.storage.intel_accel.intel_accel_native import IntelAccelArena


def _make_sparse_indexer_page(page_bytes: int, seed: int) -> torch.Tensor:
    """Mimic Hy4-flash FlashIndexPool (compress_ratio=4: 3/4 zeros, 1/4 quantized keys)."""
    g = torch.Generator().manual_seed(seed)
    buf = torch.zeros(page_bytes, dtype=torch.uint8)
    # Every 4-token group populates 1 active slot (132 B out of 528 B).
    for off in range(0, page_bytes - 132, 528):
        buf[off : off + 128] = torch.randint(1, 255, (128,), dtype=torch.uint8, generator=g)
        buf[off + 128 : off + 132] = torch.tensor([0x00, 0x00, 0x80, 0x3F], dtype=torch.uint8)
    return buf


def _reader_worker(
    shm_name: str,
    capacity: int,
    max_entries: int,
    keys: list[str],
    expected_kv_hex: list[str],
    expected_idx_hex: list[str],
    kv_size: int,
    idx_size: int,
    result_queue: multiprocessing.Queue,
) -> None:
    arena = IntelAccelArena(
        shm_name=shm_name,
        capacity_bytes=capacity,
        max_entries=max_entries,
        is_creator=False,
        unlink_on_close=False,
        numa_node=-1,
        enable_dsa=True,
        enable_iaa=True,
        prefault=False,
        cpu_threads=2,
    )
    try:
        ex_kv = arena.batch_exists(0, keys)
        ex_idx = arena.batch_exists(1, keys)
        if not all(ex_kv) or not all(ex_idx):
            result_queue.put(("FAIL", f"exists mismatch: kv={ex_kv}, idx={ex_idx}"))
            return

        kv_bufs = [torch.empty(kv_size, dtype=torch.uint8) for _ in keys]
        idx_bufs = [torch.empty(idx_size, dtype=torch.uint8) for _ in keys]
        ok_kv = arena.batch_get(0, keys, [b.data_ptr() for b in kv_bufs], [kv_size] * len(keys))
        ok_idx = arena.batch_get(1, keys, [b.data_ptr() for b in idx_bufs], [idx_size] * len(keys))
        if not all(ok_kv) or not all(ok_idx):
            result_queue.put(("FAIL", f"get mismatch: kv={ok_kv}, idx={ok_idx}"))
            return

        for i, (kv_b, idx_b) in enumerate(zip(kv_bufs, idx_bufs)):
            if kv_b.numpy().tobytes().hex() != expected_kv_hex[i]:
                result_queue.put(("FAIL", f"kv content mismatch at {i}"))
                return
            if idx_b.numpy().tobytes().hex() != expected_idx_hex[i]:
                result_queue.put(("FAIL", f"idx content mismatch at {i}"))
                return
        result_queue.put(("OK", len(keys)))
    finally:
        arena.close()


class _FakeHostPool:
    """Minimal page-first / layer-first host pool double implementing SGLang's HiCache API."""

    def __init__(self, num_pages: int, page_size: int, page_bytes: int, layout: str = "page_first"):
        self.page_size = page_size
        self.dcp_size = 1
        self.layout = layout
        self.page_bytes = page_bytes
        self.storage = torch.zeros((num_pages, page_bytes), dtype=torch.uint8)

    def get_page_buffer_meta(self, indices: torch.Tensor):
        assert len(indices) % self.page_size == 0
        ptrs = []
        base = self.storage.data_ptr()
        for i in range(0, len(indices), self.page_size):
            page_idx = int(indices[i].item()) // self.page_size
            ptrs.append(base + page_idx * self.page_bytes)
        return ptrs, [self.page_bytes] * len(ptrs)

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        return torch.empty(self.page_bytes, dtype=torch.uint8)

    def get_data_page(self, offset: int, flat: bool = True) -> torch.Tensor:
        return self.storage[offset // self.page_size].clone()

    def set_from_flat_data_page(self, offset: int, data: torch.Tensor) -> None:
        self.storage[offset // self.page_size].copy_(data)


class TestIntelAccelNativeArena(unittest.TestCase):
    def _unique_shm(self, tag: str) -> str:
        return f"/sglang_ut_{tag}_{os.getpid()}_{uuid.uuid4().hex[:8]}"

    def test_raw_and_sparse_indexer_roundtrip_and_compression(self):
        shm = self._unique_shm("roundtrip")
        kv_bytes = 503_808  # Exact Hy4-flash FP8 full_kv page bytes (12 * 64 * 656)
        idx_bytes = 101_376  # Exact Hy4-flash full_index_k page bytes (12 * 64 * 132)
        swa_bytes = 1_259_520  # Exact Hy4-flash FP8 swa_kv page bytes (30 * 64 * 656)

        arena = IntelAccelArena(
            shm_name=shm,
            capacity_bytes=32 * 1024 * 1024,
            max_entries=1024,
            is_creator=True,
            unlink_on_close=True,
            numa_node=-1,
            enable_dsa=True,
            enable_iaa=True,
            prefault=True,
            cpu_threads=2,
        )
        try:
            g = torch.Generator().manual_seed(42)
            n = 4
            keys = [f"page_{i}" for i in range(n)]
            kv_src = [torch.randint(0, 256, (kv_bytes,), dtype=torch.uint8, generator=g) for _ in range(n)]
            idx_src = [_make_sparse_indexer_page(idx_bytes, 100 + i) for i in range(n)]
            swa_src = [torch.randint(0, 256, (swa_bytes,), dtype=torch.uint8, generator=g) for _ in range(2)]

            self.assertEqual(
                arena.batch_put(0, keys, [t.data_ptr() for t in kv_src], [kv_bytes] * n, compress=False),
                [True] * n,
            )
            self.assertEqual(
                arena.batch_put(1, keys, [t.data_ptr() for t in idx_src], [idx_bytes] * n, compress=True),
                [True] * n,
            )
            self.assertEqual(
                arena.batch_put(2, keys[-2:], [t.data_ptr() for t in swa_src], [swa_bytes] * 2, compress=False),
                [True, True],
            )

            stats = arena.get_stats()
            # Sparse FlashIndexPool pattern must compress significantly (>3.0x).
            self.assertGreater(stats["indexer_compression_ratio"], 3.0)
            self.assertEqual(stats["active_entries"], 10)

            kv_dst = [torch.empty(kv_bytes, dtype=torch.uint8) for _ in range(n)]
            idx_dst = [torch.empty(idx_bytes, dtype=torch.uint8) for _ in range(n)]
            swa_dst = [torch.empty(swa_bytes, dtype=torch.uint8) for _ in range(2)]

            self.assertEqual(
                arena.batch_get(0, keys, [t.data_ptr() for t in kv_dst], [kv_bytes] * n),
                [True] * n,
            )
            self.assertEqual(
                arena.batch_get(1, keys, [t.data_ptr() for t in idx_dst], [idx_bytes] * n),
                [True] * n,
            )
            self.assertEqual(
                arena.batch_get(2, keys[-2:], [t.data_ptr() for t in swa_dst], [swa_bytes] * 2),
                [True, True],
            )
            for s, d in zip(kv_src, kv_dst):
                self.assertTrue(torch.equal(s, d))
            for s, d in zip(idx_src, idx_dst):
                self.assertTrue(torch.equal(s, d))
            for s, d in zip(swa_src, swa_dst):
                self.assertTrue(torch.equal(s, d))
            stats_after = arena.get_stats()
            if stats_after["iaa_wq_count"] > 0:
                self.assertEqual(stats_after["iaa_compress_ops"], n)
                self.assertEqual(stats_after["iaa_compress_fallback_ops"], 0)
                self.assertEqual(stats_after["iaa_decompress_ops"], n)
                self.assertEqual(stats_after["iaa_fallback_ops"], 0)
                self.assertEqual(stats_after["iaa_last_comp_status"], 0)
                self.assertEqual(stats_after["iaa_last_decomp_status"], 0)
        finally:
            arena.close()

    def test_incompressible_data_bypasses_expansion(self):
        shm = self._unique_shm("incomp")
        arena = IntelAccelArena(
            shm_name=shm,
            capacity_bytes=2 * 1024 * 1024,
            max_entries=128,
            is_creator=True,
            unlink_on_close=True,
            prefault=False,
        )
        try:
            raw = torch.frombuffer(bytearray(os.urandom(32768)), dtype=torch.uint8).clone()
            out = torch.empty_like(raw)
            self.assertEqual(
                arena.batch_put(1, ["rand0"], [raw.data_ptr()], [raw.numel()], compress=True),
                [True],
            )
            stats = arena.get_stats()
            # Must store raw without bloat when Deflate cannot shrink by >=5%.
            self.assertEqual(stats["indexer_stored_bytes"], raw.numel())
            self.assertEqual(
                arena.batch_get(1, ["rand0"], [out.data_ptr()], [out.numel()]),
                [True],
            )
            self.assertTrue(torch.equal(raw, out))
        finally:
            arena.close()

    def test_ring_buffer_wrap_eviction_and_large_batch(self):
        shm = self._unique_shm("evict")
        page_sz = 16384
        # Capacity fits ~8 pages; write 24 pages including a 10-page batch > capacity/2.
        arena = IntelAccelArena(
            shm_name=shm,
            capacity_bytes=8 * page_sz,
            max_entries=64,
            is_creator=True,
            unlink_on_close=True,
            prefault=False,
        )
        try:
            g = torch.Generator().manual_seed(7)
            pages = [torch.randint(0, 256, (page_sz,), dtype=torch.uint8, generator=g) for _ in range(24)]
            keys = [f"k{i}" for i in range(24)]
            # First batch of 10 pages exceeds capacity/2 and exercises in-batch wrap flush.
            self.assertEqual(
                arena.batch_put(0, keys[:10], [p.data_ptr() for p in pages[:10]], [page_sz] * 10),
                [True] * 10,
            )
            self.assertEqual(
                arena.batch_put(0, keys[10:], [p.data_ptr() for p in pages[10:]], [page_sz] * 14),
                [True] * 14,
            )
            stats = arena.get_stats()
            self.assertGreaterEqual(stats["evictions"], 16)
            exists = arena.batch_exists(0, keys)
            # Oldest keys must be evicted; newest tail must survive bit-exact.
            self.assertFalse(exists[0])
            self.assertTrue(all(exists[-6:]))
            tail_dst = [torch.empty(page_sz, dtype=torch.uint8) for _ in range(6)]
            self.assertEqual(
                arena.batch_get(0, keys[-6:], [t.data_ptr() for t in tail_dst], [page_sz] * 6),
                [True] * 6,
            )
            for s, d in zip(pages[-6:], tail_dst):
                self.assertTrue(torch.equal(s, d))
        finally:
            arena.close()

    def test_multiprocess_mla_dedup_concurrent_readers(self):
        shm = self._unique_shm("mp")
        cap = 16 * 1024 * 1024
        max_entries = 512
        kv_sz = 65_536
        idx_sz = 32_768
        keys = [f"mp_key_{i}" for i in range(6)]

        arena = IntelAccelArena(
            shm_name=shm,
            capacity_bytes=cap,
            max_entries=max_entries,
            is_creator=True,
            unlink_on_close=True,
            prefault=True,
        )
        try:
            g = torch.Generator().manual_seed(99)
            kv_src = [torch.randint(0, 256, (kv_sz,), dtype=torch.uint8, generator=g) for _ in keys]
            idx_src = [_make_sparse_indexer_page(idx_sz, 200 + i) for i in range(len(keys))]
            self.assertEqual(
                arena.batch_put(0, keys, [t.data_ptr() for t in kv_src], [kv_sz] * len(keys), compress=False),
                [True] * len(keys),
            )
            self.assertEqual(
                arena.batch_put(1, keys, [t.data_ptr() for t in idx_src], [idx_sz] * len(keys), compress=True),
                [True] * len(keys),
            )

            expected_kv_hex = [t.numpy().tobytes().hex() for t in kv_src]
            expected_idx_hex = [t.numpy().tobytes().hex() for t in idx_src]
            ctx = multiprocessing.get_context("spawn")
            q: multiprocessing.Queue = ctx.Queue()
            procs = [
                ctx.Process(
                    target=_reader_worker,
                    args=(shm, cap, max_entries, keys, expected_kv_hex, expected_idx_hex, kv_sz, idx_sz, q),
                )
                for _ in range(4)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=30)
                self.assertEqual(p.exitcode, 0)
            results = [q.get(timeout=5) for _ in procs]
            for status, detail in results:
                self.assertEqual(status, "OK", detail)
        finally:
            arena.close()


class TestHiCacheIntelAccelBackend(unittest.TestCase):
    def test_v1_v2_and_trailing_pages_protocol(self):
        # Skip gracefully only if full SGLang deps (e.g. msgspec) are absent.
        try:
            from sglang.srt.mem_cache.hicache_storage import (
                HiCacheStorageConfig,
                PoolHitPolicy,
                PoolName,
                PoolTransfer,
            )
            from sglang.srt.mem_cache.storage.intel_accel.intel_accel_store import (
                HiCacheIntelAccel,
            )
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional SGLang dependency unavailable locally: {exc}")

        for layout in ("page_first", "layer_first"):
            with self.subTest(layout=layout):
                shm = f"/sglang_store_{layout}_{os.getpid()}_{uuid.uuid4().hex[:6]}"
                page_size = 64
                kv_pool = _FakeHostPool(16, page_size, 32_768, layout=layout)
                idx_pool = _FakeHostPool(16, page_size, 16_384, layout=layout)
                swa_pool = _FakeHostPool(16, page_size, 16_384, layout=layout)

                g = torch.Generator().manual_seed(123)
                for p in range(6):
                    kv_pool.storage[p].copy_(torch.randint(0, 256, (32_768,), dtype=torch.uint8, generator=g))
                    idx_pool.storage[p].copy_(_make_sparse_indexer_page(16_384, 300 + p))
                    swa_pool.storage[p].copy_(torch.randint(0, 256, (16_384,), dtype=torch.uint8, generator=g))

                cfg = HiCacheStorageConfig(
                    tp_rank=0,
                    tp_size=8,
                    pp_rank=0,
                    pp_size=1,
                    attn_cp_rank=0,
                    attn_cp_size=1,
                    is_mla_model=True,
                    enable_storage_metrics=False,
                    is_page_first_layout=(layout == "page_first"),
                    model_name="Hy4-flash",
                    extra_config={
                        "shm_name": shm,
                        "capacity_bytes": 8 * 1024 * 1024,
                        "max_entries": 256,
                        "prefault": False,
                    },
                )
                store = HiCacheIntelAccel(cfg, kv_pool)
                try:
                    store.register_mem_host_pool_v2(idx_pool, PoolName.INDEXER)
                    store.register_mem_host_pool_v2(swa_pool, PoolName.SWA)

                    keys = [f"h{p}" for p in range(6)]
                    indices_all = torch.arange(6 * page_size, dtype=torch.int64)
                    # Write all 6 KV + INDEXER pages, but only trailing 2 SWA pages (pages 4, 5).
                    self.assertEqual(store.batch_set_v1(keys, indices_all), [True] * 6)
                    swa_indices_tail = torch.arange(4 * page_size, 6 * page_size, dtype=torch.int64)
                    v2_res = store.batch_set_v2(
                        [
                            PoolTransfer(name=PoolName.INDEXER, host_indices=indices_all, keys=keys),
                            PoolTransfer(name=PoolName.SWA, host_indices=swa_indices_tail, keys=keys[4:6]),
                        ]
                    )
                    self.assertEqual(v2_res[PoolName.INDEXER], [True] * 6)
                    self.assertEqual(v2_res[PoolName.SWA], [True, True])

                    # batch_exists_v2: ALL_PAGES on INDEXER + TRAILING_PAGES(2) on SWA -> only prefix len 6 is restorable!
                    ex = store.batch_exists_v2(
                        keys,
                        pool_transfers=[
                            PoolTransfer(name=PoolName.INDEXER, hit_policy=PoolHitPolicy.ALL_PAGES),
                            PoolTransfer(
                                name=PoolName.SWA,
                                keys=keys[4:6],
                                hit_policy=PoolHitPolicy.TRAILING_PAGES,
                            ),
                        ],
                    )
                    self.assertEqual(ex.kv_hit_pages, 6)
                    self.assertEqual(ex.restorable_prefix_pages, [6])

                    # Read back into pages 8..13 and verify bit-exact equality.
                    dst_indices = torch.arange(8 * page_size, 14 * page_size, dtype=torch.int64)
                    dst_swa = torch.arange(12 * page_size, 14 * page_size, dtype=torch.int64)
                    self.assertEqual(store.batch_get_v1(keys, dst_indices), [True] * 6)
                    get_v2 = store.batch_get_v2(
                        [
                            PoolTransfer(name=PoolName.INDEXER, host_indices=dst_indices, keys=keys),
                            PoolTransfer(name=PoolName.SWA, host_indices=dst_swa, keys=keys[4:6]),
                        ]
                    )
                    self.assertEqual(get_v2[PoolName.INDEXER], [True] * 6)
                    self.assertEqual(get_v2[PoolName.SWA], [True, True])
                    self.assertTrue(torch.equal(kv_pool.storage[:6], kv_pool.storage[8:14]))
                    self.assertTrue(torch.equal(idx_pool.storage[:6], idx_pool.storage[8:14]))
                    self.assertTrue(torch.equal(swa_pool.storage[4:6], swa_pool.storage[12:14]))
                    self.assertGreater(store.get_accel_stats()["indexer_compression_ratio"], 3.0)
                finally:
                    store.close()


if __name__ == "__main__":
    unittest.main()
