# SPDX-License-Identifier: Apache-2.0
"""ctypes loader and auto-builder for the native Intel DSA/IAA + SHM L3 engine."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)

_CSRC_PATH = Path(__file__).resolve().parent / "csrc" / "intel_accel_native.cpp"
_LIB_CACHE: ctypes.CDLL | None = None


class IntelAccelStatsC(ctypes.Structure):
    _fields_ = [
        ("put_pages", ctypes.c_uint64),
        ("get_pages", ctypes.c_uint64),
        ("get_hits", ctypes.c_uint64),
        ("get_misses", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("raw_bytes_written", ctypes.c_uint64),
        ("stored_bytes_written", ctypes.c_uint64),
        ("indexer_raw_bytes", ctypes.c_uint64),
        ("indexer_stored_bytes", ctypes.c_uint64),
        ("dsa_ops", ctypes.c_uint64),
        ("dsa_fallback_ops", ctypes.c_uint64),
        ("iaa_compress_ops", ctypes.c_uint64),
        ("iaa_compress_fallback_ops", ctypes.c_uint64),
        ("iaa_decompress_ops", ctypes.c_uint64),
        ("iaa_fallback_ops", ctypes.c_uint64),
        ("iaa_last_comp_status", ctypes.c_uint32),
        ("iaa_last_decomp_status", ctypes.c_uint32),
        ("used_data_bytes", ctypes.c_uint64),
        ("data_capacity_bytes", ctypes.c_uint64),
        ("active_entries", ctypes.c_uint32),
        ("max_entries", ctypes.c_uint32),
        ("dsa_wq_count", ctypes.c_int32),
        ("iaa_wq_count", ctypes.c_int32),
        ("dsa_last_errno", ctypes.c_int32),
        ("iaa_last_errno", ctypes.c_int32),
        ("dsa_found_devices", ctypes.c_int32),
        ("iaa_found_devices", ctypes.c_int32),
    ]


def _default_build_dir() -> Path:
    base = (
        os.environ.get("SGLANG_CACHE_DIR")
        or os.environ.get("TMPDIR")
        or tempfile.gettempdir()
    )
    out = Path(base) / "intel_accel_native"
    out.mkdir(parents=True, exist_ok=True)
    return out


def build_or_load_native_lib(build_dir: Path | None = None) -> ctypes.CDLL:
    """Compile (once, race-free across TP workers) and load libhy4_intel_accel.so."""
    global _LIB_CACHE
    if _LIB_CACHE is not None and build_dir is None:
        return _LIB_CACHE

    src_bytes = _CSRC_PATH.read_bytes()
    digest = hashlib.sha256(src_bytes).hexdigest()[:12]
    target_dir = build_dir or _default_build_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    so_path = target_dir / f"libhy4_intel_accel_{digest}.so"
    lock_path = target_dir / f"libhy4_intel_accel_{digest}.lock"

    if not so_path.exists():
        with open(lock_path, "w") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                if not so_path.exists():
                    cxx = os.environ.get("CXX", "g++")
                    tmp_so = target_dir / f".tmp_{os.getpid()}_{digest}.so"
                    cmd = [
                        cxx,
                        "-O3",
                        "-std=c++17",
                        "-shared",
                        "-fPIC",
                        "-pthread",
                        str(_CSRC_PATH),
                        "-o",
                        str(tmp_so),
                        "-lz",
                        "-lrt",
                    ]
                    res = subprocess.run(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        check=False,
                    )
                    if res.returncode != 0:
                        try:
                            tmp_so.unlink(missing_ok=True)
                        except OSError:
                            pass
                        raise RuntimeError(
                            f"Failed to compile {_CSRC_PATH} (rc={res.returncode}):\n"
                            f"{res.stderr}"
                        )
                    os.replace(tmp_so, so_path)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    lib = ctypes.CDLL(str(so_path))
    _configure_signatures(lib)
    if build_dir is None:
        _LIB_CACHE = lib
    return lib


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.intel_accel_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.intel_accel_open.restype = ctypes.c_void_p

    lib.intel_accel_close.argtypes = [ctypes.c_void_p]
    lib.intel_accel_close.restype = None

    lib.intel_accel_clear.argtypes = [ctypes.c_void_p]
    lib.intel_accel_clear.restype = ctypes.c_int

    lib.intel_accel_batch_exists.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.intel_accel_batch_exists.restype = ctypes.c_int

    lib.intel_accel_batch_put.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.intel_accel_batch_put.restype = ctypes.c_int

    lib.intel_accel_batch_get.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.intel_accel_batch_get.restype = ctypes.c_int

    lib.intel_accel_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(IntelAccelStatsC),
    ]
    lib.intel_accel_get_stats.restype = ctypes.c_int


def _pack_keys(keys: Sequence[str]):
    n = len(keys)
    encoded = [k.encode("utf-8") for k in keys]
    c_keys = (ctypes.c_char_p * n)(*encoded)
    c_lens = (ctypes.c_uint32 * n)(*(len(b) for b in encoded))
    return c_keys, c_lens, encoded


class IntelAccelArena:
    """Process-shared L3 DRAM arena accelerated by Intel DSA and Intel IAA v2.0."""

    def __init__(
        self,
        *,
        shm_name: str,
        capacity_bytes: int,
        max_entries: int,
        is_creator: bool,
        unlink_on_close: bool,
        numa_node: int = -1,
        enable_dsa: bool = True,
        enable_iaa: bool = True,
        prefault: bool = True,
        cpu_threads: int = 4,
    ) -> None:
        if not shm_name.startswith("/"):
            shm_name = "/" + shm_name
        self._lib = build_or_load_native_lib()
        self.shm_name = shm_name
        self._handle = self._lib.intel_accel_open(
            shm_name.encode("utf-8"),
            int(capacity_bytes),
            int(max_entries),
            1 if is_creator else 0,
            1 if unlink_on_close else 0,
            int(numa_node),
            1 if enable_dsa else 0,
            1 if enable_iaa else 0,
            1 if prefault else 0,
            int(max(1, cpu_threads)),
        )
        if not self._handle:
            raise RuntimeError(
                f"Failed to open IntelAccelArena shm={shm_name} "
                f"(capacity={capacity_bytes}, max_entries={max_entries}, creator={is_creator})"
            )

        stats = self.get_stats()
        if (
            enable_dsa
            and stats["dsa_found_devices"] > 0
            and stats["dsa_wq_count"] == 0
            and stats["dsa_last_errno"] == errno.EACCES
        ):
            logger.warning(
                "Intel DSA devices found (%d) on NUMA %d, but /dev/dsa/wq*.0 returned "
                "EACCES; falling back to CPU memcpy. Run 'sudo chmod 0666 /dev/dsa/wq*.0' "
                "to enable zero-core hardware DSA.",
                stats["dsa_found_devices"],
                numa_node,
            )
        if (
            enable_iaa
            and stats["iaa_found_devices"] > 0
            and stats["iaa_wq_count"] == 0
            and stats["iaa_last_errno"] == errno.EACCES
        ):
            logger.warning(
                "Intel IAA devices found (%d) on NUMA %d, but /dev/iax/wq*.0 returned "
                "EACCES; falling back to CPU zlib inflate.",
                stats["iaa_found_devices"],
                numa_node,
            )

    def batch_exists(self, pool_id: int, keys: Sequence[str]) -> list[bool]:
        n = len(keys)
        if n == 0:
            return []
        c_keys, c_lens, _keep = _pack_keys(keys)
        c_out = (ctypes.c_uint8 * n)()
        rc = self._lib.intel_accel_batch_exists(
            self._handle, int(pool_id), c_keys, c_lens, n, c_out
        )
        if rc != 0:
            raise RuntimeError(f"intel_accel_batch_exists failed with rc={rc}")
        return [bool(c_out[i]) for i in range(n)]

    def batch_put(
        self,
        pool_id: int,
        keys: Sequence[str],
        src_ptrs: Sequence[int],
        sizes: Sequence[int],
        *,
        compress: bool = False,
    ) -> list[bool]:
        n = len(keys)
        if n == 0:
            return []
        c_keys, c_lens, _keep = _pack_keys(keys)
        c_ptrs = (ctypes.c_uint64 * n)(*(int(p) for p in src_ptrs))
        c_sizes = (ctypes.c_uint64 * n)(*(int(s) for s in sizes))
        c_out = (ctypes.c_uint8 * n)()
        rc = self._lib.intel_accel_batch_put(
            self._handle,
            int(pool_id),
            c_keys,
            c_lens,
            c_ptrs,
            c_sizes,
            n,
            1 if compress else 0,
            c_out,
        )
        if rc != 0:
            raise RuntimeError(f"intel_accel_batch_put failed with rc={rc}")
        return [bool(c_out[i]) for i in range(n)]

    def batch_get(
        self,
        pool_id: int,
        keys: Sequence[str],
        dst_ptrs: Sequence[int],
        sizes: Sequence[int],
    ) -> list[bool]:
        n = len(keys)
        if n == 0:
            return []
        c_keys, c_lens, _keep = _pack_keys(keys)
        c_ptrs = (ctypes.c_uint64 * n)(*(int(p) for p in dst_ptrs))
        c_sizes = (ctypes.c_uint64 * n)(*(int(s) for s in sizes))
        c_out = (ctypes.c_uint8 * n)()
        rc = self._lib.intel_accel_batch_get(
            self._handle,
            int(pool_id),
            c_keys,
            c_lens,
            c_ptrs,
            c_sizes,
            n,
            c_out,
        )
        if rc != 0:
            raise RuntimeError(f"intel_accel_batch_get failed with rc={rc}")
        return [bool(c_out[i]) for i in range(n)]

    def get_stats(self) -> dict[str, int | float]:
        if not self._handle:
            return {}
        raw = IntelAccelStatsC()
        rc = self._lib.intel_accel_get_stats(self._handle, ctypes.byref(raw))
        if rc != 0:
            raise RuntimeError(f"intel_accel_get_stats failed with rc={rc}")
        idx_raw = int(raw.indexer_raw_bytes)
        idx_stored = int(raw.indexer_stored_bytes)
        return {
            "put_pages": int(raw.put_pages),
            "get_pages": int(raw.get_pages),
            "get_hits": int(raw.get_hits),
            "get_misses": int(raw.get_misses),
            "evictions": int(raw.evictions),
            "raw_bytes_written": int(raw.raw_bytes_written),
            "stored_bytes_written": int(raw.stored_bytes_written),
            "indexer_raw_bytes": idx_raw,
            "indexer_stored_bytes": idx_stored,
            "indexer_compression_ratio": (
                (idx_raw / idx_stored) if idx_stored > 0 else 1.0
            ),
            "dsa_ops": int(raw.dsa_ops),
            "dsa_fallback_ops": int(raw.dsa_fallback_ops),
            "iaa_compress_ops": int(raw.iaa_compress_ops),
            "iaa_compress_fallback_ops": int(raw.iaa_compress_fallback_ops),
            "iaa_decompress_ops": int(raw.iaa_decompress_ops),
            "iaa_fallback_ops": int(raw.iaa_fallback_ops),
            "iaa_last_comp_status": int(raw.iaa_last_comp_status),
            "iaa_last_decomp_status": int(raw.iaa_last_decomp_status),
            "used_data_bytes": int(raw.used_data_bytes),
            "data_capacity_bytes": int(raw.data_capacity_bytes),
            "active_entries": int(raw.active_entries),
            "max_entries": int(raw.max_entries),
            "dsa_wq_count": int(raw.dsa_wq_count),
            "iaa_wq_count": int(raw.iaa_wq_count),
            "dsa_last_errno": int(raw.dsa_last_errno),
            "iaa_last_errno": int(raw.iaa_last_errno),
            "dsa_found_devices": int(raw.dsa_found_devices),
            "iaa_found_devices": int(raw.iaa_found_devices),
        }

    def clear(self) -> bool:
        if not self._handle:
            return False
        return self._lib.intel_accel_clear(self._handle) == 0

    def close(self) -> None:
        handle = self._handle
        self._handle = None
        if handle:
            self._lib.intel_accel_close(handle)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
