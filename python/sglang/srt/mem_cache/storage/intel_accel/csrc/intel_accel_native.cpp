// SPDX-License-Identifier: Apache-2.0
// Native Intel DSA + IAA v2.0 + Process-Shared L3 DRAM Arena for SGLang HiCache.
//
// Design:
//   - Process-shared unpinned DRAM ring arena (shm_open + mmap) so TP rank 0
//     stores one deduplicated MLA/DSA copy and all TP ranks read concurrently
//     under a PTHREAD_PROCESS_SHARED rwlock with zero VFS syscalls.
//   - Intel DSA (Linux IDXD /dev/dsa/wq*.0): hardware DSA_OPCODE_BATCH /
//     DSA_OPCODE_MEMMOVE for zero-core L2 <-> L3 page transfers.
//   - Intel IAA v2.0 (Linux IDXD /dev/iax/wq*.0): hardware IAX_OPCODE_COMPRESS
//     (0x43, RFC 1951 Fixed Huffman AECS) and IAX_OPCODE_DECOMPRESS (0x42,
//     decompr_flags=0x001F SELECT_BFINAL_EOB) for high-speed lossless
//     compression/decompression of sparse full_index_k (~4.5x-4.7x).
//   - Transparent CPU fallback (multi-threaded memcpy / zlib raw Deflate)
//     whenever IDXD queues are absent or lack permissions (e.g. EACCES 0600).

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <immintrin.h>
#include <new>
#include <pthread.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <zlib.h>

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

namespace {

constexpr uint64_t kShmMagic = 0x4859344C3341524EULL;  // "HY4L3ARN"
constexpr uint32_t kShmVersion = 2;
constexpr uint32_t kInvalidIdx = 0xFFFFFFFFu;
constexpr uint32_t kEntryFlagCompressed = 1u << 0;
constexpr size_t kSlabAlign = 64;
constexpr size_t kMaxDsaBatch = 64;

// Linux IDXD flags and opcodes (Intel DSA / IAA v2.0 specification).
constexpr uint32_t kIdxdFlagFence = 1u << 0;
constexpr uint32_t kIdxdFlagCrav = 1u << 2;
constexpr uint32_t kIdxdFlagRcr = 1u << 3;
constexpr uint32_t kIdxdFlagCc = 1u << 8;
constexpr uint32_t kIdxdFlagRdSrc2Aecs = 1u << 16;
constexpr uint32_t kIdxdFlagWrSrc2AecsAlways = 1u << 18;

constexpr uint8_t kDsaOpcodeBatch = 0x01;
constexpr uint8_t kDsaOpcodeMemmove = 0x03;
constexpr uint8_t kIaxOpcodeDecompress = 0x42;
constexpr uint8_t kIaxOpcodeCompress = 0x43;

// IAA v2.0 raw Deflate decompress flags:
// bit 0: Enable Decompression
// bit 1: Flush Output
// bit 2: Check for EOB
// bit 3: Stop on EOB
// bit 4: Select BFINAL EOB (required for multi-block RFC 1951 streams)
constexpr uint16_t kIaxDecompFlagsBfinal = 0x001F;

// IAA v2.0 raw Deflate compress flags:
// bit 1: Flush Output
// bit 2: Append EOB (ADCF_END_PROC(1))
// bits 14:12: Enable Header Generation (7 = 2-pass dynamic + BFINAL header)
constexpr uint16_t kIaxCompFlagsFixed = (1u << 1) | (1u << 2);
constexpr uint16_t kIaxCompFlags2PassHdrGen = (7u << 12) | (1u << 1) | (1u << 2);
constexpr uint32_t kIaxComp2FlagWriteAecsHt = 1u << 1;

constexpr uint8_t kIdxdCompStatusMask = 0x7Fu;
constexpr uint8_t kIdxdCompSuccess = 0x01u;
constexpr uint8_t kIdxdCompPageFaultNobof = 0x03u;
constexpr uint8_t kIdxdCompPageFaultIr = 0x04u;
constexpr uint8_t kIaxCompOutbufOverflow = 0x05u;

struct alignas(64) DsaHwDesc {
  uint32_t pasid : 20;
  uint32_t rsvd0 : 11;
  uint32_t priv : 1;
  uint32_t flags : 24;
  uint32_t opcode : 8;
  uint64_t completion_addr;
  uint64_t src_addr;
  uint64_t dst_addr;
  uint32_t xfer_size;
  uint16_t int_handle;
  uint16_t rsvd1;
  uint8_t pad[24];
};
static_assert(sizeof(DsaHwDesc) == 64, "DsaHwDesc must be 64 bytes");

struct alignas(32) DsaCompletionRecord {
  volatile uint8_t status;
  uint8_t result;
  uint16_t rsvd;
  uint32_t bytes_completed;
  uint64_t fault_addr;
  uint8_t pad[16];
};
static_assert(sizeof(DsaCompletionRecord) == 32, "DsaCompletionRecord must be 32 bytes");

struct alignas(64) IaxHwDesc {
  uint32_t pasid : 20;
  uint32_t rsvd0 : 11;
  uint32_t priv : 1;
  uint32_t flags : 24;
  uint32_t opcode : 8;
  uint64_t completion_addr;
  uint64_t src1_addr;
  uint64_t dst_addr;
  uint32_t src1_size;
  uint16_t int_handle;
  uint16_t compr_flags;  // Also decompr_flags for opcode 0x42
  uint64_t src2_addr;
  uint32_t max_dst_size;
  uint32_t src2_size;
  uint32_t filter_flags;
  uint32_t num_inputs;
};
static_assert(sizeof(IaxHwDesc) == 64, "IaxHwDesc must be 64 bytes");

struct alignas(64) IaxCompletionRecord {
  volatile uint8_t status;
  uint8_t error_code;
  uint16_t rsvd;
  uint32_t bytes_completed;
  uint64_t fault_addr;
  uint32_t invalid_flags;
  uint32_t rsvd2;
  uint32_t output_size;
  uint8_t output_bits;
  uint8_t rsvd3;
  uint16_t xor_checksum;
  uint32_t crc;
  uint32_t min_val;
  uint32_t max_val;
  uint32_t sum;
  uint64_t rsvd4[2];
};
static_assert(sizeof(IaxCompletionRecord) == 64, "IaxCompletionRecord must be 64 bytes");

// Analytics Engine Configuration and State (AECS) for IAA Compress (opcode 0x43).
// Must be >= 32-byte aligned and 1568 bytes per Intel IAA specification.
struct alignas(32) IaxAecsCompTable {
  uint32_t crc;
  uint32_t xor_checksum;
  uint32_t reserved0[5];
  uint32_t num_output_accum_bits;
  uint8_t output_accum[256];
  uint32_t ll_sym[286];
  uint32_t reserved1;
  uint32_t reserved2;
  uint32_t d_sym[30];
  uint32_t reserved_padding[2];
};
static_assert(sizeof(IaxAecsCompTable) == 1568, "IaxAecsCompTable must be 1568 bytes");

// Dual-slot AECS buffer for IAA v2.0 2-pass dynamic header generation:
// Pass 1 (WR_SRC2_ALWAYS, AECS_SEL=0) writes the generated Huffman table and
// dynamic Deflate header into slot[1]; Pass 2 reads slot[1] directly.
struct alignas(64) IaxAecsPair {
  IaxAecsCompTable slot[2];
};
static_assert(sizeof(IaxAecsPair) == 3136, "IaxAecsPair must be 3136 bytes");

struct CompressedBatchResult {
  std::vector<const uint8_t*> ptrs;
  std::vector<size_t> lens;
  std::vector<uint8_t> use_comp;
  // Owned backing for any CPU zlib fallback entries.
  std::vector<std::vector<uint8_t>> cpu_bufs;
};

// Build the immutable RFC 1951 Fixed Huffman AECS table once per process.
// Code entry encoding per Intel IAA spec: (bitlen << 15) | canonical_code.
const IaxAecsCompTable* get_fixed_huffman_aecs() {
  alignas(64) static const IaxAecsCompTable kTable = []() {
    IaxAecsCompTable t{};
    // 3-bit Deflate block header: BFINAL=1 (bit 0) | BTYPE=01 Fixed Huffman (bits 1..2).
    t.num_output_accum_bits = 3;
    t.output_accum[0] = 0x03u;
    for (uint32_t i = 0; i <= 143; ++i) {
      t.ll_sym[i] = (8u << 15) | (0x030u + i);
    }
    for (uint32_t i = 144; i <= 255; ++i) {
      t.ll_sym[i] = (9u << 15) | (0x190u + (i - 144u));
    }
    for (uint32_t i = 256; i <= 279; ++i) {
      t.ll_sym[i] = (7u << 15) | (i - 256u);
    }
    for (uint32_t i = 280; i <= 285; ++i) {
      t.ll_sym[i] = (8u << 15) | (0x0C0u + (i - 280u));
    }
    for (uint32_t i = 0; i < 30; ++i) {
      t.d_sym[i] = (5u << 15) | i;
    }
    return t;
  }();
  return &kTable;
}

inline void fault_pages_ro(const uint8_t* ptr, size_t len) {
  if (!ptr || len == 0) return;
  volatile uint8_t sink = 0;
  for (size_t off = 0; off < len; off += 4096) {
    sink = static_cast<uint8_t>(sink ^ ptr[off]);
  }
  sink = static_cast<uint8_t>(sink ^ ptr[len - 1]);
  (void)sink;
}

inline void fault_pages_rw(uint8_t* ptr, size_t len) {
  if (!ptr || len == 0) return;
  for (size_t off = 0; off < len; off += 4096) {
    ptr[off] = 0;
  }
  ptr[len - 1] = 0;
}

inline size_t align_up(size_t n, size_t a) {
  return (n + a - 1) & ~(a - 1);
}

inline uint32_t next_pow2_u32(uint32_t v) {
  if (v <= 1) return 1;
  v--;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  return v + 1;
}

// Dual 64-bit SplitMix/FNV-1a hash (128-bit key identity).
inline void hash_key_128(uint32_t pool_id, const char* key, size_t len,
                         uint64_t& out_lo, uint64_t& out_hi) {
  uint64_t h1 = 0xcbf29ce484222325ULL ^ (static_cast<uint64_t>(pool_id) * 0x9e3779b97f4a7c15ULL);
  uint64_t h2 = 0x84222325cbf29ce4ULL ^ (static_cast<uint64_t>(len) * 0xbf58476d1ce4e5b9ULL);
  for (size_t i = 0; i < len; ++i) {
    uint8_t b = static_cast<uint8_t>(key[i]);
    h1 ^= b;
    h1 *= 0x100000001b3ULL;
    h2 ^= static_cast<uint64_t>(b) + 0x9e3779b9ULL + (h2 << 6) + (h2 >> 2);
    h2 *= 0x94d049bb133111ebULL;
  }
  h1 ^= h1 >> 30;
  h1 *= 0xbf58476d1ce4e5b9ULL;
  h1 ^= h1 >> 27;
  h1 *= 0x94d049bb133111ebULL;
  h1 ^= h1 >> 31;

  h2 ^= h2 >> 30;
  h2 *= 0xbf58476d1ce4e5b9ULL;
  h2 ^= h2 >> 27;
  h2 *= 0x94d049bb133111ebULL;
  h2 ^= h2 >> 31;

  out_lo = h1;
  out_hi = h2;
}

int read_sysfs_int(const std::string& path, int fallback = -1) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) return fallback;
  int val = fallback;
  ifs >> val;
  return val;
}

struct IdxdWqSet {
  std::vector<int> fds;
  std::vector<std::string> paths;
  int last_errno = 0;
  int found_devices = 0;

  void close_all() {
    for (int fd : fds) {
      if (fd >= 0) ::close(fd);
    }
    fds.clear();
    paths.clear();
  }

  ~IdxdWqSet() { close_all(); }
};

void discover_idxd_wqs(const char* dev_dir, const char* sys_prefix,
                       int preferred_numa, bool enable_hw, IdxdWqSet& out) {
  out.close_all();
  out.last_errno = 0;
  out.found_devices = 0;
  if (!enable_hw) return;

  DIR* dir = ::opendir(dev_dir);
  if (!dir) {
    out.last_errno = errno;
    return;
  }

  struct Candidate {
    std::string path;
    int numa;
  };
  std::vector<Candidate> local_cands;
  std::vector<Candidate> other_cands;

  while (struct dirent* ent = ::readdir(dir)) {
    if (std::strncmp(ent->d_name, "wq", 2) != 0) continue;
    std::string name(ent->d_name);
    size_t dot = name.find('.');
    if (dot == std::string::npos) continue;
    int dev_id = std::atoi(name.substr(2, dot - 2).c_str());
    std::string sys_numa = std::string("/sys/bus/dsa/devices/") + sys_prefix +
                           std::to_string(dev_id) + "/numa_node";
    int numa = read_sysfs_int(sys_numa, -1);
    std::string full_path = std::string(dev_dir) + "/" + name;
    out.found_devices++;
    if (preferred_numa < 0 || numa == preferred_numa || numa < 0) {
      local_cands.push_back({full_path, numa});
    } else {
      other_cands.push_back({full_path, numa});
    }
  }
  ::closedir(dir);

  auto open_list = [&](const std::vector<Candidate>& cands) {
    for (const auto& c : cands) {
      int fd = ::open(c.path.c_str(), O_RDWR);
      if (fd >= 0) {
        out.fds.push_back(fd);
        out.paths.push_back(c.path);
      } else {
        out.last_errno = errno;
      }
    }
  };
  open_list(local_cands);
  if (out.fds.empty()) {
    open_list(other_cands);
  }
}

// Submit one 64-byte IDXD descriptor to a shared WQ, retrying transient EAGAIN
// (shared WQ ring temporarily full under 4-rank/Socket burst) across all WQs.
inline bool submit_idxd_desc(const IdxdWqSet& wqs, size_t rr_idx,
                             const void* desc_ptr, size_t desc_bytes,
                             int& out_fd) {
  const size_t nwqs = wqs.fds.size();
  for (int retry = 0; retry < 512; ++retry) {
    int fd = wqs.fds[(rr_idx + static_cast<size_t>(retry)) % nwqs];
    ssize_t w = ::write(fd, desc_ptr, desc_bytes);
    if (w == static_cast<ssize_t>(desc_bytes)) {
      out_fd = fd;
      return true;
    }
    if (errno != EAGAIN && errno != EBUSY) {
      return false;
    }
    _mm_pause();
  }
  return false;
}

inline bool poll_idxd_status(volatile uint8_t* status_ptr, uint64_t max_spins = 200000000ULL) {
  for (uint64_t spin = 0; spin < max_spins; ++spin) {
    uint8_t s = __atomic_load_n(status_ptr, __ATOMIC_ACQUIRE);
    if (s != 0) return true;
    _mm_pause();
  }
  return false;
}

// Fast RFC 1951 raw Deflate compression (zlib level 1, wbits=-12 -> 4 KiB LZ77
// history window, strictly compliant with Intel IAA v2.0 hardware decompression
// AND standard RFC 1951 CPU inflateInit2(-15) fallback).
bool cpu_raw_deflate(const uint8_t* src, size_t src_len,
                     std::vector<uint8_t>& out_buf) {
  out_buf.resize(compressBound(static_cast<uLong>(src_len)) + 32);
  z_stream zs{};
  if (deflateInit2(&zs, Z_BEST_SPEED, Z_DEFLATED, -12, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
    return false;
  }
  zs.next_in = const_cast<Bytef*>(src);
  zs.avail_in = static_cast<uInt>(src_len);
  zs.next_out = out_buf.data();
  zs.avail_out = static_cast<uInt>(out_buf.size());
  int rc = deflate(&zs, Z_FINISH);
  size_t out_len = zs.total_out;
  deflateEnd(&zs);
  if (rc != Z_STREAM_END) return false;
  out_buf.resize(out_len);
  return true;
}

bool cpu_raw_inflate(const uint8_t* src, size_t src_len,
                     uint8_t* dst, size_t dst_cap, size_t& out_len) {
  z_stream zs{};
  if (inflateInit2(&zs, -15) != Z_OK) return false;
  zs.next_in = const_cast<Bytef*>(src);
  zs.avail_in = static_cast<uInt>(src_len);
  zs.next_out = dst;
  zs.avail_out = static_cast<uInt>(dst_cap);
  int rc = inflate(&zs, Z_FINISH);
  out_len = zs.total_out;
  inflateEnd(&zs);
  return rc == Z_STREAM_END;
}

// Shared-memory hash table entry (fixed size, cache-friendly).
struct ShmEntry {
  uint64_t hash_lo;
  uint64_t hash_hi;
  uint64_t data_off;
  uint32_t stored_bytes;
  uint32_t raw_bytes;
  uint32_t flags;
  uint32_t pool_id;
  uint32_t bucket_idx;
  uint32_t next_in_bucket;
  uint32_t valid;
  uint32_t rsvd;
};

struct alignas(64) ShmStats {
  std::atomic<uint64_t> put_pages;
  std::atomic<uint64_t> get_pages;
  std::atomic<uint64_t> get_hits;
  std::atomic<uint64_t> get_misses;
  std::atomic<uint64_t> evictions;
  std::atomic<uint64_t> raw_bytes_written;
  std::atomic<uint64_t> stored_bytes_written;
  std::atomic<uint64_t> indexer_raw_bytes;
  std::atomic<uint64_t> indexer_stored_bytes;
  std::atomic<uint64_t> dsa_ops;
  std::atomic<uint64_t> dsa_fallback_ops;
  std::atomic<uint64_t> iaa_compress_ops;
  std::atomic<uint64_t> iaa_compress_fallback_ops;
  std::atomic<uint64_t> iaa_decompress_ops;
  std::atomic<uint64_t> iaa_fallback_ops;
  std::atomic<uint32_t> iaa_last_comp_status;
  std::atomic<uint32_t> iaa_last_decomp_status;
};

struct alignas(4096) ShmHeader {
  uint64_t magic;
  uint32_t version;
  std::atomic<uint32_t> ready;

  pthread_rwlock_t rwlock;

  uint64_t total_shm_bytes;
  uint64_t buckets_offset;
  uint64_t entries_offset;
  uint64_t data_offset;
  uint64_t data_size;

  uint32_t max_entries;
  uint32_t hash_size;
  uint32_t hash_mask;

  // Ring-buffer state (guarded by rwlock wrlock).
  uint64_t write_cursor;
  uint64_t used_data_bytes;
  uint32_t fifo_head;
  uint32_t fifo_tail;
  uint32_t active_entries;

  ShmStats stats;
};

struct ArenaHandle {
  std::string shm_name;
  int shm_fd = -1;
  void* base = nullptr;
  size_t total_bytes = 0;
  bool is_owner = false;
  bool unlink_on_close = false;
  int numa_node = -1;
  int cpu_threads = 4;
  bool use_dsa_cc = true;

  ShmHeader* hdr = nullptr;
  uint32_t* buckets = nullptr;
  ShmEntry* entries = nullptr;
  uint8_t* data = nullptr;

  IdxdWqSet dsa_wqs;
  IdxdWqSet iaa_wqs;

  ~ArenaHandle() {
    dsa_wqs.close_all();
    iaa_wqs.close_all();
    if (base && base != MAP_FAILED) {
      ::munmap(base, total_bytes);
      base = nullptr;
    }
    if (shm_fd >= 0) {
      ::close(shm_fd);
      shm_fd = -1;
    }
    if (unlink_on_close && !shm_name.empty()) {
      ::shm_unlink(shm_name.c_str());
    }
  }
};

// Evict oldest entry from ring FIFO and unlink from hash bucket. Caller holds wrlock.
void evict_oldest_locked(ArenaHandle* h) {
  ShmHeader* hdr = h->hdr;
  if (hdr->active_entries == 0) return;

  uint32_t idx = hdr->fifo_head;
  ShmEntry& e = h->entries[idx];
  if (e.valid) {
    uint32_t b = e.bucket_idx;
    uint32_t cur = h->buckets[b];
    uint32_t prev = kInvalidIdx;
    while (cur != kInvalidIdx) {
      if (cur == idx) {
        if (prev == kInvalidIdx) {
          h->buckets[b] = e.next_in_bucket;
        } else {
          h->entries[prev].next_in_bucket = e.next_in_bucket;
        }
        break;
      }
      prev = cur;
      cur = h->entries[cur].next_in_bucket;
    }
    size_t aligned = align_up(e.stored_bytes, kSlabAlign);
    if (hdr->used_data_bytes >= aligned) {
      hdr->used_data_bytes -= aligned;
    } else {
      hdr->used_data_bytes = 0;
    }
    e.valid = 0;
    e.next_in_bucket = kInvalidIdx;
    hdr->stats.evictions.fetch_add(1, std::memory_order_relaxed);
  }
  hdr->fifo_head = (hdr->fifo_head + 1) % hdr->max_entries;
  hdr->active_entries--;
}

// Check if byte interval [a_start, a_end) overlaps [b_start, b_end).
inline bool ranges_overlap(uint64_t a_start, uint64_t a_end,
                           uint64_t b_start, uint64_t b_end) {
  return a_start < b_end && b_start < a_end;
}

// Reserve a contiguous 64B-aligned byte range and entry slot in ring slab.
// Caller holds wrlock.
bool reserve_ring_slot_locked(ArenaHandle* h, size_t stored_bytes,
                              uint32_t& out_entry_idx, uint64_t& out_data_off) {
  ShmHeader* hdr = h->hdr;
  size_t aligned = align_up(stored_bytes, kSlabAlign);
  if (aligned == 0) aligned = kSlabAlign;
  if (aligned > hdr->data_size) return false;

  // Ensure entry table has room.
  if (hdr->active_entries >= hdr->max_entries) {
    evict_oldest_locked(h);
  }

  // Handle wrap-around cleanly when tail of slab cannot fit aligned bytes.
  if (hdr->write_cursor + aligned > hdr->data_size) {
    // Evict any oldest entries occupying [write_cursor, data_size).
    while (hdr->active_entries > 0) {
      const ShmEntry& oldest = h->entries[hdr->fifo_head];
      if (!oldest.valid) {
        evict_oldest_locked(h);
        continue;
      }
      uint64_t o_start = oldest.data_off;
      uint64_t o_end = o_start + align_up(oldest.stored_bytes, kSlabAlign);
      if (ranges_overlap(hdr->write_cursor, hdr->data_size, o_start, o_end)) {
        evict_oldest_locked(h);
      } else {
        break;
      }
    }
    hdr->write_cursor = 0;
  }

  uint64_t new_start = hdr->write_cursor;
  uint64_t new_end = new_start + aligned;

  // Evict oldest entries overlapping [new_start, new_end).
  while (hdr->active_entries > 0) {
    const ShmEntry& oldest = h->entries[hdr->fifo_head];
    if (!oldest.valid) {
      evict_oldest_locked(h);
      continue;
    }
    uint64_t o_start = oldest.data_off;
    uint64_t o_end = o_start + align_up(oldest.stored_bytes, kSlabAlign);
    if (ranges_overlap(new_start, new_end, o_start, o_end)) {
      evict_oldest_locked(h);
    } else {
      break;
    }
  }

  out_entry_idx = hdr->fifo_tail;
  out_data_off = new_start;
  hdr->fifo_tail = (hdr->fifo_tail + 1) % hdr->max_entries;
  hdr->active_entries++;
  hdr->write_cursor = new_end;
  if (hdr->write_cursor >= hdr->data_size) {
    hdr->write_cursor = 0;
  }
  hdr->used_data_bytes += aligned;
  return true;
}

uint32_t find_entry_locked(const ArenaHandle* h, uint32_t pool_id,
                           uint64_t h_lo, uint64_t h_hi) {
  uint32_t b = static_cast<uint32_t>(h_lo) & h->hdr->hash_mask;
  uint32_t cur = h->buckets[b];
  while (cur != kInvalidIdx) {
    const ShmEntry& e = h->entries[cur];
    if (e.valid && e.pool_id == pool_id && e.hash_lo == h_lo && e.hash_hi == h_hi) {
      return cur;
    }
    cur = e.next_in_bucket;
  }
  return kInvalidIdx;
}

void cpu_parallel_memcpy(const uint64_t* srcs, const uint64_t* dsts,
                         const uint64_t* sizes, size_t count, int max_threads) {
  if (count == 0) return;
  size_t total_bytes = 0;
  for (size_t i = 0; i < count; ++i) total_bytes += sizes[i];

  int nthreads = std::min<int>(max_threads, static_cast<int>(count));
  if (nthreads <= 1 || total_bytes < (512u << 10)) {
    for (size_t i = 0; i < count; ++i) {
      if (sizes[i] > 0) {
        std::memcpy(reinterpret_cast<void*>(dsts[i]),
                    reinterpret_cast<const void*>(srcs[i]), sizes[i]);
      }
    }
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(nthreads));
  for (int t = 0; t < nthreads; ++t) {
    size_t lo = (count * static_cast<size_t>(t)) / static_cast<size_t>(nthreads);
    size_t hi = (count * static_cast<size_t>(t + 1)) / static_cast<size_t>(nthreads);
    workers.emplace_back([=]() {
      for (size_t i = lo; i < hi; ++i) {
        if (sizes[i] > 0) {
          std::memcpy(reinterpret_cast<void*>(dsts[i]),
                      reinterpret_cast<const void*>(srcs[i]), sizes[i]);
        }
      }
    });
  }
  for (auto& w : workers) w.join();
}

// Execute batch memory copy via Intel DSA hardware queues when available,
// falling back cleanly to CPU memcpy for any failed/unavailable descriptors.
void execute_batch_copy(ArenaHandle* h, const uint64_t* srcs, const uint64_t* dsts,
                        const uint64_t* sizes, size_t count) {
  if (count == 0) return;
  if (h->dsa_wqs.fds.empty()) {
    cpu_parallel_memcpy(srcs, dsts, sizes, count, h->cpu_threads);
    h->hdr->stats.dsa_fallback_ops.fetch_add(count, std::memory_order_relaxed);
    return;
  }

  const uint32_t op_flags =
      kIdxdFlagCrav | kIdxdFlagRcr | (h->use_dsa_cc ? kIdxdFlagCc : 0u);
  const size_t nwqs = h->dsa_wqs.fds.size();

  // Partition descriptors into sub-batches of <= kMaxDsaBatch and fan out across WQs.
  struct BatchJob {
    int fd;
    size_t start_idx;
    size_t n;
    std::vector<DsaHwDesc> child_descs;
    std::vector<DsaCompletionRecord> child_comps;
    DsaHwDesc batch_desc{};
    DsaCompletionRecord batch_comp{};
    bool submitted = false;
    bool single_mode = false;
  };

  size_t num_batches = (count + kMaxDsaBatch - 1) / kMaxDsaBatch;
  std::vector<BatchJob> jobs(num_batches);
  for (size_t b = 0; b < num_batches; ++b) {
    auto& job = jobs[b];
    job.fd = h->dsa_wqs.fds[b % nwqs];
    job.start_idx = b * kMaxDsaBatch;
    job.n = std::min<size_t>(kMaxDsaBatch, count - job.start_idx);
    if (job.n == 1) {
      job.single_mode = true;
      std::memset(&job.batch_desc, 0, sizeof(DsaHwDesc));
      std::memset(&job.batch_comp, 0, sizeof(DsaCompletionRecord));
      job.batch_desc.opcode = kDsaOpcodeMemmove;
      job.batch_desc.flags = op_flags;
      job.batch_desc.src_addr = srcs[job.start_idx];
      job.batch_desc.dst_addr = dsts[job.start_idx];
      job.batch_desc.xfer_size = static_cast<uint32_t>(sizes[job.start_idx]);
      job.batch_desc.completion_addr = reinterpret_cast<uint64_t>(&job.batch_comp);
      job.submitted = submit_idxd_desc(h->dsa_wqs, b, &job.batch_desc, sizeof(DsaHwDesc), job.fd);
    } else {
      job.child_descs.resize(job.n);
      job.child_comps.resize(job.n);
      std::memset(job.child_descs.data(), 0, job.n * sizeof(DsaHwDesc));
      std::memset(job.child_comps.data(), 0, job.n * sizeof(DsaCompletionRecord));
      for (size_t i = 0; i < job.n; ++i) {
        size_t gi = job.start_idx + i;
        job.child_descs[i].opcode = kDsaOpcodeMemmove;
        job.child_descs[i].flags = op_flags;
        job.child_descs[i].src_addr = srcs[gi];
        job.child_descs[i].dst_addr = dsts[gi];
        job.child_descs[i].xfer_size = static_cast<uint32_t>(sizes[gi]);
        job.child_descs[i].completion_addr =
            reinterpret_cast<uint64_t>(&job.child_comps[i]);
      }
      std::memset(&job.batch_desc, 0, sizeof(DsaHwDesc));
      std::memset(&job.batch_comp, 0, sizeof(DsaCompletionRecord));
      job.batch_desc.opcode = kDsaOpcodeBatch;
      job.batch_desc.flags = kIdxdFlagCrav | kIdxdFlagRcr;
      job.batch_desc.src_addr = reinterpret_cast<uint64_t>(job.child_descs.data());
      job.batch_desc.xfer_size = static_cast<uint32_t>(job.n);
      job.batch_desc.completion_addr = reinterpret_cast<uint64_t>(&job.batch_comp);
      job.submitted = submit_idxd_desc(h->dsa_wqs, b, &job.batch_desc, sizeof(DsaHwDesc), job.fd);
    }
  }

  uint64_t hw_ok = 0;
  uint64_t fb_cnt = 0;
  for (auto& job : jobs) {
    if (!job.submitted) {
      for (size_t i = 0; i < job.n; ++i) {
        size_t gi = job.start_idx + i;
        std::memcpy(reinterpret_cast<void*>(dsts[gi]),
                    reinterpret_cast<const void*>(srcs[gi]), sizes[gi]);
      }
      fb_cnt += job.n;
      continue;
    }
    bool done = poll_idxd_status(&job.batch_comp.status);
    uint8_t st = done ? (job.batch_comp.status & kIdxdCompStatusMask) : 0u;
    if (st == kIdxdCompSuccess) {
      hw_ok += job.n;
      continue;
    }
    // Partial or faulted batch: finish only incomplete items on CPU.
    if (job.single_mode) {
      size_t gi = job.start_idx;
      std::memcpy(reinterpret_cast<void*>(dsts[gi]),
                  reinterpret_cast<const void*>(srcs[gi]), sizes[gi]);
      fb_cnt += 1;
    } else {
      for (size_t i = 0; i < job.n; ++i) {
        if ((job.child_comps[i].status & kIdxdCompStatusMask) == kIdxdCompSuccess) {
          hw_ok += 1;
        } else {
          size_t gi = job.start_idx + i;
          std::memcpy(reinterpret_cast<void*>(dsts[gi]),
                      reinterpret_cast<const void*>(srcs[gi]), sizes[gi]);
          fb_cnt += 1;
        }
      }
    }
  }
  h->hdr->stats.dsa_ops.fetch_add(hw_ok, std::memory_order_relaxed);
  if (fb_cnt > 0) {
    h->hdr->stats.dsa_fallback_ops.fetch_add(fb_cnt, std::memory_order_relaxed);
  }
}

// Execute batch raw Deflate compression via Intel IAA v2.0 hardware queues:
//   1. Primary path: IAA v2.0 2-pass hardware Dynamic Huffman (opcode=0x43,
//      ADCF_ENABLE_HDR_GEN(7) + ADCF_WRITE_AECS_HT -> RD_SRC2_AECS compress),
//      delivering ~4.3x lossless compression at ~7.7 GB/s with zero CPU cores
//      and 100% RFC 1951 / IAA decompress compatibility.
//   2. Secondary hardware fallback: IAA Fixed Huffman AECS (for IAA v1.0 hosts
//      without hardware header generation).
//   3. Transparent CPU fallback: bounded multi-threaded zlib (wbits=-12) when
//      IAA queues are absent or lack permissions.
void execute_batch_compress(ArenaHandle* h,
                            const uint64_t* src_ptrs,
                            const uint64_t* sizes,
                            uint32_t count,
                            CompressedBatchResult& out) {
  out.ptrs.assign(count, nullptr);
  out.lens.assign(count, 0);
  out.use_comp.assign(count, 0);
  out.cpu_bufs.clear();
  if (count == 0) return;

  auto cpu_compress_item = [&](uint32_t i) {
    if (sizes[i] == 0) return;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(src_ptrs[i]);
    if (cpu_raw_deflate(src, sizes[i], out.cpu_bufs[i]) &&
        out.cpu_bufs[i].size() < (sizes[i] * 95ULL) / 100ULL) {
      out.ptrs[i] = out.cpu_bufs[i].data();
      out.lens[i] = out.cpu_bufs[i].size();
      out.use_comp[i] = 1;
    } else {
      out.cpu_bufs[i].clear();
      out.use_comp[i] = 0;
    }
  };

  if (h->iaa_wqs.fds.empty()) {
    out.cpu_bufs.resize(count);
    uint64_t non_empty = 0;
    for (uint32_t i = 0; i < count; ++i) {
      if (sizes[i] > 0) non_empty++;
    }
    int nthreads = std::min<int>(h->cpu_threads, static_cast<int>(count));
    if (nthreads <= 1) {
      for (uint32_t i = 0; i < count; ++i) cpu_compress_item(i);
    } else {
      std::vector<std::thread> workers;
      workers.reserve(static_cast<size_t>(nthreads));
      for (int t = 0; t < nthreads; ++t) {
        uint32_t lo = (count * static_cast<uint32_t>(t)) / static_cast<uint32_t>(nthreads);
        uint32_t hi = (count * static_cast<uint32_t>(t + 1)) / static_cast<uint32_t>(nthreads);
        workers.emplace_back([&, lo, hi]() {
          for (uint32_t i = lo; i < hi; ++i) cpu_compress_item(i);
        });
      }
      for (auto& w : workers) w.join();
    }
    if (non_empty > 0) {
      h->hdr->stats.iaa_compress_fallback_ops.fetch_add(
          non_empty, std::memory_order_relaxed);
    }
    return;
  }

  // Thread-local pre-faulted scratch slab and AECS ring reused across calls to
  // avoid repeated multi-hundred-MB heap allocations and memset churn.
  constexpr size_t kIaaWindow = 32;
  thread_local std::vector<uint8_t> tl_dst_slab;
  thread_local std::vector<IaxAecsPair> tl_aecs_ring;
  if (tl_aecs_ring.size() < kIaaWindow) {
    tl_aecs_ring.resize(kIaaWindow);
    std::memset(tl_aecs_ring.data(), 0, tl_aecs_ring.size() * sizeof(IaxAecsPair));
  }

  std::vector<size_t> dst_offs(count, 0);
  std::vector<size_t> dst_caps(count, 0);
  size_t total_dst_bytes = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (sizes[i] == 0) continue;
    size_t cap = align_up(
        static_cast<size_t>(sizes[i]) + (static_cast<size_t>(sizes[i]) / 4) + 512,
        64);
    dst_offs[i] = total_dst_bytes;
    dst_caps[i] = cap;
    total_dst_bytes += cap;
  }
  if (tl_dst_slab.size() < total_dst_bytes) {
    tl_dst_slab.resize(total_dst_bytes);
  }

  const IaxAecsCompTable* fixed_aecs = get_fixed_huffman_aecs();
  std::vector<IaxHwDesc> d1(kIaaWindow), d2(kIaaWindow);
  std::vector<IaxCompletionRecord> c1(kIaaWindow), c2(kIaaWindow);
  std::vector<uint8_t> sub1(kIaaWindow), sub2(kIaaWindow), p1_ok(kIaaWindow);

  uint64_t hw_ok = 0;
  uint64_t fb_cnt = 0;
  uint32_t last_err = 0;

  for (uint32_t base = 0; base < count; base += static_cast<uint32_t>(kIaaWindow)) {
    const uint32_t n = std::min<uint32_t>(count - base, static_cast<uint32_t>(kIaaWindow));
    std::memset(d1.data(), 0, n * sizeof(IaxHwDesc));
    std::memset(c1.data(), 0, n * sizeof(IaxCompletionRecord));
    std::memset(d2.data(), 0, n * sizeof(IaxHwDesc));
    std::memset(c2.data(), 0, n * sizeof(IaxCompletionRecord));
    std::fill(sub1.begin(), sub1.begin() + n, 0);
    std::fill(sub2.begin(), sub2.begin() + n, 0);
    std::fill(p1_ok.begin(), p1_ok.begin() + n, 0);

    // Pass 1: IAA v2.0 hardware statistics + dynamic Huffman header generation.
    for (uint32_t k = 0; k < n; ++k) {
      const uint32_t i = base + k;
      if (sizes[i] == 0) continue;
      d1[k].opcode = kIaxOpcodeCompress;
      d1[k].flags = kIdxdFlagCrav | kIdxdFlagRcr | kIdxdFlagCc | kIdxdFlagWrSrc2AecsAlways;
      d1[k].completion_addr = reinterpret_cast<uint64_t>(&c1[k]);
      d1[k].src1_addr = src_ptrs[i];
      d1[k].src1_size = static_cast<uint32_t>(sizes[i]);
      d1[k].src2_addr = reinterpret_cast<uint64_t>(&tl_aecs_ring[k]);
      d1[k].src2_size = static_cast<uint32_t>(sizeof(IaxAecsCompTable));
      d1[k].compr_flags = kIaxCompFlags2PassHdrGen;
      d1[k].filter_flags = kIaxComp2FlagWriteAecsHt;
      int used_fd = -1;
      sub1[k] = submit_idxd_desc(h->iaa_wqs, k, &d1[k], sizeof(IaxHwDesc), used_fd) ? 1 : 0;
    }

    // Collect Pass 1 completions and immediately enqueue Pass 2 hardware compress.
    for (uint32_t k = 0; k < n; ++k) {
      const uint32_t i = base + k;
      if (sizes[i] == 0) continue;
      if (sub1[k] && poll_idxd_status(&c1[k].status)) {
        uint8_t st1 = c1[k].status & kIdxdCompStatusMask;
        if (st1 == kIdxdCompPageFaultNobof || st1 == kIdxdCompPageFaultIr) {
          fault_pages_ro(reinterpret_cast<const uint8_t*>(src_ptrs[i]),
                         static_cast<size_t>(sizes[i]));
          std::memset(&c1[k], 0, sizeof(IaxCompletionRecord));
          int used_fd = -1;
          if (submit_idxd_desc(h->iaa_wqs, k, &d1[k], sizeof(IaxHwDesc), used_fd) &&
              poll_idxd_status(&c1[k].status)) {
            st1 = c1[k].status & kIdxdCompStatusMask;
          }
        }
        if (st1 == kIdxdCompSuccess) {
          p1_ok[k] = 1;
        }
      }
      // If Pass 1 succeeded, use the generated dynamic Huffman AECS (slot[1]);
      // otherwise fall back seamlessly to RFC 1951 Fixed Huffman AECS on IAA v1.0.
      uint8_t* dst_ptr = tl_dst_slab.data() + dst_offs[i];
      d2[k].opcode = kIaxOpcodeCompress;
      d2[k].flags = kIdxdFlagCrav | kIdxdFlagRcr | kIdxdFlagCc | kIdxdFlagRdSrc2Aecs;
      d2[k].completion_addr = reinterpret_cast<uint64_t>(&c2[k]);
      d2[k].src1_addr = src_ptrs[i];
      d2[k].src1_size = static_cast<uint32_t>(sizes[i]);
      d2[k].dst_addr = reinterpret_cast<uint64_t>(dst_ptr);
      d2[k].max_dst_size = static_cast<uint32_t>(dst_caps[i]);
      d2[k].src2_addr = reinterpret_cast<uint64_t>(
          p1_ok[k] ? &tl_aecs_ring[k].slot[1] : fixed_aecs);
      d2[k].src2_size = static_cast<uint32_t>(sizeof(IaxAecsCompTable));
      d2[k].compr_flags = kIaxCompFlagsFixed;
      int used_fd = -1;
      sub2[k] = submit_idxd_desc(h->iaa_wqs, k, &d2[k], sizeof(IaxHwDesc), used_fd) ? 1 : 0;
    }

    // Collect Pass 2 completions.
    for (uint32_t k = 0; k < n; ++k) {
      const uint32_t i = base + k;
      if (sizes[i] == 0) continue;
      uint8_t* dst_ptr = tl_dst_slab.data() + dst_offs[i];
      bool handled_by_hw = false;
      if (sub2[k] && poll_idxd_status(&c2[k].status)) {
        uint8_t st2 = c2[k].status & kIdxdCompStatusMask;
        if (st2 == kIdxdCompPageFaultNobof || st2 == kIdxdCompPageFaultIr) {
          fault_pages_ro(reinterpret_cast<const uint8_t*>(src_ptrs[i]),
                         static_cast<size_t>(sizes[i]));
          fault_pages_rw(dst_ptr, dst_caps[i]);
          std::memset(&c2[k], 0, sizeof(IaxCompletionRecord));
          int used_fd = -1;
          if (submit_idxd_desc(h->iaa_wqs, k, &d2[k], sizeof(IaxHwDesc), used_fd) &&
              poll_idxd_status(&c2[k].status)) {
            st2 = c2[k].status & kIdxdCompStatusMask;
          }
        }
        if (st2 == kIdxdCompSuccess && c2[k].output_size > 0 &&
            c2[k].output_size <= dst_caps[i]) {
          handled_by_hw = true;
          hw_ok += 1;
          if (c2[k].output_size < (sizes[i] * 95ULL) / 100ULL) {
            out.ptrs[i] = dst_ptr;
            out.lens[i] = c2[k].output_size;
            out.use_comp[i] = 1;
          } else {
            out.use_comp[i] = 0;
          }
        } else if (st2 == kIaxCompOutbufOverflow) {
          handled_by_hw = true;
          hw_ok += 1;
          out.use_comp[i] = 0;
        } else {
          last_err = (static_cast<uint32_t>(c2[k].status) << 8) |
                     static_cast<uint32_t>(c2[k].error_code);
        }
      }
      if (!handled_by_hw) {
        if (out.cpu_bufs.size() < count) out.cpu_bufs.resize(count);
        cpu_compress_item(i);
        fb_cnt += 1;
      }
    }
  }

  h->hdr->stats.iaa_compress_ops.fetch_add(hw_ok, std::memory_order_relaxed);
  if (fb_cnt > 0) {
    h->hdr->stats.iaa_compress_fallback_ops.fetch_add(fb_cnt, std::memory_order_relaxed);
  }
  if (last_err != 0) {
    h->hdr->stats.iaa_last_comp_status.store(last_err, std::memory_order_relaxed);
  }
}

// Execute batch raw Deflate decompression via Intel IAA v2.0 hardware queues
// (opcode=0x42, decompr_flags=0x001F), with transparent zlib CPU fallback.
void execute_batch_decompress(ArenaHandle* h,
                              const std::vector<const uint8_t*>& srcs,
                              const std::vector<uint32_t>& src_lens,
                              const std::vector<uint8_t*>& dsts,
                              const std::vector<uint32_t>& expected_lens,
                              std::vector<uint8_t>& out_ok) {
  const size_t n = srcs.size();
  out_ok.assign(n, 0);
  if (n == 0) return;

  if (h->iaa_wqs.fds.empty()) {
    int nthreads = std::min<int>(h->cpu_threads, static_cast<int>(n));
    if (nthreads <= 1) {
      for (size_t i = 0; i < n; ++i) {
        size_t got = 0;
        if (cpu_raw_inflate(srcs[i], src_lens[i], dsts[i], expected_lens[i], got) &&
            got == expected_lens[i]) {
          out_ok[i] = 1;
        }
      }
    } else {
      std::vector<std::thread> workers;
      workers.reserve(static_cast<size_t>(nthreads));
      for (int t = 0; t < nthreads; ++t) {
        size_t lo = (n * static_cast<size_t>(t)) / static_cast<size_t>(nthreads);
        size_t hi = (n * static_cast<size_t>(t + 1)) / static_cast<size_t>(nthreads);
        workers.emplace_back([&, lo, hi]() {
          for (size_t i = lo; i < hi; ++i) {
            size_t got = 0;
            if (cpu_raw_inflate(srcs[i], src_lens[i], dsts[i], expected_lens[i], got) &&
                got == expected_lens[i]) {
              out_ok[i] = 1;
            }
          }
        });
      }
      for (auto& w : workers) w.join();
    }
    h->hdr->stats.iaa_fallback_ops.fetch_add(n, std::memory_order_relaxed);
    return;
  }

  // Submit in bounded in-flight windows (32 descriptors) with EAGAIN retry across
  // all Socket-local IAA WQs so 4 concurrent TP ranks never overflow shared WQ rings.
  constexpr size_t kIaaWindow = 32;
  std::vector<IaxHwDesc> descs(n);
  std::vector<IaxCompletionRecord> comps(n);
  std::vector<uint8_t> submitted(n, 0);
  std::memset(descs.data(), 0, n * sizeof(IaxHwDesc));
  std::memset(comps.data(), 0, n * sizeof(IaxCompletionRecord));

  uint64_t hw_ok = 0;
  uint64_t fb_cnt = 0;
  uint32_t last_err = 0;
  for (size_t base = 0; base < n; base += kIaaWindow) {
    const size_t end = std::min(n, base + kIaaWindow);
    for (size_t i = base; i < end; ++i) {
      descs[i].opcode = kIaxOpcodeDecompress;
      descs[i].flags = kIdxdFlagCrav | kIdxdFlagRcr | kIdxdFlagCc;
      descs[i].completion_addr = reinterpret_cast<uint64_t>(&comps[i]);
      descs[i].src1_addr = reinterpret_cast<uint64_t>(srcs[i]);
      descs[i].src1_size = src_lens[i];
      descs[i].dst_addr = reinterpret_cast<uint64_t>(dsts[i]);
      descs[i].max_dst_size = expected_lens[i];
      descs[i].compr_flags = kIaxDecompFlagsBfinal;
      int used_fd = -1;
      submitted[i] =
          submit_idxd_desc(h->iaa_wqs, i, &descs[i], sizeof(IaxHwDesc), used_fd) ? 1 : 0;
    }

    for (size_t i = base; i < end; ++i) {
      bool ok = false;
      if (submitted[i] && poll_idxd_status(&comps[i].status)) {
        uint8_t st = comps[i].status & kIdxdCompStatusMask;
        // Handle minor page fault (0x03/0x04) on source (shared arena PTEs on
        // non-creator ranks) or destination buffers by faulting once and resubmitting.
        if (st == kIdxdCompPageFaultNobof || st == kIdxdCompPageFaultIr) {
          fault_pages_ro(srcs[i], src_lens[i]);
          fault_pages_rw(dsts[i], expected_lens[i]);
          std::memset(&comps[i], 0, sizeof(IaxCompletionRecord));
          int used_fd = -1;
          if (submit_idxd_desc(h->iaa_wqs, i, &descs[i], sizeof(IaxHwDesc), used_fd) &&
              poll_idxd_status(&comps[i].status)) {
            st = comps[i].status & kIdxdCompStatusMask;
          }
        }
        if (st == kIdxdCompSuccess && comps[i].output_size == expected_lens[i]) {
          ok = true;
          hw_ok += 1;
        } else {
          last_err = (static_cast<uint32_t>(comps[i].status) << 8) |
                     static_cast<uint32_t>(comps[i].error_code);
        }
      }
      if (!ok) {
        size_t got = 0;
        if (cpu_raw_inflate(srcs[i], src_lens[i], dsts[i], expected_lens[i], got) &&
            got == expected_lens[i]) {
          ok = true;
        }
        fb_cnt += 1;
      }
      out_ok[i] = ok ? 1 : 0;
    }
  }
  h->hdr->stats.iaa_decompress_ops.fetch_add(hw_ok, std::memory_order_relaxed);
  if (fb_cnt > 0) {
    h->hdr->stats.iaa_fallback_ops.fetch_add(fb_cnt, std::memory_order_relaxed);
  }
  if (last_err != 0) {
    h->hdr->stats.iaa_last_decomp_status.store(last_err, std::memory_order_relaxed);
  }
}

}  // namespace

extern "C" {

struct IntelAccelStatsC {
  uint64_t put_pages;
  uint64_t get_pages;
  uint64_t get_hits;
  uint64_t get_misses;
  uint64_t evictions;
  uint64_t raw_bytes_written;
  uint64_t stored_bytes_written;
  uint64_t indexer_raw_bytes;
  uint64_t indexer_stored_bytes;
  uint64_t dsa_ops;
  uint64_t dsa_fallback_ops;
  uint64_t iaa_compress_ops;
  uint64_t iaa_compress_fallback_ops;
  uint64_t iaa_decompress_ops;
  uint64_t iaa_fallback_ops;
  uint32_t iaa_last_comp_status;
  uint32_t iaa_last_decomp_status;
  uint64_t used_data_bytes;
  uint64_t data_capacity_bytes;
  uint32_t active_entries;
  uint32_t max_entries;
  int32_t dsa_wq_count;
  int32_t iaa_wq_count;
  int32_t dsa_last_errno;
  int32_t iaa_last_errno;
  int32_t dsa_found_devices;
  int32_t iaa_found_devices;
};

void* intel_accel_open(const char* shm_name, uint64_t data_capacity_bytes,
                       uint32_t max_entries, int is_creator, int unlink_on_close,
                       int numa_node, int enable_dsa, int enable_iaa,
                       int prefault, int cpu_threads) {
  if (!shm_name || shm_name[0] != '/' || data_capacity_bytes < 4096 || max_entries < 64) {
    return nullptr;
  }

  uint32_t hash_size = next_pow2_u32(max_entries * 2u);
  size_t header_bytes = align_up(sizeof(ShmHeader), 4096);
  size_t buckets_bytes = align_up(static_cast<size_t>(hash_size) * sizeof(uint32_t), 4096);
  size_t entries_bytes = align_up(static_cast<size_t>(max_entries) * sizeof(ShmEntry), 4096);
  size_t data_bytes = align_up(static_cast<size_t>(data_capacity_bytes), 4096);
  size_t total_bytes = header_bytes + buckets_bytes + entries_bytes + data_bytes;

  auto* h = new ArenaHandle();
  h->shm_name = shm_name;
  h->total_bytes = total_bytes;
  h->is_owner = (is_creator != 0);
  h->unlink_on_close = (unlink_on_close != 0);
  h->numa_node = numa_node;
  h->cpu_threads = std::max(1, cpu_threads);

  if (is_creator) {
    ::shm_unlink(shm_name);
    h->shm_fd = ::shm_open(shm_name, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (h->shm_fd < 0) {
      delete h;
      return nullptr;
    }
    if (::ftruncate(h->shm_fd, static_cast<off_t>(total_bytes)) != 0) {
      h->unlink_on_close = true;
      delete h;
      return nullptr;
    }
  } else {
    // Non-creator rank attaches to the shared arena created by rank 0 (brief retry).
    for (int attempt = 0; attempt < 200; ++attempt) {
      h->shm_fd = ::shm_open(shm_name, O_RDWR, 0600);
      if (h->shm_fd >= 0) break;
      ::usleep(10000);
    }
    if (h->shm_fd < 0) {
      delete h;
      return nullptr;
    }
    struct stat st{};
    for (int attempt = 0; attempt < 200; ++attempt) {
      if (::fstat(h->shm_fd, &st) == 0 && static_cast<size_t>(st.st_size) >= header_bytes) {
        total_bytes = static_cast<size_t>(st.st_size);
        h->total_bytes = total_bytes;
        break;
      }
      ::usleep(10000);
    }
  }

  h->base = ::mmap(nullptr, h->total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, h->shm_fd, 0);
  if (h->base == MAP_FAILED) {
    h->base = nullptr;
    delete h;
    return nullptr;
  }

  if (is_creator) {
    std::memset(h->base, 0, header_bytes);
    h->hdr = new (h->base) ShmHeader();
    h->hdr->magic = kShmMagic;
    h->hdr->version = kShmVersion;
    h->hdr->total_shm_bytes = total_bytes;
    h->hdr->buckets_offset = header_bytes;
    h->hdr->entries_offset = header_bytes + buckets_bytes;
    h->hdr->data_offset = header_bytes + buckets_bytes + entries_bytes;
    h->hdr->data_size = data_bytes;
    h->hdr->max_entries = max_entries;
    h->hdr->hash_size = hash_size;
    h->hdr->hash_mask = hash_size - 1;

    pthread_rwlockattr_t attr;
    pthread_rwlockattr_init(&attr);
    pthread_rwlockattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
    if (pthread_rwlock_init(&h->hdr->rwlock, &attr) != 0) {
      pthread_rwlockattr_destroy(&attr);
      delete h;
      return nullptr;
    }
    pthread_rwlockattr_destroy(&attr);

    uint32_t* bptr = reinterpret_cast<uint32_t*>(
        static_cast<uint8_t*>(h->base) + h->hdr->buckets_offset);
    std::fill(bptr, bptr + hash_size, kInvalidIdx);
    ShmEntry* eptr = reinterpret_cast<ShmEntry*>(
        static_cast<uint8_t*>(h->base) + h->hdr->entries_offset);
    std::memset(eptr, 0, static_cast<size_t>(max_entries) * sizeof(ShmEntry));

    if (prefault) {
      // Prefault data slab pages so hardware DSA/IAA avoids minor page faults.
      if (::madvise(static_cast<uint8_t*>(h->base) + h->hdr->data_offset,
                    data_bytes, MADV_POPULATE_WRITE) != 0) {
        uint8_t* d = static_cast<uint8_t*>(h->base) + h->hdr->data_offset;
        for (size_t off = 0; off < data_bytes; off += 4096) {
          d[off] = 0;
        }
      }
    }
    h->hdr->ready.store(1, std::memory_order_release);
  } else {
    h->hdr = reinterpret_cast<ShmHeader*>(h->base);
    for (int attempt = 0; attempt < 500; ++attempt) {
      if (h->hdr->ready.load(std::memory_order_acquire) == 1 &&
          h->hdr->magic == kShmMagic && h->hdr->version == kShmVersion) {
        break;
      }
      ::usleep(10000);
    }
    if (h->hdr->ready.load(std::memory_order_acquire) != 1 ||
        h->hdr->magic != kShmMagic || h->hdr->version != kShmVersion) {
      delete h;
      return nullptr;
    }
  }

  h->buckets = reinterpret_cast<uint32_t*>(
      static_cast<uint8_t*>(h->base) + h->hdr->buckets_offset);
  h->entries = reinterpret_cast<ShmEntry*>(
      static_cast<uint8_t*>(h->base) + h->hdr->entries_offset);
  h->data = static_cast<uint8_t*>(h->base) + h->hdr->data_offset;

  if (!is_creator && prefault) {
    // Populate read PTEs in attaching TP ranks so SVM hardware IAA/DSA reads
    // avoid first-touch source page faults.
    ::madvise(h->data, h->hdr->data_size, MADV_POPULATE_READ);
  }

  discover_idxd_wqs("/dev/dsa", "dsa", numa_node, enable_dsa != 0, h->dsa_wqs);
  discover_idxd_wqs("/dev/iax", "iax", numa_node, enable_iaa != 0, h->iaa_wqs);
  return h;
}

void intel_accel_close(void* handle) {
  if (!handle) return;
  delete reinterpret_cast<ArenaHandle*>(handle);
}

int intel_accel_clear(void* handle) {
  if (!handle) return -1;
  auto* h = reinterpret_cast<ArenaHandle*>(handle);
  pthread_rwlock_wrlock(&h->hdr->rwlock);
  std::fill(h->buckets, h->buckets + h->hdr->hash_size, kInvalidIdx);
  std::memset(h->entries, 0, static_cast<size_t>(h->hdr->max_entries) * sizeof(ShmEntry));
  h->hdr->write_cursor = 0;
  h->hdr->used_data_bytes = 0;
  h->hdr->fifo_head = 0;
  h->hdr->fifo_tail = 0;
  h->hdr->active_entries = 0;
  pthread_rwlock_unlock(&h->hdr->rwlock);
  return 0;
}

int intel_accel_batch_exists(void* handle, uint32_t pool_id,
                             const char* const* keys, const uint32_t* key_lens,
                             uint32_t count, uint8_t* out_exists) {
  if (!handle || (!keys && count > 0) || !out_exists) return -1;
  auto* h = reinterpret_cast<ArenaHandle*>(handle);
  pthread_rwlock_rdlock(&h->hdr->rwlock);
  for (uint32_t i = 0; i < count; ++i) {
    uint64_t lo = 0, hi = 0;
    hash_key_128(pool_id, keys[i], key_lens[i], lo, hi);
    out_exists[i] = (find_entry_locked(h, pool_id, lo, hi) != kInvalidIdx) ? 1 : 0;
  }
  pthread_rwlock_unlock(&h->hdr->rwlock);
  return 0;
}

int intel_accel_batch_put(void* handle, uint32_t pool_id,
                          const char* const* keys, const uint32_t* key_lens,
                          const uint64_t* src_ptrs, const uint64_t* sizes,
                          uint32_t count, int compress, uint8_t* out_ok) {
  if (!handle || !out_ok) return -1;
  auto* h = reinterpret_cast<ArenaHandle*>(handle);
  if (count == 0) return 0;

  std::vector<uint64_t> hashes_lo(count);
  std::vector<uint64_t> hashes_hi(count);
  for (uint32_t i = 0; i < count; ++i) {
    hash_key_128(pool_id, keys[i], key_lens[i], hashes_lo[i], hashes_hi[i]);
    out_ok[i] = 0;
  }

  // Optional compression phase executes OUTSIDE wrlock so concurrent readers
  // on all TP ranks are never stalled by compression latency.
  CompressedBatchResult comp_res;
  if (compress) {
    execute_batch_compress(h, src_ptrs, sizes, count, comp_res);
  }

  pthread_rwlock_wrlock(&h->hdr->rwlock);
  std::vector<uint64_t> copy_srcs;
  std::vector<uint64_t> copy_dsts;
  std::vector<uint64_t> copy_sizes;
  copy_srcs.reserve(count);
  copy_dsts.reserve(count);
  copy_sizes.reserve(count);

  uint64_t total_raw = 0;
  uint64_t total_stored = 0;
  uint64_t written_pages = 0;
  uint64_t batch_bytes_pending = 0;

  auto flush_pending_copies = [&]() {
    if (!copy_srcs.empty()) {
      execute_batch_copy(h, copy_srcs.data(), copy_dsts.data(), copy_sizes.data(),
                         copy_srcs.size());
      copy_srcs.clear();
      copy_dsts.clear();
      copy_sizes.clear();
      batch_bytes_pending = 0;
    }
  };

  for (uint32_t i = 0; i < count; ++i) {
    // Skip duplicate key if already stored.
    if (find_entry_locked(h, pool_id, hashes_lo[i], hashes_hi[i]) != kInvalidIdx) {
      out_ok[i] = 1;
      continue;
    }
    const bool is_comp = compress && comp_res.use_comp[i];
    const uint64_t raw_len = sizes[i];
    const uint64_t stored_len = is_comp ? comp_res.lens[i] : raw_len;
    const size_t aligned_len = std::max(align_up(stored_len, kSlabAlign), kSlabAlign);
    // Flush pending copies before ring wrap could overwrite an in-batch slot.
    if (!copy_srcs.empty() &&
        (batch_bytes_pending + aligned_len > h->hdr->data_size / 2 ||
         copy_srcs.size() + 1 >= h->hdr->max_entries)) {
      flush_pending_copies();
    }
    uint32_t entry_idx = kInvalidIdx;
    uint64_t data_off = 0;
    if (!reserve_ring_slot_locked(h, stored_len, entry_idx, data_off)) {
      out_ok[i] = 0;
      continue;
    }

    const uint64_t src_addr =
        is_comp ? reinterpret_cast<uint64_t>(comp_res.ptrs[i]) : src_ptrs[i];
    const uint64_t dst_addr = reinterpret_cast<uint64_t>(h->data + data_off);
    copy_srcs.push_back(src_addr);
    copy_dsts.push_back(dst_addr);
    copy_sizes.push_back(stored_len);
    batch_bytes_pending += aligned_len;

    uint32_t b = static_cast<uint32_t>(hashes_lo[i]) & h->hdr->hash_mask;
    ShmEntry& e = h->entries[entry_idx];
    e.hash_lo = hashes_lo[i];
    e.hash_hi = hashes_hi[i];
    e.data_off = data_off;
    e.stored_bytes = static_cast<uint32_t>(stored_len);
    e.raw_bytes = static_cast<uint32_t>(raw_len);
    e.flags = is_comp ? kEntryFlagCompressed : 0u;
    e.pool_id = pool_id;
    e.bucket_idx = b;
    e.next_in_bucket = h->buckets[b];
    e.valid = 1;
    h->buckets[b] = entry_idx;

    out_ok[i] = 1;
    total_raw += raw_len;
    total_stored += stored_len;
    written_pages += 1;
  }

  flush_pending_copies();
  pthread_rwlock_unlock(&h->hdr->rwlock);

  h->hdr->stats.put_pages.fetch_add(written_pages, std::memory_order_relaxed);
  h->hdr->stats.raw_bytes_written.fetch_add(total_raw, std::memory_order_relaxed);
  h->hdr->stats.stored_bytes_written.fetch_add(total_stored, std::memory_order_relaxed);
  if (compress) {
    h->hdr->stats.indexer_raw_bytes.fetch_add(total_raw, std::memory_order_relaxed);
    h->hdr->stats.indexer_stored_bytes.fetch_add(total_stored, std::memory_order_relaxed);
  }
  return 0;
}

int intel_accel_batch_get(void* handle, uint32_t pool_id,
                          const char* const* keys, const uint32_t* key_lens,
                          const uint64_t* dst_ptrs, const uint64_t* dst_sizes,
                          uint32_t count, uint8_t* out_ok) {
  if (!handle || !out_ok) return -1;
  auto* h = reinterpret_cast<ArenaHandle*>(handle);
  if (count == 0) return 0;

  std::vector<uint64_t> copy_srcs;
  std::vector<uint64_t> copy_dsts;
  std::vector<uint64_t> copy_sizes;
  std::vector<uint32_t> copy_indices;

  std::vector<const uint8_t*> dec_srcs;
  std::vector<uint32_t> dec_src_lens;
  std::vector<uint8_t*> dec_dsts;
  std::vector<uint32_t> dec_expected_lens;
  std::vector<uint32_t> dec_indices;

  std::memset(out_ok, 0, count);

  pthread_rwlock_rdlock(&h->hdr->rwlock);
  for (uint32_t i = 0; i < count; ++i) {
    uint64_t lo = 0, hi = 0;
    hash_key_128(pool_id, keys[i], key_lens[i], lo, hi);
    uint32_t idx = find_entry_locked(h, pool_id, lo, hi);
    if (idx == kInvalidIdx) continue;
    const ShmEntry& e = h->entries[idx];
    if (e.raw_bytes != dst_sizes[i]) continue;
    const uint8_t* src_ptr = h->data + e.data_off;
    if (e.flags & kEntryFlagCompressed) {
      dec_srcs.push_back(src_ptr);
      dec_src_lens.push_back(e.stored_bytes);
      dec_dsts.push_back(reinterpret_cast<uint8_t*>(dst_ptrs[i]));
      dec_expected_lens.push_back(e.raw_bytes);
      dec_indices.push_back(i);
    } else {
      copy_srcs.push_back(reinterpret_cast<uint64_t>(src_ptr));
      copy_dsts.push_back(dst_ptrs[i]);
      copy_sizes.push_back(e.raw_bytes);
      copy_indices.push_back(i);
    }
  }

  if (!copy_srcs.empty()) {
    execute_batch_copy(h, copy_srcs.data(), copy_dsts.data(), copy_sizes.data(),
                       copy_srcs.size());
    for (uint32_t idx : copy_indices) {
      out_ok[idx] = 1;
    }
  }

  if (!dec_srcs.empty()) {
    std::vector<uint8_t> dec_ok;
    execute_batch_decompress(h, dec_srcs, dec_src_lens, dec_dsts, dec_expected_lens,
                             dec_ok);
    for (size_t k = 0; k < dec_indices.size(); ++k) {
      out_ok[dec_indices[k]] = dec_ok[k];
    }
  }
  pthread_rwlock_unlock(&h->hdr->rwlock);

  uint64_t hits = 0;
  for (uint32_t i = 0; i < count; ++i) hits += out_ok[i];
  h->hdr->stats.get_pages.fetch_add(count, std::memory_order_relaxed);
  h->hdr->stats.get_hits.fetch_add(hits, std::memory_order_relaxed);
  h->hdr->stats.get_misses.fetch_add(count - hits, std::memory_order_relaxed);
  return 0;
}

int intel_accel_get_stats(void* handle, IntelAccelStatsC* out_stats) {
  if (!handle || !out_stats) return -1;
  auto* h = reinterpret_cast<ArenaHandle*>(handle);
  pthread_rwlock_rdlock(&h->hdr->rwlock);
  out_stats->used_data_bytes = h->hdr->used_data_bytes;
  out_stats->data_capacity_bytes = h->hdr->data_size;
  out_stats->active_entries = h->hdr->active_entries;
  out_stats->max_entries = h->hdr->max_entries;
  pthread_rwlock_unlock(&h->hdr->rwlock);

  const auto& s = h->hdr->stats;
  out_stats->put_pages = s.put_pages.load(std::memory_order_relaxed);
  out_stats->get_pages = s.get_pages.load(std::memory_order_relaxed);
  out_stats->get_hits = s.get_hits.load(std::memory_order_relaxed);
  out_stats->get_misses = s.get_misses.load(std::memory_order_relaxed);
  out_stats->evictions = s.evictions.load(std::memory_order_relaxed);
  out_stats->raw_bytes_written = s.raw_bytes_written.load(std::memory_order_relaxed);
  out_stats->stored_bytes_written = s.stored_bytes_written.load(std::memory_order_relaxed);
  out_stats->indexer_raw_bytes = s.indexer_raw_bytes.load(std::memory_order_relaxed);
  out_stats->indexer_stored_bytes = s.indexer_stored_bytes.load(std::memory_order_relaxed);
  out_stats->dsa_ops = s.dsa_ops.load(std::memory_order_relaxed);
  out_stats->dsa_fallback_ops = s.dsa_fallback_ops.load(std::memory_order_relaxed);
  out_stats->iaa_compress_ops = s.iaa_compress_ops.load(std::memory_order_relaxed);
  out_stats->iaa_compress_fallback_ops =
      s.iaa_compress_fallback_ops.load(std::memory_order_relaxed);
  out_stats->iaa_decompress_ops = s.iaa_decompress_ops.load(std::memory_order_relaxed);
  out_stats->iaa_fallback_ops = s.iaa_fallback_ops.load(std::memory_order_relaxed);
  out_stats->iaa_last_comp_status = s.iaa_last_comp_status.load(std::memory_order_relaxed);
  out_stats->iaa_last_decomp_status =
      s.iaa_last_decomp_status.load(std::memory_order_relaxed);
  out_stats->dsa_wq_count = static_cast<int32_t>(h->dsa_wqs.fds.size());
  out_stats->iaa_wq_count = static_cast<int32_t>(h->iaa_wqs.fds.size());
  out_stats->dsa_last_errno = h->dsa_wqs.last_errno;
  out_stats->iaa_last_errno = h->iaa_wqs.last_errno;
  out_stats->dsa_found_devices = h->dsa_wqs.found_devices;
  out_stats->iaa_found_devices = h->iaa_wqs.found_devices;
  return 0;
}

}  // extern "C"
