"""Unit tests for Hy4-Flash hybrid SWA KV pool and scaled FP8 KV wiring."""

import types
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsa.sparse_mla_sinks import (
    validate_sparse_mla_sinks,
)
from sglang.srt.configs.hy_v4_flash import HYV4FlashTextConfig
from sglang.srt.configs.model_config import (
    AttentionArch,
    get_hybrid_layer_ids,
    is_hybrid_swa_model,
)
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
)
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.pool_configurator import (
    HybridSWAPoolConfigurator,
    SWARequestCapPoolConfigurator,
)


def _hy4_flash_hybrid_layer_types() -> list[str]:
    # 12 DSA sparse layers + 30 sliding-window layers (42 total, matching Hy4-flash).
    dsa_indices = {0, 3, 7, 10, 14, 17, 21, 24, 28, 31, 35, 39}
    return [
        "deepseek_sparse_attention" if i in dsa_indices else "sliding_attention"
        for i in range(42)
    ]


class _DummySWAKVPool(BaseSWAKVPool):
    """Minimal BaseSWAKVPool stub exercising full->SWA slot translation."""

    def __init__(self, mapping: torch.Tensor, swa_layers: set[int]):
        self.full_to_swa_index_mapping = mapping
        self._swa_layers = swa_layers

    def register_mapping(self, full_to_swa_index_mapping: torch.Tensor) -> None:
        self.full_to_swa_index_mapping = full_to_swa_index_mapping

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor) -> torch.Tensor:
        return self.full_to_swa_index_mapping[kv_indices]

    def get_key_buffer(self, layer_id: int):
        raise NotImplementedError

    def get_value_buffer(self, layer_id: int):
        raise NotImplementedError

    def get_kv_buffer(self, layer_id: int):
        raise NotImplementedError

    def set_kv_buffer(self, *args, **kwargs):
        raise NotImplementedError

    def get_state_buf_infos(self):
        raise NotImplementedError


class _DummyLayerRouter:
    def __init__(self, swa_layers: set[int]):
        self._swa_layers = swa_layers

    def layer(self, layer_id: int):
        return types.SimpleNamespace(owner=layer_id not in self._swa_layers)


class TestHy4FlashHybridSWAFp8(unittest.TestCase):
    def test_hy4_flash_hybrid_swa_registration_and_layer_split(self):
        layer_types = _hy4_flash_hybrid_layer_types()
        cfg = HYV4FlashTextConfig(layer_types=layer_types)
        archs = ["HYV4FlashForConditionalGeneration"]
        self.assertTrue(is_hybrid_swa_model(archs, cfg))
        swa_ids, full_ids = get_hybrid_layer_ids(archs, cfg)
        self.assertEqual(len(swa_ids), 30)
        self.assertEqual(len(full_ids), 12)
        self.assertEqual(len(swa_ids) + len(full_ids), cfg.num_hidden_layers)
        self.assertEqual(
            swa_ids,
            [i for i, t in enumerate(cfg.layer_types) if t == "sliding_attention"],
        )
        self.assertEqual(
            full_ids,
            [i for i, t in enumerate(cfg.layer_types) if t != "sliding_attention"],
        )

        # Config with no sliding layers falls back to the ordinary KV pool.
        pure_dsa = HYV4FlashTextConfig(
            num_hidden_layers=4,
            layer_types=["deepseek_sparse_attention"] * 4,
        )
        self.assertFalse(is_hybrid_swa_model(archs, pure_dsa))

    def test_validate_sparse_mla_sinks_accepts_bf16_and_fp8_kv(self):
        q_nope = torch.zeros((2, 8, 512), dtype=torch.bfloat16)
        q_rope = torch.zeros((2, 8, 64), dtype=torch.bfloat16)
        sinks = torch.zeros((8,), dtype=torch.float32)

        for kv_dtype in (
            torch.bfloat16,
            torch.uint8,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
        ):
            kv = torch.zeros((4, 1, 656), dtype=kv_dtype)
            validate_sparse_mla_sinks(q_nope, q_rope, kv, sinks)

        with self.assertRaises(ValueError):
            validate_sparse_mla_sinks(
                q_nope.to(torch.float16),
                q_rope,
                torch.zeros((4, 1, 576), dtype=torch.bfloat16),
                sinks,
            )
        with self.assertRaises(ValueError):
            validate_sparse_mla_sinks(
                q_nope,
                q_rope,
                torch.zeros((4, 1, 576), dtype=torch.float32),
                sinks,
            )

    def test_dsa_backend_swa_write_and_read_translation(self):
        # Trailing -1 sentinel preserves -1 padding across full->SWA lookup.
        mapping = torch.tensor([0, 11, 12, 13, 14, -1], dtype=torch.int64)
        swa_layers = {1, 2}
        pool = _DummySWAKVPool(mapping, swa_layers)

        backend = object.__new__(DeepseekSparseAttnBackend)
        backend.token_to_kv_pool = pool
        backend.use_sliding_window_kv_pool = True
        backend.runner_ids = None
        backend._kv_layers = _DummyLayerRouter(swa_layers)

        full_out = torch.tensor([1, 3], dtype=torch.int64)
        fb = types.SimpleNamespace(
            out_cache_loc=full_out,
            out_cache_loc_is_physical=True,
        )
        swa_out = backend._resolve_swa_write_locations(fb, full_out)
        self.assertTrue(torch.equal(swa_out, torch.tensor([11, 13], dtype=torch.int64)))

        md = types.SimpleNamespace(swa_out_cache_loc=swa_out)
        layer_swa = types.SimpleNamespace(layer_id=1, is_cross_attention=False)
        layer_full = types.SimpleNamespace(layer_id=0, is_cross_attention=False)
        write_loc = backend._write_loc_for_layer(fb, layer_swa, md)
        self.assertIsInstance(write_loc, KVWriteLoc)
        self.assertTrue(
            torch.equal(
                write_loc.window_loc(BaseSWAKVPool.WINDOW_SUB_POOL),
                torch.tensor([11, 13], dtype=torch.int64),
            )
        )

        # Page table translation: FULL layer stays unchanged, SWA maps slots and keeps -1.
        page_table = torch.tensor([[1, 4, -1], [2, -1, -1]], dtype=torch.int32)
        with patch.object(
            DeepseekSparseAttnBackend,
            "kv_layers",
            new=property(lambda self: self._kv_layers),
        ):
            kept = backend._translate_page_table_for_layer(layer_full, page_table)
            translated = backend._translate_page_table_for_layer(layer_swa, page_table)
        self.assertTrue(torch.equal(kept, page_table))
        self.assertEqual(translated.dtype, torch.int32)
        self.assertTrue(
            torch.equal(
                translated,
                torch.tensor([[11, 14, -1], [12, -1, -1]], dtype=torch.int32),
            )
        )

    def test_hybrid_swa_pool_configurator_fp8_and_raw_key_budget(self):
        hf_text = HYV4FlashTextConfig(layer_types=_hy4_flash_hybrid_layer_types())
        hf_text.architectures = ["HYV4FlashForConditionalGeneration"]
        model_cfg = types.SimpleNamespace(
            hf_config=hf_text,
            hf_text_config=hf_text,
            attention_arch=AttentionArch.MLA,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            swa_kv_lora_rank=512,
            swa_qk_rope_head_dim=64,
        )
        swa_ids, full_ids = get_hybrid_layer_ids(hf_text.architectures, hf_text)

        def make_kvc(dtype, dtype_str):
            return types.SimpleNamespace(
                kv_cache_dtype=dtype,
                kv_cache_dtype_str=dtype_str,
                model_config=model_cfg,
                layer_info=types.SimpleNamespace(
                    full_attention_layer_ids=full_ids,
                    swa_attention_layer_ids=swa_ids,
                ),
                sliding_window_size=512,
                page_size=64,
                is_draft_worker=False,
                spec_algorithm=types.SimpleNamespace(
                    is_eagle=lambda: False,
                    is_standalone=lambda: False,
                    is_dflash_family=lambda: False,
                ),
                fused_entry_bytes=lambda _k: None,
                target_window_sub_pool=lambda: None,
                dflash_draft_cell_size_per_token=None,
                dflash_draft_loc_space_scale=1,
            )

        parallel = types.SimpleNamespace(attn_tp_size=8)
        schedule = types.SimpleNamespace(swa_full_tokens_ratio=0.1)
        memory = types.SimpleNamespace(enable_unified_memory=False)
        exec_cfg = types.SimpleNamespace(
            kernel=types.SimpleNamespace(
                enable_fp4_indexer=False,
                dsa_prefill_backend="triton",
                dsa_decode_backend="triton",
            )
        )
        disagg = types.SimpleNamespace(disaggregation_mode="null")

        with (
            patch(
                "sglang.srt.model_executor.pool_configurator.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.model_executor.pool_configurator.get_schedule",
                return_value=schedule,
            ),
            patch(
                "sglang.srt.model_executor.pool_configurator.get_memory",
                return_value=memory,
            ),
            patch(
                "sglang.srt.model_executor.pool_configurator.get_exec",
                return_value=exec_cfg,
            ),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.get_exec",
                return_value=exec_cfg,
            ),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.get_disagg",
                return_value=disagg,
            ),
        ):
            bf16_cfg = HybridSWAPoolConfigurator(make_kvc(torch.bfloat16, "bfloat16"))
            fp8_cfg = HybridSWAPoolConfigurator(
                make_kvc(torch.float8_e4m3fn, "fp8_e4m3")
            )

        # BF16: full = 576*2 (KV) + 132 (index_k) = 1284 B (no O(pool) _raw_keys); swa = 1152 B.
        self.assertEqual(bf16_cfg._full_per_token, 576 * 2 + 132)
        self.assertEqual(bf16_cfg._swa_per_token, 576 * 2)

        # FP8 (fp8_ds_mla): full = 656 (scaled FP8) + 132 = 788 B; swa = 656 B.
        self.assertEqual(fp8_cfg._full_per_token, 656 + 132)
        self.assertEqual(fp8_cfg._swa_per_token, 656)

        # Verify SWARequestCapPoolConfigurator on m=0 RTX 6000D baseline budget (30.9035 GiB)
        # projects ~3.43M full tokens (max_c = 33 for 100K+1K) after _raw_keys reclamation.
        cap_kvc = make_kvc(torch.float8_e4m3fn, "fp8_e4m3")
        cap_kvc.attn_dp_size = 1
        cap_schedule = types.SimpleNamespace(
            swa_full_tokens_ratio=0.1,
            max_running_requests=48,
            disable_overlap_schedule=False,
            chunked_prefill_size=8192,
        )
        cap_memory = types.SimpleNamespace(
            enable_unified_memory=False, disable_radix_cache=True
        )
        cap_disagg = types.SimpleNamespace(
            disaggregation_mode="decode", disaggregation_decode_extra_slots=0
        )
        cap_spec = types.SimpleNamespace(
            speculative_algorithm=None, speculative_num_draft_tokens=None
        )
        with (
            patch(
                "sglang.srt.model_executor.pool_configurator.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.model_executor.pool_configurator.get_schedule",
                return_value=cap_schedule,
            ),
            patch(
                "sglang.srt.model_executor.pool_configurator.get_memory",
                return_value=cap_memory,
            ),
            patch(
                "sglang.srt.model_executor.pool_configurator.get_exec",
                return_value=exec_cfg,
            ),
            patch(
                "sglang.srt.model_executor.pool_configurator.get_disagg",
                return_value=cap_disagg,
            ),
            patch(
                "sglang.srt.model_executor.pool_configurator.get_spec",
                return_value=cap_spec,
            ),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.get_exec",
                return_value=exec_cfg,
            ),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.get_disagg",
                return_value=cap_disagg,
            ),
        ):
            cap_cfg = SWARequestCapPoolConfigurator(cap_kvc)
            pool_sizes = cap_cfg.calculate_pool_sizes(int(30.9035 * (1 << 30)), 64)
        self.assertEqual(pool_sizes.swa_max_total_num_tokens, 36864)
        self.assertEqual(pool_sizes.full_max_total_num_tokens, 3432384)
        self.assertEqual(pool_sizes.full_max_total_num_tokens // 101500, 33)

    def test_swa_slot_translation_5_5m_int64_safety(self):
        # Verify int64 indexing and -1 sentinel handling at 5.5M full-slot scale.
        n_full = 5_500_000
        mapping = torch.empty(n_full + 1, dtype=torch.int64)
        mapping[:-1] = torch.arange(n_full, dtype=torch.int64) % 49152
        mapping[-1] = -1
        swa_layers = {1}
        pool = _DummySWAKVPool(mapping, swa_layers)

        backend = object.__new__(DeepseekSparseAttnBackend)
        backend.token_to_kv_pool = pool
        backend.use_sliding_window_kv_pool = True
        backend.runner_ids = None
        backend._kv_layers = _DummyLayerRouter(swa_layers)

        high_slots = torch.tensor([5_499_999, 3_432_384, 0], dtype=torch.int64)
        fb = types.SimpleNamespace(
            out_cache_loc=high_slots, out_cache_loc_is_physical=True
        )
        swa_out = backend._resolve_swa_write_locations(fb, high_slots)
        self.assertTrue(
            torch.equal(swa_out, torch.tensor([5_499_999 % 49152, 3_432_384 % 49152, 0]))
        )

        page_table = torch.tensor(
            [[5_499_999, 5_000_000, -1], [3_432_384, -1, -1]], dtype=torch.int32
        )
        layer_swa = types.SimpleNamespace(layer_id=1, is_cross_attention=False)
        with patch.object(
            DeepseekSparseAttnBackend,
            "kv_layers",
            new=property(lambda self: self._kv_layers),
        ):
            translated = backend._translate_page_table_for_layer(layer_swa, page_table)
        self.assertEqual(translated.dtype, torch.int32)
        expected = torch.tensor(
            [
                [5_499_999 % 49152, 5_000_000 % 49152, -1],
                [3_432_384 % 49152, -1, -1],
            ],
            dtype=torch.int32,
        )
        self.assertTrue(torch.equal(translated, expected))

    def test_flash_indexpool_tail_keys_extend_chunked_and_guards(self):
        from sglang.srt.models.hunyuan_v4_flash import FlashIndexPool, INDEX_DIM

        indexer = object.__new__(FlashIndexPool)
        torch.nn.Module.__init__(indexer)
        indexer.layer_id = 0
        indexer.rope_store = None
        indexer.mrope_section = None
        indexer.ratio = 4
        indexer.eps = 1e-5
        indexer._tail_keys = None
        indexer._weights_t = (
            torch.eye(INDEX_DIM, dtype=torch.float32),
            torch.eye(INDEX_DIM, dtype=torch.float32),
        )
        indexer.intra_group_ape = torch.zeros(4, INDEX_DIM, dtype=torch.float32)
        indexer.key_norm = torch.ones(INDEX_DIM, dtype=torch.float32)
        indexer.inv_freq = torch.ones(32, dtype=torch.float32)

        self.assertFalse(hasattr(indexer, "_raw_keys"))

        # Radix cache enabled with page_size not divisible by ratio=4 must fail fast.
        bad_pool = types.SimpleNamespace(page_size=1)
        req_pool = types.SimpleNamespace(size=8)
        with (
            patch(
                "sglang.srt.models.hunyuan_v4_flash.get_token_to_kv_pool",
                return_value=bad_pool,
            ),
            patch(
                "sglang.srt.models.hunyuan_v4_flash.get_req_to_token_pool",
                return_value=req_pool,
            ),
            patch(
                "sglang.srt.models.hunyuan_v4_flash.get_memory",
                return_value=types.SimpleNamespace(disable_radix_cache=False),
            ),
        ):
            with self.assertRaises(ValueError):
                indexer._tail_key_buffer(torch.device("cpu"))

        # Exercise chunked prefill across arbitrary non-4-aligned boundaries on 2 requests
        # plus a padded row (out_cache_loc == 0), comparing emitted 4-key groups bit-for-bit.
        torch.manual_seed(7)
        req_seqs = {
            0: torch.randn((17, INDEX_DIM), dtype=torch.bfloat16),
            3: torch.randn((12, INDEX_DIM), dtype=torch.bfloat16),
        }
        # Map each request's logical positions to distinct non-zero KV slots.
        slot_base = {0: 64, 3: 192}
        emitted: dict[int, tuple[int, torch.Tensor]] = {}

        def fake_pool_write(
            raw_buf, member_slots, first_positions, write_slots, *_args, **_kwargs
        ):
            for g in range(member_slots.shape[0]):
                ws = int(write_slots[g].item())
                if ws < 0:
                    continue
                emitted[ws] = (
                    int(first_positions[g].item()),
                    raw_buf[member_slots[g]].clone(),
                )

        index_buf = torch.zeros((8, 64 * 132), dtype=torch.uint8)
        good_pool = types.SimpleNamespace(
            page_size=64,
            index_page_size=64,
            get_index_k_with_scale_buffer=lambda layer_id: index_buf,
        )

        # Schedule mixed chunks covering: short mid-group chunks, boundary+tail,
        # boundary+interior+tail, exact multiple, and a trailing padded request.
        steps = [
            [(0, 0, 1), (3, 0, 4)],  # req0: 0..1 (tail=1), req3: 0..4 (1 interior)
            [(0, 1, 3), (3, 4, 11)],  # req0: 1..3 (short in-group), req3: 4..11 (1 int + tail=3)
            [(0, 3, 6), (3, 11, 12)],  # req0: 3..6 (boundary+tail=2), req3: 11..12 (boundary only)
            [(0, 6, 15)],  # req0: 6..15 (boundary+interior+tail=3)
            [(0, 15, 17)],  # req0: 15..17 (boundary+tail=1)
        ]

        with (
            patch(
                "sglang.srt.models.hunyuan_v4_flash.get_token_to_kv_pool",
                return_value=good_pool,
            ),
            patch(
                "sglang.srt.models.hunyuan_v4_flash.get_req_to_token_pool",
                return_value=req_pool,
            ),
            patch(
                "sglang.srt.models.hunyuan_v4_flash.get_memory",
                return_value=types.SimpleNamespace(disable_radix_cache=False),
            ),
            patch(
                "sglang.srt.models.hunyuan_v4_flash.indexpool_kernels.indexpool_pool_write",
                side_effect=fake_pool_write,
            ),
        ):
            for step in steps:
                # Append a padded request with out_cache_loc=0 and req_pool_idx=0 to prove
                # padded rows never corrupt request 0's live tail buffer or index cache.
                keys_parts = [req_seqs[r][s:e] for r, s, e in step]
                keys_parts.append(torch.full((2, INDEX_DIM), 99.0, dtype=torch.bfloat16))
                keys = torch.cat(keys_parts, dim=0)

                out_loc_parts = [
                    torch.arange(slot_base[r] + s, slot_base[r] + e, dtype=torch.int64)
                    for r, s, e in step
                ]
                out_loc_parts.append(torch.zeros(2, dtype=torch.int64))
                out_loc = torch.cat(out_loc_parts, dim=0)

                ends = [e for _, _, e in step] + [6]
                exts = [e - s for _, s, e in step] + [2]
                reqs = [r for r, _, _ in step] + [0]

                max_tok = 32
                page_table_1 = torch.zeros((len(reqs), max_tok), dtype=torch.int32)
                for b, (r, _, _) in enumerate(step):
                    page_table_1[b] = torch.arange(
                        slot_base[r], slot_base[r] + max_tok, dtype=torch.int32
                    )

                class _LayoutStub:
                    def slots(self, logical, rows):
                        return page_table_1[rows, logical].to(torch.int64)

                fb = types.SimpleNamespace(
                    seq_lens=torch.tensor(ends, dtype=torch.int32),
                    extend_seq_lens=torch.tensor(exts, dtype=torch.int32),
                    seq_lens_cpu=torch.tensor(ends, dtype=torch.int32),
                    extend_seq_lens_cpu=exts,
                    req_pool_indices=torch.tensor(reqs, dtype=torch.int64),
                    out_cache_loc=out_loc,
                )
                indexer._update_cache(keys, fb, _LayoutStub())

        # Every complete 4-token group across both requests must match ground truth bit-for-bit.
        expected_slots = {}
        for r, seq in req_seqs.items():
            for g in range(seq.shape[0] // 4):
                first = g * 4
                expected_slots[slot_base[r] + first] = (first, seq[first : first + 4])
        self.assertEqual(set(emitted.keys()), set(expected_slots.keys()))
        for ws, (exp_first, exp_keys) in expected_slots.items():
            got_first, got_keys = emitted[ws]
            self.assertEqual(got_first, exp_first)
            self.assertTrue(torch.equal(got_keys, exp_keys))

        # Request 0 has 17 % 4 == 1 trailing token persisted; reset_tail_keys clears only req 0.
        self.assertEqual(tuple(indexer._tail_keys.shape), (req_pool.size + 1, 4, INDEX_DIM))
        self.assertTrue(torch.equal(indexer._tail_keys[0, 0], req_seqs[0][16]))
        indexer._tail_keys[3, 0].fill_(3.0)
        indexer.reset_tail_keys(torch.tensor([0], dtype=torch.int64))
        self.assertTrue(torch.equal(indexer._tail_keys[0], torch.zeros_like(indexer._tail_keys[0])))
        self.assertEqual(float(indexer._tail_keys[3, 0, 0].item()), 3.0)

    def test_flash_indexpool_tail_keys_decode_step_by_step_gpu(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for Triton IndexPool decode update test")
        from sglang.kernels.ops.attention.dsa import hy4_flash_indexpool as kp

        torch.manual_seed(11)
        device = "cuda"
        index_dim = 128
        page_size = 64
        num_pages = 8
        req_slots = 9  # req_to_token_pool.size=8 + 1 pad_row=8

        key_norm_w = torch.randn(index_dim, dtype=torch.bfloat16, device=device) * 0.5 + 1.0
        key_eps = 1e-5
        wv_t = torch.randn(index_dim, index_dim, dtype=torch.float32, device=device) * 0.1
        wg_t = torch.randn(index_dim, index_dim, dtype=torch.float32, device=device) * 0.1
        ape = torch.randn(4, index_dim, dtype=torch.float32, device=device) * 0.1
        key_norm = torch.ones(index_dim, dtype=torch.float32, device=device)
        inv_freq = 10000.0 ** (
            -torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64
        )

        # Two live requests (req_pool_idx=0 and 2) decoded for 10 steps starting at pos=0,
        # plus 2 padded CUDA-graph rows (out_loc=0 with req=0; seq_len=0 with req=2).
        raw_proj = {
            0: torch.randn(10, index_dim, dtype=torch.bfloat16, device=device),
            2: torch.randn(10, index_dim, dtype=torch.bfloat16, device=device),
        }
        # Distinct pages for req 0 (page 1 -> slots 64..127) and req 2 (page 3 -> slots 192..255).
        page_id = {0: 1, 2: 3}
        pages = torch.tensor([[1, 0], [3, 0], [1, 0], [3, 0]], dtype=torch.int32, device=device)
        rope_xyz = torch.arange(num_pages * page_size, dtype=torch.int32, device=device)
        rope_xyz = torch.stack([rope_xyz, rope_xyz // 2, rope_xyz // 3], dim=-1).contiguous()

        for mrope_section in (None, (12, 10, 10)):
            tail_keys = torch.zeros((req_slots, 4, index_dim), dtype=torch.bfloat16, device=device)
            index_buf = torch.zeros((num_pages, page_size * 132), dtype=torch.uint8, device=device)
            ref_buf = torch.zeros_like(index_buf)

            # Build reference full-slot raw keys using exact RMSNorm math as in the kernel.
            ref_raw = torch.zeros((num_pages * page_size, index_dim), dtype=torch.bfloat16, device=device)
            for req, proj in raw_proj.items():
                x = proj.float()
                normed = (
                    x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + key_eps) * key_norm_w.float()
                ).to(torch.bfloat16)
                base = page_id[req] * page_size
                ref_raw[base : base + 10] = normed

            for step in range(10):
                step_proj = torch.stack(
                    [
                        raw_proj[0][step],
                        raw_proj[2][step],
                        torch.full((index_dim,), 77.0, dtype=torch.bfloat16, device=device),
                        torch.full((index_dim,), -88.0, dtype=torch.bfloat16, device=device),
                    ],
                    dim=0,
                ).contiguous()
                out_loc = torch.tensor(
                    [page_id[0] * page_size + step, page_id[2] * page_size + step, 0, 5],
                    dtype=torch.int64,
                    device=device,
                )
                req_idx = torch.tensor([0, 2, 0, 2], dtype=torch.int64, device=device)
                seq_lens = torch.tensor([step + 1, step + 1, step + 1, 0], dtype=torch.int32, device=device)
                kp.indexpool_decode_update(
                    step_proj,
                    key_norm_w,
                    key_eps,
                    out_loc,
                    req_idx,
                    seq_lens,
                    pages,
                    tail_keys,
                    wv_t,
                    wg_t,
                    ape,
                    key_norm,
                    key_eps,
                    inv_freq,
                    index_buf,
                    page_size,
                    rope_xyz=rope_xyz if mrope_section is not None else None,
                    mrope_section=mrope_section,
                )

            # Compute exact reference for completed groups g=0 (0..3) and g=1 (4..7) on both reqs.
            members = torch.tensor(
                [
                    [64, 65, 66, 67],
                    [68, 69, 70, 71],
                    [192, 193, 194, 195],
                    [196, 197, 198, 199],
                ],
                dtype=torch.int64,
                device=device,
            )
            write_slots = members[:, 0].contiguous()
            first_pos = (
                rope_xyz[write_slots]
                if mrope_section is not None
                else torch.tensor([0, 4, 0, 4], dtype=torch.int64, device=device)
            )
            kp.indexpool_pool_write(
                ref_raw,
                members,
                first_pos,
                write_slots,
                wv_t,
                wg_t,
                ape,
                key_norm,
                key_eps,
                inv_freq,
                ref_buf,
                page_size,
                mrope_section=mrope_section,
            )
            self.assertTrue(torch.equal(index_buf, ref_buf))
            self.assertEqual(tail_keys.nbytes, req_slots * 4 * index_dim * 2)

    def test_hy4_flash_moe_overlap_fn_wiring(self):
        from sglang.srt.models.hunyuan_v4_flash import HYV4FlashMoE

        torch.manual_seed(3)
        h_full, h_lat = 16, 8
        hidden = torch.randn(4, h_full, dtype=torch.bfloat16)
        down_w = torch.randn(h_lat, h_full, dtype=torch.bfloat16) * 0.2
        up_w = torch.randn(h_full, h_lat, dtype=torch.bfloat16) * 0.2
        shared_w = torch.randn(h_full, h_full, dtype=torch.bfloat16) * 0.2

        events: list[str] = []

        class _FakeExperts:
            def __init__(self, call_overlap: bool = True):
                self._cpu_offload_preregistered = False
                self.call_overlap = call_overlap
                self.received_overlap_fn = False

            def __call__(self, routed_in, topk_out, overlap_fn=None):
                self.received_overlap_fn = overlap_fn is not None
                events.append("routed_core")
                # Mutate routed_in in-place to confirm hidden_states is unaffected.
                out = routed_in.clone() * 0.5
                routed_in.fill_(-123.0)
                if overlap_fn is not None and self.call_overlap:
                    overlap_fn()
                events.append("combine_cpu")
                return out

        def make_moe(static_cold: bool, call_overlap: bool = True):
            moe = object.__new__(HYV4FlashMoE)
            torch.nn.Module.__init__(moe)
            moe.gate = lambda x: x
            moe.topk = lambda x, logits: logits
            moe.routed_latent_down = lambda x: (x @ down_w.t(), None)
            moe.routed_latent_up = lambda x: (x @ up_w.t(), None)

            def shared_fn(x):
                events.append("shared_experts")
                return x @ shared_w.t()

            moe.shared_experts = shared_fn
            moe.experts = _FakeExperts(call_overlap=call_overlap)
            moe.combine_output_norm = None
            moe._static_cold_offload = static_cold
            return moe

        with patch(
            "sglang.srt.models.hunyuan_v4_flash._maybe_all_reduce",
            side_effect=lambda x: x,
        ):
            # Non-offload: overlap_fn is not passed.
            events.clear()
            moe_base = make_moe(static_cold=False)
            out_base = moe_base.forward(hidden.clone())
            self.assertFalse(moe_base.experts.received_overlap_fn)
            self.assertEqual(events, ["routed_core", "combine_cpu", "shared_experts"])

            # Static cold offload: overlap_fn runs shared_experts between routed_core and combine_cpu.
            events.clear()
            moe_opt = make_moe(static_cold=True)
            hidden_copy = hidden.clone()
            out_opt = moe_opt.forward(hidden_copy)
            self.assertTrue(moe_opt.experts.received_overlap_fn)
            self.assertEqual(events, ["routed_core", "shared_experts", "combine_cpu"])
            self.assertTrue(torch.equal(hidden_copy, hidden))
            self.assertTrue(torch.equal(out_opt, out_base))

            # Fallback: if an experts impl ignores overlap_fn, shared_experts still executes.
            events.clear()
            moe_fallback = make_moe(static_cold=True, call_overlap=False)
            out_fallback = moe_fallback.forward(hidden.clone())
            self.assertEqual(events, ["routed_core", "combine_cpu", "shared_experts"])
            self.assertTrue(torch.equal(out_fallback, out_base))

    def test_triton_scaled_fp8_sparse_mla_with_sinks_matches_bf16_gpu(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for Triton sparse MLA kernel test")
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
            triton_sparse_mla_decode_splitk,
        )
        from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
            quantize_k_cache_separate,
        )

        torch.manual_seed(0)
        device = "cuda"
        d_v, d_tail, num_kv = 512, 64, 2560
        k_nope = torch.randn((num_kv, 1, d_v), dtype=torch.bfloat16, device=device) * 0.5
        k_rope = torch.randn((num_kv, 1, d_tail), dtype=torch.bfloat16, device=device) * 0.5
        kv_bf16 = torch.cat([k_nope, k_rope], dim=-1).contiguous()
        nope_fp8, rope_u8 = quantize_k_cache_separate(k_nope, k_rope)
        kv_fp8 = torch.cat([nope_fp8, rope_u8], dim=-1).contiguous().view(torch.float8_e4m3fn)
        self.assertEqual(kv_fp8.shape[-1], 656)
        sm_scale = (d_v + d_tail) ** -0.5

        # Exercise both DSA (H=4, topk=2048) and SWA (H=8, topk=512) shapes, across
        # both fused (kv_splits=1, prefill) and split-K (decode) kernels.
        for bs, heads, topk, kv_splits in (
            (4, 4, 2048, None),
            (4, 8, 512, None),
            (64, 8, 512, 1),
            (64, 4, 2048, 1),
        ):
            q_nope = torch.randn((bs, heads, d_v), dtype=torch.bfloat16, device=device) * 0.2
            q_rope = torch.randn((bs, heads, d_tail), dtype=torch.bfloat16, device=device) * 0.2
            indices = torch.arange(topk, dtype=torch.int32, device=device).view(1, 1, topk).repeat(bs, 1, 1)
            indices[1, 0, min(200, topk // 2) :] = -1
            sinks = torch.randn((heads,), dtype=torch.float32, device=device)

            out_bf16 = triton_sparse_mla_decode_splitk(
                q_nope=q_nope,
                q_rope=q_rope,
                kv=kv_bf16,
                indices=indices,
                sm_scale=sm_scale,
                d_v=d_v,
                kv_splits=kv_splits,
                attn_sink=sinks,
            )
            out_fp8 = triton_sparse_mla_decode_splitk(
                q_nope=q_nope,
                q_rope=q_rope,
                kv=kv_fp8,
                indices=indices,
                sm_scale=sm_scale,
                d_v=d_v,
                kv_splits=kv_splits,
                attn_sink=sinks,
            )
            self.assertFalse(torch.isnan(out_fp8).any())
            rel_l2 = (
                (out_fp8.float() - out_bf16.float()).norm() / out_bf16.float().norm()
            ).item()
            self.assertLess(
                rel_l2,
                0.03,
                f"FP8 scaled KV relative L2 too high for {(bs, heads, topk, kv_splits)}: {rel_l2:.4f}",
            )

    def test_dsa_kv_cache_dtype_override_allows_triton_fp8_with_sinks(self):
        from sglang.srt.arg_groups.overrides import _dsa_kv_cache_dtype_default

        hf_cfg = HYV4FlashTextConfig(layer_types=_hy4_flash_hybrid_layer_types())
        hf_cfg.architectures = ["HYV4FlashForConditionalGeneration"]
        platform = types.SimpleNamespace(is_hip=False, is_npu=False, is_xpu=False)
        model_cfg = types.SimpleNamespace(hf_config=hf_cfg)

        def make_view(kv_dtype, prefill_be, decode_be):
            return types.SimpleNamespace(
                attention_backend="dsa",
                kv_cache_dtype=kv_dtype,
                dsa_prefill_backend=prefill_be,
                dsa_decode_backend=decode_be,
                model_path="dummy",
            )

        with (
            patch(
                "sglang.srt.arg_groups.overrides.model_config_of",
                return_value=model_cfg,
            ),
            patch(
                "sglang.srt.arg_groups.overrides.get_platform",
                return_value=platform,
            ),
            patch("torch.cuda.get_device_capability", return_value=(12, 0)),
        ):
            # Triton prefill + decode allows explicit fp8_e4m3 with sinks.
            self.assertEqual(
                _dsa_kv_cache_dtype_default(make_view("fp8_e4m3", "triton", "triton")),
                {},
            )
            # Default auto remains bfloat16 for sink models.
            self.assertEqual(
                _dsa_kv_cache_dtype_default(make_view("auto", "triton", "triton")),
                {"kv_cache_dtype": "bfloat16"},
            )
            # Non-triton backends with sinks still reject fp8_e4m3.
            with self.assertRaises(ValueError):
                _dsa_kv_cache_dtype_default(
                    make_view("fp8_e4m3", "flashmla_sparse", "triton")
                )


if __name__ == "__main__":
    unittest.main()
