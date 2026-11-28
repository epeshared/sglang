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
from sglang.srt.model_executor.pool_configurator import HybridSWAPoolConfigurator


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

        # BF16: full = 576*2 (KV) + 132 (index_k) + 256 (raw_keys) = 1540 B; swa = 1152 B.
        self.assertEqual(bf16_cfg._full_per_token, 576 * 2 + 132 + 256)
        self.assertEqual(bf16_cfg._swa_per_token, 576 * 2)

        # FP8 (fp8_ds_mla): full = 656 (scaled FP8) + 132 + 256 = 1044 B; swa = 656 B.
        self.assertEqual(fp8_cfg._full_per_token, 656 + 132 + 256)
        self.assertEqual(fp8_cfg._swa_per_token, 656)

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
