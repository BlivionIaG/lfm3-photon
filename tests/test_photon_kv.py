"""Standalone CPU/GPU unit tests for lfm3_photon (no external weights required)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from lfm3_photon.convert import BUNDLED_RUNTIME_FILES, convert_checkpoint
from lfm3_photon.photon_kv import (
    PhotonHierarchicalLayer,
    _dequantize_int4_g32,
    _effective_top_k_drill,
    _hierarchical_attn_per_query,
    _hierarchical_attn_q1,
    _quantize_int4_g32,
    photon_hierarchical_attention,
)
from lfm3_photon.presets import build_photon_v5_config


class TestPhotonKV(unittest.TestCase):
    def test_v5_preset_matches_published_spec(self) -> None:
        d = build_photon_v5_config().to_dict()
        expected = {
            "mode": "vektor2_outlier_bvh",
            "chunk_size_l1": 6,
            "max_chunk_len": 10,
            "chunk_size_l2": 4,
            "use_l2_hierarchy": False,
            "l2_threshold": 64,
            "top_k_l2": 16,
            "top_k_drill": 64,
            "sink_tokens": 16,
            "local_window": 2048,
            "flush_stride": 32,
            "bvh_radius_beta": 0.3,
            "use_nope_cosine": True,
            "nope_start_dim": 64,
            "use_forced_modality_boundaries": True,
            "outlier_gamma": 2.5,
            "max_outlier_frac": 0.02,
            "cla_guided_drill": False,
            "offload_fine_to_cpu": False,
            "prefill_mode": "exact_dequant",
            "fine_storage": "flat_int4",
            "adaptive_drill_frac": 0.04,
            "top_k_drill_max": 1024,
            "prefill_chunk_size": 8192,
            "drill_agg_mode": "gqa_prob_sum",
            "bvh_box_mode": "aabb_u8",
            "jensen_var_alpha": 0.5,
            "drop_fine_archive": False,
            "use_learned_chunker": False,
            "use_global_lora": False,
            "lora_rank": 16,
            "lora_alpha": 32.0,
            "salience_outlier_frac": 0.02,
        }
        self.assertEqual(d, expected)

    def test_v5_aabb_and_jensen_buffers_and_vram(self) -> None:
        torch.manual_seed(17)
        bsz, h_kv, prev_len, d = 1, 4, 2500, 128
        v5_cfg = build_photon_v5_config()

        # Short-prompt regression check (< local_window -> no compressed L1 tiers yet)
        short_layer = PhotonHierarchicalLayer(v5_cfg, layer_idx=2)
        short_layer.ingest(
            torch.randn(bsz, h_kv, 64, d, dtype=torch.float32),
            torch.randn(bsz, h_kv, 64, d, dtype=torch.float32),
        )
        short_vb = short_layer.vram_bytes()
        self.assertEqual(short_layer.k_sink.shape[2], 16)
        self.assertEqual(short_layer.k_local.shape[2], 48)
        self.assertIsNone(short_layer.k_l1)
        self.assertEqual(short_vb["l1_coarse"], 0)
        if short_layer.k_local.device.type == "cuda":
            self.assertGreater(short_vb["local"], 0)

        layer = PhotonHierarchicalLayer(v5_cfg, layer_idx=2)
        k = torch.randn(bsz, h_kv, prev_len, d, dtype=torch.float32)
        v = torch.randn(bsz, h_kv, prev_len, d, dtype=torch.float32)
        layer.ingest(k[:, :, :1500, :], v[:, :, :1500, :])
        layer.ingest(k[:, :, 1500:, :], v[:, :, 1500:, :])

        self.assertIsNotNone(layer.k_l1)
        m1 = int(layer.k_l1.shape[2])
        self.assertGreater(m1, 0)
        self.assertEqual(layer.k_rad_u8.shape, (bsz, h_kv, m1, d))
        self.assertEqual(layer.k_rad_u8.dtype, torch.uint8)
        self.assertEqual(layer.k_rad_s.shape, (bsz, h_kv, m1, 1))
        self.assertEqual(layer.k_rad_s.dtype, torch.float16)
        self.assertTrue((layer.k_rad_s >= 0).all() and torch.isfinite(layer.k_rad_s).all())
        self.assertEqual(layer.var_b16_l1.shape, (bsz, h_kv, m1, 16))
        self.assertEqual(layer.var_b16_l1.dtype, torch.float16)
        self.assertTrue((layer.var_b16_l1 >= 0).all() and torch.isfinite(layer.var_b16_l1).all())

        vb = layer.vram_bytes()
        extra = (
            layer.k_rad_u8.numel() * layer.k_rad_u8.element_size()
            + layer.k_rad_s.numel() * layer.k_rad_s.element_size()
            + layer.var_b16_l1.numel() * layer.var_b16_l1.element_size()
        )
        self.assertGreater(extra, 0)
        if layer.k_l1.device.type == "cuda":
            self.assertGreaterEqual(vb["l1_coarse"], extra)
        self.assertEqual(vb["fine_cpu"], 0)

    def test_q1_vs_per_query_parity(self) -> None:
        torch.manual_seed(17)
        bsz, h_kv, g_rep, prev_len, d = 1, 4, 4, 2500, 128
        layer = PhotonHierarchicalLayer(build_photon_v5_config(), layer_idx=2)
        layer.ingest(
            torch.randn(bsz, h_kv, prev_len, d, dtype=torch.float32),
            torch.randn(bsz, h_kv, prev_len, d, dtype=torch.float32),
        )
        q_grp = torch.randn(bsz, h_kv, g_rep, 1, d, dtype=torch.float32)
        scaling = d**-0.5
        out_q1 = _hierarchical_attn_q1(q_grp, layer, scaling)
        out_pq = _hierarchical_attn_per_query(q_grp, layer, scaling, local_causal_q_offset=None)
        diff = float((out_q1 - out_pq).abs().max().item())
        self.assertLess(diff, 1e-4)

    def test_reconstruct_past_kv_exact_shape(self) -> None:
        torch.manual_seed(7)
        bsz, h_kv, prev_len, d = 1, 4, 2500, 128
        k = torch.randn(bsz, h_kv, prev_len, d, dtype=torch.float16)
        v = torch.randn(bsz, h_kv, prev_len, d, dtype=torch.float16)

        for fine_storage in ("flat_int4", "padded_fp16"):
            cfg_d = build_photon_v5_config().to_dict()
            cfg_d["fine_storage"] = fine_storage
            layer = PhotonHierarchicalLayer(type(build_photon_v5_config())(**cfg_d), layer_idx=2)
            layer.ingest(k[:, :, :1500, :], v[:, :, :1500, :])
            layer.ingest(k[:, :, 1500:, :], v[:, :, 1500:, :])
            self.assertEqual(layer.get_seq_length(), prev_len)
            kp, vp = layer.reconstruct_past_kv(torch.float16)
            self.assertEqual(kp.shape, (bsz, h_kv, prev_len, d))
            self.assertEqual(vp.shape, (bsz, h_kv, prev_len, d))
            self.assertEqual(kp.dtype, torch.float16)
            self.assertEqual(vp.dtype, torch.float16)
            self.assertTrue(torch.isfinite(kp).all() and torch.isfinite(vp).all())

    def test_adaptive_drill_schedule(self) -> None:
        cfg = build_photon_v5_config()
        self.assertEqual(_effective_top_k_drill(cfg, 600), 64)
        self.assertEqual(_effective_top_k_drill(cfg, 7000), 280)
        self.assertEqual(_effective_top_k_drill(cfg, 25600), 1024)

    def test_int4_g32_roundtrip_and_causality(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(1, 4, 256, 128, dtype=torch.float32)
        packed, scale = _quantize_int4_g32(x)
        deq = _dequantize_int4_g32(packed, scale)
        rmse = float((x - deq).pow(2).mean().sqrt().item())
        std = float(x.std().item())
        self.assertLess(rmse / std, 0.11)

        # Future tokens appended after prefix must not affect outputs for earlier queries
        cfg = build_photon_v5_config()
        q = torch.randn(1, 16, 128, 128, dtype=torch.float32)
        k = torch.randn(1, 4, 128, 128, dtype=torch.float32)
        v = torch.randn(1, 4, 128, 128, dtype=torch.float32)

        layer_prefix = PhotonHierarchicalLayer(cfg, layer_idx=2)
        layer_prefix.ingest(k[:, :, :64, :], v[:, :, :64, :])
        out_prefix = photon_hierarchical_attention(q[:, :, 63:64, :], layer_prefix, 128**-0.5)

        layer_full = PhotonHierarchicalLayer(cfg, layer_idx=2)
        k_mut = k.clone()
        v_mut = v.clone()
        k_mut[:, :, 64:, :] *= 10.0
        v_mut[:, :, 64:, :] *= 10.0
        layer_full.ingest(k_mut, v_mut)
        out_full = photon_hierarchical_attention(
            q[:, :, 63:64, :], layer_full, 128**-0.5, local_causal_q_offset=63 - cfg.sink_tokens
        )
        self.assertLess(float((out_prefix - out_full).abs().max().item()), 1e-4)

    def test_convert_checkpoint_mock_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src_snapshot"
            dst = tmp_path / "dst_photon"
            (src / "assets").mkdir(parents=True)
            (src / "audio_tokenizer").mkdir(parents=True)

            mock_cfg = {
                "architectures": ["Lfm3OmniForConditionalGeneration"],
                "auto_map": {
                    "AutoConfig": "configuration_lfm3_omni.Lfm3OmniConfig",
                    "AutoModel": "modeling_lfm3_omni.Lfm3OmniModel",
                    "AutoModelForImageTextToText": "modeling_lfm3_omni.Lfm3OmniForConditionalGeneration",
                    "AutoModelForMultimodalLM": "modeling_lfm3_omni.Lfm3OmniForConditionalGeneration",
                    "AutoModelForSeq2SeqLM": "modeling_lfm3_omni.Lfm3OmniForConditionalGeneration",
                },
                "model_type": "lfm3_omni",
            }
            (src / "config.json").write_text(json.dumps(mock_cfg), encoding="utf-8")
            (src / "model.safetensors").write_bytes(b"mock-weights")
            (src / "tokenizer.json").write_text("{}", encoding="utf-8")
            (src / "audio_tokenizer" / "config.json").write_text("{}", encoding="utf-8")
            (src / "assets" / "dummy.txt").write_text("ok", encoding="utf-8")

            out = convert_checkpoint(src, dst, build_photon_v5_config(), copy_weights=True)
            self.assertEqual(list(out.rglob("*")) and len([p for p in out.rglob("*") if p.is_symlink()]), 0)
            for fname in BUNDLED_RUNTIME_FILES:
                self.assertTrue((out / fname).is_file(), f"Missing {fname}")
            out_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(out_cfg["photon_config"], build_photon_v5_config().to_dict())
            self.assertEqual(
                out_cfg["auto_map"]["AutoModelForMultimodalLM"],
                "modeling_lfm3_omni_photon.PhotonLfm3OmniForConditionalGeneration",
            )


if __name__ == "__main__":
    unittest.main()
