#!/usr/bin/env python3
"""Pre-flight verification for Clean PHOTON-KV v2 (flat INT4 fine + L1 BVH)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT.parent))

from lfm3_photon.modeling_lfm3_photon import convert_model_in_place
from lfm3_photon.photon_config import PhotonLfm3Config
from lfm3_photon.photon_kv import (
    LearnedKVChunker,
    PhotonHierarchicalLayer,
    _dequantize_int4_g32,
    _quantize_int4_g32,
    photon_hierarchical_attention,
    photon_trainable_coarse_attention,
)
from lfm3_photon.screen_photon_omni import (
    DEFAULT_SNAPSHOT,
    _load_real_corpus_tokens,
    _logit_metrics,
    _teacher_forced_logits,
    eval_niah,
    eval_perf_and_memory,
)


def build_photon_v2_config() -> PhotonLfm3Config:
    return PhotonLfm3Config(
        mode="vektor2_outlier_bvh",
        chunk_size_l1=6,
        max_chunk_len=10,
        use_l2_hierarchy=False,
        top_k_drill=16,
        sink_tokens=16,
        local_window=256,
        flush_stride=32,
        bvh_radius_beta=0.25,
        use_nope_cosine=True,
        nope_start_dim=64,
        use_forced_modality_boundaries=True,
        outlier_gamma=2.5,
        max_outlier_frac=0.02,
        offload_fine_to_cpu=False,
        drop_fine_archive=False,
        fine_storage="flat_int4",
        use_learned_chunker=True,
        use_global_lora=True,
        lora_rank=16,
        lora_alpha=32.0,
        salience_outlier_frac=0.02,
    )


def test_int4_roundtrip() -> None:
    torch.manual_seed(0)
    x = torch.randn(1, 4, 256, 128, dtype=torch.float32)
    packed, scale = _quantize_int4_g32(x)
    deq = _dequantize_int4_g32(packed, scale)
    rmse = float((x - deq).pow(2).mean().sqrt().item())
    std = float(x.std().item())
    ratio = rmse / std
    assert ratio < 0.11, f"INT4 roundtrip error too high: rmse/std={ratio:.4f}"
    print(f"[PASS] Test 1 INT4 Group-32 Round-trip: rmse={rmse:.4f}, std={std:.4f}, ratio={ratio:.4f}")


def test_step0_train_infer_parity_and_causality() -> None:
    torch.manual_seed(11)
    bsz, h_q, h_kv, seq_len, d = 1, 16, 4, 650, 128
    scaling = d ** -0.5
    q = torch.randn(bsz, h_q, seq_len, d, dtype=torch.float32)
    k = torch.randn(bsz, h_kv, seq_len, d, dtype=torch.float32)
    v = torch.randn(bsz, h_kv, seq_len, d, dtype=torch.float32)
    chunker = LearnedKVChunker(num_kv_heads=h_kv, head_dim=d)
    cfg = build_photon_v2_config()

    out_train = photon_trainable_coarse_attention(q, k, v, scaling, cfg, chunker, block_size=128)
    t_check = 16 + 256 + 2 * 128  # 528
    layer = PhotonHierarchicalLayer(cfg, layer_idx=2, learned_chunker=chunker)
    layer.ingest(k[:, :, :t_check, :], v[:, :, :t_check, :])
    layer.ingest(k[:, :, t_check : t_check + 1, :], v[:, :, t_check : t_check + 1, :])
    assert layer.fine_k is None, "flat_int4 should not allocate padded fine_k!"
    assert layer.flat_fine_k_q is not None, "flat_int4 must allocate packed flat_fine_k_q!"
    out_inf = photon_hierarchical_attention(q[:, :, t_check : t_check + 1, :], layer, scaling)
    diff = float((out_train[:, :, t_check : t_check + 1, :] - out_inf).abs().max().item())
    assert diff < 1e-3, f"PHOTON-v2 Step-0 train/infer mismatch: {diff:.3e}"
    vb = layer.vram_bytes()
    print(
        f"[PASS] Test 2 Step-0 Train/Infer Parity (flat_int4): max_diff={diff:.2e}, "
        f"dense/total={vb['dense_equiv_gpu'] / max(1, vb['total_gpu']):.2f}x"
    )

    # Strict causality check with perturbed learned_chunker
    with torch.no_grad():
        chunker.salience_net[-1].weight.normal_(std=0.02)
        chunker.k_delta_w.normal_(std=0.02)
        chunker.v_delta_w.normal_(std=0.02)
    ref = photon_trainable_coarse_attention(q, k, v, scaling, cfg, chunker, block_size=128)
    worst = 0.0
    for cut in (17, 150, 300, 520):
        qm, km, vm = q.clone(), k.clone(), v.clone()
        qm[:, :, cut + 1 :, :] += 2.0
        km[:, :, cut + 1 :, :] -= 1.5
        vm[:, :, cut + 1 :, :] *= -2.0
        out_m = photon_trainable_coarse_attention(qm, km, vm, scaling, cfg, chunker, block_size=128)
        d_c = float((ref[:, :, : cut + 1, :] - out_m[:, :, : cut + 1, :]).abs().max().item())
        worst = max(worst, d_c)
        assert d_c == 0.0, f"PHOTON-v2 causality leak at cut={cut}: {d_c:.3e}"
    print(f"[PASS] Test 3 Strict FP32 Causality: max_diff={worst:.2e}")


def test_step0_model_vram_speed_and_niah(snapshot: str) -> None:
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    device = torch.device("cuda:0")
    print(f"Running PHOTON-v2 Step-0 GPU checks on {torch.cuda.get_device_name(0)}...", flush=True)
    proc = AutoProcessor.from_pretrained(snapshot, trust_remote_code=True, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float16
    ).to(device).eval()
    corpus = _load_real_corpus_tokens(snapshot, proc.tokenizer, needed=36000)

    # Stock 4K logits
    convert_model_in_place(model, PhotonLfm3Config(mode="stock"))
    p4 = torch.tensor([corpus[:4096]], dtype=torch.long, device=device)
    c4 = torch.tensor([corpus[4096 : 4096 + 64]], dtype=torch.long, device=device)
    lt4, _ = _teacher_forced_logits(model, {"input_ids": p4}, c4, device)

    # Step-0 PHOTON-v2
    v2_cfg = build_photon_v2_config()
    convert_model_in_place(model, v2_cfg)
    ls4, meta4 = _teacher_forced_logits(model, {"input_ids": p4}, c4, device)
    m4 = _logit_metrics(ls4, lt4, c4)
    print(
        f"  Step-0 4K Text: KL={m4['kl_nats']:.4f}, top1={m4['top1_match']:.4f}, "
        f"chunk_len={meta4['stats'].get('mean_chunk_len', 0):.2f}",
        flush=True,
    )
    assert m4["kl_nats"] < 0.05, f"Step-0 4K KL too high: {m4['kl_nats']:.4f}"

    niah4 = eval_niah(model, proc.tokenizer, corpus, device, lengths=(4096,))
    r4 = niah4["by_length"]["4096"]["recall"]
    print(f"  Step-0 4K NIAH: {r4*100:.1f}%", flush=True)
    assert r4 == 1.0, f"Step-0 4K NIAH expected 100%, got {r4*100:.1f}%"

    perf = eval_perf_and_memory(model, corpus, device, v2_cfg, contexts=(8192, 32768))
    p32 = perf["32768"]
    print(
        f"  Step-0 32K KV: total_gpu={p32['gpu_mib']:.2f} MiB "
        f"(fine_cpu={p32['fine_cpu_mib']:.2f} MiB, ratio={p32['gpu_compression_ratio']:.2f}x), "
        f"decode={p32['decode_ms_per_tok']:.2f} ms/tok ({p32['decode_tok_per_s']:.1f} tok/s)",
        flush=True,
    )
    assert p32["fine_cpu_mib"] == 0.0, f"Expected zero CPU fine offload, got {p32['fine_cpu_mib']}"
    assert p32["gpu_mib"] < 215.0, f"32K GPU KV {p32['gpu_mib']:.2f} MiB exceeds 215 MiB budget!"
    assert p32["decode_ms_per_tok"] < 65.0, f"32K decode {p32['decode_ms_per_tok']:.2f} ms/tok exceeds 65 ms/tok!"
    print("[PASS] Test 4 Step-0 4K KL < 0.05, 4K NIAH = 100%, 32K KV < 215 MiB, decode < 65 ms/tok.")
    print("ALL PHOTON-V2 PRE-FLIGHT TESTS PASSED.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=str, default=DEFAULT_SNAPSHOT)
    args = ap.parse_args()
    test_int4_roundtrip()
    test_step0_train_infer_parity_and_causality()
    test_step0_model_vram_speed_and_niah(args.snapshot)


if __name__ == "__main__":
    main()
