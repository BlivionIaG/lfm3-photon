#!/usr/bin/env python3
"""Pre-flight unit tests for Path A fine-free PHOTON-KV training and inference parity."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT.parent))

from lfm3_photon.modeling_lfm3_photon import (
    collect_path_a_trainable_params,
    convert_model_in_place,
    set_photon_student_mode,
    set_photon_teacher_mode,
)
from lfm3_photon.photon_config import PhotonLfm3Config
from lfm3_photon.photon_kv import (
    LearnedKVChunker,
    PhotonHierarchicalLayer,
    photon_hierarchical_attention,
    photon_trainable_coarse_attention,
)

DEFAULT_SNAPSHOT = (
    "/home/chenco_adm/.cache/huggingface/hub/models--LiquidAI--LFM3-Omni-2B/"
    "snapshots/8a1db8d1217a2d50931d2b2e65038c9b362e2a83"
)


def test_1_step0_train_infer_identity() -> None:
    torch.manual_seed(11)
    bsz, h_q, h_kv, seq_len, d = 1, 16, 4, 650, 128
    scaling = d ** -0.5
    q = torch.randn(bsz, h_q, seq_len, d, dtype=torch.float32)
    k = torch.randn(bsz, h_kv, seq_len, d, dtype=torch.float32)
    v = torch.randn(bsz, h_kv, seq_len, d, dtype=torch.float32)
    chunker = LearnedKVChunker(num_kv_heads=h_kv, head_dim=d)

    for use_l2 in (False, True):
        cfg = PhotonLfm3Config(
            mode="vektor2_outlier_bvh",
            chunk_size_l1=4,
            max_chunk_len=8,
            chunk_size_l2=4,
            use_l2_hierarchy=use_l2,
            l2_threshold=8,
            top_k_l2=16,
            top_k_drill=0,
            drop_fine_archive=True,
            sink_tokens=16,
            local_window=256,
            salience_outlier_frac=0.03,
            use_learned_chunker=True,
        )
        out_train = photon_trainable_coarse_attention(q, k, v, scaling, cfg, chunker, block_size=128)

        # Compare at block boundary t = bs = 528 (16 sink, 256 archived 16..271, 257 local 272..528)
        t_check = 16 + 256 + 2 * 128  # 528
        layer = PhotonHierarchicalLayer(cfg, layer_idx=2, learned_chunker=chunker)
        layer.ingest(k[:, :, :t_check, :], v[:, :, :t_check, :])
        layer.ingest(k[:, :, t_check : t_check + 1, :], v[:, :, t_check : t_check + 1, :])
        assert layer.fine_k is None, "drop_fine_archive=True must not allocate fine_k!"
        out_inf = photon_hierarchical_attention(q[:, :, t_check : t_check + 1, :], layer, scaling)
        diff = float((out_train[:, :, t_check : t_check + 1, :] - out_inf).abs().max().item())
        assert diff < 1e-4, f"Step-0 train/infer mismatch (use_l2={use_l2}): {diff:.3e}"
        print(
            f"[PASS] PathA Test 1 Step-0 Train/Infer Identity (use_l2={use_l2}): "
            f"max_diff={diff:.2e}, fine_k={layer.fine_k}, gpu_ratio={layer.vram_bytes()['dense_equiv_gpu'] / max(1, layer.vram_bytes()['total_gpu']):.2f}x"
        )


def test_2_strict_fp32_causality() -> None:
    torch.manual_seed(22)
    bsz, h_q, h_kv, seq_len, d = 1, 16, 4, 650, 128
    scaling = d ** -0.5
    q_base = torch.randn(bsz, h_q, seq_len, d, dtype=torch.float32)
    k_base = torch.randn(bsz, h_kv, seq_len, d, dtype=torch.float32)
    v_base = torch.randn(bsz, h_kv, seq_len, d, dtype=torch.float32)
    chunker = LearnedKVChunker(num_kv_heads=h_kv, head_dim=d)
    # Perturb chunker away from zero to test learned weights too
    with torch.no_grad():
        chunker.salience_net[-1].weight.normal_(std=0.02)
        chunker.k_delta_w.normal_(std=0.02)
        chunker.v_delta_w.normal_(std=0.02)

    cfg = PhotonLfm3Config(
        mode="vektor2_outlier_bvh",
        chunk_size_l1=4,
        max_chunk_len=8,
        use_l2_hierarchy=True,
        l2_threshold=8,
        top_k_l2=16,
        top_k_drill=0,
        drop_fine_archive=True,
        sink_tokens=16,
        local_window=256,
        salience_outlier_frac=0.03,
        use_learned_chunker=True,
    )
    ref = photon_trainable_coarse_attention(q_base, k_base, v_base, scaling, cfg, chunker, block_size=128)
    worst = 0.0
    for cut in (17, 150, 300, 520):
        qm, km, vm = q_base.clone(), k_base.clone(), v_base.clone()
        qm[:, :, cut + 1 :, :] += 2.0
        km[:, :, cut + 1 :, :] -= 1.5
        vm[:, :, cut + 1 :, :] *= -2.0
        out_m = photon_trainable_coarse_attention(qm, km, vm, scaling, cfg, chunker, block_size=128)
        diff = float((ref[:, :, : cut + 1, :] - out_m[:, :, : cut + 1, :]).abs().max().item())
        worst = max(worst, diff)
        assert diff < 1e-5, f"Path A causality leak at cut={cut}: {diff:.3e}"
    print(f"[PASS] PathA Test 2 Strict FP32 Causality: max_diff={worst:.2e}")


def test_3_teacher_toggle_and_gradients(snapshot: str) -> None:
    from transformers import AutoModelForMultimodalLM

    device = torch.device("cuda:0")
    model = AutoModelForMultimodalLM.from_pretrained(
        snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float16
    ).to(device)
    model.eval()

    x = torch.randint(100, 5000, (1, 640), device=device, dtype=torch.long)
    with torch.no_grad():
        logits_untouched = model(input_ids=x, use_cache=False).logits.float()

    student_cfg = PhotonLfm3Config(
        mode="vektor2_outlier_bvh",
        chunk_size_l1=4,
        max_chunk_len=8,
        use_l2_hierarchy=True,
        l2_threshold=32,
        top_k_l2=16,
        top_k_drill=0,
        drop_fine_archive=True,
        sink_tokens=16,
        local_window=256,
        salience_outlier_frac=0.03,
        use_learned_chunker=True,
        use_global_lora=True,
        lora_rank=16,
        lora_alpha=32.0,
    )
    convert_model_in_place(model, student_cfg)
    chunker_params, lora_params = collect_path_a_trainable_params(model)
    assert len(chunker_params) > 0 and len(lora_params) > 0
    n_train = sum(p.numel() for p in chunker_params + lora_params)

    # Teacher toggle parity (note: untouched uses FP16 SDPBackend.MATH while teacher uses FP32-accum tiled SDPA)
    set_photon_teacher_mode(model)
    with torch.no_grad():
        logits_teacher = model(input_ids=x, use_cache=False).logits.float()
    t_diff = float((logits_untouched - logits_teacher).abs().max().item())
    t_kl = float(
        F.kl_div(
            F.log_softmax(logits_teacher.view(-1, logits_teacher.shape[-1]), dim=-1),
            F.softmax(logits_untouched.view(-1, logits_untouched.shape[-1]), dim=-1),
            reduction="batchmean",
        ).item()
    )
    t_top1 = float((logits_untouched.argmax(dim=-1) == logits_teacher.argmax(dim=-1)).float().mean().item())
    assert t_kl < 1e-3 and t_top1 > 0.99, f"Teacher toggle diverged: max_diff={t_diff:.3e}, kl={t_kl:.4f}, top1={t_top1:.3f}"

    # Student backward gradient flow
    set_photon_student_mode(model, student_cfg)
    model.train()
    logits_student = model(input_ids=x, use_cache=False).logits.float()
    loss = F.kl_div(
        F.log_softmax(logits_student[:, 300:, :].reshape(-1, logits_student.shape[-1]), dim=-1),
        F.softmax(logits_teacher[:, 300:, :].reshape(-1, logits_teacher.shape[-1]), dim=-1),
        reduction="batchmean",
    )
    loss.backward()

    # Check chunker + lora grads non-zero & finite; base weights frozen (grad is None)
    chunker_nonzero = sum(1 for p in chunker_params if p.grad is not None and p.grad.abs().max() > 0)
    lora_nonzero = sum(1 for p in lora_params if p.grad is not None and p.grad.abs().max() > 0)
    assert chunker_nonzero > 0, "Zero gradients on LearnedKVChunker!"
    assert lora_nonzero > 0, "Zero gradients on LoRALinear!"
    for p in model.parameters():
        if not p.requires_grad:
            assert p.grad is None, "Frozen parameter received gradient!"
    print(
        f"[PASS] PathA Test 3 Teacher Toggle & Gradients: trainable={n_train:,} params, "
        f"teacher_kl={t_kl:.2e} top1={t_top1:.4f} (max_diff={t_diff:.2e}), init_kl={float(loss.item()):.4f}, "
        f"chunker_grads={chunker_nonzero}/{len(chunker_params)}, lora_grads={lora_nonzero}/{len(lora_params)}"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=str, default=DEFAULT_SNAPSHOT)
    p.add_argument("--cpu-only", action="store_true")
    args = p.parse_args()

    test_1_step0_train_infer_identity()
    test_2_strict_fp32_causality()
    if not args.cpu_only:
        test_3_teacher_toggle_and_gradients(args.snapshot)
    print("ALL PATH A TESTS PASSED.")


if __name__ == "__main__":
    main()
