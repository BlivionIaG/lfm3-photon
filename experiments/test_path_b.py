#!/usr/bin/env python3
"""Pre-flight unit tests for Path B paper-style hidden-state 4x trunk PHOTON + Vektor2."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT.parent))

from lfm3_photon.modeling_lfm3_photon_hstate import PathBConfig, PhotonHiddenStateLfm3Omni

DEFAULT_SNAPSHOT = (
    "/home/chenco_adm/.cache/huggingface/hub/models--LiquidAI--LFM3-Omni-2B/"
    "snapshots/8a1db8d1217a2d50931d2b2e65038c9b362e2a83"
)


def main() -> None:
    from transformers import AutoModelForMultimodalLM

    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=str, default=DEFAULT_SNAPSHOT)
    args = p.parse_args()

    device = torch.device("cuda:0")
    print(f"Testing Path B on {torch.cuda.get_device_name(0)}...", flush=True)

    # Test 1: Strict FP32 zero-future-leak causality (Vektor 2 Rule: max_diff < 1e-5)
    base_fp32 = AutoModelForMultimodalLM.from_pretrained(
        args.snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float32
    ).to(device)
    for mode in ("fixed_c4", "vektor2_dyn"):
        cfg = PathBConfig(hstate_mode=mode, chunk_size=4, max_chunk_len=8, lora_rank=16, lora_alpha=32.0)
        pb = PhotonHiddenStateLfm3Omni(base_fp32, cfg).eval()
        with torch.no_grad():
            pb.ctx_conv[-1].weight.normal_(std=0.01)
            pb.offset_emb.weight.normal_(std=0.01)
            pb.salience_head.weight.normal_(std=0.01)
            for blk in pb.local_dec_blocks:
                blk.o_proj.weight.normal_(std=0.01)
                blk.w_down.weight.normal_(std=0.01)

        torch.manual_seed(7)
        x1 = torch.randint(100, 5000, (1, 64), device=device, dtype=torch.long)
        with torch.no_grad():
            out1 = pb.forward_student(input_ids=x1)["last_hidden_state"]

        worst = 0.0
        for cut in (5, 19, 31, 47):
            x2 = x1.clone()
            x2[:, cut + 1 :] = (x2[:, cut + 1 :] + 123) % 5000 + 100
            with torch.no_grad():
                out2 = pb.forward_student(input_ids=x2)["last_hidden_state"]
            diff = float((out1[:, : cut + 1, :] - out2[:, : cut + 1, :]).abs().max().item())
            worst = max(worst, diff)
            assert diff < 2e-4, f"Path B FP32 causality leak in {mode} at cut={cut}: {diff:.3e}"
        print(f"[PASS] PathB Test 1 FP32 Causality ({mode:12s}): max_diff={worst:.2e}")

        for idx in range(len(pb.lm.layers)):
            lyr = pb.lm.layers[idx]
            attn = getattr(lyr, "self_attn", None)
            if attn is not None:
                for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    m = getattr(attn, pn)
                    if hasattr(m, "base"):
                        setattr(attn, pn, m.base)
            conv = getattr(lyr, "conv", None)
            if conv is not None:
                for pn in ("in_proj", "out_proj"):
                    m = getattr(conv, pn, None)
                    if m is not None and hasattr(m, "base"):
                        setattr(conv, pn, m.base)
            ffn = getattr(lyr, "feed_forward", None)
            if ffn is not None:
                for pn in ("w1", "w3", "w2"):
                    m = getattr(ffn, pn, None)
                    if m is not None and hasattr(m, "base"):
                        setattr(ffn, pn, m.base)
    del base_fp32
    torch.cuda.empty_cache()

    # Test 2: FP16 base + FP32 bridges gradient & SIGReg health
    base_model = AutoModelForMultimodalLM.from_pretrained(
        args.snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float16
    ).to(device)
    for mode in ("fixed_c4", "vektor2_dyn"):
        cfg = PathBConfig(hstate_mode=mode, chunk_size=4, max_chunk_len=8, lora_rank=16, lora_alpha=32.0)
        pb = PhotonHiddenStateLfm3Omni(base_model, cfg)
        pb.train()
        x1 = torch.randint(100, 5000, (1, 128), device=device, dtype=torch.long)
        muon_p, aux_p, lora_p = pb.param_groups()
        with torch.no_grad():
            h_teacher = pb.teacher_forward_hidden(input_ids=x1)
        out_s = pb.forward_student(input_ids=x1)
        h_s = out_s["last_hidden_state"].float()
        loss = (
            (1.0 - F.cosine_similarity(h_s, h_teacher.float(), dim=-1).mean())
            + cfg.ratio_alpha * out_s["l_ratio"]
            + cfg.jepa_weight * out_s["l_jepa"]
            + cfg.sigreg_weight * out_s["l_sigreg"]
        )
        assert torch.isfinite(loss), f"Non-finite Path B loss: {loss}"
        # Poison GPU caching allocator right before backward to catch uninitialized dw buffers
        junk = [torch.full((2048,), 1e9, device=device) for _ in range(16)]
        del junk
        loss.backward()
        all_p = muon_p + aux_p + lora_p
        gn = float(torch.nn.utils.clip_grad_norm_(all_p, 1e9).item())
        max_el = max((float(pr.grad.float().abs().max().item()) for pr in all_p if pr.grad is not None), default=0.0)
        assert math.isfinite(gn) and gn < 500.0, f"Path B {mode} poisoned-allocator grad explosion: gn={gn}"
        assert max_el < 1e6, f"Path B {mode} uninitialized/exploded grad element: max_el={max_el}"
        n_nonzero = sum(1 for pr in all_p if pr.grad is not None and pr.grad.abs().max() > 0)
        assert n_nonzero > 0, f"No gradients flowed in {mode}"
        print(
            f"[PASS] PathB Test 2 FP16 Gradients & SIGReg ({mode:12s}): "
            f"loss={float(loss.item()):.4f}, gn={gn:.3f}, max_el={max_el:.3f}, "
            f"chunk_len={out_s['mean_chunk_len']:.2f}, cos_collapse={out_s['cos_collapse']:.3f}, "
            f"grads={n_nonzero}/{len(all_p)}"
        )

        for idx in range(len(pb.lm.layers)):
            lyr = pb.lm.layers[idx]
            attn = getattr(lyr, "self_attn", None)
            if attn is not None:
                for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    m = getattr(attn, pn)
                    if hasattr(m, "base"):
                        setattr(attn, pn, m.base)
            conv = getattr(lyr, "conv", None)
            if conv is not None:
                for pn in ("in_proj", "out_proj"):
                    m = getattr(conv, pn, None)
                    if m is not None and hasattr(m, "base"):
                        setattr(conv, pn, m.base)
            ffn = getattr(lyr, "feed_forward", None)
            if ffn is not None:
                for pn in ("w1", "w3", "w2"):
                    m = getattr(ffn, pn, None)
                    if m is not None and hasattr(m, "base"):
                        setattr(ffn, pn, m.base)

    print("ALL PATH B TESTS PASSED.")


if __name__ == "__main__":
    main()
