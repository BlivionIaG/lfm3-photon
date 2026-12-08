#!/usr/bin/env python3
"""Pre-flight unit tests (CPU FP32 math/causality) + Full-Omni GPU smoke on LFM3-Omni-2B."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

# Ensure parent of lfm3_photon is importable as a package
PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT.parent))

from lfm3_photon.photon_config import PhotonLfm3Config
from lfm3_photon.photon_kv import (
    PhotonHierarchicalLayer,
    compute_forced_boundaries,
    photon_hierarchical_attention,
    segment_tokens_to_chunks,
)
from lfm3_photon.modeling_lfm3_photon import convert_model_in_place


DEFAULT_SNAPSHOT = (
    "/home/chenco_adm/.cache/huggingface/hub/models--LiquidAI--LFM3-Omni-2B/"
    "snapshots/8a1db8d1217a2d50931d2b2e65038c9b362e2a83"
)


def _exact_dense_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float) -> torch.Tensor:
    """Exact GQA dense attention for `[B, H_q, Q, D]` against `[B, H_kv, T, D]`."""
    bsz, h_q, q_len, d = q.shape
    h_kv = k.shape[1]
    g = h_q // h_kv
    k_rep = k[:, :, None, :, :].expand(bsz, h_kv, g, -1, d).reshape(bsz, h_q, -1, d)
    v_rep = v[:, :, None, :, :].expand(bsz, h_kv, g, -1, d).reshape(bsz, h_q, -1, d)
    logits = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * scaling
    probs = F.softmax(logits, dim=-1, dtype=torch.float32)
    return torch.matmul(probs, v_rep.float()).to(q.dtype)


def test_1_log_cardinality_exactness() -> None:
    torch.manual_seed(0)
    bsz, h_q, h_kv, t_len, d = 1, 16, 4, 400, 128
    scaling = d ** -0.5

    # 1a. Constant 4-token blocks at L1 (use_l2_hierarchy=False, top_k_drill=0)
    n_blocks = t_len // 4
    k_base = torch.randn(bsz, h_kv, n_blocks, d, dtype=torch.float32)
    v_base = torch.randn(bsz, h_kv, n_blocks, d, dtype=torch.float32)
    k = k_base.repeat_interleave(4, dim=2)
    v = v_base.repeat_interleave(4, dim=2)
    q = torch.randn(bsz, h_q, 1, d, dtype=torch.float32)

    cfg_l1 = PhotonLfm3Config(
        mode="photon_fixed",
        chunk_size_l1=4,
        use_l2_hierarchy=False,
        top_k_drill=0,
        sink_tokens=16,
        local_window=128,
    )
    layer1 = PhotonHierarchicalLayer(cfg_l1, layer_idx=2)
    layer1.ingest(k, v)
    out_p1 = photon_hierarchical_attention(q, layer1, scaling)
    out_d1 = _exact_dense_attn(q, k, v, scaling)
    diff1 = float((out_p1 - out_d1).abs().max().item())
    assert diff1 < 1e-5, f"Test 1a L1 log-cardinality failed: max_diff={diff1:.3e}"

    # 1b. Constant 16-token blocks at L2 (use_l2_hierarchy=True, top_k_l2=0, top_k_drill=0)
    k2_base = torch.randn(bsz, h_kv, t_len // 16, d, dtype=torch.float32)
    v2_base = torch.randn(bsz, h_kv, t_len // 16, d, dtype=torch.float32)
    k2 = k2_base.repeat_interleave(16, dim=2)
    v2 = v2_base.repeat_interleave(16, dim=2)
    cfg_l2 = PhotonLfm3Config(
        mode="photon_fixed",
        chunk_size_l1=4,
        chunk_size_l2=4,
        use_l2_hierarchy=True,
        l2_threshold=8,
        top_k_l2=0,
        top_k_drill=0,
        sink_tokens=16,
        local_window=128,
    )
    layer2 = PhotonHierarchicalLayer(cfg_l2, layer_idx=2)
    layer2.ingest(k2, v2)
    out_p2 = photon_hierarchical_attention(q, layer2, scaling)
    out_d2 = _exact_dense_attn(q, k2, v2, scaling)
    diff2 = float((out_p2 - out_d2).abs().max().item())
    assert diff2 < 1e-5, f"Test 1b L2 log-cardinality failed: max_diff={diff2:.3e}"
    print(f"[PASS] Test 1 Log-Cardinality Exactness (L1={diff1:.2e}, L2={diff2:.2e})")


def test_2_full_drill_identity_limit() -> None:
    torch.manual_seed(1)
    bsz, h_q, h_kv, t_len, d = 1, 16, 4, 500, 128
    scaling = d ** -0.5

    q = torch.randn(bsz, h_q, 1, d, dtype=torch.float32)
    k = torch.randn(bsz, h_kv, t_len, d, dtype=torch.float32)
    v = torch.randn(bsz, h_kv, t_len, d, dtype=torch.float32)
    # Add large outliers so outlier promotion actually triggers in vektor2_outlier_bvh
    k[:, :, 45, :] *= 8.0
    k[:, :, 111, :] *= 10.0
    k[:, :, 222, :] *= 7.5
    out_dense = _exact_dense_attn(q, k, v, scaling)

    for mode in ("photon_fixed", "vektor2_dynamic", "vektor2_outlier_bvh"):
        cfg = PhotonLfm3Config(
            mode=mode,
            chunk_size_l1=4,
            max_chunk_len=8,
            use_l2_hierarchy=False,
            top_k_drill=9999,
            sink_tokens=16,
            local_window=128,
            outlier_gamma=2.0,
            max_outlier_frac=0.05,
        )
        layer = PhotonHierarchicalLayer(cfg, layer_idx=2)
        layer.ingest(k, v)
        out_photon = photon_hierarchical_attention(q, layer, scaling)
        max_diff = float((out_photon - out_dense).abs().max().item())
        assert max_diff < 1e-5, f"Test 2 failed for {mode}: max_diff={max_diff:.3e}"
        print(
            f"[PASS] Test 2 Full-Drill Identity ({mode:20s}): max_diff={max_diff:.2e} "
            f"(L1_chunks={layer.total_chunks_l1}, outliers={layer.total_outliers})"
        )


def _run_causal_sequence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    forced: torch.Tensor,
    cfg: PhotonLfm3Config,
) -> torch.Tensor:
    bsz, h_q, t_len, d = q.shape
    scaling = d ** -0.5
    layer = PhotonHierarchicalLayer(cfg, layer_idx=2)
    outs = []
    block_sz = cfg.local_window

    # Blockwise hierarchical prefill + final 20 token-by-token decode steps
    split_t = max(0, t_len - 20)
    for start in range(0, split_t, block_sz):
        end = min(start + block_sz, split_t)
        cur_len = end - start
        k_blk = k[:, :, start:end, :]
        v_blk = v[:, :, start:end, :]
        q_blk = q[:, :, start:end, :]
        fb_blk = forced[:, start:end]
        if start == 0:
            layer.ingest(k_blk, v_blk, forced_boundaries=fb_blk)
            # Causal self-attention on initial block
            k_rep = k_blk[:, :, None, :, :].expand(bsz, k.shape[1], h_q // k.shape[1], cur_len, d).reshape(bsz, h_q, cur_len, d)
            v_rep = v_blk[:, :, None, :, :].expand(bsz, k.shape[1], h_q // k.shape[1], cur_len, d).reshape(bsz, h_q, cur_len, d)
            out_blk = F.scaled_dot_product_attention(q_blk, k_rep, v_rep, is_causal=True, scale=scaling)
        else:
            layer.ingest(k_blk, v_blk, forced_boundaries=fb_blk)
            w_cur = layer.k_local.shape[-2]
            out_blk = photon_hierarchical_attention(
                q_blk, layer, scaling, local_causal_q_offset=w_cur - cur_len
            )
        outs.append(out_blk)

    for t in range(split_t, t_len):
        layer.ingest(k[:, :, t : t + 1, :], v[:, :, t : t + 1, :], forced_boundaries=forced[:, t : t + 1])
        outs.append(photon_hierarchical_attention(q[:, :, t : t + 1, :], layer, scaling))

    return torch.cat(outs, dim=2)


def test_3_zero_future_leak_causality() -> None:
    torch.manual_seed(2)
    bsz, h_q, h_kv, t_len, d = 1, 16, 4, 450, 128
    q_base = torch.randn(bsz, h_q, t_len, d, dtype=torch.float32)
    k_base = torch.randn(bsz, h_kv, t_len, d, dtype=torch.float32)
    v_base = torch.randn(bsz, h_kv, t_len, d, dtype=torch.float32)
    forced_base = torch.zeros(bsz, t_len, dtype=torch.bool)
    forced_base[:, 0] = True

    for mode in ("photon_fixed", "vektor2_dynamic", "vektor2_outlier_bvh"):
        cfg = PhotonLfm3Config(
            mode=mode,
            chunk_size_l1=4,
            max_chunk_len=8,
            chunk_size_l2=4,
            use_l2_hierarchy=True,
            l2_threshold=16,
            top_k_l2=4,
            top_k_drill=8,
            sink_tokens=16,
            local_window=128,
            flush_stride=16,
        )
        ref_out = _run_causal_sequence(q_base, k_base, v_base, forced_base, cfg)

        worst_diff = 0.0
        for cut in (17, 100, 260, 320, 410, 435):
            q_mod = q_base.clone()
            k_mod = k_base.clone()
            v_mod = v_base.clone()
            q_mod[:, :, cut + 1 :, :] += 1.5
            k_mod[:, :, cut + 1 :, :] -= 2.0
            v_mod[:, :, cut + 1 :, :] *= -3.0
            mod_out = _run_causal_sequence(q_mod, k_mod, v_mod, forced_base, cfg)
            diff = float((ref_out[:, :, : cut + 1, :] - mod_out[:, :, : cut + 1, :]).abs().max().item())
            worst_diff = max(worst_diff, diff)
            assert diff < 1e-5, f"Causality leak in {mode} at cut={cut}: diff={diff:.3e}"
        print(f"[PASS] Test 3 Zero-Future-Leak Causality ({mode:20s}): max_diff={worst_diff:.2e}")


def test_4_modality_boundary_isolation() -> None:
    torch.manual_seed(3)
    # Build sequence: 23 text, 1 media_start, 37 image, 1 media_end, 19 text, 41 audio, 25 audio_out, 15 text
    ids = (
        [124894]
        + list(range(100, 122))
        + [125010]
        + [125030] * 37
        + [125011]
        + list(range(200, 219))
        + [125012]
        + [125031] * 41
        + [125032] * 25
        + list(range(300, 315))
    )
    input_ids = torch.tensor([ids], dtype=torch.long)
    t_len = input_ids.shape[1]
    forced = compute_forced_boundaries(input_ids)
    k = torch.randn(1, 4, t_len, 128, dtype=torch.float32)

    def _mod_label(tok: int) -> int:
        if tok in (125029, 125030, 125031, 125032):
            return tok
        if 124890 <= tok <= 125100:
            return -1
        return 0

    mods = [_mod_label(x) for x in ids]
    for mode in ("photon_fixed", "vektor2_dynamic", "vektor2_outlier_bvh"):
        cfg = PhotonLfm3Config(mode=mode, chunk_size_l1=4, max_chunk_len=8)
        chunks_per_row, _ = segment_tokens_to_chunks(k, forced, cfg)
        for st, ln in chunks_per_row[0]:
            chunk_mods = set(mods[st : st + ln])
            assert len(chunk_mods) == 1, f"Mixed modality chunk ({st}, {ln}) -> {chunk_mods} in {mode}"
        print(f"[PASS] Test 4 Modality Boundary Isolation ({mode:20s}): {len(chunks_per_row[0])} pure chunks")


def test_5_full_omni_gpu_smoke(snapshot: str) -> None:
    from PIL import Image
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    from transformers.video_utils import VideoMetadata

    assert torch.cuda.is_available(), "ROCm GPU not available"
    device = torch.device("cuda:0")
    print(f"Loading {snapshot} on {torch.cuda.get_device_name(0)} (float16)...")

    processor = AutoProcessor.from_pretrained(snapshot, trust_remote_code=True, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float16
    ).to(device)
    model.eval()

    cfg = PhotonLfm3Config(
        mode="vektor2_outlier_bvh",
        chunk_size_l1=4,
        max_chunk_len=8,
        chunk_size_l2=4,
        top_k_l2=16,
        top_k_drill=16,
        sink_tokens=16,
        local_window=128,  # smaller local window in smoke test so 300+ token prompts trigger archive
        flush_stride=16,
        outlier_gamma=2.5,
        max_outlier_frac=0.05,
    )
    convert_model_in_place(model, cfg)
    assert model.photon_converted_layers == [2, 6, 10, 14, 18, 22], model.photon_converted_layers

    # 5a. Long text prompt (> 300 tokens so L1 archive triggers during prefill+decode)
    long_text = " ".join(["Liquid foundation models blend short convolutions with attention."] * 35)
    msgs_txt = [{"role": "user", "content": f"{long_text}\nSummarize that in one short sentence."}]
    prompt_txt = processor.apply_chat_template(msgs_txt, tokenize=False, add_generation_prompt=True)
    inp_txt = processor(text=prompt_txt, return_tensors="pt").to(device)
    with torch.no_grad():
        out_txt = model.generate(
            **inp_txt, generation_mode="text", max_new_tokens=24, do_sample=False, return_dict_in_generate=True
        )
    gen_txt = processor.tokenizer.decode(out_txt.sequences[0, inp_txt["input_ids"].shape[1] :], skip_special_tokens=True)
    print(f"[PASS] Test 5a Text Omni Smoke ({inp_txt['input_ids'].shape[1]} prompt toks): {gen_txt!r}")

    # 5b. Vision Image smoke (real asset PNG)
    img_path = Path(snapshot) / "assets" / "lfm3-omni-architecture-light.png"
    img = Image.open(img_path).convert("RGB")
    img_small = img.resize((512, 512))
    msgs_img = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "What diagram is shown in this image? Reply briefly."},
            ],
        }
    ]
    prompt_img = processor.apply_chat_template(msgs_img, tokenize=False, add_generation_prompt=True)
    inp_img = processor(text=prompt_img, images=img_small, return_tensors="pt").to(device)
    for k_t, v_t in list(inp_img.items()):
        if isinstance(v_t, torch.Tensor) and v_t.is_floating_point():
            inp_img[k_t] = v_t.to(torch.float16)
    with torch.no_grad():
        out_img = model.generate(
            **inp_img, generation_mode="text", max_new_tokens=24, do_sample=False, return_dict_in_generate=True
        )
    gen_img = processor.tokenizer.decode(out_img.sequences[0, inp_img["input_ids"].shape[1] :], skip_special_tokens=True)
    print(f"[PASS] Test 5b Image Omni Smoke ({inp_img['input_ids'].shape[1]} toks): {gen_img!r}")

    # 5c. Video smoke (4 synthetic RGB frames 256x256 @ 2 fps)
    rng = np.random.default_rng(7)
    vid_frames = (rng.integers(0, 255, size=(4, 256, 256, 3), dtype=np.uint8))
    vid_meta = VideoMetadata(total_num_frames=4, fps=2.0, frames_indices=[0, 1, 2, 3])
    msgs_vid = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": "Describe the frames briefly."},
            ],
        }
    ]
    prompt_vid = processor.apply_chat_template(msgs_vid, tokenize=False, add_generation_prompt=True)
    inp_vid = processor(text=prompt_vid, videos=[vid_frames], video_metadata=[vid_meta], return_tensors="pt").to(device)
    for k_t, v_t in list(inp_vid.items()):
        if isinstance(v_t, torch.Tensor) and v_t.is_floating_point():
            inp_vid[k_t] = v_t.to(torch.float16)
    with torch.no_grad():
        out_vid = model.generate(
            **inp_vid, generation_mode="text", max_new_tokens=16, do_sample=False, return_dict_in_generate=True
        )
    gen_vid = processor.tokenizer.decode(out_vid.sequences[0, inp_vid["input_ids"].shape[1] :], skip_special_tokens=True)
    print(f"[PASS] Test 5c Video Omni Smoke ({inp_vid['input_ids'].shape[1]} toks): {gen_vid!r}")

    # 5d. Audio-In + Audio-Out (Depthformer + LiquidCodec) smoke
    sr = 16000
    t_ax = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    wav_in = 0.25 * np.sin(2.0 * np.pi * (300.0 + 180.0 * t_ax) * t_ax)
    msgs_aud = [
        {
            "role": "user",
            "content": [
                {"type": "audio"},
                {"type": "text", "text": "Respond in speech to this audio clip."},
            ],
        }
    ]
    prompt_aud = processor.apply_chat_template(msgs_aud, tokenize=False, add_generation_prompt=True)
    inp_aud = processor(text=prompt_aud, audio=wav_in, sampling_rate=sr, return_tensors="pt").to(device)
    for k_t, v_t in list(inp_aud.items()):
        if isinstance(v_t, torch.Tensor) and v_t.is_floating_point():
            inp_aud[k_t] = v_t.to(torch.float16)
    with torch.no_grad():
        out_aud = model.generate(
            **inp_aud,
            generation_mode="audio",
            max_new_tokens=20,
            do_sample=False,
            audio_temperature=0.0,
            return_dict_in_generate=True,
        )
    n_frames = int(out_aud.audio_lengths[0].item())
    assert n_frames > 0, "Audio-out generated 0 speech frames!"
    codes = out_aud.audio_codes[:, :, :n_frames].cpu()
    # Decode with LiquidCodec
    codec_dev = next(processor.audio_tokenizer.parameters()).device
    with torch.no_grad():
        wav_out = processor.audio_tokenizer.decode(codes.to(codec_dev))
    if isinstance(wav_out, dict):
        wav_tensor = wav_out.get("audio_values", wav_out.get("waveform", next(iter(wav_out.values()))))
    elif hasattr(wav_out, "audio_values"):
        wav_tensor = wav_out.audio_values
    else:
        wav_tensor = wav_out[0] if isinstance(wav_out, (tuple, list)) else wav_out
    wav_f = wav_tensor.float()
    rms = float(torch.sqrt((wav_f ** 2).mean()).item())
    assert torch.isfinite(wav_f).all() and rms > 1e-5, f"Invalid audio output: finite={torch.isfinite(wav_f).all()}, rms={rms}"
    print(f"[PASS] Test 5d Audio-In + Speech-Out Smoke: {n_frames} frames, wav_shape={tuple(wav_f.shape)}, rms={rms:.4f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=str, default=DEFAULT_SNAPSHOT)
    p.add_argument("--cpu-only", action="store_true")
    args = p.parse_args()

    test_1_log_cardinality_exactness()
    test_2_full_drill_identity_limit()
    test_3_zero_future_leak_causality()
    test_4_modality_boundary_isolation()
    if not args.cpu_only:
        test_5_full_omni_gpu_smoke(args.snapshot)
    print("ALL PRE-FLIGHT TESTS PASSED.")


if __name__ == "__main__":
    main()
