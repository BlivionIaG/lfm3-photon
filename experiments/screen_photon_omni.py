#!/usr/bin/env python3
"""Controlled 7-arm Full-Omni A/B screen on AMD Radeon Pro V620 (gfx1030).

Compares stock LFM3-Omni-2B against Fujitsu fixed-chunk PHOTON and Vektor2 dynamic
cosine-router + outlier-guarded BVH variants across:
  1. Text teacher-forced KL / top-1 / PPL at 4K & 8K
  2. Long-context NIAH passkey recall at 4K, 8K, 16K (3 depths each)
  3. Vision (Image + Video) under archived PHOTON hierarchy
  4. Audio-In under archived PHOTON hierarchy
  5. Audio-Out (Depthformer 12-codebook KL + LiquidCodec 24 kHz waveform RMS)
  6. Decode latency (ms/tok, tok/s) and KV VRAM footprint at 4K, 8K, 16K, 32K
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT.parent))

from lfm3_photon.modeling_lfm3_photon import convert_model_in_place, get_photon_kv_stats
from lfm3_photon.photon_config import PhotonLfm3Config
from lfm3_photon.photon_kv import compute_forced_boundaries, segment_tokens_to_chunks


DEFAULT_SNAPSHOT = (
    "/home/chenco_adm/.cache/huggingface/hub/models--LiquidAI--LFM3-Omni-2B/"
    "snapshots/8a1db8d1217a2d50931d2b2e65038c9b362e2a83"
)


def build_arms() -> List[Tuple[str, PhotonLfm3Config]]:
    return [
        ("A0_stock", PhotonLfm3Config(mode="stock")),
        (
            "A1_photon_fixed_coarse",
            PhotonLfm3Config(
                mode="photon_fixed",
                chunk_size_l1=4,
                chunk_size_l2=4,
                top_k_l2=16,
                top_k_drill=0,
                sink_tokens=16,
                local_window=256,
                flush_stride=32,
            ),
        ),
        (
            "A2_photon_fixed_bvh",
            PhotonLfm3Config(
                mode="photon_fixed",
                chunk_size_l1=4,
                chunk_size_l2=4,
                top_k_l2=16,
                top_k_drill=16,
                sink_tokens=16,
                local_window=256,
                flush_stride=32,
                bvh_radius_beta=0.25,
            ),
        ),
        (
            "A3_vektor2_dyn_coarse",
            PhotonLfm3Config(
                mode="vektor2_dynamic",
                chunk_size_l1=4,
                max_chunk_len=8,
                chunk_size_l2=4,
                top_k_l2=16,
                top_k_drill=0,
                sink_tokens=16,
                local_window=256,
                flush_stride=32,
            ),
        ),
        (
            "A4_vektor2_dyn_bvh",
            PhotonLfm3Config(
                mode="vektor2_dynamic",
                chunk_size_l1=4,
                max_chunk_len=8,
                chunk_size_l2=4,
                top_k_l2=16,
                top_k_drill=16,
                sink_tokens=16,
                local_window=256,
                flush_stride=32,
                bvh_radius_beta=0.25,
            ),
        ),
        (
            "A5_vektor2_outlier_bvh",
            PhotonLfm3Config(
                mode="vektor2_outlier_bvh",
                chunk_size_l1=4,
                max_chunk_len=8,
                chunk_size_l2=4,
                top_k_l2=16,
                top_k_drill=16,
                sink_tokens=16,
                local_window=256,
                flush_stride=32,
                bvh_radius_beta=0.25,
                outlier_gamma=2.5,
                max_outlier_frac=0.05,
            ),
        ),
        (
            "A6_vektor2_outlier_cla",
            PhotonLfm3Config(
                mode="vektor2_outlier_bvh",
                chunk_size_l1=4,
                max_chunk_len=8,
                chunk_size_l2=4,
                top_k_l2=16,
                top_k_drill=16,
                sink_tokens=16,
                local_window=256,
                flush_stride=32,
                bvh_radius_beta=0.25,
                outlier_gamma=2.5,
                max_outlier_frac=0.05,
                cla_guided_drill=True,
            ),
        ),
    ]


def _load_real_corpus_tokens(snapshot: str, tokenizer, needed: int = 20000) -> List[int]:
    """Load real code & docstrings from cached model python files (no external download)."""
    parts = []
    for fname in ("modeling_lfm3_omni.py", "modeling_lfm3.py", "processing_lfm3_omni.py", "README.md"):
        p = Path(snapshot) / fname
        if p.is_file():
            parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    text = "\n".join(parts)
    ids = tokenizer.encode(text, add_special_tokens=False)
    while len(ids) < needed:
        ids = ids + ids
    return ids[:needed]


@torch.no_grad()
def _teacher_forced_logits(
    model,
    prefill_kwargs: Dict[str, Any],
    cont_ids: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Prefill prompt into fresh DynamicCache, then decode `cont_ids` (`[1, K]`) step-by-step."""
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=model.config.text_config)
    out = model.model(**prefill_kwargs, past_key_values=cache, use_cache=True)
    cache = out.past_key_values
    h = out.last_hidden_state[:, -1:, :]
    logits_list = [model.lm_head(h).float().cpu()]  # [1, 1, V]

    p_len = prefill_kwargs["input_ids"].shape[1]
    k_len = cont_ids.shape[1]
    attn_mask = torch.ones((1, p_len), dtype=torch.long, device=device)

    for step in range(k_len - 1):
        tok = cont_ids[:, step : step + 1]
        attn_mask = torch.cat([attn_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
        pos = torch.tensor([[p_len + step]], dtype=torch.long, device=device)
        embeds = model.get_input_embeddings()(tok)
        # Keep forced boundary info in sync for single token
        cache._photon_forced_boundaries = compute_forced_boundaries(
            tok, model.config.text_config, model.config
        )
        cache._photon_cla_shared = {}
        lm_out = model.model.language_model(
            inputs_embeds=embeds,
            attention_mask=attn_mask,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
        )
        logits_list.append(model.lm_head(lm_out.last_hidden_state[:, -1:, :]).float().cpu())

    stats = get_photon_kv_stats(model, cache)
    last_hidden = (lm_out.last_hidden_state[:, -1, :] if k_len > 1 else out.last_hidden_state[:, -1, :]).detach()
    del cache
    return torch.cat(logits_list, dim=1), {"stats": stats, "last_hidden": last_hidden}


def _logit_metrics(logits_cand: torch.Tensor, logits_ref: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """Compute KL(ref || cand), top-1 agreement, and NLL/PPL over `[1, K, V]`."""
    p_ref = F.softmax(logits_ref.float(), dim=-1)
    log_p_cand = F.log_softmax(logits_cand.float(), dim=-1)
    log_p_ref = F.log_softmax(logits_ref.float(), dim=-1)
    # KL(P_ref || P_cand) per token
    kl = float((p_ref * (log_p_ref - log_p_cand)).sum(dim=-1).mean().item())
    top1 = float((logits_cand.argmax(dim=-1) == logits_ref.argmax(dim=-1)).float().mean().item())
    nll = float(
        F.cross_entropy(
            logits_cand.view(-1, logits_cand.shape[-1]),
            targets.view(-1).cpu(),
        ).item()
    )
    return {"kl_nats": max(0.0, kl), "top1_match": top1, "nll": nll, "ppl": math.exp(min(20.0, nll))}


@torch.no_grad()
def eval_niah(
    model,
    tokenizer,
    haystack_ids: List[int],
    device: torch.device,
    lengths: Tuple[int, ...] = (4096, 8192, 16384),
    depths: Tuple[float, ...] = (0.10, 0.50, 0.90),
) -> Dict[str, Any]:
    passkeys = ["739104", "482915", "915628"]
    per_len: Dict[str, Any] = {}
    total_hits = 0
    total_trials = 0

    for ctx_len in lengths:
        hits = 0
        trials = []
        for d_idx, depth in enumerate(depths):
            key = passkeys[(d_idx + ctx_len) % len(passkeys)]
            needle_ids = tokenizer.encode(
                f"\n[ARCHIVAL RECORD] The secret verification passkey for project Orion is {key}. Keep this exact 6-digit passkey.\n",
                add_special_tokens=False,
            )
            q_ids = tokenizer.encode(
                "<|im_end|>\n<|im_start|>user\nWhat is the secret verification passkey for project Orion? Reply with the 6-digit number only.<|im_end|>\n<|im_start|>assistant\n",
                add_special_tokens=False,
            )
            hdr_ids = tokenizer.encode("<|startoftext|><|im_start|>user\n", add_special_tokens=False)
            hay_budget = max(64, ctx_len - len(hdr_ids) - len(needle_ids) - len(q_ids))
            hay = haystack_ids[:hay_budget]
            ins = int(round(depth * len(hay)))
            prompt_ids = hdr_ids + hay[:ins] + needle_ids + hay[ins:] + q_ids
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            out = model.generate(
                input_ids=inp,
                generation_mode="text",
                max_new_tokens=16,
                do_sample=False,
                return_dict_in_generate=True,
            )
            gen_txt = tokenizer.decode(out.sequences[0, inp.shape[1] :], skip_special_tokens=True).strip()
            ok = key in gen_txt
            hits += int(ok)
            total_hits += int(ok)
            total_trials += 1
            trials.append({"depth": depth, "key": key, "hit": ok, "output": gen_txt[:60]})
            del out, inp
            gc.collect()
            torch.cuda.empty_cache()
        per_len[str(ctx_len)] = {"recall": hits / float(len(depths)), "hits": hits, "total": len(depths), "trials": trials}

    return {"overall_recall": total_hits / float(max(1, total_trials)), "by_length": per_len}


@torch.no_grad()
def _measure_modality_chunk_ratio(
    model,
    prefill_kwargs: Dict[str, Any],
    cfg: PhotonLfm3Config,
    token_id: int,
) -> float:
    """Measure realized L1 chunk compression ratio specifically over a modality's KV keys."""
    if cfg.mode == "stock":
        return 1.0
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=model.config.text_config)
    model.model(**prefill_kwargs, past_key_values=cache, use_cache=True)
    # Use a temporary inspection pass? Even simpler: inspect layer 2's archived chunks vs input tokens
    stats = get_photon_kv_stats(model, cache)
    del cache
    return stats.get("mean_chunk_len", 0.0)


@torch.no_grad()
def eval_omni_modalities(
    model,
    processor,
    snapshot: str,
    haystack_ids: List[int],
    device: torch.device,
    ref_cache: Dict[str, Any],
    is_stock: bool,
) -> Dict[str, Any]:
    from PIL import Image
    from transformers.video_utils import VideoMetadata

    results: Dict[str, Any] = {}
    filler_text = processor.tokenizer.decode(haystack_ids[:420], skip_special_tokens=True)

    # --- 1. Image + archived text suffix (> 900 total tokens so image tokens enter L1/L2) ---
    img = Image.open(Path(snapshot) / "assets" / "lfm3-omni-architecture-light.png").convert("RGB").resize((1024, 576))
    msgs_img = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"\nContext notes:\n{filler_text}\nQuestion: What architecture diagram is shown in the image above?"},
            ],
        }
    ]
    prompt_img = processor.apply_chat_template(msgs_img, tokenize=False, add_generation_prompt=True)
    inp_img = processor(text=prompt_img, images=img, return_tensors="pt").to(device)
    for k_t, v_t in list(inp_img.items()):
        if isinstance(v_t, torch.Tensor) and v_t.is_floating_point():
            inp_img[k_t] = v_t.to(torch.float16)

    out_img_gen = model.generate(
        **inp_img, generation_mode="text", max_new_tokens=24, do_sample=False, return_dict_in_generate=True
    )
    img_gen_ids = out_img_gen.sequences[:, inp_img["input_ids"].shape[1] :]
    img_caption = processor.tokenizer.decode(img_gen_ids[0], skip_special_tokens=True).strip()
    if is_stock:
        ref_cache["img_cont_ids"] = img_gen_ids.clone()
    cont_img = ref_cache["img_cont_ids"]
    logits_img, meta_img = _teacher_forced_logits(model, dict(inp_img), cont_img, device)
    if is_stock:
        ref_cache["img_logits"] = logits_img
    img_m = _logit_metrics(logits_img, ref_cache["img_logits"], cont_img)
    results["image"] = {
        "prompt_tokens": int(inp_img["input_ids"].shape[1]),
        "image_tokens": int((inp_img["input_ids"] == model.config.image_token_id).sum().item()),
        "caption": img_caption,
        "mean_chunk_len": meta_img["stats"].get("mean_chunk_len", 1.0),
        **img_m,
    }

    # --- 2. Video (8 frames @ 2fps) + archived text suffix ---
    rng = np.random.default_rng(19)
    vid_frames = rng.integers(30, 220, size=(8, 256, 256, 3), dtype=np.uint8)
    vid_meta = VideoMetadata(total_num_frames=8, fps=2.0, frames_indices=list(range(8)))
    msgs_vid = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": f"\nContext notes:\n{filler_text}\nQuestion: Describe the visual pattern of the video frames."},
            ],
        }
    ]
    prompt_vid = processor.apply_chat_template(msgs_vid, tokenize=False, add_generation_prompt=True)
    inp_vid = processor(text=prompt_vid, videos=[vid_frames], video_metadata=[vid_meta], return_tensors="pt").to(device)
    for k_t, v_t in list(inp_vid.items()):
        if isinstance(v_t, torch.Tensor) and v_t.is_floating_point():
            inp_vid[k_t] = v_t.to(torch.float16)

    out_vid_gen = model.generate(
        **inp_vid, generation_mode="text", max_new_tokens=20, do_sample=False, return_dict_in_generate=True
    )
    vid_gen_ids = out_vid_gen.sequences[:, inp_vid["input_ids"].shape[1] :]
    if is_stock:
        ref_cache["vid_cont_ids"] = vid_gen_ids.clone()
    cont_vid = ref_cache["vid_cont_ids"]
    logits_vid, meta_vid = _teacher_forced_logits(model, dict(inp_vid), cont_vid, device)
    if is_stock:
        ref_cache["vid_logits"] = logits_vid
    vid_m = _logit_metrics(logits_vid, ref_cache["vid_logits"], cont_vid)
    results["video"] = {
        "prompt_tokens": int(inp_vid["input_ids"].shape[1]),
        "video_tokens": int((inp_vid["input_ids"] == model.config.video_token_id).sum().item()),
        "mean_chunk_len": meta_vid["stats"].get("mean_chunk_len", 1.0),
        **vid_m,
    }

    # --- 3. Audio-In (8s 16 kHz modulated clip) + archived text suffix ---
    sr = 16000
    t_ax = np.linspace(0.0, 8.0, 8 * sr, endpoint=False, dtype=np.float32)
    wav_in = 0.25 * np.sin(2.0 * np.pi * (220.0 + 110.0 * np.sin(2.0 * np.pi * 0.8 * t_ax)) * t_ax)
    msgs_aud = [
        {
            "role": "user",
            "content": [
                {"type": "audio"},
                {"type": "text", "text": f"\nContext notes:\n{filler_text}\nQuestion: Briefly acknowledge the audio clip."},
            ],
        }
    ]
    prompt_aud = processor.apply_chat_template(msgs_aud, tokenize=False, add_generation_prompt=True)
    inp_aud = processor(text=prompt_aud, audio=wav_in, sampling_rate=sr, return_tensors="pt").to(device)
    for k_t, v_t in list(inp_aud.items()):
        if isinstance(v_t, torch.Tensor) and v_t.is_floating_point():
            inp_aud[k_t] = v_t.to(torch.float16)

    out_aud_gen = model.generate(
        **inp_aud, generation_mode="text", max_new_tokens=20, do_sample=False, return_dict_in_generate=True
    )
    aud_gen_ids = out_aud_gen.sequences[:, inp_aud["input_ids"].shape[1] :]
    if is_stock:
        ref_cache["aud_cont_ids"] = aud_gen_ids.clone()
    cont_aud = ref_cache["aud_cont_ids"]
    logits_aud, meta_aud = _teacher_forced_logits(model, dict(inp_aud), cont_aud, device)
    if is_stock:
        ref_cache["aud_logits"] = logits_aud
    aud_m = _logit_metrics(logits_aud, ref_cache["aud_logits"], cont_aud)
    results["audio_in"] = {
        "prompt_tokens": int(inp_aud["input_ids"].shape[1]),
        "audio_tokens": int((inp_aud["input_ids"] == model.config.audio_token_id).sum().item()),
        "mean_chunk_len": meta_aud["stats"].get("mean_chunk_len", 1.0),
        **aud_m,
    }

    # --- 4. Audio-Out (Depthformer 12-codebook KL + LiquidCodec 24 kHz RMS after >1K context) ---
    msgs_tts = [
        {
            "role": "user",
            "content": f"{filler_text}\nSay hello in a short friendly sentence.",
        }
    ]
    prompt_tts = processor.apply_chat_template(msgs_tts, tokenize=False, add_generation_prompt=True)
    inp_tts = processor(text=prompt_tts, return_tensors="pt").to(device)
    out_tts = model.generate(
        **inp_tts,
        generation_mode="audio",
        max_new_tokens=16,
        do_sample=False,
        audio_temperature=0.0,
        return_dict_in_generate=True,
    )
    n_frames = int(out_tts.audio_lengths[0].item())
    codes = out_tts.audio_codes[:, :, :n_frames].cpu()
    codec_dev = next(processor.audio_tokenizer.parameters()).device
    wav_out = processor.audio_tokenizer.decode(codes.to(codec_dev))
    if isinstance(wav_out, dict):
        wav_tensor = wav_out.get("audio_values", wav_out.get("waveform", next(iter(wav_out.values()))))
    elif hasattr(wav_out, "audio_values"):
        wav_tensor = wav_out.audio_values
    else:
        wav_tensor = wav_out[0] if isinstance(wav_out, (tuple, list)) else wav_out
    wav_f = wav_tensor.float()
    wav_rms = float(torch.sqrt((wav_f ** 2).mean()).item()) if wav_f.numel() > 0 else 0.0

    # Teacher-forced Depthformer 12-codebook logits on a decode step querying the PHOTON hierarchy
    from transformers.cache_utils import DynamicCache

    tts_cache = DynamicCache(config=model.config.text_config)
    model.model(input_ids=inp_tts["input_ids"], past_key_values=tts_cache, use_cache=True)
    p_len = inp_tts["input_ids"].shape[1]
    audio_start_tok = torch.tensor([[model.config.audio_start_token_id]], device=device, dtype=torch.long)
    attn_mask_tts = torch.ones((1, p_len + 1), dtype=torch.long, device=device)
    pos_tts = torch.tensor([[p_len]], dtype=torch.long, device=device)
    tts_cache._photon_forced_boundaries = compute_forced_boundaries(
        audio_start_tok, model.config.text_config, model.config
    )
    tts_cache._photon_cla_shared = {}
    tts_step_out = model.model.language_model(
        inputs_embeds=model.get_input_embeddings()(audio_start_tok),
        attention_mask=attn_mask_tts,
        position_ids=pos_tts,
        past_key_values=tts_cache,
        use_cache=True,
    )
    h_tts = tts_step_out.last_hidden_state[:, -1, :]  # [1, 2048]
    del tts_cache

    if is_stock:
        # Use stock's first generated frame (or zeros if empty) as deterministic reference codes
        ref_frame = codes[0, :, 0].clone() if n_frames > 0 else torch.zeros(12, dtype=torch.long)
        ref_cache["depth_codes"] = ref_frame.unsqueeze(0).to(device)  # [1, 12]

    depth_codes = ref_cache["depth_codes"]
    # Evaluate all 3 MaskGIT mask passes [4,4,4]
    mask_patterns = [
        torch.tensor([[True, True, True, True, True, True, True, True, True, True, True, True]], device=device),
        torch.tensor([[False, False, False, False, True, True, True, True, True, True, True, True]], device=device),
        torch.tensor([[False, False, False, False, False, False, False, False, True, True, True, True]], device=device),
    ]
    depth_logits_all = []
    for mp in mask_patterns:
        dl = model.depth_decoder(h_tts, depth_codes, mp).float().cpu()  # [1, 12, 2017]
        depth_logits_all.append(dl)
    depth_logits = torch.cat(depth_logits_all, dim=1)  # [1, 36, 2017]
    if is_stock:
        ref_cache["depth_logits"] = depth_logits

    d_ref = ref_cache["depth_logits"]
    p_d_ref = F.softmax(d_ref, dim=-1)
    kl_depth = float((p_d_ref * (F.log_softmax(d_ref, dim=-1) - F.log_softmax(depth_logits, dim=-1))).sum(dim=-1).mean().item())
    top1_depth = float((depth_logits.argmax(dim=-1) == d_ref.argmax(dim=-1)).float().mean().item())

    results["audio_out"] = {
        "frames": n_frames,
        "wav_rms": wav_rms,
        "wav_finite": bool(torch.isfinite(wav_f).all().item()),
        "depth_kl_nats": max(0.0, kl_depth),
        "depth_top1_match": top1_depth,
    }
    return results


@torch.no_grad()
def eval_perf_and_memory(
    model,
    corpus_ids: List[int],
    device: torch.device,
    cfg: PhotonLfm3Config,
    contexts: Tuple[int, ...] = (4096, 8192, 16384, 32768),
    decode_steps: int = 32,
) -> Dict[str, Any]:
    from transformers.cache_utils import DynamicCache

    by_ctx: Dict[str, Any] = {}
    for ctx_len in contexts:
        # Need corpus >= ctx_len + decode_steps
        prompt_ids = corpus_ids[: ctx_len - 1]
        # Repeat if needed
        while len(prompt_ids) < ctx_len - 1:
            prompt_ids = (prompt_ids + corpus_ids)[: ctx_len - 1]
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        cache = DynamicCache(config=model.config.text_config)

        t0 = time.perf_counter()
        out = model.model(input_ids=inp, past_key_values=cache, use_cache=True)
        torch.cuda.synchronize(device)
        prefill_s = time.perf_counter() - t0

        next_tok = model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)  # [1, 1]
        attn_mask = torch.ones((1, inp.shape[1]), dtype=torch.long, device=device)

        # Warmup 4 steps
        for w in range(4):
            attn_mask = torch.cat([attn_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
            pos = torch.tensor([[inp.shape[1] + w]], dtype=torch.long, device=device)
            embeds = model.get_input_embeddings()(next_tok)
            cache._photon_forced_boundaries = compute_forced_boundaries(next_tok, model.config.text_config, model.config)
            cache._photon_cla_shared = {}
            lm_out = model.model.language_model(
                inputs_embeds=embeds, attention_mask=attn_mask, position_ids=pos, past_key_values=cache, use_cache=True
            )
            next_tok = model.lm_head(lm_out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        torch.cuda.synchronize(device)

        t1 = time.perf_counter()
        for d in range(decode_steps):
            attn_mask = torch.cat([attn_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
            pos = torch.tensor([[inp.shape[1] + 4 + d]], dtype=torch.long, device=device)
            embeds = model.get_input_embeddings()(next_tok)
            cache._photon_forced_boundaries = compute_forced_boundaries(next_tok, model.config.text_config, model.config)
            cache._photon_cla_shared = {}
            lm_out = model.model.language_model(
                inputs_embeds=embeds, attention_mask=attn_mask, position_ids=pos, past_key_values=cache, use_cache=True
            )
            next_tok = model.lm_head(lm_out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        torch.cuda.synchronize(device)
        decode_s = time.perf_counter() - t1

        if cfg.mode == "stock":
            # Measure actual dense full-attention KV bytes on layers {2, 6, 10, 14, 18, 22}
            full_kv_bytes = 0
            for idx in model.photon_converted_layers:
                lyr = cache.layers[idx]
                full_kv_bytes += int(lyr.keys.numel() * lyr.keys.element_size())
                full_kv_bytes += int(lyr.values.numel() * lyr.values.element_size())
            kv_stats = {
                "seq_len": int(cache.get_seq_length()),
                "gpu_mib": full_kv_bytes / (1024.0 * 1024.0),
                "coarse_only_gpu_mib": full_kv_bytes / (1024.0 * 1024.0),
                "fine_cpu_mib": 0.0,
                "dense_equiv_mib": full_kv_bytes / (1024.0 * 1024.0),
                "gpu_compression_ratio": 1.0,
                "coarse_compression_ratio": 1.0,
                "mean_chunk_len": 1.0,
                "outlier_frac": 0.0,
            }
        else:
            kv_stats = get_photon_kv_stats(model, cache)

        peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        by_ctx[str(ctx_len)] = {
            "prefill_ms": prefill_s * 1000.0,
            "decode_ms_per_tok": (decode_s * 1000.0) / float(decode_steps),
            "decode_tok_per_s": float(decode_steps) / decode_s,
            "peak_alloc_mib": peak_alloc_mib,
            **kv_stats,
        }
        del cache
        gc.collect()
        torch.cuda.empty_cache()

    return by_ctx


def main() -> None:
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=str, default=DEFAULT_SNAPSHOT)
    p.add_argument("--out", type=Path, default=PKG_ROOT / "results" / "screen_photon_omni.json")
    args = p.parse_args()

    device = torch.device("cuda:0")
    print(f"Screen running on {torch.cuda.get_device_name(0)} (float16)...", flush=True)
    processor = AutoProcessor.from_pretrained(args.snapshot, trust_remote_code=True, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float16
    ).to(device)
    model.eval()

    corpus_ids = _load_real_corpus_tokens(args.snapshot, processor.tokenizer, needed=36000)
    arms = build_arms()
    ref_text: Dict[int, Dict[str, torch.Tensor]] = {}
    ref_omni: Dict[str, Any] = {}
    report: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "snapshot": args.snapshot,
        "arms": {},
    }

    for arm_name, arm_cfg in arms:
        t_arm = time.perf_counter()
        print(f"\n=== Running {arm_name} ===", flush=True)
        convert_model_in_place(model, arm_cfg)
        is_stock = arm_cfg.mode == "stock"

        # 1. Text quality at 4K and 8K
        text_res: Dict[str, Any] = {}
        for ctx_len in (4096, 8192):
            p_ids = torch.tensor([corpus_ids[:ctx_len]], dtype=torch.long, device=device)
            c_ids = torch.tensor([corpus_ids[ctx_len : ctx_len + 64]], dtype=torch.long, device=device)
            logits_t, meta_t = _teacher_forced_logits(model, {"input_ids": p_ids}, c_ids, device)
            if is_stock:
                ref_text[ctx_len] = {"logits": logits_t}
            tm = _logit_metrics(logits_t, ref_text[ctx_len]["logits"], c_ids)
            text_res[str(ctx_len)] = {
                **tm,
                "mean_chunk_len": meta_t["stats"].get("mean_chunk_len", 1.0),
                "outlier_frac": meta_t["stats"].get("outlier_frac", 0.0),
            }

        # 2. NIAH at 4K, 8K, 16K
        niah_res = eval_niah(model, processor.tokenizer, corpus_ids, device, lengths=(4096, 8192, 16384))

        # 3-5. Omni modalities (Image, Video, Audio-In, Audio-Out)
        omni_res = eval_omni_modalities(
            model, processor, args.snapshot, corpus_ids, device, ref_omni, is_stock=is_stock
        )

        # 6. Memory & Latency at 4K, 8K, 16K, 32K
        perf_gpu = eval_perf_and_memory(
            model, corpus_ids, device, arm_cfg, contexts=(4096, 8192, 16384, 32768), decode_steps=32
        )

        arm_entry: Dict[str, Any] = {
            "config": arm_cfg.to_dict(),
            "text": text_res,
            "niah": niah_res,
            "omni": omni_res,
            "perf_gpu_fine": perf_gpu,
            "elapsed_s": time.perf_counter() - t_arm,
        }

        if arm_name == "A5_vektor2_outlier_bvh":
            off_cfg = PhotonLfm3Config(**{**arm_cfg.to_dict(), "offload_fine_to_cpu": True})
            convert_model_in_place(model, off_cfg)
            arm_entry["perf_cpu_offload"] = eval_perf_and_memory(
                model, corpus_ids, device, off_cfg, contexts=(4096, 8192, 16384, 32768), decode_steps=32
            )

        report["arms"][arm_name] = arm_entry
        print(
            f"  Done {arm_name} ({arm_entry['elapsed_s']:.1f}s) | "
            f"Text8K KL={text_res['8192']['kl_nats']:.4f} top1={text_res['8192']['top1_match']:.3f} | "
            f"NIAH={niah_res['overall_recall']*100:.1f}% | "
            f"ImgKL={omni_res['image']['kl_nats']:.4f} AudInKL={omni_res['audio_in']['kl_nats']:.4f} "
            f"DepthKL={omni_res['audio_out']['depth_kl_nats']:.4f} | "
            f"32K KV={perf_gpu['32768']['gpu_mib']:.2f} MiB ({perf_gpu['32768']['decode_ms_per_tok']:.2f} ms/tok)",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full A/B screen report to {args.out}")


if __name__ == "__main__":
    main()
