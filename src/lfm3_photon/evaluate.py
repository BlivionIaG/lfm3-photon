"""Standalone reproducible evaluator for LFM3-Omni-2B-PHOTON (4K-128K text, NIAH, Omni, reload)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .convert import convert_checkpoint, resolve_source_dir
from .modeling_lfm3_photon import convert_model_in_place, get_photon_kv_stats
from .photon_config import PhotonLfm3Config
from .photon_kv import compute_forced_boundaries
from .presets import PRESETS, build_stock_config, get_preset


DEFAULT_PLACEHOLDER_BAD_IDS: Set[int] = {125029, 125030, 125031, 125032}


def _collect_forbidden_token_ids(config) -> Set[int]:
    bad = set(DEFAULT_PLACEHOLDER_BAD_IDS)
    for attr in ("image_token_id", "video_token_id", "audio_token_id", "audio_start_token_id", "audio_end_token_id"):
        val = getattr(config, attr, None)
        if isinstance(val, int) and val >= 0:
            bad.add(val)
    return bad


def load_unique_tokens(
    tokenizer,
    needed: int,
    start_idx: int = 0,
    jsonl_path: Optional[Path] = None,
    text_file: Optional[Path] = None,
    hf_dataset: Optional[str] = None,
    hf_config: Optional[str] = None,
    hf_split: str = "test",
    hf_text_field: str = "text",
    forbidden_ids: Optional[Set[int]] = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """Load non-repeating corpus token IDs from JSONL, plain text, or a public HF dataset."""
    bad = forbidden_ids if forbidden_ids is not None else DEFAULT_PLACEHOLDER_BAD_IDS
    toks: List[int] = []
    target = start_idx + needed

    if jsonl_path is not None:
        meta = {"source": str(jsonl_path), "kind": "jsonl", "start_idx": start_idx, "count": needed}
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if "messages" in obj and isinstance(obj["messages"], list):
                    txt = "".join(
                        f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n"
                        for m in obj["messages"]
                        if isinstance(m.get("content"), str)
                    )
                else:
                    txt = str(obj.get(hf_text_field, obj.get("text", "")))
                if not txt:
                    continue
                ids = [t for t in tokenizer.encode(txt[:120000], add_special_tokens=False) if t not in bad]
                toks.extend(ids)
                if len(toks) >= target:
                    break
    elif text_file is not None:
        meta = {"source": str(text_file), "kind": "text_file", "start_idx": start_idx, "count": needed}
        with open(text_file, "r", encoding="utf-8", errors="ignore") as f:
            while len(toks) < target:
                chunk = f.read(131072)
                if not chunk:
                    break
                ids = [t for t in tokenizer.encode(chunk, add_special_tokens=False) if t not in bad]
                toks.extend(ids)
    else:
        ds_name = hf_dataset or "Salesforce/wikitext"
        ds_cfg = hf_config if hf_config is not None else ("wikitext-103-raw-v1" if "wikitext" in ds_name else None)
        meta = {
            "source": ds_name,
            "config": ds_cfg,
            "split": hf_split,
            "kind": "hf_dataset",
            "start_idx": start_idx,
            "count": needed,
        }
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "No --jsonl or --text-file provided; loading a Hugging Face dataset requires `datasets` "
                "(`pip install lfm3-photon[eval]` or pass --jsonl / --text-file)."
            ) from exc

        ds = load_dataset(ds_name, ds_cfg, split=hf_split, streaming=True)
        for row in ds:
            txt = row.get(hf_text_field, "")
            if not isinstance(txt, str) or not txt.strip():
                continue
            ids = [t for t in tokenizer.encode(txt[:120000], add_special_tokens=False) if t not in bad]
            toks.extend(ids)
            if len(toks) >= target:
                break

    out = toks[start_idx : start_idx + needed]
    if len(out) < needed:
        raise ValueError(
            f"Corpus yielded only {len(out)} unique tokens after start_idx={start_idx}, need {needed}. "
            "Supply a larger dataset/file or smaller --lengths / --start-idx."
        )
    return out, meta


def _logit_metrics(logits_cand: torch.Tensor, logits_ref: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """Compute KL(ref || cand), top-1 agreement, NLL, and PPL over `[1, K, V]`."""
    p_ref = F.softmax(logits_ref.float(), dim=-1)
    log_p_cand = F.log_softmax(logits_cand.float(), dim=-1)
    log_p_ref = F.log_softmax(logits_ref.float(), dim=-1)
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
def eval_unique_context(
    model: torch.nn.Module,
    corpus: List[int],
    cfg: PhotonLfm3Config,
    device: torch.device,
    total_len: int,
    cont_len: int = 256,
    chunk_size: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    ctx_len = total_len - cont_len
    convert_model_in_place(model, cfg)
    model.eval()
    emb = model.get_input_embeddings()
    use_pb = cfg.mode != "stock"
    p_ids = torch.tensor([corpus[:ctx_len]], dtype=torch.long, device=device)
    c_ids = torch.tensor([corpus[ctx_len : ctx_len + cont_len]], dtype=torch.long, device=device)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    cache = DynamicCache(config=model.config.text_config)
    t0 = time.perf_counter()
    mask_dict = {"full_attention": None, "sliding_attention": None, "conv": None} if use_pb else None
    last_out = None
    for st in range(0, ctx_len, chunk_size):
        en = min(st + chunk_size, ctx_len)
        sub = p_ids[:, st:en]
        pos = torch.arange(st, en, dtype=torch.long, device=device).unsqueeze(0)
        if use_pb:
            cache._photon_forced_boundaries = compute_forced_boundaries(
                sub, model.config.text_config, model.config
            )
            cache._photon_cla_shared = {}
        last_out = model.model.language_model(
            inputs_embeds=emb(sub),
            attention_mask=mask_dict,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_s = time.perf_counter() - t0

    logits_list = [model.lm_head(last_out.last_hidden_state[:, -1:, :]).float().cpu()]
    t1 = time.perf_counter()
    for d in range(cont_len - 1):
        tok = c_ids[:, d : d + 1]
        pos = torch.tensor([[ctx_len + d]], dtype=torch.long, device=device)
        if use_pb:
            cache._photon_forced_boundaries = compute_forced_boundaries(
                tok, model.config.text_config, model.config
            )
            cache._photon_cla_shared = {}
        lo = model.model.language_model(
            inputs_embeds=emb(tok),
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
        )
        logits_list.append(model.lm_head(lo.last_hidden_state[:, -1:, :]).float().cpu())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dec_ms = (time.perf_counter() - t1) * 1000.0 / float(max(1, cont_len - 1))

    st_mem = get_photon_kv_stats(model, cache)
    st_mem["prefill_s"] = prefill_s
    st_mem["decode_ms_per_tok"] = dec_ms
    st_mem["decode_tok_per_s"] = 1000.0 / max(1e-6, dec_ms)
    st_mem["peak_alloc_mib"] = (
        float(torch.cuda.max_memory_allocated(device) / 1048576.0) if device.type == "cuda" else 0.0
    )
    logits = torch.cat(logits_list, dim=1)
    del cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return logits, c_ids.cpu(), st_mem


@torch.no_grad()
def _prefill_chunked(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    cfg: PhotonLfm3Config,
    device: torch.device,
    chunk_size: int = 8192,
) -> Tuple[torch.Tensor, DynamicCache]:
    total_len = int(prompt_ids.shape[1])
    cache = DynamicCache(config=model.config.text_config)
    use_pb = cfg.mode != "stock"
    mask_dict = {"full_attention": None, "sliding_attention": None, "conv": None} if use_pb else None
    last_out = None
    for st in range(0, total_len, chunk_size):
        en = min(st + chunk_size, total_len)
        sub_ids = prompt_ids[:, st:en]
        pos = torch.arange(st, en, dtype=torch.long, device=device).unsqueeze(0)
        if use_pb:
            cache._photon_forced_boundaries = compute_forced_boundaries(
                sub_ids, model.config.text_config, model.config
            )
            cache._photon_cla_shared = {}
        last_out = model.model.language_model(
            inputs_embeds=model.get_input_embeddings()(sub_ids),
            attention_mask=mask_dict,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
        )
    logits = model.lm_head(last_out.last_hidden_state[:, -1:, :]).float().detach().cpu()
    return logits, cache


@torch.no_grad()
def eval_chunked_niah(
    model: torch.nn.Module,
    tokenizer,
    corpus_ids: List[int],
    cfg: PhotonLfm3Config,
    device: torch.device,
    lengths: Tuple[int, ...] = (32768, 65536, 127500),
    chunk_size: int = 8192,
) -> Dict[str, Any]:
    """5-digit passkey Needle-in-a-Haystack recall at 15%, 50%, and 85% depths."""
    depths = (0.15, 0.50, 0.85)
    passkeys = ("73914", "48295", "91607")
    by_length: Dict[str, Any] = {}
    total_hits = 0
    total_probes = 0
    use_pb = cfg.mode != "stock"

    for ctx_len in lengths:
        hits = 0
        details = []
        for idx, (depth, key_str) in enumerate(zip(depths, passkeys)):
            needle = f"\n[MEMO #{idx+1}] The confidential verification passcode is {key_str}. Remember this number.\n"
            query = "\nQuestion: What is the confidential verification passcode mentioned in the text above? Reply with ONLY the 5-digit number.\nAnswer:"
            n_tok = tokenizer.encode(needle, add_special_tokens=False)
            q_tok = tokenizer.encode(query, add_special_tokens=False)
            filler_need = max(64, ctx_len - len(n_tok) - len(q_tok) - 4)
            filler = corpus_ids[:filler_need]
            ins = max(32, min(len(filler) - 32, int(depth * filler_need)))
            prompt_tok = filler[:ins] + n_tok + filler[ins:] + q_tok
            if len(prompt_tok) > ctx_len:
                excess = len(prompt_tok) - ctx_len
                if ins > excess + 32:
                    prompt_tok = filler[excess:ins] + n_tok + filler[ins:] + q_tok
            p_ids = torch.tensor([prompt_tok], dtype=torch.long, device=device)
            p_len = int(p_ids.shape[1])

            logits_last, cache = _prefill_chunked(model, p_ids, cfg, device, chunk_size=chunk_size)
            next_tok = logits_last.to(device).argmax(dim=-1)
            gen_ids = [int(next_tok.item())]
            for step in range(15):
                pos = torch.tensor([[p_len + step]], dtype=torch.long, device=device)
                if use_pb:
                    cache._photon_forced_boundaries = compute_forced_boundaries(
                        next_tok, model.config.text_config, model.config
                    )
                    cache._photon_cla_shared = {}
                out = model.model.language_model(
                    inputs_embeds=model.get_input_embeddings()(next_tok),
                    position_ids=pos,
                    past_key_values=cache,
                    use_cache=True,
                )
                next_tok = model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
                tid = int(next_tok.item())
                gen_ids.append(tid)
                if tid == tokenizer.eos_token_id:
                    break
            pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            ok = key_str in pred
            hits += int(ok)
            details.append({"depth": depth, "target": key_str, "pred": pred[:32], "hit": ok})
            del cache
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        total_hits += hits
        total_probes += len(depths)
        by_length[str(ctx_len)] = {
            "hits": hits,
            "total": len(depths),
            "recall": hits / float(len(depths)),
            "details": details,
        }

    return {
        "overall_recall": total_hits / float(max(1, total_probes)),
        "total_hits": total_hits,
        "total_probes": total_probes,
        "by_length": by_length,
    }


@torch.no_grad()
def _teacher_forced_omni_logits(
    model,
    prefill_kwargs: Dict[str, Any],
    cont_ids: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    cache = DynamicCache(config=model.config.text_config)
    out = model.model(**prefill_kwargs, past_key_values=cache, use_cache=True)
    cache = out.past_key_values
    h = out.last_hidden_state[:, -1:, :]
    logits_list = [model.lm_head(h).float().cpu()]

    p_len = prefill_kwargs["input_ids"].shape[1]
    k_len = cont_ids.shape[1]
    attn_mask = torch.ones((1, p_len), dtype=torch.long, device=device)

    for step in range(k_len - 1):
        tok = cont_ids[:, step : step + 1]
        attn_mask = torch.cat([attn_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
        pos = torch.tensor([[p_len + step]], dtype=torch.long, device=device)
        embeds = model.get_input_embeddings()(tok)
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
    del cache
    return torch.cat(logits_list, dim=1), {"stats": stats}


@torch.no_grad()
def eval_omni_modalities(
    model,
    processor,
    snapshot_dir: Path,
    haystack_ids: List[int],
    device: torch.device,
    ref_cache: Dict[str, Any],
    is_stock: bool,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    from PIL import Image
    from transformers.video_utils import VideoMetadata

    results: Dict[str, Any] = {}
    filler_text = processor.tokenizer.decode(haystack_ids[:420], skip_special_tokens=True)

    asset_img = snapshot_dir / "assets" / "lfm3-omni-architecture-light.png"
    if asset_img.is_file():
        img = Image.open(asset_img).convert("RGB").resize((1024, 576))
    else:
        arr = np.zeros((576, 1024, 3), dtype=np.uint8)
        arr[:, :, 0] = np.linspace(20, 220, 1024, dtype=np.uint8)
        arr[:, :, 1] = np.linspace(20, 200, 576, dtype=np.uint8)[:, None]
        img = Image.fromarray(arr, mode="RGB")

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
            inp_img[k_t] = v_t.to(dtype)

    out_img_gen = model.generate(
        **inp_img, generation_mode="text", max_new_tokens=24, do_sample=False, return_dict_in_generate=True
    )
    img_gen_ids = out_img_gen.sequences[:, inp_img["input_ids"].shape[1] :]
    img_caption = processor.tokenizer.decode(img_gen_ids[0], skip_special_tokens=True).strip()
    if is_stock:
        ref_cache["img_cont_ids"] = img_gen_ids.clone()
    cont_img = ref_cache["img_cont_ids"]
    logits_img, meta_img = _teacher_forced_omni_logits(model, dict(inp_img), cont_img, device)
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
            inp_vid[k_t] = v_t.to(dtype)

    out_vid_gen = model.generate(
        **inp_vid, generation_mode="text", max_new_tokens=20, do_sample=False, return_dict_in_generate=True
    )
    vid_gen_ids = out_vid_gen.sequences[:, inp_vid["input_ids"].shape[1] :]
    if is_stock:
        ref_cache["vid_cont_ids"] = vid_gen_ids.clone()
    cont_vid = ref_cache["vid_cont_ids"]
    logits_vid, meta_vid = _teacher_forced_omni_logits(model, dict(inp_vid), cont_vid, device)
    if is_stock:
        ref_cache["vid_logits"] = logits_vid
    vid_m = _logit_metrics(logits_vid, ref_cache["vid_logits"], cont_vid)
    results["video"] = {
        "prompt_tokens": int(inp_vid["input_ids"].shape[1]),
        "video_tokens": int((inp_vid["input_ids"] == model.config.video_token_id).sum().item()),
        "mean_chunk_len": meta_vid["stats"].get("mean_chunk_len", 1.0),
        **vid_m,
    }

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
            inp_aud[k_t] = v_t.to(dtype)

    out_aud_gen = model.generate(
        **inp_aud, generation_mode="text", max_new_tokens=20, do_sample=False, return_dict_in_generate=True
    )
    aud_gen_ids = out_aud_gen.sequences[:, inp_aud["input_ids"].shape[1] :]
    if is_stock:
        ref_cache["aud_cont_ids"] = aud_gen_ids.clone()
    cont_aud = ref_cache["aud_cont_ids"]
    logits_aud, meta_aud = _teacher_forced_omni_logits(model, dict(inp_aud), cont_aud, device)
    if is_stock:
        ref_cache["aud_logits"] = logits_aud
    aud_m = _logit_metrics(logits_aud, ref_cache["aud_logits"], cont_aud)
    results["audio_in"] = {
        "prompt_tokens": int(inp_aud["input_ids"].shape[1]),
        "audio_tokens": int((inp_aud["input_ids"] == model.config.audio_token_id).sum().item()),
        "mean_chunk_len": meta_aud["stats"].get("mean_chunk_len", 1.0),
        **aud_m,
    }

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
    h_tts = tts_step_out.last_hidden_state[:, -1, :]
    del tts_cache

    if is_stock:
        ref_frame = codes[0, :, 0].clone() if n_frames > 0 else torch.zeros(12, dtype=torch.long)
        ref_cache["depth_codes"] = ref_frame.unsqueeze(0).to(device)

    depth_codes = ref_cache["depth_codes"]
    mask_patterns = [
        torch.tensor([[True] * 12], device=device),
        torch.tensor([[False] * 4 + [True] * 8], device=device),
        torch.tensor([[False] * 8 + [True] * 4], device=device),
    ]
    depth_logits_all = [model.depth_decoder(h_tts, depth_codes, mp).float().cpu() for mp in mask_patterns]
    depth_logits = torch.cat(depth_logits_all, dim=1)
    if is_stock:
        ref_cache["depth_logits"] = depth_logits

    d_ref = ref_cache["depth_logits"]
    p_d_ref = F.softmax(d_ref, dim=-1)
    kl_depth = float(
        (p_d_ref * (F.log_softmax(d_ref, dim=-1) - F.log_softmax(depth_logits, dim=-1))).sum(dim=-1).mean().item()
    )
    top1_depth = float((depth_logits.argmax(dim=-1) == d_ref.argmax(dim=-1)).float().mean().item())

    results["audio_out"] = {
        "frames": n_frames,
        "wav_rms": wav_rms,
        "wav_finite": bool(torch.isfinite(wav_f).all().item()),
        "depth_kl_nats": max(0.0, kl_depth),
        "depth_top1_match": top1_depth,
    }
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reproducible end-to-end evaluator for LFM3-Omni-2B-PHOTON (4K-128K text, NIAH, Omni, reload)."
    )
    p.add_argument(
        "--src",
        type=str,
        default="LiquidAI/LFM3-Omni-2B",
        help="HF model ID or local snapshot dir of stock LiquidAI/LFM3-Omni-2B",
    )
    p.add_argument("--preset", type=str, default="v5", choices=tuple(PRESETS.keys()))
    p.add_argument("--jsonl", type=Path, default=None, help="JSONL corpus file (e.g. calib_mix.jsonl)")
    p.add_argument("--text-file", type=Path, default=None, help="Plain UTF-8 corpus file")
    p.add_argument("--hf-dataset", type=str, default=None, help="Public HF dataset name (default: Salesforce/wikitext)")
    p.add_argument("--hf-config", type=str, default=None, help="HF dataset config name")
    p.add_argument("--hf-split", type=str, default="test")
    p.add_argument("--hf-text-field", type=str, default="text")
    p.add_argument("--start-idx", type=int, default=0, help="Token offset into corpus")
    p.add_argument("--lengths", type=int, nargs="+", default=[4096, 16384, 32768, 65536, 128000])
    p.add_argument("--cont-len", type=int, default=256)
    p.add_argument("--prefill-chunk-size", type=int, default=8192)
    p.add_argument("--niah-lengths", type=int, nargs="+", default=[32768, 65536, 127500])
    p.add_argument("--skip-niah", action="store_true")
    p.add_argument("--skip-omni", action="store_true")
    p.add_argument("--export-dir", type=Path, default=None, help="Optional dir to export & verify standalone reload")
    p.add_argument("--copy-weights", action="store_true", help="Copy safetensors when exporting --export-dir")
    p.add_argument("--out-json", type=Path, default=Path("results/eval_repro.json"))
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--local-files-only", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> None:
    import transformers
    from PIL import Image
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    args = build_parser().parse_args(argv)
    device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    src_dir = resolve_source_dir(args.src, local_files_only=args.local_files_only)

    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu"
    print(f"Evaluating LFM3-Omni-2B-PHOTON (preset={args.preset}) on {dev_name} ({dtype})...", flush=True)

    processor = AutoProcessor.from_pretrained(str(src_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        str(src_dir), trust_remote_code=True, local_files_only=True, dtype=dtype
    ).to(device)
    model.eval()

    max_len = max([max(args.lengths)] + ([] if args.skip_niah else list(args.niah_lengths)))
    corpus, corpus_meta = load_unique_tokens(
        tokenizer=processor.tokenizer,
        needed=max_len,
        start_idx=args.start_idx,
        jsonl_path=args.jsonl,
        text_file=args.text_file,
        hf_dataset=args.hf_dataset,
        hf_config=args.hf_config,
        hf_split=args.hf_split,
        hf_text_field=args.hf_text_field,
        forbidden_ids=_collect_forbidden_token_ids(model.config),
    )

    stock_cfg = build_stock_config()
    target_cfg = get_preset(args.preset)

    results: Dict[str, Any] = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": dev_name,
            "dtype": str(dtype),
        },
        "preset": args.preset,
        "corpus": corpus_meta,
        "cont_len": args.cont_len,
        "arms": {},
    }

    # 1. Stock reference baseline
    ref_text: Dict[int, Tuple[torch.Tensor, Dict[str, Any]]] = {}
    stock_ctx: Dict[str, Any] = {}
    for total_len in args.lengths:
        lt, _, st = eval_unique_context(
            model,
            corpus,
            stock_cfg,
            device,
            total_len,
            cont_len=args.cont_len,
            chunk_size=args.prefill_chunk_size,
        )
        m = _logit_metrics(lt, lt, torch.tensor([corpus[total_len - args.cont_len : total_len]]))
        ref_text[total_len] = (lt, m)
        stock_ctx[str(total_len)] = {**m, **st}
        print(
            f"Stock | L={total_len}: ppl={m['ppl']:.2f} pre={st['prefill_s']:.1f}s "
            f"dec={st['decode_ms_per_tok']:.1f}ms/tok ({st['decode_tok_per_s']:.1f} tok/s) "
            f"peak={st['peak_alloc_mib']:.0f}MiB",
            flush=True,
        )
    results["arms"]["A0_stock"] = {"unique_contexts": stock_ctx}

    ref_omni: Dict[str, Any] = {}
    if not args.skip_omni:
        convert_model_in_place(model, stock_cfg)
        omni_stock = eval_omni_modalities(model, processor, src_dir, corpus, device, ref_omni, is_stock=True, dtype=dtype)
        results["arms"]["A0_stock"]["omni"] = omni_stock

    # 2. Target PHOTON preset evaluation
    arm_key = f"Photon_{args.preset}"
    ctx_res: Dict[str, Any] = {}
    for total_len in args.lengths:
        lt, c_cpu, st = eval_unique_context(
            model,
            corpus,
            target_cfg,
            device,
            total_len,
            cont_len=args.cont_len,
            chunk_size=args.prefill_chunk_size,
        )
        lt_ref, _ = ref_text[total_len]
        m = _logit_metrics(lt, lt_ref, c_cpu)
        ctx_res[str(total_len)] = {**m, **st}
        print(
            f"{arm_key} | L={total_len}: KL={m['kl_nats']:.4f} top1={m['top1_match']:.3f} "
            f"ppl={m['ppl']:.2f} kv={st['gpu_mib']:.1f}MiB ({st['gpu_compression_ratio']:.2f}x) "
            f"pre={st['prefill_s']:.1f}s dec={st['decode_ms_per_tok']:.1f}ms/tok "
            f"({st['decode_tok_per_s']:.1f} tok/s) peak={st['peak_alloc_mib']:.0f}MiB",
            flush=True,
        )

    arm_entry: Dict[str, Any] = {"config": target_cfg.to_dict(), "unique_contexts": ctx_res}

    if not args.skip_niah:
        convert_model_in_place(model, target_cfg)
        niah_res = eval_chunked_niah(
            model,
            processor.tokenizer,
            corpus,
            target_cfg,
            device,
            lengths=tuple(args.niah_lengths),
            chunk_size=args.prefill_chunk_size,
        )
        arm_entry["niah"] = niah_res
        print(
            f"{arm_key} NIAH: {niah_res['overall_recall']*100:.1f}% "
            f"({niah_res['total_hits']}/{niah_res['total_probes']})",
            flush=True,
        )

    if not args.skip_omni:
        convert_model_in_place(model, target_cfg)
        omni_res = eval_omni_modalities(model, processor, src_dir, corpus, device, ref_omni, is_stock=False, dtype=dtype)
        arm_entry["omni"] = omni_res
        print(
            f"{arm_key} Omni | ImgKL={omni_res['image']['kl_nats']:.4e} "
            f"VidKL={omni_res['video']['kl_nats']:.4e} "
            f"AudInKL={omni_res['audio_in']['kl_nats']:.4e} "
            f"DepthKL={omni_res['audio_out']['depth_kl_nats']:.4e}",
            flush=True,
        )

    results["arms"][arm_key] = arm_entry

    # 3. Optional standalone export + reload check
    if args.export_dir is not None:
        convert_checkpoint(src_dir, args.export_dir, target_cfg, copy_weights=args.copy_weights)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        p2 = AutoProcessor.from_pretrained(str(args.export_dir), trust_remote_code=True, local_files_only=True)
        m2, load_info = AutoModelForMultimodalLM.from_pretrained(
            str(args.export_dir),
            trust_remote_code=True,
            local_files_only=True,
            dtype=dtype,
            output_loading_info=True,
        )
        m2 = m2.to(device).eval()
        assert len(load_info["missing_keys"]) == 0, load_info["missing_keys"]
        assert len(load_info["unexpected_keys"]) == 0, load_info["unexpected_keys"]

        reload_info: Dict[str, Any] = {
            "export_dir": str(args.export_dir),
            "missing_keys": 0,
            "unexpected_keys": 0,
        }
        if 16384 in ref_text and args.lengths and max(args.lengths) >= 16384:
            ctx16 = 16384 - args.cont_len
            p16 = torch.tensor([corpus[:ctx16]], dtype=torch.long, device=device)
            c16 = torch.tensor([corpus[ctx16 : ctx16 + args.cont_len]], dtype=torch.long, device=device)
            with torch.no_grad():
                out16 = m2(input_ids=p16, use_cache=True, logits_to_keep=1)
                cache16 = out16.past_key_values
                logits16 = [out16.logits.float().cpu()]
                for d in range(args.cont_len - 1):
                    tok = c16[:, d : d + 1]
                    pos = torch.tensor([[ctx16 + d]], dtype=torch.long, device=device)
                    lo = m2(input_ids=tok, position_ids=pos, past_key_values=cache16, use_cache=True, logits_to_keep=1)
                    logits16.append(lo.logits.float().cpu())
            lt16_ref, _ = ref_text[16384]
            m16_t = _logit_metrics(torch.cat(logits16, dim=1), lt16_ref, c16.cpu())
            reload_info["transparent_16k_seq_len"] = int(out16.past_key_values.get_seq_length())
            reload_info["transparent_16k_kl"] = float(m16_t["kl_nats"])
            reload_info["transparent_16k_top1"] = float(m16_t["top1_match"])

        asset_img = args.export_dir / "assets" / "lfm3-omni-architecture-light.png"
        if asset_img.is_file():
            img = Image.open(asset_img).convert("RGB").resize((512, 512))
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Name the architecture in this diagram."}]}]
            pt = p2.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = p2(text=pt, images=img, return_tensors="pt").to(device)
            for k, v in list(inp.items()):
                if isinstance(v, torch.Tensor) and v.is_floating_point():
                    inp[k] = v.to(dtype)
            out = m2.generate(**inp, generation_mode="text", max_new_tokens=20, do_sample=False, return_dict_in_generate=True)
            reload_info["image_reply"] = p2.tokenizer.decode(out.sequences[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)

        results["standalone_reload"] = reload_info
        print(f"Standalone reload verified at {args.export_dir}: missing=0, unexpected=0", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved evaluation receipt to {args.out_json}")


if __name__ == "__main__":
    main()
