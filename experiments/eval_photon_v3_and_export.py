#!/usr/bin/env python3
"""Evaluate trained PHOTON-KV v3 (4K-32K KL, 4K-64K NIAH, Omni, 4K-128K speed/VRAM) and export HF checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT.parent))

from lfm3_photon.convert_lfm3_to_photon import convert_checkpoint
from lfm3_photon.modeling_lfm3_photon import (
    convert_model_in_place,
    get_photon_kv_stats,
    load_photon_adapters,
    merge_lora_weights,
    save_photon_adapters,
)
from lfm3_photon.photon_config import PhotonLfm3Config
from lfm3_photon.photon_kv import compute_forced_boundaries
from lfm3_photon.screen_photon_omni import (
    DEFAULT_SNAPSHOT,
    _load_real_corpus_tokens,
    _logit_metrics,
    _teacher_forced_logits,
    eval_omni_modalities,
)
from lfm3_photon.test_photon_v3 import build_photon_v3_config, filter_placeholder_tokens


def _prefill_chunked(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    cfg: PhotonLfm3Config,
    device: torch.device,
    chunk_size: int = 8192,
) -> Tuple[torch.Tensor, DynamicCache]:
    """Run prompt prefill via language_model in chunks of `chunk_size` (works for both stock and PHOTON)."""
    total_len = int(prompt_ids.shape[1])
    cache = DynamicCache(config=model.config.text_config)
    use_photon_bounds = cfg.mode != "stock"
    last_out = None
    with torch.no_grad():
        for st in range(0, total_len, chunk_size):
            en = min(st + chunk_size, total_len)
            sub_ids = prompt_ids[:, st:en]
            pos = torch.arange(st, en, dtype=torch.long, device=device).unsqueeze(0)
            if use_photon_bounds:
                cache._photon_forced_boundaries = compute_forced_boundaries(
                    sub_ids, model.config.text_config, model.config
                )
                cache._photon_cla_shared = {}
            out = model.model.language_model(
                inputs_embeds=model.get_input_embeddings()(sub_ids),
                position_ids=pos,
                past_key_values=cache,
                use_cache=True,
            )
            last_out = out
    logits = model.lm_head(last_out.last_hidden_state[:, -1:, :]).float().detach().cpu()
    return logits, cache


def eval_chunked_niah(
    model: torch.nn.Module,
    tokenizer,
    corpus_ids: list[int],
    cfg: PhotonLfm3Config,
    device: torch.device,
    lengths: tuple[int, ...] = (4096, 8192, 16384, 32768, 65536),
    chunk_size: int = 8192,
) -> Dict[str, Any]:
    """Long-context NIAH probe (up to 64K+) using chunked prefill so VRAM never explodes."""
    depths = (0.15, 0.50, 0.85)
    passkeys = ("73914", "48295", "91607")
    by_length: Dict[str, Any] = {}
    total_hits = 0
    total_probes = 0
    use_photon_bounds = cfg.mode != "stock"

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
            with torch.no_grad():
                for step in range(15):
                    pos = torch.tensor([[p_len + step]], dtype=torch.long, device=device)
                    if use_photon_bounds:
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
            torch.cuda.empty_cache()

        total_hits += hits
        total_probes += len(depths)
        by_length[str(ctx_len)] = {"hits": hits, "total": len(depths), "recall": hits / float(len(depths)), "details": details}

    return {
        "overall_recall": total_hits / float(max(1, total_probes)),
        "total_hits": total_hits,
        "total_probes": total_probes,
        "by_length": by_length,
    }


def eval_perf_and_memory_extended(
    model: torch.nn.Module,
    corpus_ids: list[int],
    cfg: PhotonLfm3Config,
    device: torch.device,
    contexts: tuple[int, ...] = (4096, 8192, 16384, 32768, 65536, 131072),
    chunk_size: int = 8192,
    decode_steps: int = 16,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    use_photon_bounds = cfg.mode != "stock"
    emb = model.get_input_embeddings()

    for ctx_len in contexts:
        p_ids = torch.tensor([corpus_ids[:ctx_len]], dtype=torch.long, device=device)
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            cache = DynamicCache(config=model.config.text_config)
            with torch.no_grad():
                last_out = None
                for st in range(0, ctx_len, chunk_size):
                    en = min(st + chunk_size, ctx_len)
                    sub = p_ids[:, st:en]
                    pos = torch.arange(st, en, dtype=torch.long, device=device).unsqueeze(0)
                    if use_photon_bounds:
                        cache._photon_forced_boundaries = compute_forced_boundaries(
                            sub, model.config.text_config, model.config
                        )
                        cache._photon_cla_shared = {}
                    last_out = model.model.language_model(
                        inputs_embeds=emb(sub),
                        position_ids=pos,
                        past_key_values=cache,
                        use_cache=True,
                    )
                torch.cuda.synchronize(device)
                prefill_s = time.perf_counter() - t0

                tok = model.lm_head(last_out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
                t1 = time.perf_counter()
                for step in range(decode_steps):
                    pos = torch.tensor([[ctx_len + step]], dtype=torch.long, device=device)
                    if use_photon_bounds:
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
                    tok = model.lm_head(lo.last_hidden_state[:, -1:, :]).argmax(dim=-1)
                torch.cuda.synchronize(device)
                decode_ms = (time.perf_counter() - t1) * 1000.0 / float(decode_steps)

            st_mem = get_photon_kv_stats(model, cache)
            st_mem["prefill_s"] = prefill_s
            st_mem["decode_ms_per_tok"] = decode_ms
            st_mem["decode_tok_per_s"] = 1000.0 / max(1e-6, decode_ms)
            st_mem["peak_alloc_mib"] = float(torch.cuda.max_memory_allocated(device) / 1048576.0)
            results[str(ctx_len)] = st_mem
            del cache
        except torch.OutOfMemoryError as exc:
            results[str(ctx_len)] = {"oom": True, "error": str(exc).split("\n")[0]}
        gc.collect()
        torch.cuda.empty_cache()

    return results


def main() -> None:
    from PIL import Image
    from safetensors.torch import save_file
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=str, default=DEFAULT_SNAPSHOT)
    p.add_argument("--ckpt", type=Path, default=PKG_ROOT / "checkpoints" / "photon_v3_best.safetensors")
    p.add_argument("--export-dir", type=Path, default=Path("/home/chenco_adm/models/LFM3-Omni-2B-PHOTON-v3"))
    p.add_argument("--out-json", type=Path, default=PKG_ROOT / "results" / "eval_photon_v3.json")
    args = p.parse_args()

    device = torch.device("cuda:0")
    print(f"Evaluating PHOTON-KV v3 on {torch.cuda.get_device_name(0)}...", flush=True)

    processor = AutoProcessor.from_pretrained(args.snapshot, trust_remote_code=True, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float16
    ).to(device)
    model.eval()

    raw_corpus = _load_real_corpus_tokens(args.snapshot, processor.tokenizer, needed=140000)
    corpus_ids = filter_placeholder_tokens(raw_corpus)
    assert len(corpus_ids) >= 131200, f"Need >= 131200 filtered tokens, got {len(corpus_ids)}"

    ref_text: Dict[int, Dict[str, torch.Tensor]] = {}
    ref_omni: Dict[str, Any] = {}
    results: Dict[str, Any] = {"device": torch.cuda.get_device_name(0), "arms": {}}

    # 1. Stock baseline reference (4K-32K text + Omni + 4K-64K perf)
    stock_cfg = PhotonLfm3Config(mode="stock")
    convert_model_in_place(model, stock_cfg)
    for ctx_len in (4096, 8192, 16384, 32768):
        p_ids = torch.tensor([corpus_ids[:ctx_len]], dtype=torch.long, device=device)
        c_ids = torch.tensor([corpus_ids[ctx_len : ctx_len + 64]], dtype=torch.long, device=device)
        lt, _ = _teacher_forced_logits(model, {"input_ids": p_ids}, c_ids, device)
        ref_text[ctx_len] = {"logits": lt}
    eval_omni_modalities(model, processor, args.snapshot, corpus_ids, device, ref_omni, is_stock=True)
    results["arms"]["A0_stock"] = {
        "perf": eval_perf_and_memory_extended(
            model, corpus_ids, stock_cfg, device, contexts=(4096, 8192, 16384, 32768, 65536)
        )
    }

    # 2. Trained PHOTON-v3 student
    student_cfg = build_photon_v3_config()
    convert_model_in_place(model, student_cfg)
    load_photon_adapters(model, args.ckpt)
    model.eval()

    text_res: Dict[str, Any] = {}
    for ctx_len in (4096, 8192, 16384, 32768):
        p_ids = torch.tensor([corpus_ids[:ctx_len]], dtype=torch.long, device=device)
        c_ids = torch.tensor([corpus_ids[ctx_len : ctx_len + 64]], dtype=torch.long, device=device)
        ls, meta_s = _teacher_forced_logits(model, {"input_ids": p_ids}, c_ids, device)
        tm = _logit_metrics(ls, ref_text[ctx_len]["logits"], c_ids)
        text_res[str(ctx_len)] = {
            **tm,
            "mean_chunk_len": meta_s["stats"].get("mean_chunk_len", 1.0),
            "outlier_frac": meta_s["stats"].get("outlier_frac", 0.0),
        }

    niah_res = eval_chunked_niah(
        model,
        processor.tokenizer,
        corpus_ids,
        student_cfg,
        device,
        lengths=(4096, 8192, 16384, 32768, 65536),
    )
    omni_res = eval_omni_modalities(model, processor, args.snapshot, corpus_ids, device, ref_omni, is_stock=False)
    perf_res = eval_perf_and_memory_extended(
        model,
        corpus_ids,
        student_cfg,
        device,
        contexts=(4096, 8192, 16384, 32768, 65536, 131072),
        chunk_size=student_cfg.prefill_chunk_size,
    )

    results["arms"]["PhotonV3"] = {
        "config": student_cfg.to_dict(),
        "text": text_res,
        "niah": niah_res,
        "omni": omni_res,
        "perf": perf_res,
    }

    print(
        f"PhotonV3 | "
        f"4K KL={text_res['4096']['kl_nats']:.4f} ({text_res['4096']['top1_match']:.3f}) | "
        f"8K KL={text_res['8192']['kl_nats']:.4f} ({text_res['8192']['top1_match']:.3f}) | "
        f"16K KL={text_res['16384']['kl_nats']:.4f} ({text_res['16384']['top1_match']:.3f}) | "
        f"32K KL={text_res['32768']['kl_nats']:.4f} ({text_res['32768']['top1_match']:.3f}) | "
        f"NIAH(4K-64K)={niah_res['overall_recall']*100:.1f}% | "
        f"ImgKL={omni_res['image']['kl_nats']:.4f} VidKL={omni_res['video']['kl_nats']:.4f} "
        f"AudInKL={omni_res['audio_in']['kl_nats']:.4f} DepthKL={omni_res['audio_out']['depth_kl_nats']:.5f} | "
        f"32K KV={perf_res['32768']['gpu_mib']:.2f} MiB ({perf_res['32768']['gpu_compression_ratio']:.2f}x, "
        f"{perf_res['32768']['decode_ms_per_tok']:.2f} ms/tok) | "
        f"128K KV={perf_res['131072']['gpu_mib']:.2f} MiB ({perf_res['131072']['gpu_compression_ratio']:.2f}x, "
        f"{perf_res['131072']['decode_ms_per_tok']:.2f} ms/tok, peak={perf_res['131072']['peak_alloc_mib']:.0f} MiB)",
        flush=True,
    )

    # 3. Export merged HuggingFace checkpoint
    merge_lora_weights(model)
    export_cfg = PhotonLfm3Config(**{**student_cfg.to_dict(), "use_global_lora": False})
    convert_checkpoint(Path(args.snapshot), args.export_dir, export_cfg, copy_weights=False)

    ms_path = args.export_dir / "model.safetensors"
    if ms_path.is_symlink() or ms_path.exists():
        ms_path.unlink()
    hf_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    save_file(hf_state, str(ms_path))
    save_photon_adapters(model, args.export_dir / "photon_adapters.safetensors")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Verify standalone AutoModelForMultimodalLM.from_pretrained load + transparent chunked forward + omni smoke
    p2 = AutoProcessor.from_pretrained(str(args.export_dir), trust_remote_code=True, local_files_only=True)
    m2, load_info = AutoModelForMultimodalLM.from_pretrained(
        str(args.export_dir), trust_remote_code=True, local_files_only=True, dtype=torch.float16, output_loading_info=True
    )
    m2 = m2.to(device).eval()
    assert len(load_info["missing_keys"]) == 0, load_info["missing_keys"]
    assert len(load_info["unexpected_keys"]) == 0, load_info["unexpected_keys"]
    assert m2.photon_config.prefill_chunk_size == 8192
    assert m2.photon_config.local_window == 512

    # Transparent > prefill_chunk_size forward verification (16K sequence in one forward call!)
    p16 = torch.tensor([corpus_ids[:16384]], dtype=torch.long, device=device)
    c16 = torch.tensor([corpus_ids[16384 : 16384 + 64]], dtype=torch.long, device=device)
    with torch.no_grad():
        out16 = m2(input_ids=p16, use_cache=True, logits_to_keep=1)
        assert out16.logits.shape[-2] == 1
        assert out16.past_key_values.get_seq_length() == 16384
    ls_exp, _ = _teacher_forced_logits(m2, {"input_ids": p16}, c16, device)
    m16_exp = _logit_metrics(ls_exp, ref_text[16384]["logits"], c16)
    results["standalone_reload"] = {
        "missing_keys": len(load_info["missing_keys"]),
        "unexpected_keys": len(load_info["unexpected_keys"]),
        "transparent_16k_seq_len": int(out16.past_key_values.get_seq_length()),
        "post_merge_16k_kl": m16_exp["kl_nats"],
        "post_merge_16k_top1": m16_exp["top1_match"],
    }

    img = Image.open(args.export_dir / "assets" / "lfm3-omni-architecture-light.png").convert("RGB").resize((512, 512))
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Name the architecture in this diagram."}]}]
    pt = p2.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = p2(text=pt, images=img, return_tensors="pt").to(device)
    for k, v in list(inp.items()):
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            inp[k] = v.to(torch.float16)
    with torch.no_grad():
        out = m2.generate(**inp, generation_mode="text", max_new_tokens=20, do_sample=False, return_dict_in_generate=True)
    img_reply = p2.tokenizer.decode(out.sequences[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
    print("Standalone PhotonV3 Image:", repr(img_reply))

    sr = 16000
    t_ax = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    wav = 0.25 * np.sin(2.0 * np.pi * 440.0 * t_ax)
    msgs_a = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "Reply briefly in speech."}]}]
    pa = p2.apply_chat_template(msgs_a, tokenize=False, add_generation_prompt=True)
    inpa = p2(text=pa, audio=wav, sampling_rate=sr, return_tensors="pt").to(device)
    for k, v in list(inpa.items()):
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            inpa[k] = v.to(torch.float16)
    with torch.no_grad():
        outa = m2.generate(**inpa, generation_mode="audio", max_new_tokens=16, do_sample=False, audio_temperature=0.0, return_dict_in_generate=True)
    nf = int(outa.audio_lengths[0].item())
    assert nf > 0
    results["standalone_reload"]["image_reply"] = img_reply
    results["standalone_reload"]["audio_frames"] = nf

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(
        f"Standalone PhotonV3: transparent_16k_kl={m16_exp['kl_nats']:.4f}, "
        f"Audio-Out={nf} frames, missing_keys=0, unexpected_keys=0. EXPORT VERIFIED."
    )


if __name__ == "__main__":
    main()
