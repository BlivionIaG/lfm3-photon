#!/usr/bin/env python3
"""PHOTON-KV v4 Max-Context Precision evaluation (4K-128K unique text, NIAH, Omni) and HF export."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT.parent))
sys.path.insert(0, str(PKG_ROOT))

from lfm3_photon.convert_lfm3_to_photon import convert_checkpoint
from lfm3_photon.eval_photon_v3_and_export import eval_chunked_niah
from lfm3_photon.modeling_lfm3_photon import convert_model_in_place, get_photon_kv_stats
from lfm3_photon.photon_config import PhotonLfm3Config
from lfm3_photon.photon_kv import (
    PhotonHierarchicalLayer,
    _effective_top_k_drill,
    compute_forced_boundaries,
)
from lfm3_photon.screen_photon_omni import (
    DEFAULT_SNAPSHOT,
    _logit_metrics,
    eval_omni_modalities,
)
from lfm3_photon.test_photon_v3 import PLACEHOLDER_BAD_IDS, build_photon_v3_config
from lfm3_photon.train_path_a import DEFAULT_CALIB


def build_photon_v4_config() -> PhotonLfm3Config:
    return PhotonLfm3Config(
        mode="vektor2_outlier_bvh",
        chunk_size_l1=6,
        max_chunk_len=10,
        use_l2_hierarchy=False,
        top_k_drill=64,
        adaptive_drill_frac=0.04,
        top_k_drill_max=1024,
        sink_tokens=16,
        local_window=2048,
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
        prefill_mode="exact_dequant",
        prefill_chunk_size=8192,
        use_learned_chunker=False,
        use_global_lora=False,
        salience_outlier_frac=0.02,
    )


def test_reconstruct_past_kv() -> None:
    torch.manual_seed(7)
    bsz, h_kv, prev_len, d = 1, 4, 2500, 128
    k = torch.randn(bsz, h_kv, prev_len, d, dtype=torch.float16)
    v = torch.randn(bsz, h_kv, prev_len, d, dtype=torch.float16)

    for fine_storage in ("flat_int4", "padded_fp16"):
        cfg_d = build_photon_v4_config().to_dict()
        cfg_d["fine_storage"] = fine_storage
        cfg = PhotonLfm3Config(**cfg_d)
        layer = PhotonHierarchicalLayer(cfg, layer_idx=2)
        layer.ingest(k[:, :, :1500, :], v[:, :, :1500, :])
        layer.ingest(k[:, :, 1500:, :], v[:, :, 1500:, :])
        assert layer.get_seq_length() == prev_len
        kp, vp = layer.reconstruct_past_kv(torch.float16)
        assert kp is not None and vp is not None
        assert kp.shape == (bsz, h_kv, prev_len, d), f"{fine_storage} kp shape mismatch: {kp.shape}"
        assert vp.shape == (bsz, h_kv, prev_len, d), f"{fine_storage} vp shape mismatch: {vp.shape}"
        assert kp.dtype == torch.float16 and vp.dtype == torch.float16
        assert torch.isfinite(kp).all() and torch.isfinite(vp).all()
    print(f"[PASS] Unit Test 1 reconstruct_past_kv exact shape ({bsz}, {h_kv}, {prev_len}, {d}) for flat_int4 & padded_fp16")


def test_v4_adaptive_drill() -> None:
    cfg = build_photon_v4_config()
    k4 = _effective_top_k_drill(cfg, 600)
    k32 = _effective_top_k_drill(cfg, 7000)
    k128 = _effective_top_k_drill(cfg, 25600)
    assert k4 == 64, f"Expected k4=64, got {k4}"
    assert k32 == 280, f"Expected k32=280, got {k32}"
    assert k128 == 1024, f"Expected k128=1024, got {k128}"
    print(f"[PASS] Unit Test 2 v4 Adaptive Drill Schedule: 4K->{k4}, 32K->{k32}, 128K->{k128}")


def load_unique_calib_tokens(calib_path: str, tokenizer, start_idx: int = 130000, count: int = 128000) -> List[int]:
    toks: List[int] = []
    need = start_idx + count
    with open(calib_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            txt = "".join(
                f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n"
                for m in obj.get("messages", [])
                if isinstance(m.get("content"), str)
            )
            if not txt:
                continue
            ids = [t for t in tokenizer.encode(txt[:120000], add_special_tokens=False) if t not in PLACEHOLDER_BAD_IDS]
            toks.extend(ids)
            if len(toks) >= need:
                break
    out = toks[start_idx : start_idx + count]
    assert len(out) == count, f"Expected {count} unique tokens after {start_idx}, got {len(out)}"
    return out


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
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    cache = DynamicCache(config=model.config.text_config)
    t0 = time.perf_counter()
    mask_dict = {"full_attention": None, "sliding_attention": None, "conv": None} if use_pb else None
    with torch.no_grad():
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
        torch.cuda.synchronize(device)
        dec_ms = (time.perf_counter() - t1) * 1000.0 / float(cont_len - 1)

    st_mem = get_photon_kv_stats(model, cache)
    st_mem["prefill_s"] = prefill_s
    st_mem["decode_ms_per_tok"] = dec_ms
    st_mem["decode_tok_per_s"] = 1000.0 / max(1e-6, dec_ms)
    st_mem["peak_alloc_mib"] = float(torch.cuda.max_memory_allocated(device) / 1048576.0)
    logits = torch.cat(logits_list, dim=1)
    del cache
    gc.collect()
    torch.cuda.empty_cache()
    return logits, c_ids.cpu(), st_mem


def main() -> None:
    from PIL import Image
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=str, default=DEFAULT_SNAPSHOT)
    p.add_argument("--calib", type=str, default=DEFAULT_CALIB)
    p.add_argument("--export-dir", type=Path, default=Path("/home/chenco_adm/models/LFM3-Omni-2B-PHOTON-v4"))
    p.add_argument("--out-json", type=Path, default=PKG_ROOT / "results" / "eval_photon_v4_maxctx.json")
    args = p.parse_args()

    test_reconstruct_past_kv()
    test_v4_adaptive_drill()

    device = torch.device("cuda:0")
    print(f"Evaluating PHOTON-KV v4 (Max-Context Precision) on {torch.cuda.get_device_name(0)}...", flush=True)

    processor = AutoProcessor.from_pretrained(args.snapshot, trust_remote_code=True, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float16
    ).to(device)
    model.eval()

    corpus = load_unique_calib_tokens(args.calib, processor.tokenizer, start_idx=130000, count=128000)
    print(f"Loaded {len(corpus)} 100% unique non-repeating tokens from {args.calib}.", flush=True)

    lengths = (4096, 16384, 32768, 65536, 128000)
    cont_len = 256
    results: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "calib_source": args.calib,
        "unique_tokens": len(corpus),
        "cont_len": cont_len,
        "arms": {},
    }

    # 1. Stock baseline across 4K-128K + Omni reference
    stock_cfg = PhotonLfm3Config(mode="stock")
    ref_text: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    stock_ctx: Dict[str, Any] = {}
    for total_len in lengths:
        lt, c_ids, st = eval_unique_context(model, corpus, stock_cfg, device, total_len, cont_len=cont_len)
        ref_text[total_len] = (lt, c_ids)
        m0 = _logit_metrics(lt, lt, c_ids)
        stock_ctx[str(total_len)] = {**m0, **st}
        print(
            f"Stock    @{total_len:6d} | ppl={m0['ppl']:.2f} | pre={st['prefill_s']:.1f}s "
            f"dec={st['decode_ms_per_tok']:.2f}ms/tok ({st['decode_tok_per_s']:.1f}t/s) | peak={st['peak_alloc_mib']:.0f}MiB",
            flush=True,
        )
    ref_omni: Dict[str, Any] = {}
    eval_omni_modalities(model, processor, args.snapshot, corpus, device, ref_omni, is_stock=True)
    results["arms"]["A0_stock"] = {"unique_contexts": stock_ctx}

    # 2. PHOTON-KV v3 vs PHOTON-KV v4 on identical 4K-128K unique slices
    v3_cfg = build_photon_v3_config()
    v4_cfg = build_photon_v4_config()
    for arm_name, cfg in (("PhotonV3", v3_cfg), ("PhotonV4", v4_cfg)):
        arm_ctx: Dict[str, Any] = {}
        for total_len in lengths:
            ls, c_ids, st = eval_unique_context(model, corpus, cfg, device, total_len, cont_len=cont_len)
            lt_ref, _ = ref_text[total_len]
            m = _logit_metrics(ls, lt_ref, c_ids)
            arm_ctx[str(total_len)] = {**m, **st}
            print(
                f"{arm_name:8s} @{total_len:6d} | KL={m['kl_nats']:.4f} top1={m['top1_match']:.3f} ppl={m['ppl']:.2f} | "
                f"KV={st['gpu_mib']:.1f}MiB({st['gpu_compression_ratio']:.2f}x) cpu={st['fine_cpu_mib']:.1f} "
                f"pre={st['prefill_s']:.1f}s dec={st['decode_ms_per_tok']:.2f}ms/tok ({st['decode_tok_per_s']:.1f}t/s) "
                f"peak={st['peak_alloc_mib']:.0f}MiB",
                flush=True,
            )
        results["arms"][arm_name] = {"config": cfg.to_dict(), "unique_contexts": arm_ctx}

    # 3. PHOTON-KV v4 Unique-Haystack NIAH (32K, 64K, 128K) + Full Omni
    convert_model_in_place(model, v4_cfg)
    model.eval()
    niah_res = eval_chunked_niah(
        model,
        processor.tokenizer,
        corpus,
        v4_cfg,
        device,
        lengths=(32768, 65536, 127500),
    )
    results["arms"]["PhotonV4"]["niah"] = niah_res
    print(f"PhotonV4 Unique NIAH (32K/64K/128K): {niah_res['overall_recall']*100:.1f}% ({niah_res['total_hits']}/{niah_res['total_probes']})", flush=True)

    omni_res = eval_omni_modalities(model, processor, args.snapshot, corpus, device, ref_omni, is_stock=False)
    results["arms"]["PhotonV4"]["omni"] = omni_res
    print(
        f"PhotonV4 Omni | ImgKL={omni_res['image']['kl_nats']:.4f} VidKL={omni_res['video']['kl_nats']:.4f} "
        f"AudInKL={omni_res['audio_in']['kl_nats']:.4f} DepthKL={omni_res['audio_out']['depth_kl_nats']:.5f}",
        flush=True,
    )

    # 4. Standalone HF export (/home/chenco_adm/models/LFM3-Omni-2B-PHOTON-v4) + reload verification
    convert_checkpoint(Path(args.snapshot), args.export_dir, v4_cfg, copy_weights=False)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    p2 = AutoProcessor.from_pretrained(str(args.export_dir), trust_remote_code=True, local_files_only=True)
    m2, load_info = AutoModelForMultimodalLM.from_pretrained(
        str(args.export_dir),
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.float16,
        output_loading_info=True,
    )
    m2 = m2.to(device).eval()
    assert len(load_info["missing_keys"]) == 0, load_info["missing_keys"]
    assert len(load_info["unexpected_keys"]) == 0, load_info["unexpected_keys"]
    assert m2.photon_config.prefill_mode == "exact_dequant"
    assert m2.photon_config.local_window == 2048
    assert m2.photon_config.top_k_drill_max == 1024

    # Transparent single-call > prefill_chunk_size forward (16,128 tokens -> auto-chunks at 8,192)
    ctx16 = 16384 - cont_len
    p16 = torch.tensor([corpus[:ctx16]], dtype=torch.long, device=device)
    c16 = torch.tensor([corpus[ctx16 : ctx16 + cont_len]], dtype=torch.long, device=device)
    with torch.no_grad():
        out16 = m2(input_ids=p16, use_cache=True, logits_to_keep=1)
        assert out16.logits.shape[-2] == 1
        assert out16.past_key_values.get_seq_length() == ctx16
        cache16 = out16.past_key_values
        logits16 = [out16.logits.float().cpu()]
        for d in range(cont_len - 1):
            tok = c16[:, d : d + 1]
            pos = torch.tensor([[ctx16 + d]], dtype=torch.long, device=device)
            lo = m2(input_ids=tok, position_ids=pos, past_key_values=cache16, use_cache=True, logits_to_keep=1)
            logits16.append(lo.logits.float().cpu())
    lt16_ref, _ = ref_text[16384]
    m16_t = _logit_metrics(torch.cat(logits16, dim=1), lt16_ref, c16.cpu())
    assert m16_t["kl_nats"] < 0.015, f"Transparent 16K KL {m16_t['kl_nats']:.4f} >= 0.015"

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

    results["standalone_reload"] = {
        "export_dir": str(args.export_dir),
        "missing_keys": len(load_info["missing_keys"]),
        "unexpected_keys": len(load_info["unexpected_keys"]),
        "transparent_16k_seq_len": int(out16.past_key_values.get_seq_length()),
        "transparent_16k_kl": float(m16_t["kl_nats"]),
        "transparent_16k_top1": float(m16_t["top1_match"]),
        "image_reply": img_reply,
        "audio_frames": nf,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(
        f"Standalone PhotonV4: transparent_16k_kl={m16_t['kl_nats']:.4f} (top1={m16_t['top1_match']:.3f}), "
        f"Image={img_reply!r}, Audio-Out={nf} frames, missing=0, unexpected=0. EXPORT VERIFIED."
    )


if __name__ == "__main__":
    main()
