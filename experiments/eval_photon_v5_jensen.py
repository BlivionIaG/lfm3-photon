#!/usr/bin/env python3
"""PHOTON-KV v5 evaluation (UINT8 AABB + GQA prob-sum drill + 16-band logcosh Jensen) & HF export."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT.parent))
sys.path.insert(0, str(PKG_ROOT))

from lfm3_photon.convert_lfm3_to_photon import convert_checkpoint
from lfm3_photon.eval_photon_v3_and_export import eval_chunked_niah
from lfm3_photon.eval_photon_v4_maxctx import (
    build_photon_v4_config,
    eval_unique_context,
    load_unique_calib_tokens,
)
from lfm3_photon.modeling_lfm3_photon import convert_model_in_place
from lfm3_photon.photon_config import PhotonLfm3Config
from lfm3_photon.photon_kv import (
    PhotonHierarchicalLayer,
    _hierarchical_attn_per_query,
    _hierarchical_attn_q1,
)
from lfm3_photon.screen_photon_omni import (
    DEFAULT_SNAPSHOT,
    _logit_metrics,
    eval_omni_modalities,
)
from lfm3_photon.train_path_a import DEFAULT_CALIB


def build_photon_v5_config() -> PhotonLfm3Config:
    d = build_photon_v4_config().to_dict()
    d.update(
        bvh_box_mode="aabb_u8",
        bvh_radius_beta=0.30,
        drill_agg_mode="gqa_prob_sum",
        jensen_var_alpha=0.50,
    )
    return PhotonLfm3Config(**d)


def test_v5_aabb_and_jensen_unit() -> None:
    torch.manual_seed(17)
    bsz, h_kv, g_rep, prev_len, d = 1, 4, 4, 2500, 128
    v5_cfg = build_photon_v5_config()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    short_layer = PhotonHierarchicalLayer(v5_cfg, layer_idx=2)
    short_layer.ingest(torch.randn(bsz, h_kv, 64, d, dtype=torch.float32, device=dev), torch.randn(bsz, h_kv, 64, d, dtype=torch.float32, device=dev))
    _ = short_layer.vram_bytes()
    layer = PhotonHierarchicalLayer(v5_cfg, layer_idx=2)
    k = torch.randn(bsz, h_kv, prev_len, d, dtype=torch.float32, device=dev)
    v = torch.randn(bsz, h_kv, prev_len, d, dtype=torch.float32, device=dev)
    layer.ingest(k[:, :, :1500, :], v[:, :, :1500, :])
    layer.ingest(k[:, :, 1500:, :], v[:, :, 1500:, :])

    assert layer.k_l1 is not None
    m1 = int(layer.k_l1.shape[2])
    assert m1 > 0
    assert layer.k_rad_u8 is not None and layer.k_rad_u8.shape == (bsz, h_kv, m1, d)
    assert layer.k_rad_u8.dtype == torch.uint8
    assert layer.k_rad_s is not None and layer.k_rad_s.shape == (bsz, h_kv, m1, 1)
    assert layer.k_rad_s.dtype == torch.float16 and (layer.k_rad_s >= 0).all() and torch.isfinite(layer.k_rad_s).all()
    assert layer.var_b16_l1 is not None and layer.var_b16_l1.shape == (bsz, h_kv, m1, 16)
    assert layer.var_b16_l1.dtype == torch.float16 and (layer.var_b16_l1 >= 0).all() and torch.isfinite(layer.var_b16_l1).all()

    kp, vp = layer.reconstruct_past_kv(torch.float16)
    assert kp is not None and vp is not None
    assert kp.shape == (bsz, h_kv, prev_len, d) and vp.shape == (bsz, h_kv, prev_len, d)

    vb = layer.vram_bytes()
    extra = (
        layer.k_rad_u8.numel() * layer.k_rad_u8.element_size()
        + layer.k_rad_s.numel() * layer.k_rad_s.element_size()
        + layer.var_b16_l1.numel() * layer.var_b16_l1.element_size()
    )
    if dev.type == "cuda":
        assert vb["l1_coarse"] >= extra

    # Parity between fast q1 path and general per-query path at Q=1
    q_grp = torch.randn(bsz, h_kv, g_rep, 1, d, dtype=torch.float32, device=dev)
    scaling = d ** -0.5
    out_q1 = _hierarchical_attn_q1(q_grp, layer, scaling)
    out_pq = _hierarchical_attn_per_query(q_grp, layer, scaling, local_causal_q_offset=None)
    diff = float((out_q1 - out_pq).abs().max().item())
    assert diff < 1e-4, f"_hierarchical_attn_q1 vs _per_query mismatch: {diff:.3e}"
    print(
        f"[PASS] v5 Unit Test: m1={m1}, k_rad_u8={tuple(layer.k_rad_u8.shape)}, "
        f"var_b16={tuple(layer.var_b16_l1.shape)}, q1/pq max_diff={diff:.2e}"
    )


def main() -> None:
    from PIL import Image
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=str, default=DEFAULT_SNAPSHOT)
    p.add_argument("--calib", type=str, default=DEFAULT_CALIB)
    p.add_argument("--export-dir", type=Path, default=Path("/home/chenco_adm/models/LFM3-Omni-2B-PHOTON-v5"))
    p.add_argument("--out-json", type=Path, default=PKG_ROOT / "results" / "eval_photon_v5_jensen.json")
    args = p.parse_args()

    test_v5_aabb_and_jensen_unit()

    device = torch.device("cuda:0")
    print(f"Evaluating PHOTON-KV v5 (UINT8 AABB + GQA prob-sum + 16-band Jensen) on {torch.cuda.get_device_name(0)}...", flush=True)

    processor = AutoProcessor.from_pretrained(args.snapshot, trust_remote_code=True, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float16
    ).to(device)
    model.eval()

    corpus = load_unique_calib_tokens(args.calib, processor.tokenizer, start_idx=130000, count=128000)
    lengths = (4096, 16384, 32768, 65536, 128000)
    cont_len = 256
    results: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "calib_source": args.calib,
        "unique_tokens": len(corpus),
        "cont_len": cont_len,
        "arms": {},
    }

    # 1. Stock baseline across 4K-128K + Omni ref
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

    # 2. PHOTON-KV v4 vs PHOTON-KV v5 on identical 4K-128K unique text
    v4_cfg = build_photon_v4_config()
    v5_cfg = build_photon_v5_config()
    for arm_name, cfg in (("PhotonV4", v4_cfg), ("PhotonV5", v5_cfg)):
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

    # 3. PHOTON-KV v5 Unique-Haystack NIAH (32K, 64K, 128K) + Full Omni
    convert_model_in_place(model, v5_cfg)
    model.eval()
    niah_res = eval_chunked_niah(
        model,
        processor.tokenizer,
        corpus,
        v5_cfg,
        device,
        lengths=(32768, 65536, 127500),
    )
    results["arms"]["PhotonV5"]["niah"] = niah_res
    print(f"PhotonV5 Unique NIAH (32K/64K/128K): {niah_res['overall_recall']*100:.1f}% ({niah_res['total_hits']}/{niah_res['total_probes']})", flush=True)

    omni_res = eval_omni_modalities(model, processor, args.snapshot, corpus, device, ref_omni, is_stock=False)
    results["arms"]["PhotonV5"]["omni"] = omni_res
    print(
        f"PhotonV5 Omni | ImgKL={omni_res['image']['kl_nats']:.4f} VidKL={omni_res['video']['kl_nats']:.4f} "
        f"AudInKL={omni_res['audio_in']['kl_nats']:.4f} DepthKL={omni_res['audio_out']['depth_kl_nats']:.5f}",
        flush=True,
    )

    # 4. Standalone HF export (/home/chenco_adm/models/LFM3-Omni-2B-PHOTON-v5) + reload verification
    convert_checkpoint(Path(args.snapshot), args.export_dir, v5_cfg, copy_weights=False)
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
    assert m2.photon_config.bvh_box_mode == "aabb_u8"
    assert m2.photon_config.drill_agg_mode == "gqa_prob_sum"
    assert abs(float(m2.photon_config.jensen_var_alpha) - 0.5) < 1e-6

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
    assert m16_t["kl_nats"] < 0.010, f"Transparent 16K KL {m16_t['kl_nats']:.4f} >= 0.010"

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
        f"Standalone PhotonV5: transparent_16k_kl={m16_t['kl_nats']:.4f} (top1={m16_t['top1_match']:.3f}), "
        f"Image={img_reply!r}, Audio-Out={nf} frames, missing=0, unexpected=0. EXPORT VERIFIED."
    )


if __name__ == "__main__":
    main()
