#!/usr/bin/env python3
"""Evaluate trained Path A (fine-free pure-coarse PHOTON-KV) and export HF checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT.parent))

from lfm3_photon.convert_lfm3_to_photon import convert_checkpoint
from lfm3_photon.modeling_lfm3_photon import (
    convert_model_in_place,
    load_photon_adapters,
    merge_lora_weights,
    save_photon_adapters,
)
from lfm3_photon.photon_config import PhotonLfm3Config
from lfm3_photon.screen_photon_omni import (
    DEFAULT_SNAPSHOT,
    _load_real_corpus_tokens,
    _logit_metrics,
    _teacher_forced_logits,
    eval_niah,
    eval_omni_modalities,
    eval_perf_and_memory,
)
from lfm3_photon.train_path_a import build_path_a_config


def main() -> None:
    from PIL import Image
    from safetensors.torch import save_file
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=str, default=DEFAULT_SNAPSHOT)
    p.add_argument("--ckpt", type=Path, default=PKG_ROOT / "checkpoints" / "path_a_best.safetensors")
    p.add_argument("--export-dir", type=Path, default=Path("/home/chenco_adm/models/LFM3-Omni-2B-PHOTON-PathA"))
    p.add_argument("--out-json", type=Path, default=PKG_ROOT / "results" / "eval_path_a.json")
    args = p.parse_args()

    device = torch.device("cuda:0")
    print(f"Evaluating Path A on {torch.cuda.get_device_name(0)}...", flush=True)

    processor = AutoProcessor.from_pretrained(args.snapshot, trust_remote_code=True, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float16
    ).to(device)
    model.eval()

    corpus_ids = _load_real_corpus_tokens(args.snapshot, processor.tokenizer, needed=36000)
    ref_text: Dict[int, Dict[str, torch.Tensor]] = {}
    ref_omni: Dict[str, Any] = {}
    results: Dict[str, Any] = {"device": torch.cuda.get_device_name(0), "arms": {}}

    # 1. Stock baseline reference
    stock_cfg = PhotonLfm3Config(mode="stock")
    convert_model_in_place(model, stock_cfg)
    for ctx_len in (4096, 8192):
        p_ids = torch.tensor([corpus_ids[:ctx_len]], dtype=torch.long, device=device)
        c_ids = torch.tensor([corpus_ids[ctx_len : ctx_len + 64]], dtype=torch.long, device=device)
        lt, _ = _teacher_forced_logits(model, {"input_ids": p_ids}, c_ids, device)
        ref_text[ctx_len] = {"logits": lt}
    eval_omni_modalities(model, processor, args.snapshot, corpus_ids, device, ref_omni, is_stock=True)
    results["arms"]["A0_stock"] = {
        "perf": eval_perf_and_memory(model, corpus_ids, device, stock_cfg, contexts=(4096, 8192, 16384, 32768))
    }

    # 2. Trained Path A student (fine-free pure-coarse)
    student_cfg = build_path_a_config()
    convert_model_in_place(model, student_cfg)
    load_photon_adapters(model, args.ckpt)
    model.eval()

    text_res: Dict[str, Any] = {}
    for ctx_len in (4096, 8192):
        p_ids = torch.tensor([corpus_ids[:ctx_len]], dtype=torch.long, device=device)
        c_ids = torch.tensor([corpus_ids[ctx_len : ctx_len + 64]], dtype=torch.long, device=device)
        ls, meta_s = _teacher_forced_logits(model, {"input_ids": p_ids}, c_ids, device)
        tm = _logit_metrics(ls, ref_text[ctx_len]["logits"], c_ids)
        text_res[str(ctx_len)] = {
            **tm,
            "mean_chunk_len": meta_s["stats"].get("mean_chunk_len", 1.0),
            "outlier_frac": meta_s["stats"].get("outlier_frac", 0.0),
        }

    niah_res = eval_niah(model, processor.tokenizer, corpus_ids, device, lengths=(4096, 8192, 16384))
    omni_res = eval_omni_modalities(model, processor, args.snapshot, corpus_ids, device, ref_omni, is_stock=False)
    perf_res = eval_perf_and_memory(model, corpus_ids, device, student_cfg, contexts=(4096, 8192, 16384, 32768))

    results["arms"]["PathA_trained_coarse"] = {
        "config": student_cfg.to_dict(),
        "text": text_res,
        "niah": niah_res,
        "omni": omni_res,
        "perf": perf_res,
    }

    print(
        f"PathA_trained_coarse | "
        f"Text4K KL={text_res['4096']['kl_nats']:.4f} top1={text_res['4096']['top1_match']:.3f} | "
        f"Text8K KL={text_res['8192']['kl_nats']:.4f} top1={text_res['8192']['top1_match']:.3f} | "
        f"NIAH={niah_res['overall_recall']*100:.1f}% | "
        f"ImgKL={omni_res['image']['kl_nats']:.4f} AudInKL={omni_res['audio_in']['kl_nats']:.4f} "
        f"DepthKL={omni_res['audio_out']['depth_kl_nats']:.5f} | "
        f"32K KV={perf_res['32768']['gpu_mib']:.2f} MiB ({perf_res['32768']['gpu_compression_ratio']:.2f}x, "
        f"{perf_res['32768']['decode_ms_per_tok']:.2f} ms/tok)",
        flush=True,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # 3. Export merged HuggingFace checkpoint
    merge_lora_weights(model)
    export_cfg = PhotonLfm3Config(**{**student_cfg.to_dict(), "use_global_lora": False})
    convert_checkpoint(Path(args.snapshot), args.export_dir, export_cfg, copy_weights=False)

    # Save merged model weights cleanly (replacing symlinked model.safetensors)
    ms_path = args.export_dir / "model.safetensors"
    if ms_path.is_symlink() or ms_path.exists():
        ms_path.unlink()
    # Save state dict with original HF keys (filtering out learned_chunker)
    hf_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    save_file(hf_state, str(ms_path))
    save_photon_adapters(model, args.export_dir / "photon_adapters.safetensors")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Verify standalone AutoModelForMultimodalLM.from_pretrained load + full omni smoke
    p2 = AutoProcessor.from_pretrained(str(args.export_dir), trust_remote_code=True, local_files_only=True)
    m2, load_info = AutoModelForMultimodalLM.from_pretrained(
        str(args.export_dir), trust_remote_code=True, local_files_only=True, dtype=torch.float16, output_loading_info=True
    )
    m2 = m2.to(device).eval()
    assert len(load_info["missing_keys"]) == 0, load_info["missing_keys"]
    assert len(load_info["unexpected_keys"]) == 0, load_info["unexpected_keys"]
    assert m2.photon_config.top_k_drill == 0 and m2.photon_config.drop_fine_archive

    img = Image.open(args.export_dir / "assets" / "lfm3-omni-architecture-light.png").convert("RGB").resize((512, 512))
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Name the architecture in this diagram."}]}]
    pt = p2.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = p2(text=pt, images=img, return_tensors="pt").to(device)
    for k, v in list(inp.items()):
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            inp[k] = v.to(torch.float16)
    with torch.no_grad():
        out = m2.generate(**inp, generation_mode="text", max_new_tokens=20, do_sample=False, return_dict_in_generate=True)
    print("Standalone PathA Image:", repr(p2.tokenizer.decode(out.sequences[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)))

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
    print(f"Standalone PathA Audio-Out: {nf} frames, missing_keys=0, unexpected_keys=0. EXPORT VERIFIED.")


if __name__ == "__main__":
    main()
