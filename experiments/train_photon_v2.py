#!/usr/bin/env python3
"""Train PHOTON-KV v2 (`flat_int4` fine + L1 BVH + learned chunker + global LoRA) via frozen-teacher distillation."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT.parent))

from lfm3_photon.modeling_lfm3_photon import (
    collect_path_a_trainable_params,
    convert_model_in_place,
    save_photon_adapters,
    set_photon_student_mode,
    set_photon_teacher_mode,
)
from lfm3_photon.test_photon_v2 import build_photon_v2_config
from lfm3_photon.train_path_a import (
    DEFAULT_CALIB,
    DEFAULT_SNAPSHOT,
    build_omni_anchors,
    compute_chunked_kl_and_hid_loss,
    evaluate_text8k_and_val,
    load_calib_pools,
    sample_niah_seq,
    sample_text_seq,
)


def main() -> None:
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=str, default=DEFAULT_SNAPSHOT)
    p.add_argument("--calib", type=str, default=DEFAULT_CALIB)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--chunker-lr", type=float, default=2e-4)
    p.add_argument("--lora-lr", type=float, default=1e-4)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--out-ckpt", type=Path, default=PKG_ROOT / "checkpoints" / "photon_v2_best.safetensors")
    p.add_argument("--out-log", type=Path, default=PKG_ROOT / "results" / "train_photon_v2.json")
    args = p.parse_args()

    device = torch.device("cuda:0")
    print(f"Training PHOTON-KV v2 on {torch.cuda.get_device_name(0)} (float16 base + fp32 adapters)...", flush=True)

    processor = AutoProcessor.from_pretrained(args.snapshot, trust_remote_code=True, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float16
    ).to(device)

    student_cfg = build_photon_v2_config()
    convert_model_in_place(model, student_cfg)
    chunker_params, lora_params = collect_path_a_trainable_params(model)
    model.model.language_model.gradient_checkpointing_enable()

    print(
        f"Trainable params: chunker={sum(x.numel() for x in chunker_params):,}, "
        f"lora={sum(x.numel() for x in lora_params):,}",
        flush=True,
    )

    train_docs, val_docs = load_calib_pools(args.calib, processor.tokenizer, max_samples=450, seq_len=args.seq_len)
    omni_anchors = build_omni_anchors(processor, args.snapshot, train_docs, device)
    print(f"Loaded {len(train_docs)} train docs, {len(val_docs)} val docs, {len(omni_anchors)} omni anchors.", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": chunker_params, "lr": args.chunker_lr, "weight_decay": 0.01},
            {"params": lora_params, "lr": args.lora_lr, "weight_decay": 0.01},
        ]
    )

    def _lr_mult(step: int) -> float:
        warm = min(30, max(4, args.steps // 10))
        if step < warm:
            return float(step + 1) / float(warm)
        prog = (step - warm) / float(max(1, args.steps - warm))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    rng = random.Random(2027)
    hist_split = student_cfg.sink_tokens + student_cfg.local_window
    best_val_kl = float("inf")
    history: List[Dict[str, Any]] = []

    val0 = evaluate_text8k_and_val(model, val_docs, student_cfg, device)
    print(f"[Step 000] val_kl={val0['val_kl']:.4f} val_top1={val0['val_top1']:.4f}", flush=True)
    history.append({"step": 0, **val0})
    best_val_kl = val0["val_kl"]
    save_photon_adapters(model, args.out_ckpt)

    t_start = time.perf_counter()
    for step in range(1, args.steps + 1):
        mult = _lr_mult(step - 1)
        opt.param_groups[0]["lr"] = args.chunker_lr * mult
        opt.param_groups[1]["lr"] = args.lora_lr * mult

        opt.zero_grad(set_to_none=True)
        step_metrics = {"loss": 0.0, "kl_hist": 0.0, "hid_cos": 0.0}

        for micro in range(args.grad_accum):
            u = rng.random()
            if ((step * args.grad_accum + micro) % 20 == 0) and omni_anchors:
                batch_kwargs = omni_anchors[(step + micro) % len(omni_anchors)]
                ce_w = 0.0
                inp_ids = None
            elif u < 0.18:
                inp_ids = sample_niah_seq(train_docs, processor.tokenizer, args.seq_len, rng).to(device)
                batch_kwargs = {"input_ids": inp_ids}
                ce_w = 0.25
            else:
                inp_ids = sample_text_seq(train_docs, args.seq_len, rng).to(device)
                batch_kwargs = {"input_ids": inp_ids}
                ce_w = 0.10

            set_photon_teacher_mode(model)
            model.eval()
            with torch.no_grad():
                h_teacher = model.model(**batch_kwargs, use_cache=False).last_hidden_state.detach()

            set_photon_student_mode(model, student_cfg)
            model.train()
            h_student = model.model(**batch_kwargs, use_cache=False).last_hidden_state

            loss, m = compute_chunked_kl_and_hid_loss(
                model, h_student, h_teacher, inp_ids, hist_split=hist_split, ce_weight=ce_w
            )
            (loss / float(args.grad_accum)).backward()

            step_metrics["loss"] += float(loss.item()) / float(args.grad_accum)
            step_metrics["kl_hist"] += m["kl_hist"] / float(args.grad_accum)
            step_metrics["hid_cos"] += m["hid_cos"] / float(args.grad_accum)

        gn = float(torch.nn.utils.clip_grad_norm_(chunker_params + lora_params, 1.0).item())
        if math.isfinite(gn) and math.isfinite(step_metrics["loss"]):
            opt.step()
        else:
            print(f"[WARN] Non-finite grad/loss at step {step}: gn={gn}, loss={step_metrics['loss']}", flush=True)
            opt.zero_grad(set_to_none=True)

        if step % 10 == 0 or step == 1:
            elapsed = time.perf_counter() - t_start
            print(
                f"[Step {step:03d}/{args.steps}] loss={step_metrics['loss']:.4f} "
                f"kl_hist={step_metrics['kl_hist']:.4f} hid_cos={step_metrics['hid_cos']:.4f} "
                f"gn={gn:.3f} lr={opt.param_groups[0]['lr']:.2e} ({elapsed:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            val_m = evaluate_text8k_and_val(model, val_docs, student_cfg, device)
            entry = {"step": step, **step_metrics, **val_m, "elapsed_s": time.perf_counter() - t_start}
            history.append(entry)
            print(
                f"  >>> EVAL Step {step:03d}: val_kl={val_m['val_kl']:.4f} val_top1={val_m['val_top1']:.4f}",
                flush=True,
            )
            if val_m["val_kl"] < best_val_kl:
                best_val_kl = val_m["val_kl"]
                save_photon_adapters(model, args.out_ckpt)
                print(f"  >>> Saved new best PHOTON-v2 checkpoint ({best_val_kl:.4f}) -> {args.out_ckpt}", flush=True)

    args.out_log.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_log, "w", encoding="utf-8") as f:
        json.dump({"config": student_cfg.to_dict(), "best_val_kl": best_val_kl, "history": history}, f, indent=2)
    print(f"PHOTON-v2 training complete. Best val_kl={best_val_kl:.4f}. Log saved to {args.out_log}")


if __name__ == "__main__":
    main()
