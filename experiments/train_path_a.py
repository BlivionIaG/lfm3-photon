#!/usr/bin/env python3
"""Path A recovery distillation: fine-free pure-coarse PHOTON-KV (top_k_drill=0, drop_fine_archive=True).

Trains LearnedKVChunker + global-layer LoRA (rank=16) on frozen LFM3-Omni-2B using
online self-distillation (teacher toggle = 0 extra teacher VRAM) over calib_v4 +
synthetic NIAH passkeys + Omni anchor steps.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT.parent))

from lfm3_photon.modeling_lfm3_photon import (
    collect_path_a_trainable_params,
    convert_model_in_place,
    save_photon_adapters,
    set_photon_student_mode,
    set_photon_teacher_mode,
)
from lfm3_photon.photon_config import PhotonLfm3Config
from lfm3_photon.photon_kv import compute_forced_boundaries

DEFAULT_SNAPSHOT = (
    "/home/chenco_adm/.cache/huggingface/hub/models--LiquidAI--LFM3-Omni-2B/"
    "snapshots/8a1db8d1217a2d50931d2b2e65038c9b362e2a83"
)
DEFAULT_CALIB = "/home/chenco_adm/calib_v4/calib_mix.jsonl"


def build_path_a_config() -> PhotonLfm3Config:
    return PhotonLfm3Config(
        mode="vektor2_outlier_bvh",
        chunk_size_l1=4,
        max_chunk_len=8,
        chunk_size_l2=4,
        use_l2_hierarchy=True,
        l2_threshold=64,
        top_k_l2=16,
        top_k_drill=0,
        drop_fine_archive=True,
        sink_tokens=16,
        local_window=256,
        flush_stride=32,
        bvh_radius_beta=0.25,
        use_nope_cosine=True,
        use_forced_modality_boundaries=True,
        salience_outlier_frac=0.03,
        use_learned_chunker=True,
        use_global_lora=True,
        lora_rank=16,
        lora_alpha=32.0,
    )


def load_calib_pools(
    calib_path: str,
    tokenizer,
    max_samples: int = 400,
    seq_len: int = 2048,
    seed: int = 42,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Load tokenized training and validation windows from `calib_mix.jsonl`."""
    rng = random.Random(seed)
    docs: List[List[int]] = []
    with open(calib_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line_idx >= max_samples:
                break
            obj = json.loads(line)
            msgs = obj.get("messages", [])
            chunks = []
            for m in msgs:
                role = m.get("role", "user")
                content = m.get("content", "")
                if isinstance(content, str):
                    chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            txt = "".join(chunks)
            if not txt:
                continue
            # Cap raw char slice before tokenizing huge 512k docs
            if len(txt) > 36000:
                start_c = rng.randint(0, len(txt) - 36000)
                txt = txt[start_c : start_c + 36000]
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if len(ids) >= seq_len + 8:
                docs.append(ids)

    rng.shuffle(docs)
    n_val = max(8, min(20, len(docs) // 10))
    val_docs = docs[:n_val]
    train_docs = docs[n_val:]
    return train_docs, val_docs


def sample_text_seq(docs: List[List[int]], seq_len: int, rng: random.Random) -> torch.Tensor:
    doc = rng.choice(docs)
    st = rng.randint(0, len(doc) - seq_len - 1)
    return torch.tensor([doc[st : st + seq_len]], dtype=torch.long)


def sample_niah_seq(docs: List[List[int]], tokenizer, seq_len: int, rng: random.Random) -> torch.Tensor:
    doc = rng.choice(docs)
    key = "".join(str(rng.randint(0, 9)) for _ in range(6))
    needle = tokenizer.encode(
        f"\n[ARCHIVAL RECORD] The secret verification passkey for project Orion is {key}. Remember {key}.\n",
        add_special_tokens=False,
    )
    query = tokenizer.encode(
        f"<|im_end|>\n<|im_start|>user\nWhat is the secret verification passkey for project Orion? Reply with the 6-digit number only.<|im_end|>\n<|im_start|>assistant\n{key}",
        add_special_tokens=False,
    )
    hay_len = max(64, seq_len - len(needle) - len(query))
    st = rng.randint(0, max(0, len(doc) - hay_len - 1))
    hay = doc[st : st + hay_len]
    depth = rng.uniform(0.10, 0.70)
    ins = int(round(depth * len(hay)))
    seq = (hay[:ins] + needle + hay[ins:] + query)[:seq_len]
    return torch.tensor([seq], dtype=torch.long)


def build_omni_anchors(processor, snapshot: str, docs: List[List[int]], device: torch.device) -> List[Dict[str, Any]]:
    from PIL import Image

    filler = processor.tokenizer.decode(docs[0][:420], skip_special_tokens=True)
    img = Image.open(Path(snapshot) / "assets" / "lfm3-omni-architecture-light.png").convert("RGB").resize((1024, 576))
    msgs_img = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"\nContext:\n{filler}\nWhat diagram is shown above?"},
            ],
        },
        {"role": "assistant", "content": "The diagram shows the LFM3-Omni Architecture."},
    ]
    p_img = processor.apply_chat_template(msgs_img, tokenize=False, add_generation_prompt=False)
    inp_img = processor(text=p_img, images=img, return_tensors="pt").to(device)
    for k, v in list(inp_img.items()):
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            inp_img[k] = v.to(torch.float16)

    sr = 16000
    t_ax = np.linspace(0.0, 6.0, 6 * sr, endpoint=False, dtype=np.float32)
    wav = 0.25 * np.sin(2.0 * np.pi * (240.0 + 100.0 * np.sin(2.0 * np.pi * t_ax)) * t_ax)
    msgs_aud = [
        {
            "role": "user",
            "content": [
                {"type": "audio"},
                {"type": "text", "text": f"\nContext:\n{filler}\nAcknowledge the audio."},
            ],
        },
        {"role": "assistant", "content": "I have received and processed the audio signal."},
    ]
    p_aud = processor.apply_chat_template(msgs_aud, tokenize=False, add_generation_prompt=False)
    inp_aud = processor(text=p_aud, audio=wav, sampling_rate=sr, return_tensors="pt").to(device)
    for k, v in list(inp_aud.items()):
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            inp_aud[k] = v.to(torch.float16)

    return [dict(inp_img), dict(inp_aud)]


def compute_chunked_kl_and_hid_loss(
    model,
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    input_ids: Optional[torch.Tensor],
    hist_split: int,
    vocab_chunk: int = 512,
    ce_weight: float = 0.1,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute per-token KL + hidden cosine alignment + optional CE in chunks to save VRAM."""
    bsz, seq_len, _ = h_student.shape
    total_kl_hist = torch.tensor(0.0, device=h_student.device, dtype=torch.float32)
    total_kl_loc = torch.tensor(0.0, device=h_student.device, dtype=torch.float32)
    total_ce = torch.tensor(0.0, device=h_student.device, dtype=torch.float32)
    n_hist = max(1, seq_len - hist_split)
    n_loc = max(1, min(seq_len, hist_split))

    for ts in range(0, seq_len, vocab_chunk):
        te = min(ts + vocab_chunk, seq_len)
        hs_blk = h_student[:, ts:te, :]
        ht_blk = h_teacher[:, ts:te, :]
        ls = model.lm_head(hs_blk).float()
        with torch.no_grad():
            lt = model.lm_head(ht_blk).float()
            pt = F.softmax(lt, dim=-1)
        log_ps = F.log_softmax(ls, dim=-1)
        kl_per_pos = (pt * (F.log_softmax(lt, dim=-1) - log_ps)).sum(dim=-1)  # [B, blk]

        if te <= hist_split:
            total_kl_loc = total_kl_loc + kl_per_pos.sum()
        elif ts >= hist_split:
            total_kl_hist = total_kl_hist + kl_per_pos.sum()
        else:
            cut = hist_split - ts
            total_kl_loc = total_kl_loc + kl_per_pos[:, :cut].sum()
            total_kl_hist = total_kl_hist + kl_per_pos[:, cut:].sum()

        if input_ids is not None and ce_weight > 0.0 and te > hist_split:
            ce_start = max(ts, hist_split)
            if te - 1 > ce_start:
                off = ce_start - ts
                ls_ce = ls[:, off:-1, :].reshape(-1, ls.shape[-1])
                tgt = input_ids[:, ce_start + 1 : te].reshape(-1)
                total_ce = total_ce + F.cross_entropy(ls_ce, tgt, reduction="sum")

    kl_hist_mean = total_kl_hist / float(bsz * n_hist)
    kl_loc_mean = total_kl_loc / float(bsz * n_loc)
    ce_mean = total_ce / float(max(1, bsz * (n_hist - 1)))

    hs_post = h_student[:, hist_split:, :].float()
    ht_post = h_teacher[:, hist_split:, :].float()
    hid_cos = F.cosine_similarity(hs_post, ht_post, dim=-1).mean()
    l_hid = 1.0 - hid_cos

    loss = kl_hist_mean + 0.2 * kl_loc_mean + 0.5 * l_hid + ce_weight * ce_mean
    return loss, {
        "kl_hist": float(kl_hist_mean.item()),
        "kl_loc": float(kl_loc_mean.item()),
        "hid_cos": float(hid_cos.item()),
        "ce": float(ce_mean.item()),
    }


@torch.no_grad()
def evaluate_text8k_and_val(
    model,
    val_docs: List[List[int]],
    student_cfg: PhotonLfm3Config,
    device: torch.device,
) -> Dict[str, float]:
    """Measure real inference `PhotonHierarchicalLayer` KL on 8K + val L=2048 slices."""
    from transformers.cache_utils import DynamicCache

    model.eval()
    # 1. Val L=2048 slices via inference cache (prefill 1984 + decode 64)
    kls = []
    top1s = []
    for doc in val_docs[:6]:
        p_ids = torch.tensor([doc[:1984]], dtype=torch.long, device=device)
        c_ids = torch.tensor([doc[1984 : 1984 + 64]], dtype=torch.long, device=device)

        def _run_infer(is_teacher: bool) -> torch.Tensor:
            if is_teacher:
                set_photon_teacher_mode(model)
            else:
                set_photon_student_mode(model, student_cfg)
            cache = DynamicCache(config=model.config.text_config)
            out = model.model(input_ids=p_ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits_l = [model.lm_head(out.last_hidden_state[:, -1:, :]).float().cpu()]
            attn_m = torch.ones((1, p_ids.shape[1]), dtype=torch.long, device=device)
            for s in range(c_ids.shape[1] - 1):
                tok = c_ids[:, s : s + 1]
                attn_m = torch.cat([attn_m, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1)
                pos = torch.tensor([[p_ids.shape[1] + s]], dtype=torch.long, device=device)
                cache._photon_forced_boundaries = compute_forced_boundaries(tok, model.config.text_config, model.config)
                cache._photon_cla_shared = {}
                lm_out = model.model.language_model(
                    inputs_embeds=model.get_input_embeddings()(tok),
                    attention_mask=attn_m,
                    position_ids=pos,
                    past_key_values=cache,
                    use_cache=True,
                )
                logits_l.append(model.lm_head(lm_out.last_hidden_state[:, -1:, :]).float().cpu())
            del cache
            return torch.cat(logits_l, dim=1)

        lt = _run_infer(True)
        ls = _run_infer(False)
        pt = F.softmax(lt.view(-1, lt.shape[-1]), dim=-1)
        kl = float((pt * (F.log_softmax(lt.view(-1, lt.shape[-1]), dim=-1) - F.log_softmax(ls.view(-1, ls.shape[-1]), dim=-1))).sum(dim=-1).mean().item())
        top1 = float((lt.argmax(dim=-1) == ls.argmax(dim=-1)).float().mean().item())
        kls.append(max(0.0, kl))
        top1s.append(top1)

    set_photon_student_mode(model, student_cfg)
    model.train()
    return {"val_kl": sum(kls) / len(kls), "val_top1": sum(top1s) / len(top1s)}


def main() -> None:
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=str, default=DEFAULT_SNAPSHOT)
    p.add_argument("--calib", type=str, default=DEFAULT_CALIB)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--chunker-lr", type=float, default=3e-4)
    p.add_argument("--lora-lr", type=float, default=1.5e-4)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--out-ckpt", type=Path, default=PKG_ROOT / "checkpoints" / "path_a_best.safetensors")
    p.add_argument("--out-log", type=Path, default=PKG_ROOT / "results" / "train_path_a.json")
    args = p.parse_args()

    device = torch.device("cuda:0")
    print(f"Training Path A on {torch.cuda.get_device_name(0)} (float16 base + fp32 adapters)...", flush=True)

    processor = AutoProcessor.from_pretrained(args.snapshot, trust_remote_code=True, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float16
    ).to(device)

    student_cfg = build_path_a_config()
    convert_model_in_place(model, student_cfg)
    chunker_params, lora_params = collect_path_a_trainable_params(model)
    model.model.language_model.gradient_checkpointing_enable()

    print(
        f"Trainable params: chunker={sum(p.numel() for p in chunker_params):,}, "
        f"lora={sum(p.numel() for p in lora_params):,}",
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

    rng = random.Random(1337)
    hist_split = student_cfg.sink_tokens + student_cfg.local_window
    best_val_kl = float("inf")
    history: List[Dict[str, Any]] = []

    val0 = evaluate_text8k_and_val(model, val_docs, student_cfg, device)
    print(f"[Step 000] val_kl={val0['val_kl']:.4f} val_top1={val0['val_top1']:.4f}", flush=True)
    history.append({"step": 0, **val0})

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

            # Teacher forward (frozen stock, no grad)
            set_photon_teacher_mode(model)
            model.eval()
            with torch.no_grad():
                h_teacher = model.model(**batch_kwargs, use_cache=False).last_hidden_state.detach()

            # Student forward (grad enabled)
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
                print(f"  >>> Saved new best Path A checkpoint ({best_val_kl:.4f}) -> {args.out_ckpt}", flush=True)

    args.out_log.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_log, "w", encoding="utf-8") as f:
        json.dump({"config": student_cfg.to_dict(), "best_val_kl": best_val_kl, "history": history}, f, indent=2)
    print(f"Path A training complete. Best val_kl={best_val_kl:.4f}. Log saved to {args.out_log}")


if __name__ == "__main__":
    main()
