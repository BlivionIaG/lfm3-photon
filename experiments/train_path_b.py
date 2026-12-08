#!/usr/bin/env python3
"""Path B training & evaluation: paper-style arXiv:2512.20687 4x hidden-state PHOTON + Vektor2."""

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

import torch
import torch.nn.functional as F

PKG_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG_ROOT.parent))

from lfm3_photon.modeling_lfm3_photon_hstate import PathBConfig, PhotonHiddenStateLfm3Omni
from lfm3_photon.train_path_a import (
    DEFAULT_CALIB,
    DEFAULT_SNAPSHOT,
    build_omni_anchors,
    compute_chunked_kl_and_hid_loss,
    load_calib_pools,
    sample_niah_seq,
    sample_text_seq,
)


def _polar_express_5(g: torch.Tensor) -> torch.Tensor:
    """5-step Polar Express orthogonalization (matching Vektor 2 NorMuonPolar)."""
    coeffs = (
        (8.2051, -22.9019, 16.4607),
        (4.0664, -2.8612, 0.5184),
        (3.9096, -2.8234, 0.5250),
        (3.2856, -2.4153, 0.4853),
        (2.2779, -1.6198, 0.3985),
    )
    orig_dtype = g.dtype
    x = g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (torch.linalg.matrix_norm(x) * 1.01 + 1e-7)
    for a, b, c in coeffs:
        x_t = x.T
        gram = x @ x_t
        gram2 = gram @ gram
        x = (a * x) + (b * gram + c * gram2) @ x
    if transposed:
        x = x.T
    return x.to(orig_dtype)


class NorMuonPolar(torch.optim.Optimizer):
    """NorMuon with Polar Express orthogonalization and cautious weight decay for 2D bridge matrices."""

    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.85, beta2: float = 0.95, weight_decay: float = 0.01):
        defaults = dict(lr=lr, momentum=momentum, beta2=beta2, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            mom = group["momentum"]
            b2 = group["beta2"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if len(st) == 0:
                    st["buf"] = torch.zeros_like(g)
                    st["v_row"] = torch.zeros((g.shape[0], 1), dtype=torch.float32, device=g.device)
                buf = st["buf"]
                buf.mul_(mom).add_(g, alpha=1.0 - mom)
                u = g.mul(1.0 - mom).add(buf, alpha=mom)
                ortho = _polar_express_5(u)
                v_row = st["v_row"]
                v_row.mul_(b2).add_((ortho ** 2).mean(dim=-1, keepdim=True), alpha=1.0 - b2)
                row_scale = (v_row / v_row.mean().clamp_min(1e-12)).rsqrt().clamp(0.5, 2.0)
                ortho = ortho * row_scale
                scale = max(1.0, math.sqrt(float(p.shape[0]) / float(max(1, p.shape[1]))))
                if wd > 0.0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_(ortho.to(p.dtype), alpha=-lr * scale)


@torch.no_grad()
def eval_path_b(
    pb: PhotonHiddenStateLfm3Omni,
    processor,
    val_docs: List[List[int]],
    omni_anchors: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    pb.eval()
    kls, top1s, nlls, chunk_lens, off0_kls, offlast_kls = [], [], [], [], [], []
    cs = max(1, int(pb.cfg.chunk_size))

    # 1. Val L=1024 slices + 4K slice
    for idx, doc in enumerate(val_docs[:4]):
        seq_l = 4096 if idx == 0 and len(doc) >= 4096 else 1024
        inp = torch.tensor([doc[:seq_l]], dtype=torch.long, device=device)
        h_t = pb.teacher_forward_hidden(input_ids=inp)
        out_s = pb.forward_student(input_ids=inp)
        h_s = out_s["last_hidden_state"]
        chunk_lens.append(out_s["mean_chunk_len"])

        # Measure tail 128 positions
        ht_tail = h_t[:, -129:-1, :]
        hs_tail = h_s[:, -129:-1, :]
        tgt = inp[:, -128:]
        lt = pb.base_model.lm_head(ht_tail).float()
        ls = pb.base_model.lm_head(hs_tail).float()
        pt = F.softmax(lt, dim=-1)
        kl_seq = (pt * (F.log_softmax(lt, dim=-1) - F.log_softmax(ls, dim=-1))).sum(dim=-1)[0]
        kl = float(kl_seq.mean().item())
        top1 = float((lt.argmax(dim=-1) == ls.argmax(dim=-1)).float().mean().item())
        nll = float(F.cross_entropy(ls.view(-1, ls.shape[-1]), tgt.reshape(-1)).item())
        kls.append(max(0.0, kl))
        top1s.append(top1)
        nlls.append(nll)
        off0_kls.append(max(0.0, float(kl_seq[0::cs].mean().item())))
        offlast_kls.append(max(0.0, float(kl_seq[cs - 1 :: cs].mean().item())))

    # 2. Omni anchor KL (Image & Audio-In)
    omni_metrics: Dict[str, Any] = {}
    for name, anch in zip(("image", "audio_in"), omni_anchors):
        h_t = pb.teacher_forward_hidden(**anch)[:, -32:, :]
        h_s = pb.forward_student(**anch)["last_hidden_state"][:, -32:, :]
        lt = pb.base_model.lm_head(h_t).float()
        ls = pb.base_model.lm_head(h_s).float()
        pt = F.softmax(lt.view(-1, lt.shape[-1]), dim=-1)
        kl = float((pt * (F.log_softmax(lt.view(-1, lt.shape[-1]), dim=-1) - F.log_softmax(ls.view(-1, ls.shape[-1]), dim=-1))).sum(dim=-1).mean().item())
        top1 = float((lt.argmax(dim=-1) == ls.argmax(dim=-1)).float().mean().item())
        omni_metrics[name] = {"kl_nats": max(0.0, kl), "top1": top1}

    # 3. Synthetic 2K NIAH test + real trunk-call reduction
    hits = 0
    trunk_calls_total = 0
    gen_toks_total = 0
    for d in (0.2, 0.5, 0.8):
        key = "739104" if d < 0.4 else ("482915" if d < 0.7 else "915628")
        needle = processor.tokenizer.encode(
            f"\n[ARCHIVAL RECORD] The secret verification passkey for project Orion is {key}.\n",
            add_special_tokens=False,
        )
        q_tok = processor.tokenizer.encode(
            "<|im_end|>\n<|im_start|>user\nWhat is the secret verification passkey for project Orion? Reply with the 6-digit number only.<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        )
        hay = val_docs[0][: max(64, 2048 - len(needle) - len(q_tok))]
        ins = int(round(d * len(hay)))
        inp_n = torch.tensor([hay[:ins] + needle + hay[ins:] + q_tok], dtype=torch.long, device=device)
        seq_out, st = pb.generate_text_fast(inp_n, max_new_tokens=16)
        gen_txt = processor.tokenizer.decode(seq_out[0, inp_n.shape[1] :], skip_special_tokens=True)
        hits += int(key in gen_txt)
        trunk_calls_total += st["trunk_calls"]
        gen_toks_total += st["generated_tokens"]

    # 32K global KV estimate: 6 full_attn layers at M = 32768 / mean_chunk_len
    mcl = sum(chunk_lens) / max(1, len(chunk_lens))
    kv_32k_mib = (6.0 * 2.0 * 4.0 * 128.0 * (32768.0 / max(1.0, mcl)) * 2.0) / (1024.0 * 1024.0)

    pb.train()
    return {
        "val_kl": sum(kls) / len(kls),
        "val_top1": sum(top1s) / len(top1s),
        "val_ppl": math.exp(min(20.0, sum(nlls) / len(nlls))),
        "kl_4k": kls[0],
        "top1_4k": top1s[0],
        "off0_kl": sum(off0_kls) / len(off0_kls),
        "off_last_kl": sum(offlast_kls) / len(offlast_kls),
        "mean_chunk_len": mcl,
        "niah_2k_recall": hits / 3.0,
        "trunk_call_ratio": gen_toks_total / float(max(1, trunk_calls_total)),
        "proj_32k_full_kv_mib": kv_32k_mib,
        "omni": omni_metrics,
    }


def main() -> None:
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=str, default=DEFAULT_SNAPSHOT)
    p.add_argument("--calib", type=str, default=DEFAULT_CALIB)
    p.add_argument("--mode", type=str, default="vektor2_dyn", choices=("fixed_c4", "vektor2_dyn"))
    p.add_argument("--chunk-size", type=int, default=4)
    p.add_argument("--sigreg-weight", type=float, default=0.0)
    p.add_argument("--jepa-weight", type=float, default=0.0)
    p.add_argument("--lora-lr", type=float, default=2.5e-4)
    p.add_argument("--no-ffn-lora", action="store_true")
    p.add_argument("--phase1-steps", type=int, default=150)
    p.add_argument("--phase2-steps", type=int, default=450)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-ckpt", type=Path, default=None)
    args = p.parse_args()

    out_json = args.out_json or (PKG_ROOT / "results" / f"path_b_{args.mode}.json")
    out_ckpt = args.out_ckpt or (PKG_ROOT / "checkpoints" / f"path_b_{args.mode}_best.pt")

    device = torch.device("cuda:0")
    print(f"Training Path B ({args.mode}) on {torch.cuda.get_device_name(0)}...", flush=True)

    processor = AutoProcessor.from_pretrained(args.snapshot, trust_remote_code=True, local_files_only=True)
    base_model = AutoModelForMultimodalLM.from_pretrained(
        args.snapshot, trust_remote_code=True, local_files_only=True, dtype=torch.float16
    ).to(device)
    base_model.model.language_model.gradient_checkpointing_enable()

    cfg = PathBConfig(
        hstate_mode=args.mode,
        chunk_size=args.chunk_size,
        max_chunk_len=max(4, args.chunk_size * 2),
        lora_rank=32,
        lora_alpha=64.0,
        sigreg_weight=args.sigreg_weight,
        jepa_weight=args.jepa_weight,
        use_ffn_lora=not args.no_ffn_lora,
    )
    pb = PhotonHiddenStateLfm3Omni(base_model, cfg)
    muon_p, aux_p, lora_p = pb.param_groups()
    router_p = [p for p in aux_p if p is pb.router_q.weight or p is pb.router_k.weight or p is pb.router_thresh]
    other_aux_p = [p for p in aux_p if p is not pb.router_q.weight and p is not pb.router_k.weight and p is not pb.router_thresh]

    print(
        f"Path B params: muon_2d={sum(x.numel() for x in muon_p):,}, "
        f"aux={sum(x.numel() for x in aux_p):,}, lora={sum(x.numel() for x in lora_p):,}",
        flush=True,
    )

    train_docs, val_docs = load_calib_pools(args.calib, processor.tokenizer, max_samples=600, seq_len=4096)
    omni_anchors = build_omni_anchors(processor, args.snapshot, train_docs, device)

    opt_muon = NorMuonPolar(muon_p, lr=1e-3, momentum=0.85, weight_decay=0.01)
    opt_adam = torch.optim.AdamW(
        [
            {"params": router_p, "lr": 1.5e-4, "weight_decay": 0.01},
            {"params": other_aux_p, "lr": 1e-3, "weight_decay": 0.0},
            {"params": lora_p, "lr": 0.0, "weight_decay": 0.01},
        ]
    )

    total_steps = args.phase1_steps + args.phase2_steps
    rng = random.Random(2026)
    best_kl = float("inf")
    history: List[Dict[str, Any]] = []

    e0 = eval_path_b(pb, processor, val_docs, omni_anchors, device)
    print(f"[Step 000] val_kl={e0['val_kl']:.4f} val_top1={e0['val_top1']:.4f} chunk_len={e0['mean_chunk_len']:.2f}", flush=True)
    history.append({"step": 0, **e0})

    t_start = time.perf_counter()
    for step in range(1, total_steps + 1):
        in_phase2 = step > args.phase1_steps
        for p_l in lora_p:
            p_l.requires_grad_(in_phase2)

        warm = min(30, max(4, total_steps // 10))
        if step < warm:
            mult = float(step) / float(warm)
        else:
            prog = (step - warm) / float(max(1, total_steps - warm))
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        opt_muon.param_groups[0]["lr"] = 1e-3 * mult
        opt_adam.param_groups[0]["lr"] = 1.5e-4 * mult
        opt_adam.param_groups[1]["lr"] = 1e-3 * mult
        opt_adam.param_groups[2]["lr"] = (args.lora_lr * mult) if in_phase2 else 0.0

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)

        m_acc = {"loss": 0.0, "kl": 0.0, "hid_cos": 0.0, "chunk_len": 0.0, "cos_col": 0.0}
        for micro in range(args.grad_accum):
            u = rng.random()
            if ((step * args.grad_accum + micro) % 20 == 0) and omni_anchors:
                bkw = omni_anchors[(step + micro) % len(omni_anchors)]
                inp_ids = None
                ce_w = 0.0
            elif u < 0.15:
                inp_ids = sample_niah_seq(train_docs, processor.tokenizer, args.seq_len, rng).to(device)
                bkw = {"input_ids": inp_ids}
                ce_w = 0.20
            else:
                inp_ids = sample_text_seq(train_docs, args.seq_len, rng).to(device)
                bkw = {"input_ids": inp_ids}
                ce_w = 0.15

            h_t = pb.teacher_forward_hidden(**bkw)
            pb.train()
            out_s = pb.forward_student(**bkw)
            h_s = out_s["last_hidden_state"]

            loss_distill, dm = compute_chunked_kl_and_hid_loss(
                base_model, h_s, h_t, inp_ids, hist_split=0, ce_weight=ce_w
            )
            loss = (
                loss_distill
                + cfg.ratio_alpha * out_s["l_ratio"]
                + cfg.jepa_weight * out_s["l_jepa"]
                + cfg.sigreg_weight * out_s["l_sigreg"]
            )
            (loss / float(args.grad_accum)).backward()

            m_acc["loss"] += float(loss.item()) / float(args.grad_accum)
            m_acc["kl"] += dm["kl_hist"] / float(args.grad_accum)
            m_acc["hid_cos"] += dm["hid_cos"] / float(args.grad_accum)
            m_acc["chunk_len"] += out_s["mean_chunk_len"] / float(args.grad_accum)
            m_acc["cos_col"] += out_s["cos_collapse"] / float(args.grad_accum)

        gn_muon = float(torch.nn.utils.clip_grad_norm_(muon_p, 20.0).item())
        gn_aux = float(torch.nn.utils.clip_grad_norm_(aux_p, 1.0).item())
        gn_lora = float(torch.nn.utils.clip_grad_norm_(lora_p, 1.0).item()) if in_phase2 else 0.0
        gn = max(gn_muon, gn_aux, gn_lora)
        if math.isfinite(gn) and math.isfinite(m_acc["loss"]):
            opt_muon.step()
            opt_adam.step()
        else:
            print(f"[WARN] Non-finite at step {step}: gn={gn} (m={gn_muon}, a={gn_aux}, l={gn_lora})", flush=True)
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

        if step % 20 == 0 or step == 1:
            phase = "P2" if in_phase2 else "P1"
            print(
                f"[{phase} {step:03d}/{total_steps}] loss={m_acc['loss']:.4f} kl={m_acc['kl']:.4f} "
                f"hid_cos={m_acc['hid_cos']:.4f} chk={m_acc['chunk_len']:.2f} cos_col={m_acc['cos_col']:.3f} "
                f"gn_m={gn_muon:.1f} gn_a={gn_aux:.2f} gn_l={gn_lora:.2f} ({time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == total_steps:
            ev = eval_path_b(pb, processor, val_docs, omni_anchors, device)
            entry = {"step": step, **m_acc, **ev, "elapsed_s": time.perf_counter() - t_start}
            history.append(entry)
            print(
                f"  >>> EVAL Step {step:03d}: val_kl={ev['val_kl']:.4f} val_top1={ev['val_top1']:.4f} "
                f"4K_kl={ev['kl_4k']:.4f} off0={ev['off0_kl']:.4f} offL={ev['off_last_kl']:.4f} "
                f"chk={ev['mean_chunk_len']:.2f} niah2K={ev['niah_2k_recall']*100:.0f}% 32K_KV={ev['proj_32k_full_kv_mib']:.1f}MiB",
                flush=True,
            )
            if ev["val_kl"] < best_kl:
                best_kl = ev["val_kl"]
                out_ckpt.parent.mkdir(parents=True, exist_ok=True)
                bridge_state = {
                    k: v.detach().cpu()
                    for k, v in pb.state_dict().items()
                    if not k.startswith("base_model.") or "lora_" in k
                }
                torch.save({"config": cfg.to_dict(), "state": bridge_state}, out_ckpt)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"config": cfg.to_dict(), "best_val_kl": best_kl, "history": history}, f, indent=2)
    print(f"Path B ({args.mode}) complete. Best val_kl={best_kl:.4f} -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
