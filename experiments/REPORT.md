# Experiment History & Rejection Report

This directory archives every script produced from the first 7-arm screen through the shipped **PHOTON-KV v5** release.

> **Reproducibility boundary:** Scripts in `experiments/` are kept verbatim as historical records and reference `/home/chenco_adm/...` paths on the original `par1-cs25` server. Use `src/lfm3_photon/` (`lfm3-photon-convert` and `lfm3-photon-eval`) for portable reproduction.

All measurements below come verbatim from [`../results/`](../results/README.md) on a single AMD Radeon PRO V620 (`gfx1030`, `torch.float16`).

---

## Decision Flow

```mermaid
flowchart TD
    S0["v1 7-Arm Screen (screen_photon_omni.json)"]
    S0 -->|"A1/A3 no outlier+BVH: NIAH 11%-56%"| REJ1["Rejected: no outlier/BVH drill"]
    S0 -->|"A5: 100% NIAH, padded FP16 = 0.34x KV, CPU offload = 3.75 tok/s"| NEXT1["Fix storage & test training"]

    NEXT1 --> PA["Path A: Fine-free coarse + chunker/LoRA (300 steps)"]
    PA -->|"2.32x KV, 23.2 tok/s, NIAH dropped to 44.4% (0/3 at 4K)"| REJA["Rejected: failed retrieval"]

    NEXT1 --> PB["Path B v1/v2: Latent-trunk conversion (600-2,500 steps)"]
    PB -->|"val_kl=1.67..3.45, val_ppl=33.5..148.9, 0% NIAH at 2K"| REJB["Rejected: trunk bottleneck unrecoverable"]

    NEXT1 --> V2["PHOTON-KV v2: flat_int4 GPU, local=512, top_k=32 (300 steps)"]
    V2 -->|"1.86x KV, 100% NIAH, but 8K KL=0.0995, Img KL=0.0228"| V3["PHOTON-KV v3: adaptive drill 1.5%, 150 steps"]

    V3 -->|"Step 0 val_kl=0.0113 beat Step 150 val_kl=0.0176; 64K KL=0.2208"| V4["PHOTON-KV v4: zero-training, local=2048, exact_dequant, 4% drill"]
    V4 -->|"128K KL=0.0122, 9/9 NIAH, 64K diffuse KL=0.0922"| V5["PHOTON-KV v5 (SHIPPED): aabb_u8 + gqa_prob_sum + 16-band Jensen"]
    V5 -->|"64K KL=0.0492, 128K KL=0.0086, 9/9 NIAH, <1e-5 Omni, 2.24x decode"| KEEP["BlivionIaG/LFM3-Omni-2B-PHOTON"]
```

---

## Summary Table

| Iteration | Configuration Core | Kept? | Measured Evidence & Rejection Reason |
| --- | --- | --- | --- |
| **v1 (`A1`/`A3`/`A5`)** | `local=256`, L1+L2, padded FP16 or CPU offload | No | `A1` NIAH `55.6%`; `A3` NIAH `11.1%`; `A5` fixed NIAH (`100%`) but padded FP16 expanded 32K KV to `1,117.0 MiB` (`0.34×`), and CPU offload dropped decode to `3.75 tok/s` |
| **Path A** | `drop_fine_archive=True`, `top_k_drill=0`, learned chunker + LoRA (`300` steps) | No | Reached `2.32×` 32K KV (`165.9 MiB`) and `23.2 tok/s`, but NIAH fell to `44.4%` (`0/3` at 4K), `8K KL = 0.2641`, `Image KL = 0.0975` |
| **Path B (`v1`/`v2`)** | Latent-trunk bridge + LoRA (`C=4`/`C=2`, `600`/`2,500` steps) | No | Best 2,500-step run (`C=2`) plateaued at `val_kl = 1.6673`, `val_top1 = 44.1%`, `val_ppl = 33.5`, and `0%` NIAH at 2K |
| **PHOTON-KV v2** | `flat_int4` GPU, `local=512`, `top_k=32`, `300` steps | No | Solved KV size (`1.86×` at 32K) and decode (`19.5 tok/s`), but `8K KL = 0.0995` and `Image KL = 0.0228` |
| **PHOTON-KV v3** | Adaptive drill `1.5%`, `local=512/1024`, `150` steps | No | Training degraded val KL (`Step 0 = 0.0113` -> `Step 150 = 0.0176`); unique-context `64K KL = 0.2208`, `Image KL = 0.0033` |
| **PHOTON-KV v4** | Zero-training, `local=2048`, `exact_dequant`, `4%` drill, sphere BVH | No | Cut unique KL ~4× (`128K KL = 0.0122`, `9/9` NIAH, `<1e-5` Omni), but `64K` diffuse text left `KL = 0.0922` (`top-1 = 88.3%`) |
| **PHOTON-KV v5** | **Zero-training + `aabb_u8` + `gqa_prob_sum` + 16-band Jensen (`alpha=0.5`)** | **Yes** | Halved `64K KL` (`0.0492`, `top-1 = 91.0%`), `128K KL = 0.0086` (`top-1 = 95.3%`), `9/9` NIAH, `<1e-5` Omni, `1.67×` KV, `2.24×` decode |

---

## Iteration Notes

### 1. v1 Screening (`screen_photon_omni.py`, `screen_photon_omni.json`)
- **`A1_photon_fixed_coarse`:** `4K KL = 0.1373`, `8K KL = 0.7351`, `Image KL = 1.5184`, `NIAH = 55.6%`, `32K KV = 508.1 MiB` (`0.76×`).
- **`A3_vektor2_dyn_coarse`:** `4K KL = 0.1337`, `8K KL = 0.7319`, `Image KL = 1.4775`, `NIAH = 11.1%`, `32K KV = 1,112.5 MiB` (`0.35×`).
- **`A5_vektor2_outlier_bvh`:** Restored `100%` NIAH (`4K/8K/16K`) and `4K KL = 0.0307`, but padded FP16 storage bloated 32K KV to `1,117.0 MiB` (`0.34×`) and CPU offload cut decode from `23.6 tok/s` to `3.75 tok/s` (`266.9 ms/tok`).

### 2. Path A (`train_path_a.py`, `eval_path_a_and_export.py`, `path_a_eval.json`)
- Trained a learned salience chunker and LoRA (`300` steps, `3,638s`) with zero fine-archive drill-down (`drop_fine_archive=True`).
- Validation KL dropped from `0.2444` to `0.1216`, `32K KV = 165.9 MiB` (`2.32×`), decode `23.2 tok/s`.
- Rejected because removing exact chunk drill-down broke exact lookup (`NIAH = 44.4%`, `0/3` at 4K with hallucinated digits) and hurt `8K KL` (`0.2641`) and `Image/Video KL` (`0.0975 / 0.1138`).

### 3. Path B (`modeling_lfm3_photon_hstate.py`, `train_path_b.py`)
- Attempted full hierarchical latent-trunk conversion (`30.9M` trainable LoRA + chunk encoder/converter bridge params).
- `path_b_fixed_c4.json` (`600` steps, `2,172s`): `val_kl = 6.0817 -> 3.2535`, `val_top1 = 23.0%`, `val_ppl = 137.3`, `0%` NIAH (2K).
- `path_b_vektor2_dyn.json` (`600` steps, `2,074s`): `val_kl = 6.0429 -> 3.4477`, `val_top1 = 20.1%`, `val_ppl = 148.9`, `0%` NIAH (2K).
- `path_b_v2_c4.json` (`2,500` steps, `9,910s`): `val_kl = 6.0817 -> best 2.2433`, `val_top1 = 36.5%`, `val_ppl = 53.2`, `0%` NIAH (2K).
- `path_b_v2_c2.json` (`2,500` steps, `11,194s`): `val_kl = 5.9631 -> best 1.6673`, `val_top1 = 44.1%`, `val_ppl = 33.5`, `0%` NIAH (2K).
- Rejected because post-hoc distillation on small compute cannot rebuild a token-level backbone into a latent bottleneck.

### 4. PHOTON-KV v2 (`train_photon_v2.py`, `eval_photon_v2_and_export.py`, `eval_photon_v2.json`)
- Replaced padded FP16 + L2 + CPU offload with contiguous group-32 INT4 GPU storage (`flat_int4`), `local_window=512`, `top_k_drill=32`, and 300 training steps (`4,444s`, `val_kl = 0.0339 -> 0.0230`).
- Reached `1.86×` 32K KV (`206.7 MiB`), `19.5 tok/s`, `100%` NIAH (`4K–16K`), and `4K KL = 0.0129`.
- Superseded because fixed `top_k_drill=32` degraded at `8K` (`KL = 0.0995`) and `local_window=512` compressed `1,025`-token image prompts (`Image KL = 0.0228`).

### 5. PHOTON-KV v3 (`train_photon_v3.py`, `eval_photon_v3_and_export.py`, `eval_photon_v4_maxctx.json`)
- Added adaptive drill (`1.5%`, cap `128`), chunked prefill (`8,192`), and 150-step multi-length distillation (`2K/4K/8K`, `3,952s`).
- `Step 0` untouched weights (`val_kl = 0.0113`) outperformed `Step 150` (`val_kl = 0.0176`), proving short-context distillation overfit.
- On 100% unique long context (`eval_photon_v4_maxctx.json`), `exact_then_compress` prefill plus compressed image prompts left `32K KL = 0.0805`, `64K KL = 0.2208`, `128K KL = 0.0516`, and `Image KL = 0.0033`.

### 6. PHOTON-KV v4 (`eval_photon_v4_maxctx.json`, `eval_photon_v5_jensen.json`)
- Removed all weight training (`use_learned_chunker=False`, `use_global_lora=False`), raised `local_window=2048`, added `exact_dequant` prefill + `TiledSwaLfm3Attention`, and scaled adaptive drill to `4%` (`64..1024`).
- In the head-to-head run (`eval_photon_v5_jensen.json`): `4K KL = 0.0006`, `16K KL = 0.0069`, `32K KL = 0.0330`, `64K KL = 0.0922` (`top-1 = 88.3%`), `128K KL = 0.0122` (`top-1 = 94.9%`, `792.7 MiB`, `12.2 tok/s`), `9/9` NIAH, `< 1e-5` Omni KL.
- Superseded by v5 solely on the diffuse `64K` error tail.

### 7. PHOTON-KV v5 — Shipped (`eval_photon_v5_jensen.py`, `eval_photon_v5_jensen.json`)
- Added UINT8 centered AABB bounds (`aabb_u8`, `beta=0.30`), `gqa_prob_sum` drill selection, and a 16-band FP16 key-variance `logcosh` Jensen correction (`alpha=0.50`).
- Reduced `64K KL` from `0.0922` to `0.0492` (`top-1: 88.3% -> 91.0%`) and `128K KL` to `0.0086` (`top-1 = 95.3%`), while keeping `9/9` NIAH (`32K/64K/127.5K`), `< 1e-5` Omni KL, `1.67×` global KV compression (`900.5 MiB` vs `1,500.0 MiB`, `0 MiB` CPU offload), and `2.24×` faster decode (`11.6` vs `5.2 tok/s`) at `128K`.
