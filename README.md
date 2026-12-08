# LFM3-Photon

Zero-training hierarchical KV-cache runtime (`PHOTON-KV v5`) and reproducible conversion/evaluation suite for [`LiquidAI/LFM3-Omni-2B`](https://huggingface.co/LiquidAI/LFM3-Omni-2B).

- **Published checkpoint:** [`BlivionIaG/LFM3-Omni-2B-PHOTON`](https://huggingface.co/BlivionIaG/LFM3-Omni-2B-PHOTON)
- **Modalities:** Accepts text, image, video, and audio inputs; outputs text and speech (does not generate images or video)
- **What changes:** Only runtime attention and KV-cache layout (`src/lfm3_photon/`). Base model weights remain 100% unmodified (`use_learned_chunker=False`, `use_global_lora=False`)
- **What this is NOT:** Not a from-scratch latent-trunk PHOTON pretrain; see [`experiments/REPORT.md`](./experiments/REPORT.md) for why latent-trunk and fine-tuning paths were rejected

---

## Architecture Overview

`LiquidAI/LFM3-Omni-2B` contains 24 text layers. PHOTON-KV v5 leaves all 13 convolution layers untouched, tiles prefill on the 5 sliding-window attention (SWA) layers, and compresses the KV cache on the 6 global attention layers.

```mermaid
flowchart LR
    IN["Prompt & Decode Step (batch_size=1, FP16)"] --> SPLIT["LFM3 24-Layer Text Backbone"]
    SPLIT --> CONV["13 Conv Layers (untouched)"]
    SPLIT --> SWA["5 SWA Layers (window=256, tiled prefill)"]
    SPLIT --> GLOB["6 Global Layers (PHOTON-KV v5)"]

    GLOB --> TIER1["Sink (first 16 tok, FP16)"]
    GLOB --> TIER2["Local Window (last 2,048 tok, FP16)"]
    GLOB --> TIER3["Singleton Outliers (gamma=2.5, cap=2%, FP16)"]
    GLOB --> TIER4["Dynamic L1 Chunks (NoPE cosine, C=6/max=10, UINT8 AABB, 16-band Var)"]
    GLOB --> TIER5["Flat INT4 GPU Archive (group-32, 0 MiB CPU offload)"]

    TIER4 --> DRILL["gqa_prob_sum Drill Selection (4%, clamp 64..1024)"]
    TIER5 --> DRILL
    DRILL --> ATTN["Exact-Dequant Drilled + Jensen Undrilled Logits (alpha=0.5)"]
    TIER1 --> ATTN
    TIER2 --> ATTN
    TIER3 --> ATTN
    ATTN --> OUT["Next-Token Logits / Depthformer Speech"]
```

---

## Reproduction Pipeline

```mermaid
flowchart LR
    BASE["LiquidAI/LFM3-Omni-2B (weights untouched)"] --> CONVCLI["lfm3-photon-convert --preset v5 --copy-weights"]
    CONVCLI --> CKPT["Standalone HF Checkpoint (5 bundled .py + config.json)"]
    CKPT --> TF["transformers (trust_remote_code=True)"]
    CKPT --> EVALCLI["lfm3-photon-eval (KL, NIAH, Omni, reload)"]
```

### 1. Install

```bash
pip install -e ".[eval,dev]"
```

### 2. Run Unit Tests (CPU or GPU, no weights required)

```bash
python -m unittest discover -s tests -v
# or: pytest -v
```

### 3. Convert `LiquidAI/LFM3-Omni-2B`

Generates a self-contained checkpoint with exact v5 `photon_config` and `auto_map` entries (`--copy-weights` dereferences symlinks for Hub upload):

```bash
lfm3-photon-convert \
  --src LiquidAI/LFM3-Omni-2B \
  --dst ./LFM3-Omni-2B-PHOTON \
  --preset v5 \
  --copy-weights
```

### 4. Evaluate (`4K–128K` Text, NIAH, Omni, Reload)

```bash
# Public Hugging Face corpus (WikiText-103 test split):
lfm3-photon-eval \
  --src LiquidAI/LFM3-Omni-2B \
  --preset v5 \
  --hf-dataset Salesforce/wikitext \
  --hf-config wikitext-103-raw-v1 \
  --hf-split test \
  --export-dir ./exports/LFM3-Omni-2B-PHOTON \
  --out-json results/eval_repro.json

# Or local JSONL / plain-text file:
lfm3-photon-eval \
  --src /path/to/LFM3-Omni-2B \
  --preset v5 \
  --jsonl /path/to/corpus.jsonl \
  --start-idx 130000 \
  --out-json results/eval_repro.json
```

---

## Verified v5 Measurements

Hardware and stack: single **AMD Radeon PRO V620 (`gfx1030`)**, `torch.float16`, `Python 3.12.16`, `PyTorch 2.12.0+rocm7.14.0`, `transformers 5.17.0` (both Stock and PHOTON ran with `transformers`' PyTorch reference `causal_conv1d_fn` fallback). Corpus: `128,000` unique tokens from `calib_mix.jsonl`, `cont_len=256`. Source receipt: [`results/eval_photon_v5_jensen.json`](./results/eval_photon_v5_jensen.json).

| Context | KL vs Stock ↓ | Top-1 ↑ | Global KV (PHOTON / Stock) | Decode Speed (PHOTON vs Stock) | Peak VRAM (PHOTON / Stock) |
| --- | --- | --- | --- | --- | --- |
| **4,096** | `0.0005` | `98.8%` | `38.3 / 48.0 MiB` (`1.25×`) | `22.8 vs 25.0 tok/s` (`0.91×`) | `4,594 / 4,623 MiB` |
| **16,384** | `0.0050` | `95.3%` | `123.0 / 192.0 MiB` (`1.56×`) | `22.2 vs 15.6 tok/s` (`1.42×`) | `5,763 / 5,969 MiB` |
| **32,768** | `0.0249` | `93.0%` | `236.3 / 384.0 MiB` (`1.63×`) | `18.5 vs 11.4 tok/s` (`1.62×`) | `7,100 / 7,438 MiB` |
| **65,536** | `0.0492` | `91.0%` | `463.8 / 768.0 MiB` (`1.66×`) | `14.9 vs 6.4 tok/s` (`2.33×`) | `7,731 / 10,375 MiB` |
| **128,000** | `0.0086` | `95.3%` | `900.5 / 1,500.0 MiB` (`1.67×`) | `11.6 vs 5.2 tok/s` (`2.24×`) | `10,775 / 11,743 MiB` |

- **Unique-haystack NIAH (`32,768` / `65,536` / `127,500`, depths `0.15 / 0.50 / 0.85`):** `9 / 9 (100.0%)`.
- **Omni parity (`< 2,048` tokens, inside exact local window):** Image KL `3.48e-6`, Video KL `6.20e-6`, Audio-In KL `6.71e-6`, Audio-Out Depthformer KL `7.31e-6` (`100.0%` top-1 across all four).
- **Standalone reload:** `missing_keys = 0`, `unexpected_keys = 0`, single-call transparent `16,383`-token prefill `KL = 0.0051` (`95.3%` top-1).
- **Engine support:** Works drop-in in `transformers` (`trust_remote_code=True`). `vLLM`, `SGLang`, and `llama.cpp` do not execute Hugging Face `auto_map` KV layouts without a custom backend.
- **Not measured:** RULER, LongBench, InfiniteBench, multi-turn long conversations, multimodal prompts `> 2,048` tokens, `batch_size > 1`, `bfloat16`, and NVIDIA/CPU/Apple Silicon hardware.

---

## Papers, Authors & Inspirations Actually Used

- **Liquid AI (`LiquidAI/LFM3-Omni-2B`)** — Pretrained base weights, hybrid backbone architecture, multimodal encoders/decoders, and processor.
  - Liquid AI, *LFM3 Technical Report*, [`arXiv:2612.00514`](https://arxiv.org/abs/2612.00514) (2026).
  - Liquid AI, *Introducing LFM3: Every Modality for Specialized Intelligence*, `www.liquid.ai/blog/lfm3` (2026).
- **PHOTON (Fujitsu Limited, RIKEN Center for AIP, Institute of Science Tokyo, Tokai University)** — Multi-resolution chunk hierarchy design inspiration (adapted here solely to runtime KV-cache storage and selection rather than a latent-trunk pretrain).
  - Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, and Akira Sakai, *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, [`arXiv:2512.20687`](https://arxiv.org/abs/2512.20687) (2025).
- **Vektor2 (`BlivionIaG/chipsterl`)** — Dynamic NoPE-cosine chunk boundary segmentation and hierarchical KV notes from [`github.com/BlivionIaG/chipsterl`](https://github.com/BlivionIaG/chipsterl).
- **Engineering mechanisms implemented directly in `photon_kv.py`:** First-token attention sinks, high-norm singleton key outlier promotion, per-group-32 INT4 fine archive (`0 MiB` CPU offload), centered UINT8 axis-aligned bounding boxes (`aabb_u8`), GQA probability-sum drill aggregation (`gqa_prob_sum`), and a 16-band FP16 per-chunk key variance `logcosh` Jensen correction (`jensen_var_alpha`).

---

## License & Attribution

- **This repository (`src/lfm3_photon/`, `tests/`, docs, scripts):** **Apache License, Version 2.0** ([`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE)).
- **Base model weights & upstream Liquid AI files (`LiquidAI/LFM3-Omni-2B`):** Not distributed in this repository. When fetched and bundled by `lfm3-photon-convert`, upstream weights and files remain governed by **LFM Open License v1.0** (commercial use permitted up to `$10M USD` annual revenue; Section 4 requires retaining `LICENSE`, attribution notices, and modified-file notices).
- **Model card & experiment receipts:** See [`MODEL_CARD.md`](./MODEL_CARD.md), [`results/README.md`](./results/README.md), and [`experiments/REPORT.md`](./experiments/REPORT.md).
