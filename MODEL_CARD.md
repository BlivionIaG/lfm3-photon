---
base_model: LiquidAI/LFM3-Omni-2B
library_name: transformers
license: other
license_name: lfm1.0
license_link: LICENSE
pipeline_tag: any-to-any
tags:
- liquid
- lfm3
- lfm3-omni
- omni
- audio
- vision
- speech-to-speech
- edge
- conversational
- custom_code
- photon
- kv-cache-compression
- long-context
language:
- en
- ar
- zh
- fr
- de
- it
- ja
- ko
- pt
- es
- vi
- th
- id
- hi
- ru
- pl
- da
- el
- fi
- he
- nl
- sv
- tr
---

# LFM3-Omni-2B-PHOTON

**LFM3-Omni-2B-PHOTON** is an independent, zero-training KV-cache and long-context runtime adaptation of [`LiquidAI/LFM3-Omni-2B`](https://huggingface.co/LiquidAI/LFM3-Omni-2B). It is not an official Liquid AI release.

> **Modalities:** Accepts **text, image, video, and audio** inputs; outputs **text and speech** (does **not** generate images or video; `pipeline_tag: any-to-any` is inherited from upstream `LiquidAI/LFM3-Omni-2B` as Hugging Face Hub's standard omni-modal tag).

> **Code & Reproduction:** Full converter, evaluation suite, unit tests, and experiment archive are available at [`BlivionIaG/lfm3-photon`](https://github.com/BlivionIaG/lfm3-photon).

## Summary

- **Base weights are 100% untouched:** `model.safetensors` is identical to `LiquidAI/LFM3-Omni-2B` (no fine-tuning, no LoRA adapters, and no weight quantization).
- **Zero-training hierarchical KV compression:** Bundled `transformers` `auto_map` code replaces only the attention KV cache and prefill/decode runtime of the 6 global attention layers with a 5-tier hierarchical cache (`PHOTON` + `Vektor2` + singleton outlier promotion + INT4 GPU archive + Jensen variance correction).
- **What it is NOT:** This is **not** a from-scratch latent-trunk PHOTON pretrain. It keeps LFM3-Omni-2B's exact token-level weights and omni-modal encoders/decoders intact, and modifies how long-context KV state is stored and queried at inference time.
- **Measured result at 128K context (FP16, single GPU):** `1.67×` global KV-cache compression (`900.5 MiB` vs `1,500.0 MiB`, `0 MiB` CPU offload), `2.24×` faster single-token decode (`11.6 tok/s` vs `5.2 tok/s`), `9/9 (100%)` passkey NIAH across `32K / 64K / 127.5K`, and `KL = 0.0086` (`95.3%` top-1 match) relative to the unmodified stock baseline.

---

## Requirements & Compatibility

### Tested Software & Hardware Stack

- **Library:** Hugging Face `transformers` with `trust_remote_code=True`
- **Precision:** `torch.float16` (FP16)
- **Verified environment:** Python `3.12.16`, PyTorch `2.12.0+rocm7.14.0`, `transformers 5.17.0`, single AMD Radeon PRO V620 (`gfx1030`)
- **Memory:** Tested end-to-end up to `128,000` context tokens in `10,775 MiB` peak allocated GPU VRAM (`batch_size=1`, `0 MiB` CPU KV offload)

### Inference Engine Support

| Runtime / Engine | Status | Notes |
| --- | --- | --- |
| **Hugging Face `transformers`** (`trust_remote_code=True`) | **Supported (drop-in)** | Loads via bundled `auto_map` classes (`PhotonLfm3OmniForConditionalGeneration`) |
| **vLLM / SGLang / llama.cpp** | **Not supported out of the box** | External serving engines do not execute HF `auto_map` custom KV layouts; supporting PHOTON KV there requires a custom attention/KV backend |

### Current Runtime Constraints

- **Unpadded `batch_size=1`:** Transparent chunked prefill (`prefill_chunk_size=8192`) and `exact_dequant` prefill are implemented and verified for unpadded `batch_size=1`.
- **Short prompts (`<= 2,048` tokens):** Stay completely inside the exact FP16 local attention window (`local_window=2048`), so no KV compression is triggered on short prompts or short multimodal turns.

### Quickstart (`transformers`)

```python
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

model_id = "BlivionIaG/LFM3-Omni-2B-PHOTON"

processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForMultimodalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    dtype=torch.float16,
).to("cuda").eval()

messages = [
    {"role": "user", "content": [{"type": "text", "text": "Summarize the key points clearly."}]}
]
prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=prompt, return_tensors="pt").to("cuda")

with torch.no_grad():
    out = model.generate(
        **inputs,
        generation_mode="text",
        max_new_tokens=128,
        do_sample=False,
    )

reply = processor.tokenizer.decode(
    out[0, inputs["input_ids"].shape[1]:],
    skip_special_tokens=True,
)
print(reply)
```

For speech or interleaved text/speech generation (`generation_mode="audio"`), follow Liquid AI's recommended parameters: `audio_temperature=0.4` and `audio_repetition_penalty=1.2`.

---

## What We Did

`LiquidAI/LFM3-Omni-2B` uses a 24-layer hybrid text backbone (`hidden_size=2048`, `16` query heads, `4` KV heads, `head_dim=128`, `max_position_embeddings=128000`): `13` gated short-convolution layers, `5` sliding-window attention layers (`sliding_window=256` at layers `4, 8, 12, 16, 20`), and `6` global full-attention layers (at layers `2, 6, 10, 14, 18, 22`).

### 1. 5-Tier Hierarchical KV Cache on the 6 Global Attention Layers

Implemented in `PhotonLfm3Attention` and `PhotonHierarchicalLayer` (`photon_config.mode="vektor2_outlier_bvh"`):

1. **Attention sinks (`sink_tokens=16`):** The first 16 tokens are retained in exact FP16.
2. **Exact local window (`local_window=2048`, `flush_stride=32`):** The most recent 2,048 tokens are retained in exact FP16 and flushed into the archived tiers in strides of 32 tokens.
3. **Singleton outlier promotion (`outlier_gamma=2.5`, `max_outlier_frac=0.02`):** High-norm key tokens exceeding `gamma = 2.5` are promoted out of coarse chunking and retained in exact FP16 (in our long-context evaluations, `0.35%–0.57%` of archived tokens triggered promotion).
4. **Dynamic L1 semantic chunks + UINT8 AABB + 2nd-order Jensen correction:** Remaining archived tokens are segmented dynamically via cosine similarity on the upper 64 key dimensions (`use_nope_cosine=True`, `nope_start_dim=64`, target `chunk_size_l1=6`, `max_chunk_len=10`, mean chunk length `4.33–4.41` tokens in evaluation), with forced chunk boundaries at modality transitions (`use_forced_modality_boundaries=True`). Each chunk stores:
   - An FP16 key/value centroid.
   - A centered UINT8 axis-aligned bounding box (`bvh_box_mode="aabb_u8"`, `bvh_radius_beta=0.3`).
   - A 16-band FP16 per-chunk key variance vector (`var_b16_l1`) used to compute a bounded `logcosh` 2nd-order Jensen variance correction (`jensen_var_alpha=0.5`) on undrilled coarse chunk logits.
5. **Contiguous group-32 INT4 GPU archive + adaptive GQA drill-down:** Archived tokens are kept on GPU in a contiguous group-32 INT4 buffer (`fine_storage="flat_int4"`, `offload_fine_to_cpu=False`, `0 MiB` CPU offload). During decode, `drill_agg_mode="gqa_prob_sum"` aggregates coarse softmax probabilities across each KV head's 4 query heads and drills into `clamp(ceil(0.04 * N_chunks), 64, 1024)` exact-dequantized chunks (`top_k_drill=64`, `adaptive_drill_frac=0.04`, `top_k_drill_max=1024`).

### 2. Chunked Prefill & Tiled Sliding-Window Prefill

- **Transparent chunked prefill (`prefill_chunk_size=8192`, `prefill_mode="exact_dequant"`):** `PhotonLfm3OmniForConditionalGeneration.forward` processes unpadded `batch_size=1` prompts longer than `8,192` tokens in `8,192`-token chunks, evaluating global attention with `exact_dequant` against the dequantized INT4 archive (with `tile_q=128` for `k_len > 32768`).
- **Tiled sliding-window prefill (`TiledSwaLfm3Attention`):** On the 5 sliding-window attention layers, prompts with `q_len > 256` are tiled along the query axis to prevent long-context prefill VRAM spikes while remaining mathematically equivalent to standard SWA.
- **Untouched components:** All 13 convolution layers, the vision encoder, the audio encoder, the audio Depthformer, the tokenizer/processor, and all pretrained weights (`use_learned_chunker=False`, `use_global_lora=False`) are unchanged.

### 3. Methodology Note (Why Zero-Training)

Before finalizing this release, we also tested post-hoc latent-trunk training (LoRA + bridge) and short-context KV-adapter distillation. Neither improved long-context fidelity or retrieval over keeping the pretrained weights untouched, so this release ships zero weight modifications.

### 4. Repository File Changes (per LFM Open License v1.0 Section 4(b))

- **Modified:** `config.json` (added `photon_config` and updated `auto_map` for `AutoModelForImageTextToText`, `AutoModelForMultimodalLM`, and `AutoModelForSeq2SeqLM`), `README.md` (this model card).
- **Added:** `__init__.py`, `photon_config.py`, `photon_kv.py`, `modeling_lfm3_photon.py`, `modeling_lfm3_omni_photon.py`.
- **Unmodified:** `model.safetensors`, `LICENSE`, tokenizer/processor configurations, and upstream Liquid AI modeling/configuration source files.

---

## What We Measured

All measurements below were recorded on a single **AMD Radeon PRO V620 (`gfx1030`)** in `torch.float16` (`Python 3.12.16`, `PyTorch 2.12.0+rocm7.14.0`, `transformers 5.17.0`). Note that `causal_conv1d` was not installed in the test environment, so both Stock `LiquidAI/LFM3-Omni-2B` and `LFM3-Omni-2B-PHOTON` ran using `transformers`' PyTorch reference `causal_conv1d_fn` fallback.

### Long-Context Text Evaluation (`4K` to `128K`)

Evaluated on `128,000` unique non-repeating tokens from `calib_mix.jsonl` with a `256`-token continuation at each context length, compared directly against the unmodified Stock model (`batch_size=1`):

| Context | KL vs Stock ↓ | Top-1 Match ↑ | PPL (PHOTON / Stock) | Global KV VRAM (PHOTON / Stock) | Global KV Ratio | Decode Speed (PHOTON vs Stock) | Prefill Time (PHOTON / Stock) | Peak GPU VRAM (PHOTON / Stock) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **4,096** | `0.0005` | `98.8%` | `11.24` / `11.18` | `38.3` / `48.0 MiB` | `1.25×` | `22.8` vs `25.0 tok/s` (`0.91×`) | `0.8s` / `1.6s` | `4,594` / `4,623 MiB` |
| **16,384** | `0.0050` | `95.3%` | `6.28` / `6.23` | `123.0` / `192.0 MiB` | `1.56×` | `22.2` vs `15.6 tok/s` (`1.42×`) | `5.7s` / `4.8s` | `5,763` / `5,969 MiB` |
| **32,768** | `0.0249` | `93.0%` | `45.16` / `45.86` | `236.3` / `384.0 MiB` | `1.63×` | `18.5` vs `11.4 tok/s` (`1.62×`) | `17.0s` / `15.5s` | `7,100` / `7,438 MiB` |
| **65,536\*** | `0.0492` | `91.0%` | `94.47` / `90.84` | `463.8` / `768.0 MiB` | `1.66×` | `14.9` vs `6.4 tok/s` (`2.33×`) | `60.4s` / `48.2s` | `7,731` / `10,375 MiB` |
| **128,000** | `0.0086` | `95.3%` | `8.80` / `8.46` | `900.5` / `1,500.0 MiB` | `1.67×` | `11.6` vs `5.2 tok/s` (`2.24×`) | `201.3s` / `181.9s` | `10,775` / `11,743 MiB` |

\* The `65,536` split lands on a higher-entropy evaluation passage (`Stock PPL = 90.84`) with more diffuse attention. At `128,000` tokens, the `900.5 MiB` global KV budget breaks down into `486.9 MiB` for the coarse + local + sink + outlier tiers (`3.08×` vs dense) plus `413.6 MiB` for the GPU-resident flat INT4 archive (`0 MiB` CPU offload).

### Needle-in-a-Haystack (Unique Haystack, 5-Digit Passkey)

Tested across 3 needle depths (`15%`, `50%`, `85%`) at three context lengths on unique non-repeating haystack text:

| Context Length | Depths Tested | Exact Passkeys Recovered | Recall |
| --- | --- | --- | --- |
| **32,768** | `0.15`, `0.50`, `0.85` | `3 / 3` | `100.0%` |
| **65,536** | `0.15`, `0.50`, `0.85` | `3 / 3` | `100.0%` |
| **127,500** | `0.15`, `0.50`, `0.85` | `3 / 3` | `100.0%` |
| **Overall** | 9 probes | **9 / 9** | **100.0%** |

### Multimodal (Omni) Parity vs Stock

Measured on single-turn multimodal prompts (all under `2,048` tokens, inside the exact FP16 local window):

| Modality Check | Prompt / Output Size | KL vs Stock ↓ | Top-1 Match ↑ | Notes |
| --- | --- | --- | --- | --- |
| **Image** | `1,026` prompt tokens (`576` image) | `3.48e-6` | `100.0%` | Correct diagram identification |
| **Video** | `737` prompt tokens (`256` video) | `6.20e-6` | `100.0%` | Logit parity verified |
| **Audio-In** | `547` prompt tokens (`100` audio) | `6.71e-6` | `100.0%` | Logit parity verified |
| **Audio-Out (Depthformer)** | `16` audio frames | `7.31e-6` | `100.0%` | Finite waveform (`RMS = 0.1059`) |

### Standalone Export & Reload Verification

Reloading the exported checkpoint directory via `AutoModelForMultimodalLM.from_pretrained(..., trust_remote_code=True, dtype=torch.float16)` verified:
- `missing_keys = 0`, `unexpected_keys = 0`
- Single-call transparent `16,383`-token prefill + `256`-token decode vs Stock: `KL = 0.0051`, `top-1 = 95.3%`
- Image caption generation and 16-frame speech synthesis confirmed working end-to-end

### What Was Not Measured

The following were **not** evaluated for this conversion and remain unverified:
- Standard long-context downstream suites (e.g., RULER, LongBench, InfiniteBench)
- Multi-turn long conversations or multimodal prompts exceeding `2,048` tokens
- `batch_size > 1` or `torch.bfloat16`
- NVIDIA CUDA, CPU-only, or Apple Silicon inference

For general capability benchmarks of the underlying weights, see the upstream [`LiquidAI/LFM3-Omni-2B`](https://huggingface.co/LiquidAI/LFM3-Omni-2B) model card.

---

## License, Attribution & Credits

### License

This distribution is governed by the **LFM Open License v1.0** (included in [`LICENSE`](./LICENSE)), inherited from `LiquidAI/LFM3-Omni-2B`.
- Under Section 5, Commercial Use is permitted for entities whose annual revenue does not exceed `$10,000,000 USD` (with an exception for Qualified Non-Profit Organizations for Non-Commercial or Research Purposes).
- Under Section 4, any further redistribution must retain [`LICENSE`](./LICENSE), preserve upstream attribution notices, and keep prominent notices of modified files.

### Credits & Acknowledgements

- **Liquid AI** — Creators of [`LiquidAI/LFM3-Omni-2B`](https://huggingface.co/LiquidAI/LFM3-Omni-2B), whose weights, multimodal encoders/decoders, processor, and baseline implementation power this model.
- **PHOTON (Fujitsu Limited, RIKEN Center for AIP, Institute of Science Tokyo, Tokai University)** — Hierarchical multi-resolution context concepts inspired by *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation* (Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, and Akira Sakai, `arXiv:2512.20687`). Here those ideas are adapted strictly to runtime KV-cache compression rather than a pretrained latent-trunk model.
- **Vektor2 (`chipsterl`)** — Dynamic NoPE-cosine chunk segmentation and hierarchical KV ideas adapted from [`BlivionIaG/chipsterl`](https://github.com/BlivionIaG/chipsterl).
- **Additional KV techniques applied:** Singleton outlier promotion for high-norm key tokens outside coarse centroids, UINT8 centered axis-aligned bounding-box (`aabb_u8`) chunk representation, and 2nd-order Jensen key-variance correction on undrilled chunks.

### Upstream Citations

```bibtex
@article{liquidai2026lfm3,
  title   = {LFM3 Technical Report},
  author  = {Liquid AI},
  journal = {arXiv preprint arXiv:2612.00514},
  year    = {2026}
}
```

```bibtex
@article{liquidAI2026LFM3blog,
  author  = {Liquid AI},
  title   = {Introducing LFM3: Every Modality for Specialized Intelligence},
  journal = {Liquid AI Blog},
  year    = {2026},
  note    = {www.liquid.ai/blog/lfm3},
}
```
