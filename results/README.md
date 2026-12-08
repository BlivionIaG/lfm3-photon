# Experimental & Evaluation Receipts (`results/`)

All JSON files in this directory are verbatim outputs recorded on a single **AMD Radeon PRO V620 (`gfx1030`)** in `torch.float16` (`Python 3.12.16`, `PyTorch 2.12.0+rocm7.14.0`, `transformers 5.17.0`, PyTorch reference `causal_conv1d_fn` fallback).

> **Corpus provenance note:** Earlier runs (`screen_photon_omni.json`, `train_*`, `eval_photon_v2.json`, `eval_photon_v3.json`) used either the model's bundled Python/markdown files (`_load_real_corpus_tokens`) or a private mixed calibration corpus (`/home/chenco_adm/calib_v4/calib_mix.jsonl` on `par1-cs25`). The long-context v4/v5 benchmarks (`eval_photon_v4_maxctx.json`, `eval_photon_v5_jensen.json`) used 128,000 strictly unique non-repeating tokens from `calib_mix.jsonl`. External users reproducing this repo with `lfm3-photon-eval` can supply any local `.jsonl` / `.txt` file or stream a public dataset via `--hf-dataset` (e.g. `Salesforce/wikitext`).

## File Index

| Receipt File | Experiment / Milestone | Key Outcome |
| --- | --- | --- |
| [`screen_photon_omni.json`](./screen_photon_omni.json) | Initial 7-arm zero-training screening (`A0`..`A6`) | Identified singleton outliers + BVH as essential (`A5` 100% NIAH vs `55.6%`/`11.1%` without); exposed padded FP16 bloat and CPU-offload slowdown |
| [`screen_path_a_b.json`](./screen_path_a_b.json) | Combined multi-arm tracking ledger | Tracks zero-training baselines alongside `path_a`, `path_b`, `photon_v2`, `photon_v3`, `photon_v4`, and `photon_v5` |
| [`train_path_a.json`](./train_path_a.json) | Path A training log (300 steps, salience chunker + LoRA) | Val KL improved `0.2444 -> 0.1216` in `3,638s` |
| [`path_a_eval.json`](./path_a_eval.json) | Path A evaluation (pure-coarse, `drop_fine_archive=True`) | `2.32×` KV ratio at 32K, **but NIAH dropped to `44.4%` (`0/3` at 4K)** — rejected |
| [`path_b_fixed_c4.json`](./path_b_fixed_c4.json) | Path B v1 latent-trunk conversion (`C=4`, 600 steps) | Plateaued at `val_kl=3.2535`, `0%` NIAH (2K) — rejected |
| [`path_b_vektor2_dyn.json`](./path_b_vektor2_dyn.json) | Path B v1 dynamic router trunk (`600` steps) | Plateaued at `val_kl=3.4477`, `0%` NIAH (2K) — rejected |
| [`path_b_v2_c4.json`](./path_b_v2_c4.json) | Path B v2 extended trunk (`C=4`, `2,500` steps, ~2.8h) | Plateaued at `val_kl=2.2433` (`val_ppl=53.2`), `0%` NIAH (2K) — rejected |
| [`path_b_v2_c2.json`](./path_b_v2_c2.json) | Path B v2 extended trunk (`C=2`, `2,500` steps, ~3.1h) | Plateaued at `val_kl=1.6673` (`val_ppl=33.5`), `0%` NIAH (2K) — rejected |
| [`train_photon_v2.json`](./train_photon_v2.json) | PHOTON-KV v2 distillation log (300 steps) | Val KL `0.0339 -> 0.0230` (`4,444s`) |
| [`eval_photon_v2.json`](./eval_photon_v2.json) | PHOTON-KV v2 evaluation (`flat_int4` GPU, `local_window=512`) | `100%` NIAH (`4K–16K`), `1.86×` KV at 32K, but `8K KL=0.0995` and `Image KL=0.0228` — superseded |
| [`train_photon_v3.json`](./train_photon_v3.json) | PHOTON-KV v3 distillation log (150 steps, `2K/4K/8K`) | **Step 0 (`0.0113`) beat Step 150 (`0.0176`)** — proved short-context training overfits |
| [`eval_photon_v3.json`](./eval_photon_v3.json) | PHOTON-KV v3 evaluation (`4K–131K` + `64K` NIAH) | `15/15` NIAH to 64K, `1.87×` KV to 128K; still `Image KL=0.0033` — superseded |
| [`eval_photon_v4_maxctx.json`](./eval_photon_v4_maxctx.json) | 128K unique-token comparison: Stock vs `v3` vs `v4` | `v4` zero-training + `exact_dequant` + `local=2048` cut KL ~4× vs `v3`; `64K KL=0.0913` motivated v5 |
| [`eval_photon_v5_jensen.json`](./eval_photon_v5_jensen.json) | **Final shipped `v5` evaluation** (`Stock` vs `v4` vs `v5`) | `v5` cut `64K KL` nearly in half (`0.0922 -> 0.0492`), `128K KL=0.0086`, `9/9` NIAH, `<1e-5` Omni KL, `1.67×` KV, `2.24×` decode |
