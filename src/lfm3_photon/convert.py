"""Standalone reproducible converter: LiquidAI/LFM3-Omni-2B -> LFM3-Omni-2B-PHOTON."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Optional

from .photon_config import (
    VALID_BVH_BOX_MODES,
    VALID_DRILL_AGG_MODES,
    VALID_FINE_STORAGE,
    VALID_MODES,
    VALID_PREFILL_MODES,
    PhotonLfm3Config,
)
from .presets import PRESETS, get_preset


PKG_DIR = Path(__file__).resolve().parent

BUNDLED_RUNTIME_FILES = (
    "__init__.py",
    "photon_config.py",
    "photon_kv.py",
    "modeling_lfm3_photon.py",
    "modeling_lfm3_omni_photon.py",
)


def resolve_source_dir(src: str, local_files_only: bool = False) -> Path:
    """Resolve a local snapshot directory or download from Hugging Face Hub."""
    candidate = Path(src).expanduser()
    if candidate.is_dir():
        return candidate.resolve()

    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(repo_id=src, local_files_only=local_files_only)
    return Path(downloaded).resolve()


def convert_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    photon_cfg: PhotonLfm3Config,
    copy_weights: bool = False,
    model_card_path: Optional[Path] = None,
) -> Path:
    """Create a standalone HuggingFace-loadable LFM3-Omni-2B-PHOTON checkpoint."""
    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()
    if not (src_dir / "config.json").is_file():
        raise FileNotFoundError(f"Source config.json not found in {src_dir}")

    dst_dir.mkdir(parents=True, exist_ok=True)

    heavy_names = {"model.safetensors", "tokenizer.json"}
    for entry in sorted(src_dir.iterdir()):
        name = entry.name
        if name in ("config.json", ".gitattributes", "__pycache__"):
            continue
        dst_entry = dst_dir / name
        if dst_entry.exists() or dst_entry.is_symlink():
            if dst_entry.is_dir() and not dst_entry.is_symlink():
                shutil.rmtree(dst_entry)
            else:
                dst_entry.unlink()

        if entry.is_dir():
            if copy_weights:
                shutil.copytree(entry.resolve(), dst_entry, symlinks=False)
            else:
                os.symlink(entry.resolve(), dst_entry)
        elif (name in heavy_names or name.endswith(".safetensors")) and not copy_weights:
            os.symlink(entry.resolve(), dst_entry)
        else:
            shutil.copy2(entry.resolve(), dst_entry)

    for mod_name in BUNDLED_RUNTIME_FILES:
        src_mod = PKG_DIR / mod_name
        if not src_mod.is_file():
            raise FileNotFoundError(f"Bundled runtime module missing: {src_mod}")
        shutil.copy2(src_mod, dst_dir / mod_name)

    if model_card_path is not None:
        mc = Path(model_card_path).expanduser().resolve()
        if not mc.is_file():
            raise FileNotFoundError(f"Model card file not found: {mc}")
        shutil.copy2(mc, dst_dir / "README.md")

    with open(src_dir / "config.json", "r", encoding="utf-8") as f:
        cfg_json = json.load(f)

    cfg_json["photon_config"] = photon_cfg.to_dict()
    auto_map = dict(cfg_json.get("auto_map", {}))
    photon_cls = "modeling_lfm3_omni_photon.PhotonLfm3OmniForConditionalGeneration"
    for k in (
        "AutoModelForImageTextToText",
        "AutoModelForMultimodalLM",
        "AutoModelForSeq2SeqLM",
        "AutoModelForCausalLM",
    ):
        if k in auto_map or k == "AutoModelForMultimodalLM":
            auto_map[k] = photon_cls
    cfg_json["auto_map"] = auto_map

    with open(dst_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_json, f, indent=2)
        f.write("\n")

    return dst_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert LiquidAI/LFM3-Omni-2B to LFM3-Omni-2B-PHOTON (zero-training v5 defaults)."
    )
    p.add_argument(
        "--src",
        type=str,
        default="LiquidAI/LFM3-Omni-2B",
        help="Hugging Face repo ID or local snapshot directory of LiquidAI/LFM3-Omni-2B",
    )
    p.add_argument("--dst", type=Path, required=True, help="Output directory for converted HF checkpoint")
    p.add_argument(
        "--preset",
        type=str,
        default="v5",
        choices=tuple(PRESETS.keys()),
        help="Hyperparameter preset (default: v5)",
    )
    p.add_argument("--mode", type=str, default=None, choices=VALID_MODES)
    p.add_argument("--chunk-size", type=int, default=None)
    p.add_argument("--max-chunk-len", type=int, default=None)
    p.add_argument("--sink-tokens", type=int, default=None)
    p.add_argument("--local-window", type=int, default=None)
    p.add_argument("--top-k-drill", type=int, default=None)
    p.add_argument("--adaptive-drill-frac", type=float, default=None)
    p.add_argument("--top-k-drill-max", type=int, default=None)
    p.add_argument("--bvh-box-mode", type=str, default=None, choices=VALID_BVH_BOX_MODES)
    p.add_argument("--bvh-beta", type=float, default=None)
    p.add_argument("--drill-agg-mode", type=str, default=None, choices=VALID_DRILL_AGG_MODES)
    p.add_argument("--jensen-var-alpha", type=float, default=None)
    p.add_argument("--prefill-mode", type=str, default=None, choices=VALID_PREFILL_MODES)
    p.add_argument("--prefill-chunk-size", type=int, default=None)
    p.add_argument("--fine-storage", type=str, default=None, choices=VALID_FINE_STORAGE)
    p.add_argument("--outlier-gamma", type=float, default=None)
    p.add_argument("--max-outlier-frac", type=float, default=None)
    p.add_argument("--copy-weights", action="store_true", help="Copy files instead of symlinking (Hub-ready)")
    p.add_argument("--model-card", type=Path, default=None, help="Optional README.md/MODEL_CARD.md to copy")
    p.add_argument("--local-files-only", action="store_true", help="Do not hit network when resolving --src")
    return p


def main(argv: Optional[list[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    cfg_dict = get_preset(args.preset).to_dict()

    overrides = {
        "mode": args.mode,
        "chunk_size_l1": args.chunk_size,
        "max_chunk_len": args.max_chunk_len,
        "sink_tokens": args.sink_tokens,
        "local_window": args.local_window,
        "top_k_drill": args.top_k_drill,
        "adaptive_drill_frac": args.adaptive_drill_frac,
        "top_k_drill_max": args.top_k_drill_max,
        "bvh_box_mode": args.bvh_box_mode,
        "bvh_radius_beta": args.bvh_beta,
        "drill_agg_mode": args.drill_agg_mode,
        "jensen_var_alpha": args.jensen_var_alpha,
        "prefill_mode": args.prefill_mode,
        "prefill_chunk_size": args.prefill_chunk_size,
        "fine_storage": args.fine_storage,
        "outlier_gamma": args.outlier_gamma,
        "max_outlier_frac": args.max_outlier_frac,
    }
    for k, v in overrides.items():
        if v is not None:
            cfg_dict[k] = v

    photon_cfg = PhotonLfm3Config(**cfg_dict)
    src_dir = resolve_source_dir(args.src, local_files_only=args.local_files_only)

    default_mc = PKG_DIR.parent.parent / "MODEL_CARD.md"
    mc_path = args.model_card
    if mc_path is None and default_mc.is_file():
        mc_path = default_mc

    out = convert_checkpoint(
        src_dir=src_dir,
        dst_dir=args.dst,
        photon_cfg=photon_cfg,
        copy_weights=args.copy_weights,
        model_card_path=mc_path,
    )
    print(f"Converted {args.src} -> {out} (preset={args.preset}, copy_weights={args.copy_weights})")
    print(json.dumps(photon_cfg.to_dict(), indent=2))


if __name__ == "__main__":
    main()
