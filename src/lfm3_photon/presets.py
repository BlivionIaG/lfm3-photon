"""Reproducible hyperparameter presets for LFM3-Omni-2B-PHOTON."""

from __future__ import annotations

from typing import Callable, Dict

from .photon_config import PhotonLfm3Config


def build_stock_config() -> PhotonLfm3Config:
    """Unmodified stock LFM3-Omni-2B baseline (no KV compression)."""
    return PhotonLfm3Config(mode="stock")


def build_photon_v4_config() -> PhotonLfm3Config:
    """Zero-training PHOTON-KV v4 configuration (spherical BVH, exact_dequant, INT4 GPU)."""
    return PhotonLfm3Config(
        mode="vektor2_outlier_bvh",
        chunk_size_l1=6,
        max_chunk_len=10,
        chunk_size_l2=4,
        use_l2_hierarchy=False,
        l2_threshold=64,
        top_k_l2=16,
        top_k_drill=64,
        sink_tokens=16,
        local_window=2048,
        flush_stride=32,
        bvh_radius_beta=0.25,
        use_nope_cosine=True,
        nope_start_dim=64,
        use_forced_modality_boundaries=True,
        outlier_gamma=2.5,
        max_outlier_frac=0.02,
        cla_guided_drill=False,
        offload_fine_to_cpu=False,
        prefill_mode="exact_dequant",
        fine_storage="flat_int4",
        adaptive_drill_frac=0.04,
        top_k_drill_max=1024,
        prefill_chunk_size=8192,
        drill_agg_mode="logit_max",
        bvh_box_mode="sphere",
        jensen_var_alpha=0.0,
        drop_fine_archive=False,
        use_learned_chunker=False,
        use_global_lora=False,
        lora_rank=16,
        lora_alpha=32.0,
        salience_outlier_frac=0.02,
    )


def build_photon_v5_config() -> PhotonLfm3Config:
    """Final shipped PHOTON-KV v5 configuration (aabb_u8 + gqa_prob_sum + Jensen alpha=0.5)."""
    cfg = build_photon_v4_config().to_dict()
    cfg.update(
        bvh_box_mode="aabb_u8",
        bvh_radius_beta=0.3,
        drill_agg_mode="gqa_prob_sum",
        jensen_var_alpha=0.5,
    )
    return PhotonLfm3Config(**cfg)


PRESETS: Dict[str, Callable[[], PhotonLfm3Config]] = {
    "v5": build_photon_v5_config,
    "v4": build_photon_v4_config,
    "stock": build_stock_config,
}


def get_preset(name: str) -> PhotonLfm3Config:
    """Return a fresh PhotonLfm3Config instance for the named preset."""
    key = name.strip().lower()
    if key not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {tuple(PRESETS)}")
    return PRESETS[key]()
