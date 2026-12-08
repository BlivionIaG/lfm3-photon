"""Zero-training PHOTON + Vektor2 hierarchical KV conversion for LiquidAI/LFM3-Omni-2B."""

from .photon_config import PhotonLfm3Config
from .photon_kv import (
    PhotonHierarchicalLayer,
    compute_forced_boundaries,
    photon_hierarchical_attention,
    segment_tokens_to_chunks,
)
from .modeling_lfm3_photon import PhotonLfm3Attention, convert_model_in_place

__all__ = [
    "PhotonLfm3Config",
    "PhotonHierarchicalLayer",
    "PhotonLfm3Attention",
    "compute_forced_boundaries",
    "photon_hierarchical_attention",
    "segment_tokens_to_chunks",
    "convert_model_in_place",
]
