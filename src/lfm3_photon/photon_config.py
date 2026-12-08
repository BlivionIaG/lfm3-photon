"""Configuration dataclass for zero-training and distilled PHOTON + Vektor2 LFM3-Omni conversion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict


VALID_MODES = ("stock", "photon_fixed", "vektor2_dynamic", "vektor2_outlier_bvh")
VALID_PREFILL_MODES = ("exact_then_compress", "block_hierarchical", "exact_dequant")
VALID_FINE_STORAGE = ("padded_fp16", "flat_int4")
VALID_DRILL_AGG_MODES = ("logit_max", "gqa_prob_sum", "gqa_prob_max")
VALID_BVH_BOX_MODES = ("sphere", "aabb_u8")


@dataclass
class PhotonLfm3Config:
    """Hyperparameters controlling hierarchical multi-resolution KV compression.

    Modes:
      - "stock": untouched stock Lfm3Attention baseline.
      - "photon_fixed": Fujitsu PHOTON fixed-size chunking (C1) + L2 hierarchy + optional BVH drill-down.
      - "vektor2_dynamic": Vektor2 NoPE cosine boundary router + forced modality edges + L2 hierarchy.
      - "vektor2_outlier_bvh": vektor2_dynamic + "Small Is Not Dead" singleton outlier promotion.
    """

    mode: str = "vektor2_outlier_bvh"
    chunk_size_l1: int = 4
    max_chunk_len: int = 8
    chunk_size_l2: int = 4
    use_l2_hierarchy: bool = True
    l2_threshold: int = 64
    top_k_l2: int = 16
    top_k_drill: int = 16
    sink_tokens: int = 16
    local_window: int = 256
    flush_stride: int = 32
    bvh_radius_beta: float = 0.25
    use_nope_cosine: bool = True
    nope_start_dim: int = 64
    use_forced_modality_boundaries: bool = True
    outlier_gamma: float = 2.5
    max_outlier_frac: float = 0.05
    cla_guided_drill: bool = False
    offload_fine_to_cpu: bool = False
    prefill_mode: str = "exact_then_compress"
    fine_storage: str = "padded_fp16"
    adaptive_drill_frac: float = 0.0
    top_k_drill_max: int = 128
    prefill_chunk_size: int = 8192
    drill_agg_mode: str = "logit_max"
    bvh_box_mode: str = "sphere"
    jensen_var_alpha: float = 0.0

    # Path A recovery extensions (fine-free pure-coarse + learned salience chunker + global LoRA)
    drop_fine_archive: bool = False
    use_learned_chunker: bool = False
    use_global_lora: bool = False
    lora_rank: int = 16
    lora_alpha: float = 32.0
    salience_outlier_frac: float = 0.03

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {self.mode!r}; expected one of {VALID_MODES}")
        if self.prefill_mode not in VALID_PREFILL_MODES:
            raise ValueError(
                f"Unsupported prefill_mode {self.prefill_mode!r}; expected one of {VALID_PREFILL_MODES}"
            )
        if self.fine_storage not in VALID_FINE_STORAGE:
            raise ValueError(
                f"Unsupported fine_storage {self.fine_storage!r}; expected one of {VALID_FINE_STORAGE}"
            )
        if not (0.0 <= float(self.adaptive_drill_frac) <= 1.0):
            raise ValueError(
                f"adaptive_drill_frac must be in [0, 1], got {self.adaptive_drill_frac}"
            )
        if int(self.top_k_drill_max) < int(self.top_k_drill):
            raise ValueError(
                f"top_k_drill_max ({self.top_k_drill_max}) must be >= top_k_drill ({self.top_k_drill})"
            )
        if int(self.prefill_chunk_size) < 0:
            raise ValueError(
                f"prefill_chunk_size must be >= 0, got {self.prefill_chunk_size}"
            )
        if self.drill_agg_mode not in VALID_DRILL_AGG_MODES:
            raise ValueError(
                f"Unsupported drill_agg_mode {self.drill_agg_mode!r}; expected one of {VALID_DRILL_AGG_MODES}"
            )
        if self.bvh_box_mode not in VALID_BVH_BOX_MODES:
            raise ValueError(
                f"Unsupported bvh_box_mode {self.bvh_box_mode!r}; expected one of {VALID_BVH_BOX_MODES}"
            )
        if float(self.jensen_var_alpha) < 0.0:
            raise ValueError(
                f"jensen_var_alpha must be >= 0.0, got {self.jensen_var_alpha}"
            )
        if self.chunk_size_l1 < 1:
            raise ValueError("chunk_size_l1 must be >= 1")
        if self.max_chunk_len < self.chunk_size_l1:
            self.max_chunk_len = self.chunk_size_l1
        if self.chunk_size_l2 < 2:
            raise ValueError("chunk_size_l2 must be >= 2")
        if self.local_window < 1:
            raise ValueError("local_window must be >= 1")

    @property
    def effective_max_chunk_len(self) -> int:
        if self.mode == "photon_fixed":
            return self.chunk_size_l1
        return self.max_chunk_len

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PhotonLfm3Config":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)
