"""Core zero-training PHOTON + Vektor2 hierarchical KV cache and attention."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicLayer

from .photon_config import PhotonLfm3Config


def _quantize_int4_g32(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group-32 INT4 quantization (`[..., D]` -> `(packed uint8, scale fp16)`)."""
    head_dim = x.shape[-1]
    n_grp = head_dim // 32
    xf = x.float().reshape(*x.shape[:-1], n_grp, 32)
    max_abs = xf.abs().amax(dim=-1, keepdim=True)
    scale = (max_abs / 7.0).clamp_min(1e-6).to(torch.float16)
    q_int = torch.round(xf / scale.float()).clamp(-8, 7).to(torch.int32) + 8
    q_pair = q_int.reshape(*x.shape[:-1], head_dim // 2, 2)
    packed = ((q_pair[..., 0] & 0x0F) | ((q_pair[..., 1] & 0x0F) << 4)).to(torch.uint8)
    return packed, scale.squeeze(-1)


def _dequantize_int4_g32(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize packed group-32 INT4 (`uint8`, `fp16` scales) to FP32 `[..., D]`."""
    p_i = packed.to(torch.int32)
    lo = (p_i & 0x0F) - 8
    hi = ((p_i >> 4) & 0x0F) - 8
    n_grp = scale.shape[-1]
    q_int = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], n_grp, 32)
    return (q_int.float() * scale.float().unsqueeze(-1)).reshape(*packed.shape[:-1], n_grp * 32)


def _fake_quant_int4_g32(x: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator (STE) matching group-32 INT4 quantization noise."""
    xf = x.float()
    packed, scale = _quantize_int4_g32(xf)
    deq = _dequantize_int4_g32(packed, scale)
    return xf + (deq - xf).detach()


def _gather_flat_int4_drilled(
    layer: "PhotonHierarchicalLayer",
    flat_drill_idx: torch.Tensor,
    c_max: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather and dequantize `[B, H_kv, N_chunks]` drilled chunks from flat INT4 GPU store."""
    bsz, h_kv, n_chunks = flat_drill_idx.shape
    head_dim = layer._head_dim
    device = flat_drill_idx.device
    if layer.flat_fine_k_q is None or layer.flat_fine_k_q.shape[2] == 0 or layer.chunk_starts is None or layer.chunk_lens is None:
        n_tot = n_chunks * c_max
        return (
            torch.zeros((bsz, h_kv, n_tot, head_dim), dtype=torch.float32, device=device),
            torch.zeros((bsz, h_kv, n_tot, head_dim), dtype=torch.float32, device=device),
            torch.zeros((bsz, h_kv, n_tot), dtype=torch.bool, device=device),
        )
    cs = layer.chunk_starts[:, None, :].expand(bsz, h_kv, -1)
    cl = layer.chunk_lens[:, None, :].expand(bsz, h_kv, -1)
    st = torch.gather(cs, 2, flat_drill_idx).to(torch.long)
    ln = torch.gather(cl, 2, flat_drill_idx).to(torch.long)
    offs = torch.arange(c_max, device=device, dtype=torch.long).view(1, 1, 1, c_max)
    drilled_valid = (offs < ln.unsqueeze(-1)).reshape(bsz, h_kv, n_chunks * c_max)
    n_flat = layer.flat_fine_k_q.shape[2]
    tok_idx = (st.unsqueeze(-1) + offs).clamp_max(max(0, n_flat - 1)).reshape(bsz, h_kv, n_chunks * c_max)
    idx_q = tok_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim // 2)
    idx_s = tok_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim // 32)
    dk = _dequantize_int4_g32(
        torch.gather(layer.flat_fine_k_q, 2, idx_q),
        torch.gather(layer.flat_fine_k_s, 2, idx_s),
    )
    dv = _dequantize_int4_g32(
        torch.gather(layer.flat_fine_v_q, 2, idx_q),
        torch.gather(layer.flat_fine_v_s, 2, idx_s),
    )
    return dk, dv, drilled_valid


def compute_forced_boundaries(
    input_ids: Optional[torch.LongTensor],
    text_config: Any = None,
    omni_config: Any = None,
) -> Optional[torch.BoolTensor]:
    """Compute Vektor2-style forced chunk boundaries for LFM3-Omni sequences.

    Marks `True` at:
      - position 0
      - modality transitions among text / image / video / audio_in / audio_out
      - special / control / chat-template tokens (and the token immediately following one)
    """
    if input_ids is None or input_ids.numel() == 0:
        return None

    bsz, seq_len = input_ids.shape
    device = input_ids.device

    image_id = getattr(omni_config, "image_token_id", 125030) if omni_config is not None else 125030
    video_id = getattr(omni_config, "video_token_id", 125029) if omni_config is not None else 125029
    audio_id = getattr(omni_config, "audio_token_id", 125031) if omni_config is not None else 125031
    audio_out_id = getattr(omni_config, "audio_out_token_id", 125032) if omni_config is not None else 125032

    # Assign modality ID: 0=text, 1=image, 2=video, 3=audio_in, 4=audio_out
    mod = torch.zeros_like(input_ids, dtype=torch.int8)
    mod = torch.where(input_ids == image_id, torch.tensor(1, device=device, dtype=torch.int8), mod)
    mod = torch.where(input_ids == video_id, torch.tensor(2, device=device, dtype=torch.int8), mod)
    mod = torch.where(input_ids == audio_id, torch.tensor(3, device=device, dtype=torch.int8), mod)
    mod = torch.where(input_ids == audio_out_id, torch.tensor(4, device=device, dtype=torch.int8), mod)

    # Special/control tokens in LFM3 sit in [124890, 125100] (plus explicit bos/eos/pad)
    is_media = mod > 0
    is_ctrl = (input_ids >= 124890) & (input_ids <= 125100) & (~is_media)
    if text_config is not None:
        for attr in ("bos_token_id", "pad_token_id"):
            val = getattr(text_config, attr, None)
            if isinstance(val, int):
                is_ctrl = is_ctrl | (input_ids == val)
        eos_val = getattr(text_config, "eos_token_id", None)
        if isinstance(eos_val, int):
            is_ctrl = is_ctrl | (input_ids == eos_val)
        elif isinstance(eos_val, (list, tuple)):
            for ev in eos_val:
                is_ctrl = is_ctrl | (input_ids == int(ev))

    forced = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    forced[:, 0] = True
    if seq_len > 1:
        mod_change = mod[:, 1:] != mod[:, :-1]
        after_ctrl = is_ctrl[:, :-1]
        forced[:, 1:] = is_ctrl[:, 1:] | mod_change | after_ctrl
    return forced


def segment_tokens_to_chunks(
    k_states: torch.Tensor,
    forced_boundaries: Optional[torch.Tensor],
    cfg: PhotonLfm3Config,
) -> Tuple[List[List[Tuple[int, int]]], torch.Tensor]:
    """Segment `[B, H_kv, T, D]` keys into contiguous `(start, length)` chunks per batch row.

    Returns:
      - `chunks_per_row`: list of length `B`, each a list of `(start_idx, length)` tuples
        covering `[0, T)` with `1 <= length <= cfg.effective_max_chunk_len`.
      - `boundary_probs`: `[B, T]` float32 tensor of Vektor2 cosine boundary probabilities.
    """
    bsz, _, seq_len, head_dim = k_states.shape
    device = k_states.device
    if seq_len == 0:
        return [[] for _ in range(bsz)], torch.empty((bsz, 0), dtype=torch.float32, device=device)

    if forced_boundaries is None:
        forced = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        forced[:, 0] = True
    else:
        forced = forced_boundaries.to(device=device, dtype=torch.bool).clone()
        forced[:, 0] = True

    if cfg.mode == "photon_fixed":
        p_t = torch.zeros((bsz, seq_len), dtype=torch.float32, device=device)
        p_t[:, 0] = 1.0
        c1 = cfg.chunk_size_l1
        chunks_per_row: List[List[Tuple[int, int]]] = []
        forced_cpu = forced.detach().cpu().tolist()
        for b in range(bsz):
            f_row = forced_cpu[b]
            row_chunks: List[Tuple[int, int]] = []
            start = 0
            while start < seq_len:
                end = min(start + c1, seq_len)
                # Respect forced modality/control boundaries inside the fixed chunk
                for t in range(start + 1, end):
                    if f_row[t]:
                        end = t
                        break
                row_chunks.append((start, end - start))
                start = end
            chunks_per_row.append(row_chunks)
        return chunks_per_row, p_t

    # Vektor2 dynamic cosine boundary router (computed in FP32 on NoPE key half)
    nope_start = min(cfg.nope_start_dim, head_dim // 2) if cfg.use_nope_cosine else 0
    u = k_states[:, :, :, nope_start:].float()  # [B, H_kv, T, D_u]
    u = u.permute(0, 2, 1, 3).reshape(bsz, seq_len, -1)  # [B, T, H_kv * D_u]

    p_t = torch.ones((bsz, seq_len), dtype=torch.float32, device=device)
    if seq_len > 1:
        cos = F.cosine_similarity(u[:, 1:], u[:, :-1], dim=-1, eps=1e-6)
        p_t[:, 1:] = 0.5 * (1.0 - cos.clamp(-1.0, 1.0))

    max_len = cfg.effective_max_chunk_len
    target_frac = min(1.0, max(0.05, 1.0 / float(cfg.chunk_size_l1)))

    p_cpu = p_t.detach().cpu().tolist()
    forced_cpu = forced.detach().cpu().tolist()
    chunks_per_row = []

    for b in range(bsz):
        p_row = p_cpu[b]
        f_row = forced_cpu[b]
        non_forced_p = [p_row[t] for t in range(1, seq_len) if not f_row[t]]
        if non_forced_p:
            sorted_p = sorted(non_forced_p)
            q_idx = min(len(sorted_p) - 1, max(0, int(round((1.0 - target_frac) * (len(sorted_p) - 1)))))
            tau = sorted_p[q_idx]
        else:
            tau = 0.5

        is_bound = [f_row[t] or (p_row[t] >= tau) for t in range(seq_len)]
        is_bound[0] = True

        row_chunks = []
        start = 0
        while start < seq_len:
            limit = min(start + max_len, seq_len)
            next_b = None
            for t in range(start + 1, limit):
                if is_bound[t]:
                    next_b = t
                    break
            if next_b is None:
                if limit < seq_len and is_bound[limit]:
                    next_b = limit
                elif limit == seq_len:
                    next_b = seq_len
                else:
                    # Run exceeds max_len: split at the highest cosine boundary inside (start, limit]
                    best_t = limit
                    best_p = -1.0
                    for t in range(start + 1, limit + 1):
                        if p_row[t] > best_p:
                            best_p = p_row[t]
                            best_t = t
                    next_b = best_t
            row_chunks.append((start, next_b - start))
            start = next_b
        chunks_per_row.append(row_chunks)

    return chunks_per_row, p_t


class LearnedKVChunker(nn.Module):
    """Lightweight FP32 salience-weighted KV chunker and mass adapter (Path A).

    Zero-initialized at creation so Step-0 matches zero-training PHOTON identically.
    """

    def __init__(self, num_kv_heads: int = 4, head_dim: int = 128) -> None:
        super().__init__()
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        hidden = max(32, head_dim // 2)
        self.salience_net = nn.Sequential(
            nn.Linear(2 * head_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.salience_net[-1].weight)
        nn.init.zeros_(self.salience_net[-1].bias)

        self.k_delta_w = nn.Parameter(torch.zeros(num_kv_heads, head_dim, head_dim, dtype=torch.float32))
        self.v_delta_w = nn.Parameter(torch.zeros(num_kv_heads, head_dim, head_dim, dtype=torch.float32))
        self.log_mass_scale = nn.Parameter(torch.ones(1, num_kv_heads, 1, dtype=torch.float32))
        self.log_mass_bias = nn.Parameter(torch.zeros(1, num_kv_heads, 1, dtype=torch.float32))

    def score_salience(self, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Compute FP32 salience logits matching `k, v` leading dims `[..., D]` -> `[...]`."""
        feats = torch.cat([k.float(), v.float()], dim=-1)
        return self.salience_net(feats).squeeze(-1)

    def pool_chunks(
        self,
        fine_k: torch.Tensor,
        fine_v: torch.Tensor,
        fine_valid: torch.Tensor,
        sal_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool `[B, H_kv, M, C_max, D]` chunks into `[B, H_kv, M, D]` + `log_mass` (`[B, H_kv, M]`)."""
        fk_f = fine_k.float()
        fv_f = fine_v.float()
        raw_counts = fine_valid.float().sum(dim=-1)  # [B, H_kv, M]
        nonempty = raw_counts > 0.0
        safe_counts = raw_counts.clamp_min(1.0)

        if sal_logits is None:
            w = fine_valid.float() / safe_counts.unsqueeze(-1)
        else:
            masked_sal = sal_logits.float().masked_fill(~fine_valid, -1e9)
            w = F.softmax(masked_sal, dim=-1)
            w = torch.where(fine_valid, w, torch.zeros_like(w))

        k_pool = (fk_f * w.unsqueeze(-1)).sum(dim=-2)  # [B, H_kv, M, D]
        v_pool = (fv_f * w.unsqueeze(-1)).sum(dim=-2)

        k_out = k_pool + torch.einsum("bhmd,hde->bhme", k_pool, self.k_delta_w)
        v_out = v_pool + torch.einsum("bhmd,hde->bhme", v_pool, self.v_delta_w)

        raw_log_m = torch.log(safe_counts) * self.log_mass_scale + self.log_mass_bias
        log_mass = torch.where(nonempty, raw_log_m, torch.full_like(raw_counts, float("-inf")))
        return k_out, v_out, log_mass


class PhotonHierarchicalLayer(DynamicLayer):
    """Transformers `DynamicLayer` storing multi-resolution PHOTON + Vektor2 KV hierarchy."""

    is_sliding = False
    is_croppable = True

    def __init__(
        self,
        photon_config: PhotonLfm3Config,
        layer_idx: int,
        learned_chunker: Optional[LearnedKVChunker] = None,
    ) -> None:
        super().__init__()
        self.cfg = photon_config
        self.layer_idx = layer_idx
        self.learned_chunker = learned_chunker
        self._seq_len = 0
        self._batch_size = 0
        self._num_kv_heads = 0
        self._head_dim = 0

        # Exact sinks and recent sliding window
        self.k_sink: Optional[torch.Tensor] = None
        self.v_sink: Optional[torch.Tensor] = None
        self.k_local: Optional[torch.Tensor] = None
        self.v_local: Optional[torch.Tensor] = None
        self.local_forced: Optional[torch.Tensor] = None

        # Level-1 chunk archive: [B, H_kv, M1, D]
        self.k_l1: Optional[torch.Tensor] = None
        self.v_l1: Optional[torch.Tensor] = None
        self.log_mass_l1: Optional[torch.Tensor] = None  # [B, H_kv, M1] fp32
        self.radius_l1: Optional[torch.Tensor] = None    # [B, H_kv, M1] fp32
        self.k_rad_u8: Optional[torch.Tensor] = None     # [B, H_kv, M1, D] uint8
        self.k_rad_s: Optional[torch.Tensor] = None      # [B, H_kv, M1, 1] fp16
        self.var_b16_l1: Optional[torch.Tensor] = None   # [B, H_kv, M1, 16] fp16
        self.fine_k: Optional[torch.Tensor] = None       # [B, H_kv, M1, C_max, D]
        self.fine_v: Optional[torch.Tensor] = None       # [B, H_kv, M1, C_max, D]
        self.fine_valid: Optional[torch.Tensor] = None   # [B, H_kv, M1, C_max] bool
        # Flat zero-padding INT4 GPU fine store: [B, H_kv, N_flat, D//2] uint8 + [B, H_kv, N_flat, D//32] fp16
        self.flat_fine_k_q: Optional[torch.Tensor] = None
        self.flat_fine_k_s: Optional[torch.Tensor] = None
        self.flat_fine_v_q: Optional[torch.Tensor] = None
        self.flat_fine_v_s: Optional[torch.Tensor] = None
        self.chunk_starts: Optional[torch.Tensor] = None  # [B, M1] int32
        self.chunk_lens: Optional[torch.Tensor] = None    # [B, M1] int16

        # Level-2 super-chunk archive: [B, H_kv, M2, D]
        self.k_l2: Optional[torch.Tensor] = None
        self.v_l2: Optional[torch.Tensor] = None
        self.log_mass_l2: Optional[torch.Tensor] = None  # [B, H_kv, M2] fp32
        self.radius_l2: Optional[torch.Tensor] = None    # [B, H_kv, M2] fp32

        # Vektor2 "Small Is Not Dead" promoted outlier bank: [B, H_kv, O, D]
        self.k_out: Optional[torch.Tensor] = None
        self.v_out: Optional[torch.Tensor] = None
        self._mse_ema: Optional[torch.Tensor] = None  # [B, H_kv] fp32

        # Telemetry
        self.total_archived_tokens: int = 0
        self.total_chunks_l1: int = 0
        self.total_outliers: int = 0
        self.last_boundary_probs_mean: float = 0.0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        self._batch_size, self._num_kv_heads, _, self._head_dim = key_states.shape
        self.is_initialized = True

    def get_seq_length(self) -> int:
        return self._seq_len

    def get_max_length(self) -> int:
        return -1

    def get_mask_sizes(self, query_length: int) -> Tuple[int, int]:
        return self._seq_len + query_length, 0

    def reset(self) -> None:
        self._seq_len = 0
        self.k_sink = None
        self.v_sink = None
        self.k_local = None
        self.v_local = None
        self.local_forced = None
        self.k_l1 = None
        self.v_l1 = None
        self.log_mass_l1 = None
        self.radius_l1 = None
        self.k_rad_u8 = None
        self.k_rad_s = None
        self.var_b16_l1 = None
        self.fine_k = None
        self.fine_v = None
        self.fine_valid = None
        self.flat_fine_k_q = None
        self.flat_fine_k_s = None
        self.flat_fine_v_q = None
        self.flat_fine_v_s = None
        self.chunk_starts = None
        self.chunk_lens = None
        self.k_l2 = None
        self.v_l2 = None
        self.log_mass_l2 = None
        self.radius_l2 = None
        self.k_out = None
        self.v_out = None
        self._mse_ema = None
        self.total_archived_tokens = 0
        self.total_chunks_l1 = 0
        self.total_outliers = 0
        self.is_initialized = False

    def crop(self, tokens_to_remove: int) -> None:
        # Cropping inside a compressed archive is only supported when tokens lie in k_local
        if tokens_to_remove == 0:
            return
        n_rm = abs(tokens_to_remove) if tokens_to_remove < 0 else max(0, self._seq_len - tokens_to_remove)
        if n_rm == 0:
            return
        if self.k_local is not None and n_rm <= self.k_local.shape[-2]:
            self.k_local = self.k_local[..., :-n_rm, :]
            self.v_local = self.v_local[..., :-n_rm, :]
            if self.local_forced is not None:
                self.local_forced = self.local_forced[:, :-n_rm]
            self._seq_len -= n_rm
        else:
            self.reset()

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if not self.is_initialized or self._seq_len == 0:
            return
        idx_cpu = indices.cpu() if self.cfg.offload_fine_to_cpu else indices
        for attr in ("k_sink", "v_sink", "k_local", "v_local", "local_forced", "k_l1", "v_l1", "log_mass_l1", "radius_l1", "k_rad_u8", "k_rad_s", "var_b16_l1", "k_l2", "v_l2", "log_mass_l2", "radius_l2", "k_out", "v_out", "_mse_ema", "flat_fine_k_q", "flat_fine_k_s", "flat_fine_v_q", "flat_fine_v_s", "chunk_starts", "chunk_lens"):
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, val[indices])
        for attr in ("fine_k", "fine_v", "fine_valid"):
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, val[idx_cpu if val.device.type == "cpu" else indices])
        self._batch_size = int(indices.shape[0])

    def batch_repeat_interleave(self, repeats: int) -> None:
        if not self.is_initialized or self._seq_len == 0:
            return
        for attr in ("k_sink", "v_sink", "k_local", "v_local", "local_forced", "k_l1", "v_l1", "log_mass_l1", "radius_l1", "k_rad_u8", "k_rad_s", "var_b16_l1", "fine_k", "fine_v", "fine_valid", "flat_fine_k_q", "flat_fine_k_s", "flat_fine_v_q", "flat_fine_v_s", "chunk_starts", "chunk_lens", "k_l2", "v_l2", "log_mass_l2", "radius_l2", "k_out", "v_out", "_mse_ema"):
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, val.repeat_interleave(repeats, dim=0))
        self._batch_size *= repeats

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args,
        forced_boundaries: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Ingest new `(k, v)` tokens into Sinks / Local window and flush overflow into L1/L2."""
        self.ingest(key_states, value_states, forced_boundaries=forced_boundaries)
        return key_states, value_states

    def ingest(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        forced_boundaries: Optional[torch.Tensor] = None,
    ) -> None:
        if key_states.shape[-2] == 0:
            return
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        bsz, _, n_new, _ = key_states.shape
        device = key_states.device
        if forced_boundaries is None:
            fb = torch.zeros((bsz, n_new), dtype=torch.bool, device=device)
        else:
            fb = forced_boundaries.to(device=device, dtype=torch.bool)
            if fb.shape[1] != n_new:
                fb = fb[:, -n_new:]

        # 1. Fill attention sink buffer first
        sink_cur = 0 if self.k_sink is None else self.k_sink.shape[-2]
        sink_rem = max(0, self.cfg.sink_tokens - sink_cur)
        take_sink = min(sink_rem, n_new)
        if take_sink > 0:
            ks_add = key_states[:, :, :take_sink, :]
            vs_add = value_states[:, :, :take_sink, :]
            if self.k_sink is None:
                self.k_sink = ks_add.contiguous()
                self.v_sink = vs_add.contiguous()
            else:
                self.k_sink = torch.cat([self.k_sink, ks_add], dim=-2)
                self.v_sink = torch.cat([self.v_sink, vs_add], dim=-2)

        # 2. Append remaining tokens to local sliding window
        if take_sink < n_new:
            kl_add = key_states[:, :, take_sink:, :]
            vl_add = value_states[:, :, take_sink:, :]
            fb_add = fb[:, take_sink:]
            if self.k_local is None:
                self.k_local = kl_add.contiguous()
                self.v_local = vl_add.contiguous()
                self.local_forced = fb_add.contiguous()
            else:
                self.k_local = torch.cat([self.k_local, kl_add], dim=-2)
                self.v_local = torch.cat([self.v_local, vl_add], dim=-2)
                self.local_forced = torch.cat([self.local_forced, fb_add], dim=-1)

        self._seq_len += n_new

        # 3. Flush overflow from local window into Level-1/Level-2 PHOTON hierarchy
        if self.k_local is not None:
            w_cur = self.k_local.shape[-2]
            trigger = self.cfg.local_window + (0 if n_new > 1 else self.cfg.flush_stride)
            if w_cur > trigger:
                n_flush = w_cur - self.cfg.local_window
                k_flush = self.k_local[:, :, :n_flush, :]
                v_flush = self.v_local[:, :, :n_flush, :]
                fb_flush = self.local_forced[:, :n_flush] if self.local_forced is not None else None
                self.k_local = self.k_local[:, :, n_flush:, :].contiguous()
                self.v_local = self.v_local[:, :, n_flush:, :].contiguous()
                if self.local_forced is not None:
                    self.local_forced = self.local_forced[:, n_flush:].contiguous()
                self._archive_tokens(k_flush, v_flush, fb_flush)

    def _archive_tokens(
        self,
        k_flush: torch.Tensor,
        v_flush: torch.Tensor,
        fb_flush: Optional[torch.Tensor],
    ) -> None:
        bsz, h_kv, n_flush, head_dim = k_flush.shape
        if n_flush == 0:
            return

        fb_arg = fb_flush if self.cfg.use_forced_modality_boundaries else None
        chunks_per_row, p_t = segment_tokens_to_chunks(k_flush, fb_arg, self.cfg)
        self.last_boundary_probs_mean = float(p_t.mean().item()) if p_t.numel() > 0 else 0.0

        c_max = self.cfg.effective_max_chunk_len
        m_batch = max(len(r) for r in chunks_per_row)
        device = k_flush.device
        dtype = k_flush.dtype

        fine_k_new = torch.zeros((bsz, h_kv, m_batch, c_max, head_dim), dtype=dtype, device=device)
        fine_v_new = torch.zeros((bsz, h_kv, m_batch, c_max, head_dim), dtype=dtype, device=device)
        fine_valid_new = torch.zeros((bsz, h_kv, m_batch, c_max), dtype=torch.bool, device=device)

        # Scatter tokens into [B, H_kv, M_batch, C_max, D]
        for b in range(bsz):
            for g, (st, ln) in enumerate(chunks_per_row[b]):
                fine_k_new[b, :, g, :ln, :] = k_flush[b, :, st : st + ln, :]
                fine_v_new[b, :, g, :ln, :] = v_flush[b, :, st : st + ln, :]
                fine_valid_new[b, :, g, :ln] = True

        # Initial FP32 centroids and per-token squared Euclidean distances
        fk_f = fine_k_new.float()
        fv_f = fine_v_new.float()
        valid_f = fine_valid_new.float()
        counts = valid_f.sum(dim=-1).clamp_min(1.0)  # [B, H_kv, M_batch]
        mu_k = (fk_f * valid_f.unsqueeze(-1)).sum(dim=-2) / counts.unsqueeze(-1)  # [B, H_kv, M_batch, D]
        diff_sq = ((fk_f - mu_k.unsqueeze(-2)) ** 2).sum(dim=-1)  # [B, H_kv, M_batch, C_max]
        diff_sq = torch.where(fine_valid_new, diff_sq, torch.zeros_like(diff_sq))

        sal_logits = (
            self.learned_chunker.score_salience(fine_k_new, fine_v_new)
            if self.learned_chunker is not None
            else None
        )

        # Vektor2 "Small Is Not Dead" + learned salience singleton outlier promotion
        out_frac = (
            self.cfg.salience_outlier_frac
            if (self.cfg.top_k_drill == 0 and self.cfg.drop_fine_archive and self.cfg.salience_outlier_frac > 0.0)
            else (self.cfg.max_outlier_frac if self.cfg.mode == "vektor2_outlier_bvh" else 0.0)
        )
        if out_frac > 0.0:
            batch_mse = diff_sq.sum(dim=(-2, -1)) / valid_f.sum(dim=(-2, -1)).clamp_min(1.0)  # [B, H_kv]
            if self._mse_ema is None:
                self._mse_ema = batch_mse
            else:
                self._mse_ema = 0.8 * self._mse_ema + 0.2 * batch_mse

            max_out = int(math.floor(out_frac * float(n_flush)))
            head_mean_mse = batch_mse.mean(dim=1, keepdim=True)  # [B, 1]
            head_mean_dist = diff_sq.mean(dim=1)  # [B, M_batch, C_max]
            if sal_logits is not None:
                # Combine learned salience with distance-aware norm ratio
                sal_score = sal_logits.mean(dim=1) + torch.log1p(head_mean_dist / head_mean_mse.clamp_min(1e-4).unsqueeze(-1))
                shared_cand = fine_valid_new[:, 0]
            else:
                sal_score = head_mean_dist
                shared_cand = fine_valid_new[:, 0] & (head_mean_dist > (self.cfg.outlier_gamma * head_mean_mse.unsqueeze(-1)))

            if max_out > 0 and bool(shared_cand.any()):
                flat_valid = fine_valid_new.reshape(bsz, h_kv, -1).clone()
                flat_k = fine_k_new.reshape(bsz, h_kv, -1, head_dim)
                flat_v = fine_v_new.reshape(bsz, h_kv, -1, head_dim)
                k_take = min(max_out, flat_k.shape[-2])
                shared_flat = torch.where(shared_cand, sal_score, torch.full_like(sal_score, -1e9)).reshape(bsz, -1)
                s_vals, s_idx = torch.topk(shared_flat, k=k_take, dim=-1)

                keep_counts = (s_vals > -1e8).sum(dim=-1)
                min_keep = int(keep_counts.min().item()) if bsz > 1 else int(keep_counts[0].item())
                max_keep = int(keep_counts.max().item())
                if max_keep > 0:
                    if bsz == 1:
                        sel = s_idx[0, :max_keep]
                        flat_valid[0, :, sel] = False
                        fine_valid_new = flat_valid.view(bsz, h_kv, m_batch, c_max)
                        out_k = flat_k[:, :, sel, :]
                        out_v = flat_v[:, :, sel, :]
                    else:
                        if min_keep > 0:
                            sel = s_idx[:, :min_keep]
                            for b_i in range(bsz):
                                flat_valid[b_i, :, sel[b_i]] = False
                            fine_valid_new = flat_valid.view(bsz, h_kv, m_batch, c_max)
                            idx_exp = sel[:, None, :, None].expand(bsz, h_kv, min_keep, head_dim)
                            out_k = torch.gather(flat_k, 2, idx_exp)
                            out_v = torch.gather(flat_v, 2, idx_exp)
                        else:
                            out_k = None
                            out_v = None

                    if out_k is not None:
                        if self.k_out is None:
                            self.k_out = out_k.contiguous()
                            self.v_out = out_v.contiguous()
                        else:
                            self.k_out = torch.cat([self.k_out, out_k], dim=-2)
                            self.v_out = torch.cat([self.v_out, out_v], dim=-2)
                        self.total_outliers += int(out_k.shape[-2])

        # Recompute exact L1 centroids, log_mass, and radius after any outlier promotion
        if self.learned_chunker is not None:
            k_l1_f, v_l1_f, log_mass_new = self.learned_chunker.pool_chunks(
                fine_k_new, fine_v_new, fine_valid_new, sal_logits=sal_logits
            )
            k_l1_new = k_l1_f.to(dtype)
            v_l1_new = v_l1_f.to(dtype)
        else:
            valid_f = fine_valid_new.float()
            raw_counts = valid_f.sum(dim=-1)  # [B, H_kv, M_batch]
            nonempty = raw_counts > 0.0
            safe_counts = raw_counts.clamp_min(1.0)
            k_l1_new = ((fk_f * valid_f.unsqueeze(-1)).sum(dim=-2) / safe_counts.unsqueeze(-1)).to(dtype)
            v_l1_new = ((fv_f * valid_f.unsqueeze(-1)).sum(dim=-2) / safe_counts.unsqueeze(-1)).to(dtype)
            log_mass_new = torch.where(
                nonempty,
                torch.log(safe_counts),
                torch.full_like(raw_counts, float("-inf")),
            )

        dist_new = torch.linalg.vector_norm(fk_f - k_l1_new.float().unsqueeze(-2), dim=-1)
        dist_new = torch.where(fine_valid_new, dist_new, torch.zeros_like(dist_new))
        radius_new = dist_new.max(dim=-1).values  # [B, H_kv, M_batch] fp32

        k_rad_u8_new = None
        k_rad_s_new = None
        var_b16_new = None
        if self.cfg.bvh_box_mode == "aabb_u8" or self.cfg.jensen_var_alpha > 0.0:
            diff_k = torch.where(
                fine_valid_new.unsqueeze(-1),
                fk_f - k_l1_new.float().unsqueeze(-2),
                torch.zeros_like(fk_f),
            )
            if self.cfg.bvh_box_mode == "aabb_u8":
                k_rad_d = diff_k.abs().max(dim=-2).values  # [B, H_kv, M_batch, D]
                scale_rad = (k_rad_d.amax(dim=-1, keepdim=True) / 255.0).clamp_min(1e-6)
                k_rad_u8_new = torch.round(k_rad_d / scale_rad).clamp(0, 255).to(torch.uint8)
                k_rad_s_new = scale_rad.to(torch.float16)
            if self.cfg.jensen_var_alpha > 0.0:
                raw_cnt = fine_valid_new.float().sum(dim=-1).clamp_min(1.0).unsqueeze(-1)
                var_d = (diff_k * diff_k).sum(dim=-2) / raw_cnt  # [B, H_kv, M_batch, D]
                n_bands = 16 if head_dim % 16 == 0 else 1
                var_b16_new = (
                    var_d.view(bsz, h_kv, m_batch, n_bands, head_dim // n_bands)
                    .mean(dim=-1)
                    .to(torch.float16)
                )

        store_fine = not (self.cfg.top_k_drill == 0 and self.cfg.drop_fine_archive)
        if store_fine and self.cfg.fine_storage == "flat_int4":
            base_off = 0 if self.flat_fine_k_q is None else int(self.flat_fine_k_q.shape[2])
            lens_new = fine_valid_new[:, 0].sum(dim=-1).to(torch.int16)  # [B, M_batch]
            starts_new = (
                base_off + torch.cumsum(lens_new.to(torch.int32), dim=-1) - lens_new.to(torch.int32)
            ).to(torch.int32)
            if bsz == 1:
                sel_mask = fine_valid_new[0, 0]
                fk_flat = fine_k_new[0][:, sel_mask, :].unsqueeze(0)
                fv_flat = fine_v_new[0][:, sel_mask, :].unsqueeze(0)
            else:
                max_v = max(1, max(int(fine_valid_new[b_i, 0].sum().item()) for b_i in range(bsz)))
                fk_flat = torch.zeros((bsz, h_kv, max_v, head_dim), dtype=dtype, device=device)
                fv_flat = torch.zeros((bsz, h_kv, max_v, head_dim), dtype=dtype, device=device)
                for b_i in range(bsz):
                    sel_b = fine_valid_new[b_i, 0]
                    nv = int(sel_b.sum().item())
                    if nv > 0:
                        fk_flat[b_i, :, :nv, :] = fine_k_new[b_i][:, sel_b, :]
                        fv_flat[b_i, :, :nv, :] = fine_v_new[b_i][:, sel_b, :]
            if fk_flat.shape[2] > 0:
                fk_q_new, fk_s_new = _quantize_int4_g32(fk_flat)
                fv_q_new, fv_s_new = _quantize_int4_g32(fv_flat)
            else:
                fk_q_new = torch.empty((bsz, h_kv, 0, head_dim // 2), dtype=torch.uint8, device=device)
                fk_s_new = torch.empty((bsz, h_kv, 0, head_dim // 32), dtype=torch.float16, device=device)
                fv_q_new = torch.empty((bsz, h_kv, 0, head_dim // 2), dtype=torch.uint8, device=device)
                fv_s_new = torch.empty((bsz, h_kv, 0, head_dim // 32), dtype=torch.float16, device=device)
            if self.flat_fine_k_q is None:
                self.flat_fine_k_q = fk_q_new
                self.flat_fine_k_s = fk_s_new
                self.flat_fine_v_q = fv_q_new
                self.flat_fine_v_s = fv_s_new
                self.chunk_starts = starts_new
                self.chunk_lens = lens_new
            else:
                self.flat_fine_k_q = torch.cat([self.flat_fine_k_q, fk_q_new], dim=2)
                self.flat_fine_k_s = torch.cat([self.flat_fine_k_s, fk_s_new], dim=2)
                self.flat_fine_v_q = torch.cat([self.flat_fine_v_q, fv_q_new], dim=2)
                self.flat_fine_v_s = torch.cat([self.flat_fine_v_s, fv_s_new], dim=2)
                self.chunk_starts = torch.cat([self.chunk_starts, starts_new], dim=1)
                self.chunk_lens = torch.cat([self.chunk_lens, lens_new], dim=1)
            fk_store = None
            fv_store = None
            fval_store = None
        elif store_fine:
            fine_k_new = torch.where(fine_valid_new.unsqueeze(-1), fine_k_new, torch.zeros_like(fine_k_new))
            fine_v_new = torch.where(fine_valid_new.unsqueeze(-1), fine_v_new, torch.zeros_like(fine_v_new))
            if self.cfg.offload_fine_to_cpu:
                fk_store = fine_k_new.detach().to("cpu", non_blocking=False)
                fv_store = fine_v_new.detach().to("cpu", non_blocking=False)
                fval_store = fine_valid_new.detach().to("cpu", non_blocking=False)
            else:
                fk_store = fine_k_new
                fv_store = fine_v_new
                fval_store = fine_valid_new
        else:
            fk_store = None
            fv_store = None
            fval_store = None

        if self.k_l1 is None:
            self.k_l1 = k_l1_new
            self.v_l1 = v_l1_new
            self.log_mass_l1 = log_mass_new
            self.radius_l1 = radius_new
            self.k_rad_u8 = k_rad_u8_new
            self.k_rad_s = k_rad_s_new
            self.var_b16_l1 = var_b16_new
            self.fine_k = fk_store
            self.fine_v = fv_store
            self.fine_valid = fval_store
        else:
            self.k_l1 = torch.cat([self.k_l1, k_l1_new], dim=2)
            self.v_l1 = torch.cat([self.v_l1, v_l1_new], dim=2)
            self.log_mass_l1 = torch.cat([self.log_mass_l1, log_mass_new], dim=2)
            self.radius_l1 = torch.cat([self.radius_l1, radius_new], dim=2)
            if k_rad_u8_new is not None:
                self.k_rad_u8 = k_rad_u8_new if self.k_rad_u8 is None else torch.cat([self.k_rad_u8, k_rad_u8_new], dim=2)
                self.k_rad_s = k_rad_s_new if self.k_rad_s is None else torch.cat([self.k_rad_s, k_rad_s_new], dim=2)
            if var_b16_new is not None:
                self.var_b16_l1 = var_b16_new if self.var_b16_l1 is None else torch.cat([self.var_b16_l1, var_b16_new], dim=2)
            if store_fine and self.fine_k is not None and fk_store is not None:
                self.fine_k = torch.cat([self.fine_k, fk_store], dim=2)
                self.fine_v = torch.cat([self.fine_v, fv_store], dim=2)
                self.fine_valid = torch.cat([self.fine_valid, fval_store], dim=2)

        self.total_archived_tokens += n_flush
        self.total_chunks_l1 = int(self.k_l1.shape[2])

        # Maintain Level-2 bottom-up super-chunk summaries for complete C2 groups
        if self.cfg.use_l2_hierarchy:
            self._sync_level2()

    def _sync_level2(self) -> None:
        if self.k_l1 is None:
            return
        c2 = self.cfg.chunk_size_l2
        m1 = self.k_l1.shape[2]
        m2_target = m1 // c2
        m2_cur = 0 if self.k_l2 is None else self.k_l2.shape[2]
        if m2_target <= m2_cur:
            return

        start_l1 = m2_cur * c2
        end_l1 = m2_target * c2
        n_groups = m2_target - m2_cur

        k_grp = self.k_l1[:, :, start_l1:end_l1, :].float().view(self._batch_size, self._num_kv_heads, n_groups, c2, self._head_dim)
        v_grp = self.v_l1[:, :, start_l1:end_l1, :].float().view(self._batch_size, self._num_kv_heads, n_groups, c2, self._head_dim)
        lm_grp = self.log_mass_l1[:, :, start_l1:end_l1].view(self._batch_size, self._num_kv_heads, n_groups, c2)
        rad_grp = self.radius_l1[:, :, start_l1:end_l1].view(self._batch_size, self._num_kv_heads, n_groups, c2)

        mass_grp = torch.where(torch.isfinite(lm_grp), torch.exp(lm_grp), torch.zeros_like(lm_grp))  # [B, H_kv, G2, C2]
        tot_mass = mass_grp.sum(dim=-1)  # [B, H_kv, G2]
        nonempty = tot_mass > 0.0
        safe_mass = tot_mass.clamp_min(1.0)

        w = (mass_grp / safe_mass.unsqueeze(-1)).unsqueeze(-1)
        k_l2_new = (k_grp * w).sum(dim=-2).to(self.dtype)
        v_l2_new = (v_grp * w).sum(dim=-2).to(self.dtype)
        lm_l2_new = torch.where(nonempty, torch.log(safe_mass), torch.full_like(tot_mass, float("-inf")))

        # Triangle-inequality upper-bound radius across non-empty children
        child_dist = torch.linalg.vector_norm(k_grp - k_l2_new.float().unsqueeze(-2), dim=-1) + rad_grp
        child_dist = torch.where(mass_grp > 0.0, child_dist, torch.zeros_like(child_dist))
        rad_l2_new = child_dist.max(dim=-1).values

        if self.k_l2 is None:
            self.k_l2 = k_l2_new
            self.v_l2 = v_l2_new
            self.log_mass_l2 = lm_l2_new
            self.radius_l2 = rad_l2_new
        else:
            self.k_l2 = torch.cat([self.k_l2, k_l2_new], dim=2)
            self.v_l2 = torch.cat([self.v_l2, v_l2_new], dim=2)
            self.log_mass_l2 = torch.cat([self.log_mass_l2, lm_l2_new], dim=2)
            self.radius_l2 = torch.cat([self.radius_l2, rad_l2_new], dim=2)

    def vram_bytes(self) -> Dict[str, int]:
        def _nbytes(t: Optional[torch.Tensor], on_cpu: bool = False) -> int:
            if t is None:
                return 0
            is_cpu = t.device.type == "cpu"
            if is_cpu != on_cpu:
                return 0
            return int(t.numel() * t.element_size())

        sink_b = _nbytes(self.k_sink) + _nbytes(self.v_sink)
        local_b = _nbytes(self.k_local) + _nbytes(self.v_local)
        l1_b = (
            _nbytes(self.k_l1)
            + _nbytes(self.v_l1)
            + _nbytes(self.log_mass_l1)
            + _nbytes(self.radius_l1)
            + _nbytes(self.k_rad_u8)
            + _nbytes(self.k_rad_s)
            + _nbytes(self.var_b16_l1)
        )
        l2_b = _nbytes(self.k_l2) + _nbytes(self.v_l2) + _nbytes(self.log_mass_l2) + _nbytes(self.radius_l2)
        out_b = _nbytes(self.k_out) + _nbytes(self.v_out)
        fine_gpu_b = (
            _nbytes(self.fine_k)
            + _nbytes(self.fine_v)
            + _nbytes(self.fine_valid)
            + _nbytes(self.flat_fine_k_q)
            + _nbytes(self.flat_fine_k_s)
            + _nbytes(self.flat_fine_v_q)
            + _nbytes(self.flat_fine_v_s)
            + _nbytes(self.chunk_starts)
            + _nbytes(self.chunk_lens)
        )
        fine_cpu_b = (
            _nbytes(self.fine_k, on_cpu=True)
            + _nbytes(self.fine_v, on_cpu=True)
            + _nbytes(self.fine_valid, on_cpu=True)
        )
        elem_sz = 2 if self.dtype == torch.float16 or self.dtype == torch.bfloat16 else 4
        dense_equiv = 2 * self._batch_size * self._num_kv_heads * self._seq_len * self._head_dim * elem_sz
        total_gpu = sink_b + local_b + l1_b + l2_b + out_b + fine_gpu_b
        return {
            "sink": sink_b,
            "local": local_b,
            "l1_coarse": l1_b,
            "l2_coarse": l2_b,
            "outliers": out_b,
            "fine_gpu": fine_gpu_b,
            "fine_cpu": fine_cpu_b,
            "total_gpu": total_gpu,
            "coarse_only_gpu": sink_b + local_b + l1_b + l2_b + out_b,
            "dense_equiv_gpu": dense_equiv,
        }

    def reconstruct_past_kv(self, dtype: torch.dtype) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Reconstruct exact `[1, H_kv, prev_len, D]` past KV on device for single-sequence (`bsz == 1`) tiled prefill."""
        if self._batch_size != 1:
            raise ValueError(f"reconstruct_past_kv requires bsz == 1, got {self._batch_size}")
        ks: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        if self.k_sink is not None and self.v_sink is not None:
            ks.append(self.k_sink.to(dtype))
            vs.append(self.v_sink.to(dtype))
        if self.k_out is not None and self.v_out is not None:
            ks.append(self.k_out.to(dtype))
            vs.append(self.v_out.to(dtype))
        if self.flat_fine_k_q is not None and self.flat_fine_v_q is not None:
            ks.append(_dequantize_int4_g32(self.flat_fine_k_q, self.flat_fine_k_s).to(dtype))
            vs.append(_dequantize_int4_g32(self.flat_fine_v_q, self.flat_fine_v_s).to(dtype))
        elif self.fine_k is not None and self.fine_v is not None and self.fine_valid is not None:
            dev = self.k_local.device if self.k_local is not None else self.k_sink.device  # type: ignore[union-attr]
            fk = self.fine_k.to(dev, dtype=dtype)
            fv = self.fine_v.to(dev, dtype=dtype)
            fval = self.fine_valid.to(dev)
            m0 = fval[0, 0].reshape(-1)
            ks.append(fk.reshape(fk.shape[0], fk.shape[1], -1, fk.shape[-1])[:, :, m0, :])
            vs.append(fv.reshape(fv.shape[0], fv.shape[1], -1, fv.shape[-1])[:, :, m0, :])
        if self.k_local is not None and self.v_local is not None:
            ks.append(self.k_local.to(dtype))
            vs.append(self.v_local.to(dtype))
        if not ks:
            return None, None
        return torch.cat(ks, dim=2), torch.cat(vs, dim=2)


def _score_and_norm(
    q_grp: torch.Tensor,
    keys: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Compute `[B, H_kv, G, Q, N]` float32 attention logits for `q_grp` `[B, H_kv, G, Q, D]` and `keys` `[B, H_kv, N, D]`."""
    return torch.einsum("bhgqd,bhnd->bhgqn", q_grp.float(), keys.float()) * scaling


def _effective_top_k_drill(cfg: PhotonLfm3Config, n_active_l1: int) -> int:
    if cfg.top_k_drill <= 0 or n_active_l1 <= 0:
        return 0
    k = cfg.top_k_drill
    if cfg.adaptive_drill_frac > 0.0:
        k = max(
            k,
            min(
                cfg.top_k_drill_max,
                int(math.ceil(cfg.adaptive_drill_frac * float(n_active_l1))),
            ),
        )
    return min(k, n_active_l1)


def _compute_l1_box_and_jensen(
    q_grp: torch.Tensor,
    layer: PhotonHierarchicalLayer,
    active_l1_idx: Optional[torch.Tensor],
    n_active_l1: int,
    m1: int,
    s1_raw: torch.Tensor,
    lm_l1_act: torch.Tensor,
    rad_l1_act: torch.Tensor,
    scaling: float,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Compute BVH selection score (`sphere` or `aabb_u8`) and optional 16-band `logcosh` Jensen correction."""
    bsz, h_kv, g_rep, q_len, head_dim = q_grp.shape
    cfg = layer.cfg
    q_f = q_grp.float()

    if cfg.bvh_box_mode == "aabb_u8" and layer.k_rad_u8 is not None and layer.k_rad_s is not None:
        if active_l1_idx is not None and n_active_l1 < m1:
            k_rad_u8 = torch.gather(layer.k_rad_u8, 2, active_l1_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim))
            k_rad_s = torch.gather(layer.k_rad_s, 2, active_l1_idx.unsqueeze(-1))
        else:
            k_rad_u8 = layer.k_rad_u8
            k_rad_s = layer.k_rad_s
        k_rad = k_rad_u8.float() * k_rad_s.float()
        s_ext = torch.einsum("bhgqd,bhmd->bhgqm", q_f.abs(), k_rad) * scaling
        s1_sel = s1_raw + cfg.bvh_radius_beta * s_ext
    else:
        q_norm = torch.linalg.vector_norm(q_f, dim=-1, keepdim=True)
        s1_sel = s1_raw + (cfg.bvh_radius_beta * scaling) * q_norm * rad_l1_act[:, :, None, None, :]

    s1_sel = torch.where(
        torch.isfinite(lm_l1_act[:, :, None, None, :]),
        s1_sel,
        torch.full_like(s1_sel, float("-inf")),
    )

    jensen_delta: Optional[torch.Tensor] = None
    if cfg.jensen_var_alpha > 0.0 and layer.var_b16_l1 is not None:
        n_bands = int(layer.var_b16_l1.shape[-1])
        if active_l1_idx is not None and n_active_l1 < m1:
            var_b = torch.gather(layer.var_b16_l1, 2, active_l1_idx.unsqueeze(-1).expand(-1, -1, -1, n_bands))
        else:
            var_b = layer.var_b16_l1
        q_sq_b = (q_f * q_f).view(bsz, h_kv, g_rep, q_len, n_bands, head_dim // n_bands).sum(dim=-1)
        var_s = ((scaling * scaling) * torch.einsum("bhgqk,bhmk->bhgqm", q_sq_b, var_b.float())).clamp_min(0.0)
        sig = var_s.sqrt()
        jensen_delta = cfg.jensen_var_alpha * (sig + torch.log1p(torch.exp(-2.0 * sig)) - math.log(2.0))

    return s1_sel, jensen_delta


def _hierarchical_attn_q1(
    q_grp: torch.Tensor,
    layer: PhotonHierarchicalLayer,
    scaling: float,
    cla_shared: Optional[Dict[str, torch.Tensor]] = None,
    cla_layer_key: Optional[str] = None,
) -> torch.Tensor:
    """Fast `Q == 1` decode path for `photon_hierarchical_attention`."""
    bsz, h_kv, g_rep, q_len, head_dim = q_grp.shape
    cfg = layer.cfg
    device = q_grp.device
    q_norm = torch.linalg.vector_norm(q_grp.float(), dim=-1, keepdim=True)

    logit_parts: List[torch.Tensor] = []
    val_parts: List[torch.Tensor] = []

    if layer.k_sink is not None and layer.k_sink.shape[-2] > 0:
        logit_parts.append(_score_and_norm(q_grp, layer.k_sink, scaling))
        val_parts.append(layer.v_sink.float())

    m1 = 0 if layer.k_l1 is None else layer.k_l1.shape[2]
    if m1 > 0:
        c2 = cfg.chunk_size_l2
        m2 = 0 if layer.k_l2 is None else layer.k_l2.shape[2]
        use_l2 = cfg.use_l2_hierarchy and (m1 > cfg.l2_threshold) and (m2 > 0)

        cla_entry = (
            cla_shared.get(cla_layer_key)
            if (cfg.cla_guided_drill and cla_shared is not None and cla_layer_key is not None)
            else None
        )
        cla_valid = (
            cla_entry is not None
            and cla_entry.get("m1") == m1
            and cla_entry.get("m2") == m2
            and cla_entry.get("use_l2") == use_l2
        )

        if use_l2:
            s2_raw = _score_and_norm(q_grp, layer.k_l2, scaling)
            if cfg.top_k_l2 > 0:
                k2 = min(cfg.top_k_l2, m2)
                if cla_valid and cla_entry.get("exp_l2_idx") is not None and cla_entry["exp_l2_idx"].shape[-1] == k2:
                    exp_l2_idx = cla_entry["exp_l2_idx"]
                else:
                    s2_sel = s2_raw + (cfg.bvh_radius_beta * scaling) * q_norm * layer.radius_l2[:, :, None, None, :]
                    s2_sel = torch.where(
                        torch.isfinite(layer.log_mass_l2[:, :, None, None, :]),
                        s2_sel,
                        torch.full_like(s2_sel, float("-inf")),
                    )
                    s2_agg = s2_sel.amax(dim=(2, 3))
                    _, exp_l2_idx = torch.topk(s2_agg, k=k2, dim=-1)

                l2_expanded = torch.zeros((bsz, h_kv, m2), dtype=torch.bool, device=device)
                l2_expanded.scatter_(2, exp_l2_idx, True)

                l2_logits = s2_raw + layer.log_mass_l2[:, :, None, None, :]
                l2_logits = l2_logits.masked_fill(l2_expanded[:, :, None, None, :], float("-inf"))
                logit_parts.append(l2_logits)
                val_parts.append(layer.v_l2.float())

                child_offsets = torch.arange(c2, device=device).view(1, 1, 1, c2)
                active_l1_idx = (exp_l2_idx.unsqueeze(-1) * c2 + child_offsets).reshape(bsz, h_kv, k2 * c2)
                tail_start = m2 * c2
                if tail_start < m1:
                    tail_idx = torch.arange(tail_start, m1, device=device).view(1, 1, -1).expand(bsz, h_kv, -1)
                    active_l1_idx = torch.cat([active_l1_idx, tail_idx], dim=-1)
            else:
                exp_l2_idx = None
                l2_logits = s2_raw + layer.log_mass_l2[:, :, None, None, :]
                logit_parts.append(l2_logits)
                val_parts.append(layer.v_l2.float())
                tail_start = m2 * c2
                active_l1_idx = (
                    torch.arange(tail_start, m1, device=device).view(1, 1, -1).expand(bsz, h_kv, -1)
                    if tail_start < m1
                    else torch.empty((bsz, h_kv, 0), dtype=torch.long, device=device)
                )
        else:
            exp_l2_idx = None
            active_l1_idx = torch.arange(m1, device=device).view(1, 1, m1).expand(bsz, h_kv, m1)

        n_active_l1 = active_l1_idx.shape[-1]
        if n_active_l1 > 0:
            if n_active_l1 == m1:
                k_l1_act = layer.k_l1
                v_l1_act = layer.v_l1
                lm_l1_act = layer.log_mass_l1
                rad_l1_act = layer.radius_l1
            else:
                idx_d = active_l1_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)
                k_l1_act = torch.gather(layer.k_l1, 2, idx_d)
                v_l1_act = torch.gather(layer.v_l1, 2, idx_d)
                lm_l1_act = torch.gather(layer.log_mass_l1, 2, active_l1_idx)
                rad_l1_act = torch.gather(layer.radius_l1, 2, active_l1_idx)

            s1_raw = _score_and_norm(q_grp, k_l1_act, scaling)
            s1_sel, jensen_delta = _compute_l1_box_and_jensen(
                q_grp, layer, active_l1_idx, n_active_l1, m1, s1_raw, lm_l1_act, rad_l1_act, scaling
            )

            k_drill = _effective_top_k_drill(cfg, n_active_l1)
            if k_drill > 0:
                if (
                    cla_valid
                    and cla_entry.get("drill_pos") is not None
                    and cla_entry["drill_pos"].shape[-1] == k_drill
                ):
                    drill_pos = cla_entry["drill_pos"]
                    drilled_local_mask = torch.zeros((bsz, h_kv, n_active_l1), dtype=torch.bool, device=device)
                    drilled_local_mask.scatter_(2, drill_pos, True)
                    global_drill_idx = torch.gather(active_l1_idx, 2, drill_pos)
                else:
                    if cfg.drill_agg_mode == "gqa_prob_sum":
                        s1_agg = F.softmax(s1_sel + lm_l1_act[:, :, None, None, :], dim=-1).sum(dim=(2, 3))
                    elif cfg.drill_agg_mode == "gqa_prob_max":
                        s1_agg = F.softmax(s1_sel + lm_l1_act[:, :, None, None, :], dim=-1).amax(dim=(2, 3))
                    else:
                        s1_agg = s1_sel.amax(dim=(2, 3))
                    _, drill_pos = torch.topk(s1_agg, k=k_drill, dim=-1)
                    drilled_local_mask = torch.zeros((bsz, h_kv, n_active_l1), dtype=torch.bool, device=device)
                    drilled_local_mask.scatter_(2, drill_pos, True)
                    global_drill_idx = torch.gather(active_l1_idx, 2, drill_pos)
                    if cfg.cla_guided_drill and cla_shared is not None and cla_layer_key is not None:
                        cla_shared[cla_layer_key] = {
                            "m1": m1,
                            "m2": m2,
                            "use_l2": use_l2,
                            "exp_l2_idx": exp_l2_idx,
                            "drill_pos": drill_pos,
                        }

                l1_logits = s1_raw + lm_l1_act[:, :, None, None, :]
                if jensen_delta is not None:
                    l1_logits = l1_logits + jensen_delta
                l1_logits = l1_logits.masked_fill(drilled_local_mask[:, :, None, None, :], float("-inf"))
                logit_parts.append(l1_logits)
                val_parts.append(v_l1_act.float())

                if cfg.fine_storage == "flat_int4" and layer.chunk_starts is not None:
                    c_max = cfg.effective_max_chunk_len
                    drilled_k, drilled_v, drilled_valid = _gather_flat_int4_drilled(layer, global_drill_idx, c_max)
                else:
                    c_max = layer.fine_k.shape[3]
                    if cfg.offload_fine_to_cpu:
                        g_cpu = global_drill_idx.cpu()
                        g_kd = g_cpu[:, :, :, None, None].expand(-1, -1, -1, c_max, head_dim)
                        g_kv_mask = g_cpu[:, :, :, None].expand(-1, -1, -1, c_max)
                        drilled_k = torch.gather(layer.fine_k, 2, g_kd).to(device=device, non_blocking=False)
                        drilled_v = torch.gather(layer.fine_v, 2, g_kd).to(device=device, non_blocking=False)
                        drilled_valid = torch.gather(layer.fine_valid, 2, g_kv_mask).to(device=device, non_blocking=False)
                    else:
                        g_kd = global_drill_idx[:, :, :, None, None].expand(-1, -1, -1, c_max, head_dim)
                        g_kv_mask = global_drill_idx[:, :, :, None].expand(-1, -1, -1, c_max)
                        drilled_k = torch.gather(layer.fine_k, 2, g_kd)
                        drilled_v = torch.gather(layer.fine_v, 2, g_kd)
                        drilled_valid = torch.gather(layer.fine_valid, 2, g_kv_mask)

                    drilled_k = drilled_k.reshape(bsz, h_kv, k_drill * c_max, head_dim)
                    drilled_v = drilled_v.reshape(bsz, h_kv, k_drill * c_max, head_dim)
                    drilled_valid = drilled_valid.reshape(bsz, h_kv, k_drill * c_max)

                s0_raw = _score_and_norm(q_grp, drilled_k, scaling)
                s0_raw = s0_raw.masked_fill(~drilled_valid[:, :, None, None, :], float("-inf"))
                logit_parts.append(s0_raw)
                val_parts.append(drilled_v.float())
            else:
                l1_logits = s1_raw + lm_l1_act[:, :, None, None, :]
                if jensen_delta is not None:
                    l1_logits = l1_logits + jensen_delta
                logit_parts.append(l1_logits)
                val_parts.append(v_l1_act.float())

    if layer.k_out is not None and layer.k_out.shape[-2] > 0:
        logit_parts.append(_score_and_norm(q_grp, layer.k_out, scaling))
        val_parts.append(layer.v_out.float())

    if layer.k_local is not None and layer.k_local.shape[-2] > 0:
        logit_parts.append(_score_and_norm(q_grp, layer.k_local, scaling))
        val_parts.append(layer.v_local.float())

    all_logits = torch.cat(logit_parts, dim=-1)
    all_vals = torch.cat(val_parts, dim=-2)
    attn_probs = F.softmax(all_logits, dim=-1, dtype=torch.float32)
    out = torch.einsum("bhgqn,bhnd->bhgqd", attn_probs, all_vals)
    return out.reshape(bsz, h_kv * g_rep, q_len, head_dim).to(q_grp.dtype)


def _hierarchical_attn_per_query(
    q_grp: torch.Tensor,
    layer: PhotonHierarchicalLayer,
    scaling: float,
    local_causal_q_offset: Optional[int],
) -> torch.Tensor:
    """Strictly per-query causal hierarchical attention when `Q > 1` (zero future-query leakage)."""
    bsz, h_kv, g_rep, q_len, head_dim = q_grp.shape
    cfg = layer.cfg
    device = q_grp.device
    q_norm = torch.linalg.vector_norm(q_grp.float(), dim=-1, keepdim=True)  # [B, H_kv, G, Q, 1]

    # Shared non-drilled context: Sinks + Outliers + Local
    shared_logits: List[torch.Tensor] = []
    shared_vals: List[torch.Tensor] = []

    if layer.k_sink is not None and layer.k_sink.shape[-2] > 0:
        shared_logits.append(_score_and_norm(q_grp, layer.k_sink, scaling))
        shared_vals.append(layer.v_sink.float())

    if layer.k_out is not None and layer.k_out.shape[-2] > 0:
        shared_logits.append(_score_and_norm(q_grp, layer.k_out, scaling))
        shared_vals.append(layer.v_out.float())

    if layer.k_local is not None and layer.k_local.shape[-2] > 0:
        s_loc = _score_and_norm(q_grp, layer.k_local, scaling)
        if local_causal_q_offset is not None:
            w_cur = layer.k_local.shape[-2]
            q_pos = (local_causal_q_offset + torch.arange(q_len, device=device)).unsqueeze(1)
            k_pos = torch.arange(w_cur, device=device).unsqueeze(0)
            s_loc = s_loc.masked_fill((k_pos > q_pos).view(1, 1, 1, q_len, w_cur), float("-inf"))
        shared_logits.append(s_loc)
        shared_vals.append(layer.v_local.float())

    m1 = 0 if layer.k_l1 is None else layer.k_l1.shape[2]
    if m1 == 0:
        all_logits = torch.cat(shared_logits, dim=-1)
        all_vals = torch.cat(shared_vals, dim=-2)
        probs = F.softmax(all_logits, dim=-1, dtype=torch.float32)
        out = torch.einsum("bhgqn,bhnd->bhgqd", probs, all_vals)
        return out.reshape(bsz, h_kv * g_rep, q_len, head_dim).to(q_grp.dtype)

    # Compute full-hierarchy L2 and L1 raw scores across Q
    c2 = cfg.chunk_size_l2
    m2 = 0 if layer.k_l2 is None else layer.k_l2.shape[2]
    use_l2 = cfg.use_l2_hierarchy and (m1 > cfg.l2_threshold) and (m2 > 0)

    s1_all = _score_and_norm(q_grp, layer.k_l1, scaling)  # [B, H_kv, G, Q, M1]
    s2_all = _score_and_norm(q_grp, layer.k_l2, scaling) if use_l2 else None

    q_chunk = 32
    out_chunks: List[torch.Tensor] = []
    shared_logits_cat = torch.cat(shared_logits, dim=-1)
    shared_vals_cat = torch.cat(shared_vals, dim=-2)  # [B, H_kv, N_sh, D]

    for qs in range(0, q_len, q_chunk):
        qe = min(qs + q_chunk, q_len)
        qc = qe - qs
        q_sub = q_grp[:, :, :, qs:qe, :]
        qn_sub = q_norm[:, :, :, qs:qe, :]

        # Determine per-query active L1 mask and L2 coarse logits
        part_logits: List[torch.Tensor] = [shared_logits_cat[:, :, :, qs:qe, :]]
        part_ctx_out = torch.zeros((bsz, h_kv, g_rep, qc, head_dim), dtype=torch.float32, device=device)

        if use_l2:
            assert s2_all is not None
            s2_sub = s2_all[:, :, :, qs:qe, :]  # [B, H_kv, G, qc, M2]
            if cfg.top_k_l2 > 0:
                k2 = min(cfg.top_k_l2, m2)
                s2_sel = s2_sub + (cfg.bvh_radius_beta * scaling) * qn_sub * layer.radius_l2[:, :, None, None, :]
                s2_sel = torch.where(
                    torch.isfinite(layer.log_mass_l2[:, :, None, None, :]),
                    s2_sel,
                    torch.full_like(s2_sel, float("-inf")),
                )
                s2_agg = s2_sel.amax(dim=2)  # [B, H_kv, qc, M2] -> per query!
                _, exp_l2_idx = torch.topk(s2_agg, k=k2, dim=-1)  # [B, H_kv, qc, K2]
                l2_expanded = torch.zeros((bsz, h_kv, qc, m2), dtype=torch.bool, device=device)
                l2_expanded.scatter_(3, exp_l2_idx, True)

                l2_logits = s2_sub + layer.log_mass_l2[:, :, None, None, :]
                l2_logits = l2_logits.masked_fill(l2_expanded.unsqueeze(2), float("-inf"))

                # Active L1 mask: expanded L2 children + tail L1
                active_l1_mask = torch.zeros((bsz, h_kv, qc, m1), dtype=torch.bool, device=device)
                active_l1_mask[:, :, :, : m2 * c2] = l2_expanded.unsqueeze(-1).expand(-1, -1, -1, -1, c2).reshape(
                    bsz, h_kv, qc, m2 * c2
                )
                if m2 * c2 < m1:
                    active_l1_mask[:, :, :, m2 * c2 :] = True
            else:
                l2_logits = s2_sub + layer.log_mass_l2[:, :, None, None, :]
                active_l1_mask = torch.zeros((bsz, h_kv, qc, m1), dtype=torch.bool, device=device)
                if m2 * c2 < m1:
                    active_l1_mask[:, :, :, m2 * c2 :] = True
        else:
            l2_logits = None
            active_l1_mask = torch.ones((bsz, h_kv, qc, m1), dtype=torch.bool, device=device)

        s1_sub = s1_all[:, :, :, qs:qe, :]  # [B, H_kv, G, qc, M1]
        s1_sel, jensen_delta = _compute_l1_box_and_jensen(
            q_sub, layer, None, m1, m1, s1_sub, layer.log_mass_l1, layer.radius_l1, scaling
        )
        l1_logits = s1_sub + layer.log_mass_l1[:, :, None, None, :]
        if jensen_delta is not None:
            l1_logits = l1_logits + jensen_delta
        l1_logits = l1_logits.masked_fill(~active_l1_mask.unsqueeze(2), float("-inf"))

        n_act_min = int(active_l1_mask.sum(dim=-1).min().item()) if active_l1_mask.numel() > 0 else 0
        k_drill = _effective_top_k_drill(cfg, n_act_min)
        if k_drill > 0:
            s1_sel = s1_sel.masked_fill(~active_l1_mask.unsqueeze(2), float("-inf"))
            if cfg.drill_agg_mode == "gqa_prob_sum":
                s1_agg = F.softmax(s1_sel + layer.log_mass_l1[:, :, None, None, :], dim=-1).sum(dim=2)
            elif cfg.drill_agg_mode == "gqa_prob_max":
                s1_agg = F.softmax(s1_sel + layer.log_mass_l1[:, :, None, None, :], dim=-1).amax(dim=2)
            else:
                s1_agg = s1_sel.amax(dim=2)  # [B, H_kv, qc, M1]
            _, drill_idx = torch.topk(s1_agg, k=k_drill, dim=-1)  # [B, H_kv, qc, K_drill]
            drilled_mask = torch.zeros((bsz, h_kv, qc, m1), dtype=torch.bool, device=device)
            drilled_mask.scatter_(3, drill_idx, True)
            l1_logits = l1_logits.masked_fill(drilled_mask.unsqueeze(2), float("-inf"))

            # Gather per-query fine tokens [B, H_kv, qc, K_drill * C_max, D]
            if cfg.fine_storage == "flat_int4" and layer.chunk_starts is not None:
                c_max = cfg.effective_max_chunk_len
                flat_idx = drill_idx.reshape(bsz, h_kv, qc * k_drill)
                dk_f, dv_f, dval_f = _gather_flat_int4_drilled(layer, flat_idx, c_max)
                dk = dk_f.view(bsz, h_kv, qc, k_drill * c_max, head_dim)
                dv = dv_f.view(bsz, h_kv, qc, k_drill * c_max, head_dim)
                dval = dval_f.view(bsz, h_kv, qc, k_drill * c_max)
            else:
                c_max = layer.fine_k.shape[3]
                if cfg.offload_fine_to_cpu:
                    fk_src = layer.fine_k.to(device=device)
                    fv_src = layer.fine_v.to(device=device)
                    fval_src = layer.fine_valid.to(device=device)
                else:
                    fk_src, fv_src, fval_src = layer.fine_k, layer.fine_v, layer.fine_valid

                flat_idx = drill_idx.reshape(bsz, h_kv, qc * k_drill)
                g_kd = flat_idx[:, :, :, None, None].expand(-1, -1, -1, c_max, head_dim)
                g_kv = flat_idx[:, :, :, None].expand(-1, -1, -1, c_max)
                dk = torch.gather(fk_src, 2, g_kd).view(bsz, h_kv, qc, k_drill * c_max, head_dim)
                dv = torch.gather(fv_src, 2, g_kd).view(bsz, h_kv, qc, k_drill * c_max, head_dim)
                dval = torch.gather(fval_src, 2, g_kv).view(bsz, h_kv, qc, k_drill * c_max)

            s0_sub = torch.einsum("bhgqd,bhqnd->bhgqn", q_sub.float(), dk.float()) * scaling
            s0_sub = s0_sub.masked_fill(~dval.unsqueeze(2), float("-inf"))
        else:
            s0_sub = None
            dv = None

        # Combined numerically-stable log-sum-exp softmax across shared + L2 + L1 + fine
        all_sub_logits = [shared_logits_cat[:, :, :, qs:qe, :], l1_logits]
        if l2_logits is not None:
            all_sub_logits.append(l2_logits)
        if s0_sub is not None:
            all_sub_logits.append(s0_sub)

        cat_logits = torch.cat(all_sub_logits, dim=-1)
        probs = F.softmax(cat_logits, dim=-1, dtype=torch.float32)

        n_sh = shared_logits_cat.shape[-1]
        p_sh = probs[..., :n_sh]
        p_l1 = probs[..., n_sh : n_sh + m1]
        off = n_sh + m1
        part_ctx_out = torch.einsum("bhgqn,bhnd->bhgqd", p_sh, shared_vals_cat)
        part_ctx_out = part_ctx_out + torch.einsum("bhgqn,bhnd->bhgqd", p_l1, layer.v_l1.float())
        if l2_logits is not None:
            p_l2 = probs[..., off : off + m2]
            off += m2
            part_ctx_out = part_ctx_out + torch.einsum("bhgqn,bhnd->bhgqd", p_l2, layer.v_l2.float())
        if s0_sub is not None and dv is not None:
            p_0 = probs[..., off:]
            part_ctx_out = part_ctx_out + torch.einsum("bhgqn,bhqnd->bhgqd", p_0, dv.float())

        out_chunks.append(part_ctx_out)

    out = torch.cat(out_chunks, dim=3)
    return out.reshape(bsz, h_kv * g_rep, q_len, head_dim).to(q_grp.dtype)


def photon_hierarchical_attention(
    q: torch.Tensor,
    layer: PhotonHierarchicalLayer,
    scaling: float,
    local_causal_q_offset: Optional[int] = None,
    attention_mask_pad: Optional[torch.Tensor] = None,
    cla_shared: Optional[Dict[str, torch.Tensor]] = None,
    cla_layer_key: Optional[str] = None,
) -> torch.Tensor:
    """Execute exact multi-resolution PHOTON + Vektor2 attention over `PhotonHierarchicalLayer`."""
    bsz, h_q, q_len, head_dim = q.shape
    h_kv = layer._num_kv_heads
    g_rep = h_q // h_kv
    q_grp = q.view(bsz, h_kv, g_rep, q_len, head_dim)
    if q_len == 1 and local_causal_q_offset is None:
        return _hierarchical_attn_q1(q_grp, layer, scaling, cla_shared=cla_shared, cla_layer_key=cla_layer_key)
    return _hierarchical_attn_per_query(q_grp, layer, scaling, local_causal_q_offset=local_causal_q_offset)


def _gather_chunks_differentiable(
    k_hist: torch.Tensor,
    v_hist: torch.Tensor,
    fb_hist: Optional[torch.Tensor],
    cfg: PhotonLfm3Config,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Segment `[B, H_kv, N_hist, D]` into differentiable padded `[B, H_kv, M_h, C_max, D]` chunks."""
    bsz, h_kv, n_hist, head_dim = k_hist.shape
    device = k_hist.device
    chunks_per_row, _ = segment_tokens_to_chunks(k_hist.detach(), fb_hist, cfg)
    c_max = cfg.effective_max_chunk_len
    m_h = max(len(r) for r in chunks_per_row)

    fk_rows: List[torch.Tensor] = []
    fv_rows: List[torch.Tensor] = []
    fval_rows: List[torch.Tensor] = []
    for b in range(bsz):
        idx_list = [0] * (m_h * c_max)
        val_list = [False] * (m_h * c_max)
        for g, (st, ln) in enumerate(chunks_per_row[b]):
            base = g * c_max
            for off in range(ln):
                idx_list[base + off] = st + off
                val_list[base + off] = True
        idx_t = torch.tensor(idx_list, device=device, dtype=torch.long)
        val_t = torch.tensor(val_list, device=device, dtype=torch.bool).view(1, 1, m_h, c_max).expand(1, h_kv, m_h, c_max)
        fk_b = k_hist[b : b + 1, :, idx_t, :].view(1, h_kv, m_h, c_max, head_dim)
        fv_b = v_hist[b : b + 1, :, idx_t, :].view(1, h_kv, m_h, c_max, head_dim)
        fk_rows.append(torch.where(val_t.unsqueeze(-1), fk_b, torch.zeros_like(fk_b)))
        fv_rows.append(torch.where(val_t.unsqueeze(-1), fv_b, torch.zeros_like(fv_b)))
        fval_rows.append(val_t)

    return torch.cat(fk_rows, dim=0), torch.cat(fv_rows, dim=0), torch.cat(fval_rows, dim=0)


def photon_trainable_coarse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scaling: float,
    cfg: PhotonLfm3Config,
    learned_chunker: Optional[LearnedKVChunker] = None,
    forced_boundaries: Optional[torch.Tensor] = None,
    block_size: int = 128,
) -> torch.Tensor:
    """Strictly causal differentiable block-training attention for fine-free PHOTON-KV (Path A).

    Returns `[B, H_q, L, D]` in `q.dtype`. Guarantees zero future-token leakage and full
    autograd flow through `learned_chunker` and `LoRALinear` projections.
    """
    bsz, h_q, seq_len, head_dim = q.shape
    h_kv = k.shape[1]
    g_rep = h_q // h_kv
    device = q.device

    sink = cfg.sink_tokens
    local_win = cfg.local_window
    head_end = min(seq_len, sink + local_win)

    def _exact_causal_tile(q_sub: torch.Tensor, k_ctx: torch.Tensor, v_ctx: torch.Tensor, q_offset: int) -> torch.Tensor:
        q_g = q_sub.view(bsz, h_kv, g_rep, q_sub.shape[2], head_dim)
        s = _score_and_norm(q_g, k_ctx, scaling)
        qc = q_sub.shape[2]
        kc = k_ctx.shape[2]
        q_pos = (q_offset + torch.arange(qc, device=device)).unsqueeze(1)
        k_pos = torch.arange(kc, device=device).unsqueeze(0)
        s = s.masked_fill((k_pos > q_pos).view(1, 1, 1, qc, kc), float("-inf"))
        probs = F.softmax(s, dim=-1, dtype=torch.float32)
        out_g = torch.einsum("bhgqn,bhnd->bhgqd", probs, v_ctx.float())
        return out_g.reshape(bsz, h_q, qc, head_dim).to(q.dtype)

    out_parts: List[torch.Tensor] = [_exact_causal_tile(q[:, :, :head_end, :], k[:, :, :head_end, :], v[:, :, :head_end, :], 0)]
    if head_end >= seq_len:
        return out_parts[0]

    k_sink = k[:, :, :sink, :]
    v_sink = v[:, :, :sink, :]
    out_frac = (
        cfg.max_outlier_frac
        if cfg.mode == "vektor2_outlier_bvh"
        else (cfg.salience_outlier_frac if (cfg.top_k_drill == 0 and cfg.drop_fine_archive and cfg.salience_outlier_frac > 0.0) else 0.0)
    )

    for bs in range(head_end, seq_len, block_size):
        be = min(bs + block_size, seq_len)
        qc = be - bs
        hist_end = bs - local_win  # >= sink
        q_blk = q[:, :, bs:be, :]
        q_grp = q_blk.view(bsz, h_kv, g_rep, qc, head_dim)

        k_hist = k[:, :, sink:hist_end, :]
        v_hist = v[:, :, sink:hist_end, :]
        n_hist = k_hist.shape[-2]

        logit_parts: List[torch.Tensor] = [_score_and_norm(q_grp, k_sink, scaling)]
        val_parts: List[torch.Tensor] = [v_sink.float()]
        s0_sub: Optional[torch.Tensor] = None
        dv_fine: Optional[torch.Tensor] = None

        if n_hist > 0:
            fb_hist = (
                forced_boundaries[:, sink:hist_end]
                if (forced_boundaries is not None and cfg.use_forced_modality_boundaries)
                else None
            )
            fine_k, fine_v, fine_valid = _gather_chunks_differentiable(k_hist, v_hist, fb_hist, cfg)
            m_h = fine_k.shape[2]
            c_max = fine_k.shape[3]

            sal_logits = learned_chunker.score_salience(fine_k, fine_v) if learned_chunker is not None else None

            if out_frac > 0.0:
                fk_det = fine_k.detach().float()
                val_det = fine_valid.float()
                cnt_det = val_det.sum(dim=-1).clamp_min(1.0)
                mu_det = (fk_det * val_det.unsqueeze(-1)).sum(dim=-2) / cnt_det.unsqueeze(-1)
                diff_sq = ((fk_det - mu_det.unsqueeze(-2)) ** 2).sum(dim=-1)
                diff_sq = torch.where(fine_valid, diff_sq, torch.zeros_like(diff_sq))
                mse_det = diff_sq.sum(dim=(-2, -1)) / val_det.sum(dim=(-2, -1)).clamp_min(1.0)

                max_out = int(math.floor(out_frac * float(n_hist)))
                head_mean_mse = mse_det.mean(dim=1, keepdim=True)
                head_mean_dist = diff_sq.mean(dim=1)
                if sal_logits is not None:
                    sal_score = sal_logits.detach().mean(dim=1) + torch.log1p(
                        head_mean_dist / head_mean_mse.clamp_min(1e-4).unsqueeze(-1)
                    )
                    shared_cand = fine_valid[:, 0]
                else:
                    sal_score = head_mean_dist
                    shared_cand = fine_valid[:, 0] & (head_mean_dist > (cfg.outlier_gamma * head_mean_mse.unsqueeze(-1)))

                if max_out > 0 and bool(shared_cand.any()):
                    k_take = min(max_out, m_h * c_max)
                    shared_flat = torch.where(shared_cand, sal_score, torch.full_like(sal_score, -1e9)).reshape(bsz, -1)
                    s_vals, s_idx = torch.topk(shared_flat, k=k_take, dim=-1)
                    keep_counts = (s_vals > -1e8).sum(dim=-1)
                    k_use = int(keep_counts.min().item()) if bsz > 1 else int(keep_counts[0].item())
                    if k_use > 0:
                        sel = s_idx[:, :k_use]  # [B, k_use]
                        flat_k = fine_k.reshape(bsz, h_kv, m_h * c_max, head_dim)
                        flat_v = fine_v.reshape(bsz, h_kv, m_h * c_max, head_dim)
                        idx_exp = sel[:, None, :, None].expand(bsz, h_kv, k_use, head_dim)
                        out_k = torch.gather(flat_k, 2, idx_exp)
                        out_v = torch.gather(flat_v, 2, idx_exp)
                        logit_parts.append(_score_and_norm(q_grp, out_k, scaling))
                        val_parts.append(out_v.float())

                        flat_val = fine_valid.reshape(bsz, h_kv, m_h * c_max).clone()
                        for b_i in range(bsz):
                            flat_val[b_i, :, sel[b_i]] = False
                        fine_valid = flat_val.view(bsz, h_kv, m_h, c_max)

            if learned_chunker is not None:
                k_l1, v_l1, lm_l1 = learned_chunker.pool_chunks(fine_k, fine_v, fine_valid, sal_logits=sal_logits)
            else:
                val_f = fine_valid.float()
                raw_cnt = val_f.sum(dim=-1)
                nonempty = raw_cnt > 0.0
                safe_cnt = raw_cnt.clamp_min(1.0)
                k_l1 = (fine_k.float() * val_f.unsqueeze(-1)).sum(dim=-2) / safe_cnt.unsqueeze(-1)
                v_l1 = (fine_v.float() * val_f.unsqueeze(-1)).sum(dim=-2) / safe_cnt.unsqueeze(-1)
                lm_l1 = torch.where(nonempty, torch.log(safe_cnt), torch.full_like(raw_cnt, float("-inf")))

            # Optional L2 super-chunk condensation matching PhotonHierarchicalLayer
            c2 = cfg.chunk_size_l2
            m2 = m_h // c2
            if cfg.use_l2_hierarchy and m_h > cfg.l2_threshold and m2 > 0:
                k_grp = k_l1[:, :, : m2 * c2, :].view(bsz, h_kv, m2, c2, head_dim)
                v_grp = v_l1[:, :, : m2 * c2, :].view(bsz, h_kv, m2, c2, head_dim)
                lm_grp = lm_l1[:, :, : m2 * c2].view(bsz, h_kv, m2, c2)
                mass_grp = torch.where(torch.isfinite(lm_grp), torch.exp(lm_grp), torch.zeros_like(lm_grp))
                tot_m = mass_grp.sum(dim=-1)
                safe_m = tot_m.clamp_min(1.0)
                w2 = (mass_grp / safe_m.unsqueeze(-1)).unsqueeze(-1)
                k_l2 = (k_grp * w2).sum(dim=-2)
                v_l2 = (v_grp * w2).sum(dim=-2)
                lm_l2 = torch.where(tot_m > 0.0, torch.log(safe_m), torch.full_like(tot_m, float("-inf")))

                s2_raw = _score_and_norm(q_grp, k_l2, scaling)
                if cfg.top_k_l2 > 0:
                    k2 = min(cfg.top_k_l2, m2)
                    q_norm = torch.linalg.vector_norm(q_grp.float(), dim=-1, keepdim=True)
                    rad_l1 = torch.linalg.vector_norm(
                        fine_k.detach().float() - k_l1.detach().unsqueeze(-2), dim=-1
                    )
                    rad_l1 = torch.where(fine_valid, rad_l1, torch.zeros_like(rad_l1)).max(dim=-1).values
                    r_grp = rad_l1[:, :, : m2 * c2].view(bsz, h_kv, m2, c2)
                    rad_l2 = torch.where(
                        mass_grp > 0.0,
                        torch.linalg.vector_norm(k_grp.detach() - k_l2.detach().unsqueeze(-2), dim=-1) + r_grp,
                        torch.zeros_like(r_grp),
                    ).max(dim=-1).values

                    s2_sel = s2_raw + (cfg.bvh_radius_beta * scaling) * q_norm * rad_l2[:, :, None, None, :]
                    s2_sel = torch.where(
                        torch.isfinite(lm_l2[:, :, None, None, :]),
                        s2_sel,
                        torch.full_like(s2_sel, float("-inf")),
                    )
                    _, exp_l2 = torch.topk(s2_sel.amax(dim=2), k=k2, dim=-1)  # [B, H_kv, qc, K2]
                    l2_exp_mask = torch.zeros((bsz, h_kv, qc, m2), dtype=torch.bool, device=device)
                    l2_exp_mask.scatter_(3, exp_l2, True)
                    l2_logits = (s2_raw + lm_l2[:, :, None, None, :]).masked_fill(
                        l2_exp_mask.unsqueeze(2), float("-inf")
                    )
                    logit_parts.append(l2_logits)
                    val_parts.append(v_l2.float())

                    act_l1 = torch.zeros((bsz, h_kv, qc, m_h), dtype=torch.bool, device=device)
                    act_l1[:, :, :, : m2 * c2] = l2_exp_mask.unsqueeze(-1).expand(-1, -1, -1, -1, c2).reshape(
                        bsz, h_kv, qc, m2 * c2
                    )
                    if m2 * c2 < m_h:
                        act_l1[:, :, :, m2 * c2 :] = True
                    l1_logits = (_score_and_norm(q_grp, k_l1, scaling) + lm_l1[:, :, None, None, :]).masked_fill(
                        ~act_l1.unsqueeze(2), float("-inf")
                    )
                    logit_parts.append(l1_logits)
                    val_parts.append(v_l1.float())
                else:
                    logit_parts.append(_score_and_norm(q_grp, k_l2, scaling) + lm_l2[:, :, None, None, :])
                    val_parts.append(v_l2.float())
                    if m2 * c2 < m_h:
                        logit_parts.append(
                            _score_and_norm(q_grp, k_l1[:, :, m2 * c2 :, :], scaling)
                            + lm_l1[:, :, None, None, m2 * c2 :]
                        )
                        val_parts.append(v_l1[:, :, m2 * c2 :, :].float())
            else:
                s1_raw = _score_and_norm(q_grp, k_l1, scaling)
                l1_logits = s1_raw + lm_l1[:, :, None, None, :]
                k_drill = _effective_top_k_drill(cfg, m_h)
                if k_drill > 0:
                    q_norm = torch.linalg.vector_norm(q_grp.float(), dim=-1, keepdim=True)
                    rad_l1 = torch.linalg.vector_norm(
                        fine_k.detach().float() - k_l1.detach().unsqueeze(-2), dim=-1
                    )
                    rad_l1 = torch.where(fine_valid, rad_l1, torch.zeros_like(rad_l1)).max(dim=-1).values
                    s1_sel = s1_raw.detach() + (cfg.bvh_radius_beta * scaling) * q_norm.detach() * rad_l1[:, :, None, None, :]
                    s1_sel = torch.where(
                        torch.isfinite(lm_l1[:, :, None, None, :]),
                        s1_sel,
                        torch.full_like(s1_sel, float("-inf")),
                    )
                    _, drill_idx = torch.topk(s1_sel.amax(dim=2), k=k_drill, dim=-1)  # [B, H_kv, qc, k_drill]
                    drilled_mask = torch.zeros((bsz, h_kv, qc, m_h), dtype=torch.bool, device=device)
                    drilled_mask.scatter_(3, drill_idx, True)
                    l1_logits = l1_logits.masked_fill(drilled_mask.unsqueeze(2), float("-inf"))
                    logit_parts.append(l1_logits)
                    val_parts.append(v_l1.float())

                    flat_idx = drill_idx.reshape(bsz, h_kv, qc * k_drill)
                    g_kd = flat_idx[:, :, :, None, None].expand(-1, -1, -1, c_max, head_dim)
                    g_kv = flat_idx[:, :, :, None].expand(-1, -1, -1, c_max)
                    dk = torch.gather(fine_k, 2, g_kd).view(bsz, h_kv, qc, k_drill * c_max, head_dim)
                    dv_fine = torch.gather(fine_v, 2, g_kd).view(bsz, h_kv, qc, k_drill * c_max, head_dim)
                    dval = torch.gather(fine_valid, 2, g_kv).view(bsz, h_kv, qc, k_drill * c_max)
                    if cfg.fine_storage == "flat_int4":
                        dk = _fake_quant_int4_g32(dk)
                        dv_fine = _fake_quant_int4_g32(dv_fine)
                    s0_sub = torch.einsum("bhgqd,bhqnd->bhgqn", q_grp.float(), dk.float()) * scaling
                    s0_sub = s0_sub.masked_fill(~dval.unsqueeze(2), float("-inf"))
                else:
                    logit_parts.append(l1_logits)
                    val_parts.append(v_l1.float())

        # Local exact causal window
        k_loc = k[:, :, hist_end:be, :]
        v_loc = v[:, :, hist_end:be, :]
        loc_len = k_loc.shape[-2]
        s_loc = _score_and_norm(q_grp, k_loc, scaling)
        q_pos = (local_win + torch.arange(qc, device=device)).unsqueeze(1)
        k_pos = torch.arange(loc_len, device=device).unsqueeze(0)
        s_loc = s_loc.masked_fill((k_pos > q_pos).view(1, 1, 1, qc, loc_len), float("-inf"))
        logit_parts.append(s_loc)
        val_parts.append(v_loc.float())

        n_shared = sum(lp.shape[-1] for lp in logit_parts)
        all_vals_shared = torch.cat(val_parts, dim=-2)
        if s0_sub is not None and dv_fine is not None:
            logit_parts.append(s0_sub)
        all_logits = torch.cat(logit_parts, dim=-1)
        probs = F.softmax(all_logits, dim=-1, dtype=torch.float32)
        out_blk = torch.einsum("bhgqn,bhnd->bhgqd", probs[..., :n_shared], all_vals_shared)
        if s0_sub is not None and dv_fine is not None:
            out_blk = out_blk + torch.einsum("bhgqn,bhqnd->bhgqd", probs[..., n_shared:], dv_fine.float())
        out_parts.append(out_blk.reshape(bsz, h_q, qc, head_dim).to(q.dtype))

    return torch.cat(out_parts, dim=2)
