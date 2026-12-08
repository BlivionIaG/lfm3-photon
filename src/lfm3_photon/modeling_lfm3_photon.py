"""In-place zero-training PHOTON + Vektor2 attention wrapper for LFM3 / LFM3-Omni."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import Cache

from .photon_config import PhotonLfm3Config
from .photon_kv import (
    LearnedKVChunker,
    PhotonHierarchicalLayer,
    compute_forced_boundaries,
    photon_hierarchical_attention,
    photon_trainable_coarse_attention,
)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos_f = cos.unsqueeze(unsqueeze_dim).float()
    sin_f = sin.unsqueeze(unsqueeze_dim).float()
    q_embed = (q.float() * cos_f) + (_rotate_half(q.float()) * sin_f)
    k_embed = (k.float() * cos_f) + (_rotate_half(k.float()) * sin_f)
    return q_embed.to(q.dtype), k_embed.to(k.dtype)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _eager_sdpa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    num_kv_groups: int,
    sliding_window: Optional[int] = None,
    tile_q: int = 256,
) -> torch.Tensor:
    """Exact causal/SWA attention for prefill returning `[B, H_q, Q, D]`.

    Uses 256-row query tiling whenever `Q > tile_q` so `SDPBackend.MATH` on `gfx1030`
    never materializes an `O(Q^2)` attention matrix (16-64 GiB) at 16K-32K context.
    """
    bsz, h_q, q_len, head_dim = q.shape
    k_len = k.shape[-2]

    if q_len <= tile_q and sliding_window is None and k_len == q_len:
        k_rep = _repeat_kv(k, num_kv_groups)
        v_rep = _repeat_kv(v, num_kv_groups)
        if attention_mask is None:
            return F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=(q_len > 1), scale=scaling)
        attn_weights = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * scaling
        if attention_mask.dtype == torch.bool:
            attn_weights = attn_weights.masked_fill(~attention_mask, float("-inf"))
        else:
            attn_weights = attn_weights + attention_mask.float()
        probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32)
        return torch.matmul(probs, v_rep.float()).to(q.dtype)

    # Tiled exact attention (covers both full causal and sliding-window prefill)
    out = torch.empty_like(q)
    past_offset = k_len - q_len
    for qs in range(0, q_len, tile_q):
        qe = min(qs + tile_q, q_len)
        q_abs_start = past_offset + qs
        q_abs_end = past_offset + qe
        ks = max(0, q_abs_start - (sliding_window - 1)) if sliding_window is not None else 0
        ke = q_abs_end

        q_tile = q[:, :, qs:qe, :]
        k_tile = _repeat_kv(k[:, :, ks:ke, :], num_kv_groups)
        v_tile = _repeat_kv(v[:, :, ks:ke, :], num_kv_groups)

        scores = torch.matmul(q_tile.float(), k_tile.float().transpose(-2, -1)) * scaling
        if attention_mask is not None:
            m_slice = attention_mask[:, :, qs:qe, ks:ke]
            if m_slice.dtype == torch.bool:
                scores = scores.masked_fill(~m_slice, float("-inf"))
            else:
                scores = scores + m_slice.float()
        else:
            q_pos = torch.arange(q_abs_start, q_abs_end, device=q.device).unsqueeze(1)
            k_pos = torch.arange(ks, ke, device=q.device).unsqueeze(0)
            allow = k_pos <= q_pos
            if sliding_window is not None:
                allow = allow & ((q_pos - k_pos) < sliding_window)
            scores = scores.masked_fill(~allow.view(1, 1, qe - qs, ke - ks), float("-inf"))

        probs = F.softmax(scores, dim=-1, dtype=torch.float32)
        out[:, :, qs:qe, :] = torch.matmul(probs, v_tile.float()).to(q.dtype)

    return out


def _is_unpadded_causal_mask(
    attention_mask: Optional[torch.Tensor],
    prev_seq_len: int,
    q_len: int,
) -> bool:
    if attention_mask is None or prev_seq_len == 0:
        return True
    if attention_mask.ndim != 4 or attention_mask.shape[-2] != q_len or attention_mask.shape[-1] < prev_seq_len:
        return False
    past_row = attention_mask[:, :, -1, :prev_seq_len]
    if past_row.dtype == torch.bool:
        return bool(past_row.all().item())
    return bool((past_row == 0).all().item())


class TiledSwaLfm3Attention(nn.Module):
    """Lightweight tiled-prefill wrapper for `sliding_attention` layers on `gfx1030`.

    Preserves 100% identical `state_dict` keys and exact SWA mathematics while avoiding
    16-64 GiB `SDPBackend.MATH` allocations at 16K-32K prefill.
    """

    def __init__(self, base_attn: nn.Module) -> None:
        super().__init__()
        self.config = base_attn.config
        self.layer_idx = int(base_attn.layer_idx)
        self.head_dim = int(base_attn.head_dim)
        self.num_key_value_groups = int(base_attn.num_key_value_groups)
        self.scaling = float(base_attn.scaling)
        self.is_causal = True
        self.sliding_window = getattr(base_attn, "sliding_window", None)

        self.q_proj = base_attn.q_proj
        self.k_proj = base_attn.k_proj
        self.v_proj = base_attn.v_proj
        self.o_proj = base_attn.o_proj
        self.q_norm = base_attn.q_norm
        self.k_norm = base_attn.k_norm
        self.gate_proj = base_attn.gate_proj

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        q_len = input_shape[1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin)

        prev_len = past_key_values.get_seq_length(self.layer_idx) if past_key_values is not None else 0
        if past_key_values is not None:
            k_all, v_all = past_key_values.update(key_states, value_states, self.layer_idx)
        else:
            k_all, v_all = key_states, value_states

        if q_len > 256:
            swa_mask = (
                attention_mask
                if (attention_mask is not None and attention_mask.shape[-1] == k_all.shape[-2])
                else None
            )
            attn_h = _eager_sdpa_prefill(
                query_states,
                k_all,
                v_all,
                swa_mask,
                self.scaling,
                self.num_key_value_groups,
                sliding_window=self.sliding_window,
            )
        else:
            k_rep = _repeat_kv(k_all, self.num_key_value_groups)
            v_rep = _repeat_kv(v_all, self.num_key_value_groups)
            attn_h = F.scaled_dot_product_attention(
                query_states,
                k_rep,
                v_rep,
                attn_mask=attention_mask,
                is_causal=(q_len > 1 and attention_mask is None),
                scale=self.scaling,
            )

        attn_output = attn_h.transpose(1, 2).contiguous()
        gate = torch.sigmoid(self.gate_proj(hidden_states)).unsqueeze(-1)
        attn_output = (attn_output * gate).reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None


class LoRALinear(nn.Module):
    """Frozen linear base with FP32 trainable LoRA adapter (`lora_enabled` toggles teacher/student)."""

    def __init__(self, base_linear: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.lora_enabled = True

        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.rank, base_linear.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((base_linear.out_features, self.rank), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.lora_enabled:
            return out
        # Compute LoRA delta in FP32 for numerical stability with float16 base weights
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merge_and_unwrap(self) -> nn.Linear:
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base.weight.data.add_(delta.to(self.base.weight.dtype))
        return self.base


class PhotonLfm3Attention(nn.Module):
    """Drop-in replacement for `Lfm3Attention` on `full_attention` layers.

    Keeps the exact parameter names (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`,
    `k_norm`, `gate_proj`) so HuggingFace `state_dict` keys remain 100% identical
    whenever `use_global_lora=False` or after `merge_lora_weights(model)`.
    """

    def __init__(
        self,
        base_attn: nn.Module,
        photon_config: PhotonLfm3Config,
        full_layer_ordinal: int = 0,
        shared_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.config = base_attn.config
        self.layer_idx = int(base_attn.layer_idx)
        self.head_dim = int(base_attn.head_dim)
        self.num_key_value_groups = int(base_attn.num_key_value_groups)
        self.scaling = float(base_attn.scaling)
        self.is_causal = True
        self.sliding_window = getattr(base_attn, "sliding_window", None)

        self.q_proj = base_attn.q_proj
        self.k_proj = base_attn.k_proj
        self.v_proj = base_attn.v_proj
        self.o_proj = base_attn.o_proj
        self.q_norm = base_attn.q_norm
        self.k_norm = base_attn.k_norm
        self.gate_proj = base_attn.gate_proj

        self.photon_config = photon_config
        self.full_layer_ordinal = full_layer_ordinal
        self.cla_pair_key = f"pair_{full_layer_ordinal // 2}"
        self._shared_state = shared_state if shared_state is not None else {}

        self.learned_chunker: Optional[LearnedKVChunker] = None
        self.configure_adapters(photon_config)

    def configure_adapters(self, photon_config: PhotonLfm3Config) -> None:
        self.photon_config = photon_config
        dev = self.q_norm.weight.device
        num_kv_heads = int(getattr(self.config, "num_key_value_heads", 4))

        if photon_config.use_learned_chunker:
            if self.learned_chunker is None:
                self.learned_chunker = LearnedKVChunker(num_kv_heads=num_kv_heads, head_dim=self.head_dim).to(dev)
        else:
            self.learned_chunker = None

        if photon_config.use_global_lora:
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(self, pname)
                if isinstance(mod, nn.Linear):
                    setattr(self, pname, LoRALinear(mod, rank=photon_config.lora_rank, alpha=photon_config.lora_alpha))
                elif isinstance(mod, LoRALinear):
                    mod.lora_enabled = True

    def set_lora_enabled(self, enabled: bool) -> None:
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(self, pname)
            if isinstance(mod, LoRALinear):
                mod.lora_enabled = enabled

    @torch.no_grad()
    def merge_lora(self) -> None:
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(self, pname)
            if isinstance(mod, LoRALinear):
                setattr(self, pname, mod.merge_and_unwrap())

    def _ensure_photon_layer(self, past_key_values: Cache) -> PhotonHierarchicalLayer:
        layers = getattr(past_key_values, "layers", None)
        if layers is None:
            raise TypeError(
                f"Expected DynamicCache with `.layers`, got {type(past_key_values).__name__}"
            )
        cur = layers[self.layer_idx]
        if isinstance(cur, PhotonHierarchicalLayer):
            cur.cfg = self.photon_config
            cur.learned_chunker = self.learned_chunker
            return cur
        new_layer = PhotonHierarchicalLayer(
            self.photon_config, self.layer_idx, learned_chunker=self.learned_chunker
        )
        layers[self.layer_idx] = new_layer
        return new_layer

    def _stock_forward(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache],
    ) -> torch.Tensor:
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
        tile_q = 128 if key_states.shape[-2] > 65536 else 256
        out = _eager_sdpa_prefill(
            query_states, key_states, value_states, attention_mask, self.scaling, self.num_key_value_groups, tile_q=tile_q
        )
        return out.transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        bsz, q_len = input_shape[0], input_shape[1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if self.photon_config.mode == "stock":
            attn_output = self._stock_forward(
                query_states, key_states, value_states, attention_mask, past_key_values
            )
        elif past_key_values is None:
            # Differentiable causal block-training path (use_cache=False)
            forced_b = self._shared_state.get("forced")
            attn_h = photon_trainable_coarse_attention(
                query_states,
                key_states,
                value_states,
                self.scaling,
                self.photon_config,
                self.learned_chunker,
                forced_boundaries=forced_b,
            )
            attn_output = attn_h.transpose(1, 2).contiguous()
        else:
            photon_layer = self._ensure_photon_layer(past_key_values)
            forced_b = getattr(past_key_values, "_photon_forced_boundaries", None)
            if forced_b is None:
                forced_b = self._shared_state.get("forced")
            cla_shared = getattr(past_key_values, "_photon_cla_shared", None)
            prev_seq_len = photon_layer.get_seq_length()

            if q_len == 1:
                photon_layer.ingest(key_states, value_states, forced_boundaries=forced_b)
                attn_h = photon_hierarchical_attention(
                    query_states,
                    photon_layer,
                    self.scaling,
                    local_causal_q_offset=None,
                    cla_shared=cla_shared,
                    cla_layer_key=self.cla_pair_key,
                )
                attn_output = attn_h.transpose(1, 2).contiguous()
            elif (
                q_len > 1
                and self.photon_config.prefill_mode == "exact_dequant"
                and bsz == 1
                and _is_unpadded_causal_mask(attention_mask, prev_seq_len, q_len)
                and not self.photon_config.drop_fine_archive
            ):
                if prev_seq_len == 0:
                    attn_h = _eager_sdpa_prefill(
                        query_states,
                        key_states,
                        value_states,
                        attention_mask,
                        self.scaling,
                        self.num_key_value_groups,
                        tile_q=256,
                    )
                else:
                    kp, vp = photon_layer.reconstruct_past_kv(key_states.dtype)
                    k_all = torch.cat([kp, key_states], dim=2) if kp is not None else key_states
                    v_all = torch.cat([vp, value_states], dim=2) if vp is not None else value_states
                    tile_q = 128 if k_all.shape[-2] > 32768 else 256
                    attn_h = _eager_sdpa_prefill(
                        query_states,
                        k_all,
                        v_all,
                        None,
                        self.scaling,
                        self.num_key_value_groups,
                        tile_q=tile_q,
                    )
                    del kp, vp, k_all, v_all
                photon_layer.ingest(key_states, value_states, forced_boundaries=forced_b)
                attn_output = attn_h.transpose(1, 2).contiguous()
            elif prev_seq_len == 0 and self.photon_config.prefill_mode == "exact_then_compress":
                attn_h = _eager_sdpa_prefill(
                    query_states, key_states, value_states, attention_mask, self.scaling, self.num_key_value_groups
                )
                photon_layer.ingest(key_states, value_states, forced_boundaries=forced_b)
                attn_output = attn_h.transpose(1, 2).contiguous()
            else:
                block_sz = max(1, self.photon_config.local_window)
                out_chunks = []
                for start in range(0, q_len, block_sz):
                    end = min(start + block_sz, q_len)
                    cur_len = end - start
                    fb_slice = forced_b[:, start:end] if forced_b is not None else None
                    k_blk = key_states[:, :, start:end, :]
                    v_blk = value_states[:, :, start:end, :]
                    q_blk = query_states[:, :, start:end, :]

                    sink_before = 0 if photon_layer.k_sink is None else photon_layer.k_sink.shape[-2]
                    if sink_before < self.photon_config.sink_tokens:
                        if photon_layer.get_seq_length() == 0:
                            photon_layer.ingest(k_blk, v_blk, forced_boundaries=fb_slice)
                            out_blk = _eager_sdpa_prefill(
                                q_blk, k_blk, v_blk, None, self.scaling, self.num_key_value_groups
                            )
                        else:
                            sink_need = min(cur_len, self.photon_config.sink_tokens - sink_before)
                            sub_outs = []
                            for t in range(sink_need):
                                fb_t = fb_slice[:, t : t + 1] if fb_slice is not None else None
                                photon_layer.ingest(k_blk[:, :, t : t + 1, :], v_blk[:, :, t : t + 1, :], forced_boundaries=fb_t)
                                sub_outs.append(
                                    photon_hierarchical_attention(
                                        q_blk[:, :, t : t + 1, :],
                                        photon_layer,
                                        self.scaling,
                                        local_causal_q_offset=None,
                                        cla_shared=cla_shared,
                                        cla_layer_key=self.cla_pair_key,
                                    )
                                )
                            if sink_need < cur_len:
                                fb_rem = fb_slice[:, sink_need:] if fb_slice is not None else None
                                rem_len = cur_len - sink_need
                                photon_layer.ingest(k_blk[:, :, sink_need:, :], v_blk[:, :, sink_need:, :], forced_boundaries=fb_rem)
                                w_cur = photon_layer.k_local.shape[-2]
                                sub_outs.append(
                                    photon_hierarchical_attention(
                                        q_blk[:, :, sink_need:, :],
                                        photon_layer,
                                        self.scaling,
                                        local_causal_q_offset=w_cur - rem_len,
                                        cla_shared=cla_shared,
                                        cla_layer_key=self.cla_pair_key,
                                    )
                                )
                            out_blk = torch.cat(sub_outs, dim=2)
                    else:
                        photon_layer.ingest(k_blk, v_blk, forced_boundaries=fb_slice)
                        w_cur = photon_layer.k_local.shape[-2]
                        out_blk = photon_hierarchical_attention(
                            q_blk,
                            photon_layer,
                            self.scaling,
                            local_causal_q_offset=w_cur - cur_len,
                            cla_shared=cla_shared,
                            cla_layer_key=self.cla_pair_key,
                        )
                    out_chunks.append(out_blk)
                attn_output = torch.cat(out_chunks, dim=2).transpose(1, 2).contiguous()

        gate = torch.sigmoid(self.gate_proj(hidden_states)).unsqueeze(-1)
        attn_output = (attn_output * gate).reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None


def _resolve_language_model(model: nn.Module) -> Tuple[nn.Module, Optional[nn.Module], Any, Any]:
    """Return `(language_model, omni_model_or_none, text_config, omni_config_or_none)`."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        omni = model.model
        lm = omni.language_model
        return lm, omni, lm.config, getattr(model, "config", None)
    if hasattr(model, "language_model"):
        lm = model.language_model
        return lm, model, lm.config, getattr(model, "config", None)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        lm = model.model
        return lm, None, lm.config, None
    if hasattr(model, "layers"):
        return model, None, model.config, None
    raise ValueError(f"Unsupported model structure for PHOTON conversion: {type(model).__name__}")


def get_photon_kv_stats(model: nn.Module, past_key_values: Optional[Cache]) -> Dict[str, Any]:
    """Summarize active GPU/CPU KV bytes, compression ratios, and outlier counts across PHOTON layers."""
    if past_key_values is None or not hasattr(past_key_values, "layers"):
        return {}
    totals: Dict[str, int] = {
        "sink": 0,
        "local": 0,
        "l1_coarse": 0,
        "l2_coarse": 0,
        "outliers": 0,
        "fine_gpu": 0,
        "fine_cpu": 0,
        "total_gpu": 0,
        "coarse_only_gpu": 0,
        "dense_equiv_gpu": 0,
        "archived_tokens": 0,
        "chunks_l1": 0,
        "outlier_tokens": 0,
        "num_photon_layers": 0,
    }
    seq_len = 0
    for layer in past_key_values.layers:
        if isinstance(layer, PhotonHierarchicalLayer):
            vb = layer.vram_bytes()
            for k in (
                "sink",
                "local",
                "l1_coarse",
                "l2_coarse",
                "outliers",
                "fine_gpu",
                "fine_cpu",
                "total_gpu",
                "coarse_only_gpu",
                "dense_equiv_gpu",
            ):
                totals[k] += vb[k]
            totals["archived_tokens"] += layer.total_archived_tokens
            totals["chunks_l1"] += layer.total_chunks_l1
            totals["outlier_tokens"] += layer.total_outliers
            totals["num_photon_layers"] += 1
            seq_len = max(seq_len, layer.get_seq_length())

    archived = totals["archived_tokens"]
    chunks = totals["chunks_l1"]
    dense_b = totals["dense_equiv_gpu"]
    return {
        **totals,
        "seq_len": seq_len,
        "mean_chunk_len": (archived / float(chunks)) if chunks > 0 else 0.0,
        "outlier_frac": (totals["outlier_tokens"] / float(archived)) if archived > 0 else 0.0,
        "gpu_mib": totals["total_gpu"] / (1024.0 * 1024.0),
        "coarse_only_gpu_mib": totals["coarse_only_gpu"] / (1024.0 * 1024.0),
        "fine_cpu_mib": totals["fine_cpu"] / (1024.0 * 1024.0),
        "dense_equiv_mib": dense_b / (1024.0 * 1024.0),
        "gpu_compression_ratio": (dense_b / float(totals["total_gpu"])) if totals["total_gpu"] > 0 else 1.0,
        "coarse_compression_ratio": (
            (dense_b / float(totals["coarse_only_gpu"])) if totals["coarse_only_gpu"] > 0 else 1.0
        ),
    }


def convert_model_in_place(model: nn.Module, photon_config: PhotonLfm3Config) -> nn.Module:
    """Convert `Lfm3-Omni-2B` (or `Lfm3ForCausalLM`) in-place to PHOTON + Vektor2 architecture.

    Only `full_attention` layers (`{2, 6, 10, 14, 18, 22}`) are wrapped; `conv` and
    `sliding_attention` layers, vision tower, audio encoder, projectors, Depthformer, and
    LiquidCodec remain untouched with 100% frozen pretrained weights.
    """
    lm, omni, text_config, omni_config = _resolve_language_model(model)
    layer_types = getattr(text_config, "layer_types", [])

    # Remove old hooks if re-converting
    for target in (omni, lm):
        if target is not None and hasattr(target, "_photon_hook_handle"):
            target._photon_hook_handle.remove()
            delattr(target, "_photon_hook_handle")

    full_ord = 0
    converted_layers = []
    shared_state: Dict[str, Any] = {"forced": None}
    for idx, layer in enumerate(lm.layers):
        ltype = layer_types[idx] if idx < len(layer_types) else "full_attention"
        if ltype == "full_attention":
            if isinstance(layer.self_attn, PhotonLfm3Attention):
                layer.self_attn.full_layer_ordinal = full_ord
                layer.self_attn.cla_pair_key = f"pair_{full_ord // 2}"
                layer.self_attn._shared_state = shared_state
                layer.self_attn.configure_adapters(photon_config)
            else:
                layer.self_attn = PhotonLfm3Attention(
                    layer.self_attn, photon_config, full_layer_ordinal=full_ord, shared_state=shared_state
                )
            converted_layers.append(idx)
            full_ord += 1
        elif ltype == "sliding_attention":
            if not isinstance(layer.self_attn, TiledSwaLfm3Attention):
                layer.self_attn = TiledSwaLfm3Attention(layer.self_attn)

    if omni is not None:
        def _omni_pre_hook(module, args, kwargs):
            input_ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
            if input_ids is not None:
                lm._pending_photon_forced = compute_forced_boundaries(input_ids, text_config, omni_config)
            else:
                lm._pending_photon_forced = None
            return None

        omni._photon_hook_handle = omni.register_forward_pre_hook(_omni_pre_hook, with_kwargs=True)

    def _lm_pre_hook(module, args, kwargs):
        pending = getattr(module, "_pending_photon_forced", None)
        if pending is not None:
            forced = pending
            module._pending_photon_forced = None
        else:
            input_ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
            forced = (
                compute_forced_boundaries(input_ids, text_config, omni_config)
                if input_ids is not None
                else None
            )
        shared_state["forced"] = forced
        past = kwargs.get("past_key_values", None)
        if past is not None:
            past._photon_forced_boundaries = forced
            past._photon_cla_shared = {}
        return None

    lm._photon_hook_handle = lm.register_forward_pre_hook(_lm_pre_hook, with_kwargs=True)
    model.photon_config = photon_config
    model.photon_converted_layers = converted_layers
    model.get_photon_kv_stats = lambda pkv: get_photon_kv_stats(model, pkv)  # type: ignore[attr-defined]
    return model


def set_photon_teacher_mode(model: nn.Module) -> None:
    """Switch wrapped model in-place to act as exact frozen stock teacher (0 extra VRAM)."""
    lm, _, _, _ = _resolve_language_model(model)
    stock_cfg = PhotonLfm3Config(mode="stock")
    for layer in lm.layers:
        attn = getattr(layer, "self_attn", None)
        if isinstance(attn, PhotonLfm3Attention):
            attn.photon_config = stock_cfg
            attn.set_lora_enabled(False)


def set_photon_student_mode(model: nn.Module, student_cfg: PhotonLfm3Config) -> None:
    """Restore student PHOTON config and enable LoRA adapters."""
    lm, _, _, _ = _resolve_language_model(model)
    for layer in lm.layers:
        attn = getattr(layer, "self_attn", None)
        if isinstance(attn, PhotonLfm3Attention):
            attn.photon_config = student_cfg
            attn.set_lora_enabled(True)
    model.photon_config = student_cfg


def collect_path_a_trainable_params(model: nn.Module) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Freeze entire model, then unfreeze and return `(chunker_params, lora_params)`."""
    for p in model.parameters():
        p.requires_grad_(False)
    lm, _, _, _ = _resolve_language_model(model)
    chunker_params: List[nn.Parameter] = []
    lora_params: List[nn.Parameter] = []
    for layer in lm.layers:
        attn = getattr(layer, "self_attn", None)
        if isinstance(attn, PhotonLfm3Attention):
            if attn.learned_chunker is not None:
                for p in attn.learned_chunker.parameters():
                    p.requires_grad_(True)
                    chunker_params.append(p)
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(attn, pname)
                if isinstance(mod, LoRALinear):
                    mod.lora_A.requires_grad_(True)
                    mod.lora_B.requires_grad_(True)
                    lora_params.extend([mod.lora_A, mod.lora_B])
    return chunker_params, lora_params


@torch.no_grad()
def merge_lora_weights(model: nn.Module) -> None:
    """Merge LoRA weights directly into frozen linear weights and unwrap `LoRALinear`."""
    lm, _, _, _ = _resolve_language_model(model)
    for layer in lm.layers:
        attn = getattr(layer, "self_attn", None)
        if isinstance(attn, PhotonLfm3Attention):
            attn.merge_lora()


def save_photon_adapters(model: nn.Module, path: Path) -> None:
    """Save `LearnedKVChunker` (and unmerged LoRA if present) state to a `.pt` / `.safetensors` file."""
    lm, _, _, _ = _resolve_language_model(model)
    state: Dict[str, torch.Tensor] = {}
    for layer in lm.layers:
        attn = getattr(layer, "self_attn", None)
        if isinstance(attn, PhotonLfm3Attention):
            idx = attn.layer_idx
            if attn.learned_chunker is not None:
                for k, v in attn.learned_chunker.state_dict().items():
                    state[f"layer_{idx}.learned_chunker.{k}"] = v.detach().cpu()
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(attn, pname)
                if isinstance(mod, LoRALinear):
                    state[f"layer_{idx}.{pname}.lora_A"] = mod.lora_A.detach().cpu()
                    state[f"layer_{idx}.{pname}.lora_B"] = mod.lora_B.detach().cpu()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".safetensors":
        from safetensors.torch import save_file
        save_file(state, str(path))
    else:
        torch.save(state, str(path))


@torch.no_grad()
def load_photon_adapters(model: nn.Module, path: Path) -> None:
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(str(path), map_location="cpu", weights_only=True)

    lm, _, _, _ = _resolve_language_model(model)
    for layer in lm.layers:
        attn = getattr(layer, "self_attn", None)
        if isinstance(attn, PhotonLfm3Attention):
            idx = attn.layer_idx
            if attn.learned_chunker is not None:
                attn.learned_chunker.float()
                prefix = f"layer_{idx}.learned_chunker."
                sub = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
                if sub:
                    attn.learned_chunker.load_state_dict(sub)
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(attn, pname)
                if isinstance(mod, LoRALinear):
                    ka = f"layer_{idx}.{pname}.lora_A"
                    kb = f"layer_{idx}.{pname}.lora_B"
                    if ka in state and kb in state:
                        mod.lora_A.data.copy_(state[ka].to(mod.lora_A.device, mod.lora_A.dtype))
                        mod.lora_B.data.copy_(state[kb].to(mod.lora_B.device, mod.lora_B.dtype))
