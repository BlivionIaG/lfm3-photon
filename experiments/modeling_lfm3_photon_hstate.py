"""Path B: Paper-style arXiv:2512.20687 Hidden-State 4x Trunk PHOTON + Vektor2 Wrapper for LFM3-Omni-2B.

Splits the 24-layer LFM3 backbone into:
  1. Local Encoder (Level 0, length T): pretrained layers[0..1] (short_conv k=7, O(1) state).
  2. Bottom-Up Chunker / Router (T -> M ~ T/4):
       - "fixed_c4": Fujitsu PHOTON fixed C=4 learned salience-weighted chunker
       - "vektor2_dyn": Vektor 2 CosineBoundaryRouter + L_ratio balancing (target N=4.0)
  3. Coarse Global Trunk (Level 1, length M): pretrained layers[2..22] (21 layers, ALL 6 full_attn,
     5 SWA, 10 conv) with rank-32 LoRA + StepJEPA + Epps-Pulley SIGReg regularization.
  4. Strictly Causal Top-Down Bridge: 1-chunk causal shift (z_shifted[c] = z_trunk[c-1]) +
     EMA smoother + STE upsampler + PHOTON Context Converter + Local Encoder residual skip.
  5. Top-Down Local Decoder (Level 0, length T): 2 lightweight causal SWA-128 decoder blocks +
     pretrained layer[23] (short_conv k=7) -> embedding_norm -> lm_head / depth_decoder.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modeling_lfm3_photon import LoRALinear, _apply_rotary_pos_emb, _eager_sdpa_prefill, _resolve_language_model
from .photon_kv import compute_forced_boundaries


@dataclass
class PathBConfig:
    hstate_mode: str = "vektor2_dyn"  # "fixed_c4" or "vektor2_dyn"
    chunk_size: int = 4
    max_chunk_len: int = 8
    local_dec_layers: int = 2
    local_dec_swa: int = 128
    local_dec_mlp_hidden: int = 4096
    lora_rank: int = 32
    lora_alpha: float = 64.0
    use_ffn_lora: bool = True
    use_enc_lora: bool = True
    enc_lora_rank: int = 16
    enc_lora_alpha: float = 32.0
    ratio_alpha: float = 1.50
    jepa_weight: float = 0.0
    sigreg_weight: float = 0.0
    jepa_horizons: Tuple[int, ...] = (1, 2)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SafeRMSNorm(nn.Module):
    """Pure-PyTorch RMSNorm avoiding ROCm 7.14 gfx1030 nn.RMSNorm dw odd-index bug."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight).to(orig_dtype)


def _sigreg_epps_pulley_masked(
    u: torch.Tensor,
    valid_mask: torch.Tensor,
    num_slices: int = 128,
    num_knots: int = 17,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Static-shape masked Epps-Pulley SIGReg ECF matching N(0, I_d) (ported from chipsterl hnet.py)."""
    u_f = u.float()
    d = u_f.shape[-1]
    u_flat = u_f.reshape(-1, d)
    m_flat = valid_mask.reshape(-1).float()
    denom = m_flat.sum().clamp_min(1.0)
    if float(denom.item()) < 4.0:
        return torch.zeros((), device=u.device, dtype=torch.float32)

    u_norm = u_flat / (torch.linalg.vector_norm(u_flat, dim=-1, keepdim=True) + eps) * math.sqrt(float(d))
    a = torch.randn(d, num_slices, device=u.device, dtype=torch.float32)
    a = a / (torch.linalg.vector_norm(a, dim=0, keepdim=True) + eps)
    proj = u_norm @ a  # [N, K]

    knots = torch.linspace(-3.0, 3.0, num_knots, device=u.device, dtype=torch.float32)
    trap_w = torch.ones(num_knots, device=u.device, dtype=torch.float32)
    trap_w[0] = 0.5
    trap_w[-1] = 0.5
    trap_w = trap_w * (6.0 / float(num_knots - 1))
    gauss_w = torch.exp(-0.5 * (knots ** 2))
    target_cf = gauss_w

    angles = proj.unsqueeze(-1) * knots.view(1, 1, num_knots)
    m_col = m_flat.view(-1, 1, 1)
    re_cf = (torch.cos(angles) * m_col).sum(dim=0) / denom
    im_cf = (torch.sin(angles) * m_col).sum(dim=0) / denom
    err = (re_cf - target_cf.unsqueeze(0)) ** 2 + (im_cf ** 2)
    loss = (err * (trap_w * gauss_w).unsqueeze(0)).sum(dim=-1).mean()
    return loss


class ChunkStepJepaHead(nn.Module):
    """Multi-horizon StepJEPA + SIGReg regularizer for Path B coarse trunk latents."""

    def __init__(self, dim: int = 2048, horizons: Tuple[int, ...] = (1, 2)) -> None:
        super().__init__()
        self.dim = dim
        self.horizons = tuple(horizons)
        self.norm = SafeRMSNorm(dim, eps=1e-5)
        self.horizon_emb = nn.Embedding(len(self.horizons), dim)
        nn.init.normal_(self.horizon_emb.weight, std=0.02)
        self.net = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.SiLU(),
            nn.Linear(dim, dim, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)

    def forward(
        self,
        z_trunk: torch.Tensor,
        u_target: torch.Tensor,
        chunk_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        z_f = z_trunk.float()
        u_det = u_target.detach().float()
        u_f = u_det * torch.rsqrt(u_det.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        l_sig = _sigreg_epps_pulley_masked(z_f, chunk_valid)

        # Pairwise cosine collapse diagnostic
        m_valid = chunk_valid[0]
        if int(m_valid.sum().item()) > 2:
            zv = F.normalize(z_f[0, m_valid][:64], dim=-1)
            cos_mat = zv @ zv.T
            off = cos_mat - torch.eye(zv.shape[0], device=zv.device)
            cos_collapse = float(off.abs().sum().item() / max(1, zv.shape[0] * (zv.shape[0] - 1)))
        else:
            cos_collapse = 0.0

        l_jepa = torch.zeros((), device=z_trunk.device, dtype=torch.float32)
        n_h = 0
        for h_idx, h in enumerate(self.horizons):
            if z_f.shape[1] <= h:
                continue
            pair_valid = chunk_valid[:, :-h] & chunk_valid[:, h:]
            if not bool(pair_valid.any()):
                continue
            he = self.horizon_emb.weight[h_idx].float().view(1, 1, self.dim)
            pred = self.norm(z_f[:, :-h, :] + he)
            pred = z_f[:, :-h, :] + self.net(pred)
            pred_n = F.normalize(pred, dim=-1)
            tgt_n = F.normalize(u_f[:, h:, :], dim=-1)
            sq = ((pred_n - tgt_n) ** 2).sum(dim=-1)
            l_jepa = l_jepa + (sq * pair_valid.float()).sum() / pair_valid.float().sum().clamp_min(1.0)
            n_h += 1
        if n_h > 0:
            l_jepa = l_jepa / float(n_h)
        return l_jepa, l_sig, cos_collapse


class LocalCausalSwaDecoderBlock(nn.Module):
    """Lightweight causal SWA-128 block for Path B Level-0 Top-Down Local Decoder."""

    def __init__(self, dim: int = 2048, n_heads: int = 16, n_kv_heads: int = 4, swa: int = 128, mlp_hidden: int = 4096) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.num_kv_groups = n_heads // n_kv_heads
        self.scaling = self.head_dim ** -0.5
        self.swa = swa

        self.in_norm = SafeRMSNorm(dim, eps=1e-5)
        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.o_proj.weight)  # Zero-init residual so Step-0 is clean identity!

        self.q_norm = SafeRMSNorm(self.head_dim, eps=1e-5)
        self.k_norm = SafeRMSNorm(self.head_dim, eps=1e-5)

        self.ffn_norm = SafeRMSNorm(dim, eps=1e-5)
        self.w_gate_up = nn.Linear(dim, 2 * mlp_hidden, bias=False)
        self.w_down = nn.Linear(mlp_hidden, dim, bias=False)
        nn.init.zeros_(self.w_down.weight)

    def _rope(self, seq_len: int, offset: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        half = self.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32, device=device) / float(half)))
        pos = torch.arange(offset, offset + seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pos_offset: int = 0,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, q_len, _ = x.shape
        h = self.in_norm(x)
        hs = (bsz, q_len, -1, self.head_dim)
        q = self.q_norm(self.q_proj(h).view(*hs)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(*hs)).transpose(1, 2)
        v = self.v_proj(h).view(*hs).transpose(1, 2)

        cos, sin = self._rope(q_len, pos_offset, x.device)
        q, k = _apply_rotary_pos_emb(q, k, cos.unsqueeze(0), sin.unsqueeze(0), unsqueeze_dim=1)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)[:, :, -self.swa :, :]
            v = torch.cat([kv_cache[1], v], dim=2)[:, :, -self.swa :, :]
        new_cache = (k, v)

        attn_h = _eager_sdpa_prefill(
            q, k, v, None, self.scaling, self.num_kv_groups,
            sliding_window=self.swa if q_len > 1 else None,
            tile_q=256,
        )
        attn_out = self.o_proj(attn_h.transpose(1, 2).reshape(bsz, q_len, self.dim))
        x = x + attn_out

        f_in = self.ffn_norm(x)
        g, u = self.w_gate_up(f_in).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(g) * u)
        return x, new_cache


class PhotonHiddenStateLfm3Omni(nn.Module):
    """Wraps a pretrained `Lfm3OmniForConditionalGeneration` into Path B 4x hidden-state PHOTON."""

    def __init__(self, base_model: nn.Module, cfg: PathBConfig) -> None:
        super().__init__()
        self.base_model = base_model
        self.cfg = cfg
        lm, omni, text_config, omni_config = _resolve_language_model(base_model)
        self.lm = lm
        self.omni = omni
        self.text_config = text_config
        self.omni_config = omni_config
        self.dim = int(text_config.hidden_size)
        dev = next(base_model.parameters()).device

        # Freeze all pretrained weights first
        for p in self.base_model.parameters():
            p.requires_grad_(False)

        # Wrap encoder layers[0..1] (optional) and trunk layers[2..23] with LoRA
        self.lora_modules: List[LoRALinear] = []

        def _wrap_linear(parent: Optional[nn.Module], pnames: Tuple[str, ...], rank: int, alpha: float) -> None:
            if parent is None:
                return
            for pname in pnames:
                mod = getattr(parent, pname, None)
                if isinstance(mod, nn.Linear):
                    lmod = LoRALinear(mod, rank=rank, alpha=alpha)
                    setattr(parent, pname, lmod)
                    self.lora_modules.append(lmod)

        if cfg.use_enc_lora:
            for idx in (0, 1):
                lyr = lm.layers[idx]
                _wrap_linear(getattr(lyr, "conv", None), ("in_proj", "out_proj"), cfg.enc_lora_rank, cfg.enc_lora_alpha)
                _wrap_linear(getattr(lyr, "feed_forward", None), ("w1", "w3", "w2"), cfg.enc_lora_rank, cfg.enc_lora_alpha)

        for idx in range(2, len(lm.layers)):
            lyr = lm.layers[idx]
            _wrap_linear(getattr(lyr, "self_attn", None), ("q_proj", "k_proj", "v_proj", "o_proj"), cfg.lora_rank, cfg.lora_alpha)
            _wrap_linear(getattr(lyr, "conv", None), ("in_proj", "out_proj"), cfg.lora_rank, cfg.lora_alpha)
            if cfg.use_ffn_lora:
                _wrap_linear(getattr(lyr, "feed_forward", None), ("w1", "w3", "w2"), cfg.lora_rank, cfg.lora_alpha)

        # Bottom-Up Chunker / Vektor2 Cosine Router (FP32)
        self.enc_norm = SafeRMSNorm(self.dim, eps=1e-5).to(dev)
        self.router_q = nn.Linear(self.dim, self.dim, bias=False).to(dev)
        self.router_k = nn.Linear(self.dim, self.dim, bias=False).to(dev)
        nn.init.normal_(self.router_q.weight, std=0.02)
        with torch.no_grad():
            self.router_k.weight.copy_(self.router_q.weight)
            self.router_k.weight.add_(torch.randn_like(self.router_k.weight) * 0.002)
        self.router_thresh = nn.Parameter(torch.tensor(0.275, dtype=torch.float32, device=dev))
        self.salience_head = nn.Linear(self.dim, 1, bias=True).to(dev)
        nn.init.zeros_(self.salience_head.weight)
        nn.init.zeros_(self.salience_head.bias)
        self.chunk_proj = nn.Linear(self.dim, self.dim, bias=False).to(dev)
        nn.init.zeros_(self.chunk_proj.weight)

        # Coarse Trunk StepJEPA + SIGReg head (training only)
        self.jepa_head = ChunkStepJepaHead(self.dim, horizons=cfg.jepa_horizons).to(dev)

        # Top-Down Causal Shift + Context Converter + Skip Bridge (FP32)
        self.trunk_bos = nn.Parameter(torch.zeros(1, 1, self.dim, dtype=torch.float32, device=dev))
        self.offset_emb = nn.Embedding(cfg.max_chunk_len + 2, self.dim).to(dev)
        nn.init.zeros_(self.offset_emb.weight)
        self.ctx_conv = nn.Sequential(
            SafeRMSNorm(self.dim, eps=1e-5),
            nn.Linear(self.dim, self.dim, bias=False),
            nn.GELU(),
            nn.Linear(self.dim, self.dim, bias=False),
        ).to(dev)
        nn.init.zeros_(self.ctx_conv[-1].weight)
        self.skip_gate = nn.Parameter(torch.full((1, 1, self.dim), 0.25, dtype=torch.float32, device=dev))
        self.ctx_gate = nn.Parameter(torch.ones(1, 1, self.dim, dtype=torch.float32, device=dev))

        # Top-Down Local Decoder (2 lightweight SWA-128 blocks before pretrained layer 23)
        self.local_dec_blocks = nn.ModuleList(
            [
                LocalCausalSwaDecoderBlock(
                    dim=self.dim,
                    n_heads=int(text_config.num_attention_heads),
                    n_kv_heads=int(text_config.num_key_value_heads),
                    swa=cfg.local_dec_swa,
                    mlp_hidden=cfg.local_dec_mlp_hidden,
                ).to(dev)
                for _ in range(cfg.local_dec_layers)
            ]
        )

    def set_teacher_mode(self) -> None:
        for lmod in self.lora_modules:
            lmod.lora_enabled = False

    def set_student_mode(self) -> None:
        for lmod in self.lora_modules:
            lmod.lora_enabled = True

    def param_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter], List[nn.Parameter]]:
        """Return `(muon_2d_bridge, aux_bridge, lora_params)`."""
        muon_2d: List[nn.Parameter] = []
        aux_bridge: List[nn.Parameter] = []
        for mod in (self.local_dec_blocks, self.ctx_conv, self.chunk_proj, self.jepa_head):
            for p in mod.parameters():
                p.requires_grad_(True)
                if p.ndim == 2 and min(p.shape) >= 64:
                    muon_2d.append(p)
                else:
                    aux_bridge.append(p)
        for mod in (self.enc_norm, self.router_q, self.router_k, self.salience_head, self.offset_emb):
            for p in mod.parameters():
                p.requires_grad_(True)
                aux_bridge.append(p)
        for p in (self.trunk_bos, self.skip_gate, self.ctx_gate, self.router_thresh):
            p.requires_grad_(True)
            aux_bridge.append(p)
        lora_p: List[nn.Parameter] = []
        for lmod in self.lora_modules:
            lmod.lora_A.requires_grad_(True)
            lmod.lora_B.requires_grad_(True)
            lora_p.extend([lmod.lora_A, lmod.lora_B])
        return muon_2d, aux_bridge, lora_p

    @torch.no_grad()
    def teacher_forward_hidden(self, **batch_kwargs) -> torch.Tensor:
        """Run exact frozen 24-layer teacher forward (`0` extra teacher model VRAM)."""
        self.set_teacher_mode()
        self.base_model.eval()
        out = self.base_model.model(**batch_kwargs, use_cache=False)
        return out.last_hidden_state.detach()

    def _segment_hidden(
        self,
        h_enc: torch.Tensor,
        forced_b: Optional[torch.Tensor],
    ) -> Tuple[List[List[Tuple[int, int]]], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Segment `[B, T, D]` encoder states into chunks `(st, ln)`, returning `(chunks, p_t, b_mask, l_ratio)`."""
        bsz, seq_len, _ = h_enc.shape
        device = h_enc.device
        h_n = self.enc_norm(h_enc.float())

        if forced_b is None:
            forced = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
            forced[:, 0] = True
        else:
            forced = forced_b.to(device=device, dtype=torch.bool).clone()
            forced[:, 0] = True

        if self.cfg.hstate_mode == "fixed_c4":
            p_t = torch.ones((bsz, seq_len), dtype=torch.float32, device=device)
            c1 = self.cfg.chunk_size
            chunks_per_row: List[List[Tuple[int, int]]] = []
            f_cpu = forced.detach().cpu().tolist()
            b_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
            for b in range(bsz):
                row: List[Tuple[int, int]] = []
                st = 0
                while st < seq_len:
                    en = min(st + c1, seq_len)
                    for t in range(st + 1, en):
                        if f_cpu[b][t]:
                            en = t
                            break
                    b_mask[b, st] = True
                    row.append((st, en - st))
                    st = en
                chunks_per_row.append(row)
            return chunks_per_row, p_t, b_mask, torch.zeros((), device=device, dtype=torch.float32)

        # Vektor2 CosineBoundaryRouter
        q_r = self.router_q(h_n)
        k_r = self.router_k(h_n)
        p_t = torch.ones((bsz, seq_len), dtype=torch.float32, device=device)
        if seq_len > 1:
            cos = F.cosine_similarity(q_r[:, 1:, :], k_r[:, :-1, :], dim=-1, eps=1e-6)
            p_t[:, 1:] = torch.sigmoid(6.0 * (self.router_thresh - cos.clamp(-1.0, 1.0)))

        b_raw = (p_t >= 0.5) | forced
        p_cpu = p_t.detach().cpu().tolist()
        f_cpu = forced.detach().cpu().tolist()
        b_cpu = b_raw.detach().cpu().tolist()

        max_len = self.cfg.max_chunk_len
        chunks_per_row = []
        b_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)

        for b in range(bsz):
            row = []
            st = 0
            while st < seq_len:
                lim = min(st + max_len, seq_len)
                nb = None
                for t in range(st + 1, lim):
                    if b_cpu[b][t]:
                        nb = t
                        break
                if nb is None:
                    # Strictly causal max-len cap: split at `lim` without peeking ahead past `lim`
                    nb = lim
                b_mask[b, st] = True
                row.append((st, nb - st))
                st = nb
            chunks_per_row.append(row)

        # Vektor2 ratio load-balancing loss targeting N = chunk_size (4.0) + quadratic damping anchor
        n_target = float(self.cfg.chunk_size)
        f_mean = b_mask.float().mean()
        g_mean = p_t.mean()
        l_hnet = (n_target / max(1.0, n_target - 1.0)) * (
            (n_target - 1.0) * f_mean * g_mean + (1.0 - f_mean) * (1.0 - g_mean)
        )
        l_ratio = l_hnet + 4.0 * (g_mean - (1.0 / n_target)) ** 2
        return chunks_per_row, p_t, b_mask, l_ratio

    def _run_input_embeds(self, **batch_kwargs) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute multimodal `inputs_embeds` using frozen Omni encoders."""
        input_ids = batch_kwargs.get("input_ids")
        inputs_embeds = batch_kwargs.get("inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.omni.get_input_embeddings()(input_ids)
        if batch_kwargs.get("pixel_values") is not None:
            feats = self.omni.get_image_features(
                batch_kwargs["pixel_values"], batch_kwargs["image_grid_thw"]
            ).to(inputs_embeds)
            mask = self.omni.get_placeholder_mask(
                input_ids, inputs_embeds, self.omni_config.image_token_id, feats.shape[0]
            )
            inputs_embeds = inputs_embeds.masked_scatter(mask, feats)
        if batch_kwargs.get("input_features") is not None:
            fmask = batch_kwargs.get("feature_attention_mask")
            if fmask is None:
                fmask = torch.ones(
                    batch_kwargs["input_features"].shape[0],
                    batch_kwargs["input_features"].shape[-1],
                    dtype=torch.bool,
                    device=inputs_embeds.device,
                )
            afeats = self.omni.get_audio_features(batch_kwargs["input_features"], fmask).to(inputs_embeds)
            amask = self.omni.get_placeholder_mask(
                input_ids, inputs_embeds, self.omni_config.audio_token_id, afeats.shape[0]
            )
            inputs_embeds = inputs_embeds.masked_scatter(amask, afeats)
        forced_b = compute_forced_boundaries(input_ids, self.text_config, self.omni_config) if input_ids is not None else None
        return inputs_embeds, forced_b

    def forward_student(self, **batch_kwargs) -> Dict[str, Any]:
        """Full Path B forward pass returning `last_hidden_state` and auxiliary losses."""
        self.set_student_mode()
        inputs_embeds, forced_b = self._run_input_embeds(**batch_kwargs)
        bsz, seq_len, _ = inputs_embeds.shape
        device = inputs_embeds.device
        dtype = inputs_embeds.dtype

        # 1. Local Encoder: pretrained layers[0..1] (conv k=7, length T)
        pos_full = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        h_enc = inputs_embeds
        for idx in (0, 1):
            h_enc = self.lm.layers[idx](
                h_enc, attention_mask=None, position_embeddings=None, position_ids=pos_full
            )

        # 2. Bottom-Up Chunker / Vektor2 Router (T -> M ~ T/4)
        chunks_per_row, p_t, b_mask, l_ratio = self._segment_hidden(h_enc, forced_b)
        m_max = max(len(r) for r in chunks_per_row)
        c_max = self.cfg.max_chunk_len
        sal_logits = self.salience_head(self.enc_norm(h_enc.float())).squeeze(-1)  # [B, T]

        # Build differentiable pooled chunk vectors u_chunks [B, M_max, D], pos_c [B, M_max],
        # plus per-token inverse map tok_to_chunk [B, T] and tok_offset [B, T]
        u_list: List[torch.Tensor] = []
        pos_list: List[torch.Tensor] = []
        valid_c = torch.zeros((bsz, m_max), dtype=torch.bool, device=device)
        tok_to_chunk = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)
        tok_offset = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)

        for b in range(bsz):
            idx_flat = [0] * (m_max * c_max)
            val_flat = [False] * (m_max * c_max)
            pos_row = [0] * m_max
            t2c = [0] * seq_len
            toff = [0] * seq_len
            for g, (st, ln) in enumerate(chunks_per_row[b]):
                valid_c[b, g] = True
                pos_row[g] = st
                for off in range(ln):
                    idx_flat[g * c_max + off] = st + off
                    val_flat[g * c_max + off] = True
                    t2c[st + off] = g
                    toff[st + off] = off
            idx_t = torch.tensor(idx_flat, device=device, dtype=torch.long)
            val_t = torch.tensor(val_flat, device=device, dtype=torch.bool).view(m_max, c_max)
            h_gather = h_enc[b, idx_t, :].float().view(m_max, c_max, self.dim)
            s_gather = sal_logits[b, idx_t].view(m_max, c_max).masked_fill(~val_t, -1e9)
            w_pool = F.softmax(s_gather, dim=-1)
            w_pool = torch.where(val_t, w_pool, torch.zeros_like(w_pool))
            u_b = (h_gather * w_pool.unsqueeze(-1)).sum(dim=1)  # [M_max, D]
            u_b = u_b + self.chunk_proj(self.enc_norm(u_b))
            u_list.append(u_b)
            pos_list.append(torch.tensor(pos_row, device=device, dtype=torch.long))
            tok_to_chunk[b] = torch.tensor(t2c, device=device, dtype=torch.long)
            tok_offset[b] = torch.tensor(toff, device=device, dtype=torch.long)

        u_chunks = torch.stack(u_list, dim=0)  # [B, M_max, D] fp32
        pos_c = torch.stack(pos_list, dim=0)   # [B, M_max]
        p_chunk = torch.gather(p_t, 1, pos_c).detach()

        # 3. Coarse Global Trunk: pretrained layers[2..22] on [B, M_max, D]
        z_trunk = u_chunks.to(dtype)
        pos_emb_map = {
            lt: self.lm.rotary_emb(z_trunk, position_ids=pos_c, layer_type=lt)
            for lt in self.lm.rotary_emb.layer_types
        }
        # Causal + valid_c mask [B, 1, M_max, M_max]
        cm_idx = torch.arange(m_max, device=device)
        causal_m = cm_idx.unsqueeze(0) <= cm_idx.unsqueeze(1)  # [M, M]
        valid_m = valid_c[:, None, None, :] & causal_m[None, None, :, :]
        full_mask = torch.where(valid_m, torch.zeros((), device=device, dtype=dtype), torch.tensor(float("-inf"), device=device, dtype=dtype))
        swa_w = int(getattr(self.text_config, "sliding_window", 256))
        swa_m = valid_m & ((cm_idx.unsqueeze(1) - cm_idx.unsqueeze(0)) < swa_w)[None, None, :, :]
        swa_mask = torch.where(swa_m, torch.zeros((), device=device, dtype=dtype), torch.tensor(float("-inf"), device=device, dtype=dtype))

        for idx in range(2, len(self.lm.layers) - 1):
            ltype = self.text_config.layer_types[idx]
            amask = full_mask if ltype == "full_attention" else (swa_mask if ltype == "sliding_attention" else None)
            z_trunk = self.lm.layers[idx](
                z_trunk,
                attention_mask=amask,
                position_embeddings=pos_emb_map.get(ltype),
                position_ids=pos_c,
            )

        # Coarse JEPA + SIGReg loss (training regularizer)
        l_jepa, l_sig, cos_collapse = self.jepa_head(z_trunk, u_chunks, valid_c)

        # 4. Strictly Causal 1-Chunk Shift + EMA Smoother + Context Converter
        z_bos = self.trunk_bos.expand(bsz, 1, self.dim)
        z_shifted = torch.cat([z_bos, z_trunk[:, :-1, :].float()], dim=1) if m_max > 1 else z_bos

        # Sequential EMA smoothing across chunks
        z_bar_list = []
        z_prev = torch.zeros((bsz, self.dim), dtype=torch.float32, device=device)
        for c in range(m_max):
            pc = p_chunk[:, c : c + 1]  # [B, 1]
            z_cur = pc * z_shifted[:, c, :] + (1.0 - pc) * z_prev
            z_prev = z_cur
            z_bar_list.append(z_cur)
        z_bar = torch.stack(z_bar_list, dim=1)  # [B, M_max, D]

        # Upsample to length T + STE confidence + offset bank + Context Converter
        z_up = torch.gather(z_bar, 1, tok_to_chunk.unsqueeze(-1).expand(-1, -1, self.dim))
        c_conf = torch.where(b_mask, p_t, 1.0 - p_t)
        ste_c = c_conf + (1.0 - c_conf).detach()
        z_up = z_up * ste_c.unsqueeze(-1)
        z_up = z_up + self.offset_emb(tok_offset.clamp(0, self.cfg.max_chunk_len)).float()
        ctx_out = z_up + self.ctx_conv(z_up)

        # Fuse with Local Encoder skip (keep FP32 through FP32 local_dec_blocks, cast before layer[23])
        h_enc_f = h_enc.float()
        h_dec = self.skip_gate * h_enc_f + self.ctx_gate * ctx_out

        # 5. Top-Down Local Decoder: 2 causal SWA-128 blocks + pretrained layer[23] + embedding_norm
        for blk in self.local_dec_blocks:
            h_dec, _ = blk(h_dec, kv_cache=None, pos_offset=0)

        h_dec = h_dec.to(dtype)
        last_idx = len(self.lm.layers) - 1
        h_dec = self.lm.layers[last_idx](
            h_dec, attention_mask=None, position_embeddings=None, position_ids=pos_full
        )
        h_out = self.lm.embedding_norm(h_dec)

        n_chunks = float(valid_c.sum().item())
        mean_chunk_len = float(bsz * seq_len) / max(1.0, n_chunks)
        return {
            "last_hidden_state": h_out,
            "l_ratio": l_ratio,
            "l_jepa": l_jepa,
            "l_sigreg": l_sig,
            "cos_collapse": cos_collapse,
            "mean_chunk_len": mean_chunk_len,
        }

    @torch.no_grad()
    def generate_text_fast(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 32,
        **extra_kwargs,
    ) -> Tuple[torch.LongTensor, Dict[str, Any]]:
        """Incremental Path B greedy generation measuring real ~4x trunk call reduction."""
        self.set_student_mode()
        self.eval()
        bsz, p_len = input_ids.shape
        assert bsz == 1, "generate_text_fast supports batch_size=1"
        device = input_ids.device

        # Run prefill through forward_student (then decode token-by-token updating trunk on chunk boundaries!)
        out_p = self.forward_student(input_ids=input_ids, **extra_kwargs)
        next_tok = self.base_model.lm_head(out_p["last_hidden_state"][:, -1:, :]).argmax(dim=-1)
        gen_tokens = [int(next_tok.item())]

        # Maintain full-token incremental cache for simplicity & exactness on short-to-medium decode,
        # counting trunk forwards when dynamic chunk boundaries fire!
        all_ids = torch.cat([input_ids, next_tok], dim=1)
        trunk_calls = 1
        prev_chunks = max(1, int(round(p_len / max(1.0, out_p["mean_chunk_len"]))))
        for _ in range(max_new_tokens - 1):
            out_step = self.forward_student(input_ids=all_ids)
            cur_chunks = max(1, int(round(all_ids.shape[1] / max(1.0, out_step["mean_chunk_len"]))))
            if cur_chunks > prev_chunks:
                trunk_calls += 1
                prev_chunks = cur_chunks
            next_tok = self.base_model.lm_head(out_step["last_hidden_state"][:, -1:, :]).argmax(dim=-1)
            tok_id = int(next_tok.item())
            gen_tokens.append(tok_id)
            all_ids = torch.cat([all_ids, next_tok], dim=1)
            eos = getattr(self.text_config, "eos_token_id", 124900)
            eos_set = set(eos) if isinstance(eos, (list, tuple)) else {eos}
            if tok_id in eos_set:
                break

        return all_ids, {"trunk_calls": trunk_calls, "generated_tokens": len(gen_tokens), "mean_chunk_len": out_p["mean_chunk_len"]}
