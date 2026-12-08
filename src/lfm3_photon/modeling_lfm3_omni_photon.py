"""HuggingFace auto_map wrapper for converted PHOTON + Vektor2 LFM3-Omni checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from transformers.cache_utils import DynamicCache

from .modeling_lfm3_omni import Lfm3OmniCausalLMOutputWithPast, Lfm3OmniForConditionalGeneration
from .modeling_lfm3_photon import convert_model_in_place, load_photon_adapters
from .photon_config import PhotonLfm3Config
from .photon_kv import compute_forced_boundaries


class PhotonLfm3OmniForConditionalGeneration(Lfm3OmniForConditionalGeneration):
    """LFM3-Omni-2B with zero-training or distilled PHOTON + Vektor2 hierarchical attention."""

    def __init__(self, config):
        super().__init__(config)
        raw_cfg = getattr(config, "photon_config", None)
        photon_cfg = PhotonLfm3Config.from_dict(raw_cfg) if isinstance(raw_cfg, dict) else PhotonLfm3Config()
        self.photon_config = photon_cfg
        convert_model_in_place(self, photon_cfg)

    def _prepare_chunked_inputs_embeds(
        self,
        input_ids: Optional[torch.LongTensor],
        inputs_embeds: Optional[torch.FloatTensor],
        input_features: Optional[torch.FloatTensor],
        feature_attention_mask: Optional[torch.Tensor],
        audio_out_codes: Optional[torch.LongTensor],
        pixel_values: Optional[torch.FloatTensor],
        image_grid_thw: Optional[torch.LongTensor],
        pixel_values_videos: Optional[torch.FloatTensor],
        video_grid_thw: Optional[torch.LongTensor],
    ) -> torch.FloatTensor:
        omni = self.model
        if inputs_embeds is None:
            inputs_embeds = omni.get_input_embeddings()(input_ids)
        omni.check_speech_placeholders(input_ids, inputs_embeds, input_features, audio_out_codes)
        if (pixel_values is None) != (image_grid_thw is None):
            raise ValueError("pixel_values and image_grid_thw must be supplied together")
        if pixel_values is not None:
            features = omni.get_image_features(pixel_values, image_grid_thw).to(inputs_embeds)
            mask = omni.get_placeholder_mask(input_ids, inputs_embeds, omni.config.image_token_id, features.shape[0])
            inputs_embeds = inputs_embeds.masked_scatter(mask, features)
        if (pixel_values_videos is None) != (video_grid_thw is None):
            raise ValueError("pixel_values_videos and video_grid_thw must be supplied together")
        if pixel_values_videos is not None:
            features = omni.get_video_features(pixel_values_videos, video_grid_thw).to(inputs_embeds)
            mask = omni.get_placeholder_mask(input_ids, inputs_embeds, omni.config.video_token_id, features.shape[0])
            inputs_embeds = inputs_embeds.masked_scatter(mask, features)
        if input_features is not None:
            if feature_attention_mask is None:
                feature_attention_mask = torch.ones(
                    input_features.shape[0], input_features.shape[-1], dtype=torch.bool, device=input_features.device
                )
            audio_features = omni.get_audio_features(input_features, feature_attention_mask).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            audio_mask = omni.get_placeholder_mask(
                input_ids, inputs_embeds, omni.config.audio_token_id, audio_features.shape[0]
            )
            inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)
        if audio_out_codes is not None:
            audio_out_embeds = omni.get_audio_out_embeds(audio_out_codes).to(inputs_embeds.device, inputs_embeds.dtype)
            audio_out_mask = omni.get_placeholder_mask(
                input_ids, inputs_embeds, omni.config.audio_out_token_id, audio_out_embeds.shape[0]
            )
            inputs_embeds = inputs_embeds.masked_scatter(audio_out_mask, audio_out_embeds)
        return inputs_embeds

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        input_features=None,
        feature_attention_mask=None,
        audio_out_codes=None,
        labels=None,
        audio_labels=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        cfg = next(
            (
                m.photon_config
                for m in self.model.language_model.modules()
                if m is not self and isinstance(getattr(m, "photon_config", None), PhotonLfm3Config)
            ),
            None,
        )
        chunk_sz = int(getattr(cfg, "prefill_chunk_size", 0)) if cfg is not None else 0
        eff_use_cache = getattr(self.config.text_config, "use_cache", True) if use_cache is None else bool(use_cache)
        q_len = (
            input_ids.shape[1]
            if input_ids is not None
            else (inputs_embeds.shape[1] if inputs_embeds is not None else 0)
        )
        can_chunk = (
            cfg is not None
            and cfg.mode != "stock"
            and chunk_sz > 0
            and eff_use_cache
            and labels is None
            and audio_labels is None
            and q_len > chunk_sz
            and not kwargs.get("output_attentions", False)
            and not kwargs.get("output_hidden_states", False)
        )
        if not can_chunk:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                input_features=input_features,
                feature_attention_mask=feature_attention_mask,
                audio_out_codes=audio_out_codes,
                labels=labels,
                audio_labels=audio_labels,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        embeds = self._prepare_chunked_inputs_embeds(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            input_features=input_features,
            feature_attention_mask=feature_attention_mask,
            audio_out_codes=audio_out_codes,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
        )
        if past_key_values is None:
            past_key_values = DynamicCache(config=self.config.text_config)

        prev_len = past_key_values.get_seq_length()
        bsz = embeds.shape[0]
        dev = embeds.device
        mask_2d = attention_mask
        if mask_2d is not None and mask_2d.ndim == 2 and bool((mask_2d == 1).all().item()):
            mask_2d = None

        keep_tail = isinstance(logits_to_keep, int) and logits_to_keep > 0
        tail_h = []
        chunk_logits = []
        last_hidden = None

        for st in range(0, q_len, chunk_sz):
            en = min(st + chunk_sz, q_len)
            emb_c = embeds[:, st:en, :]
            if position_ids is not None:
                pos_c = position_ids[..., st:en]
            else:
                pos_c = torch.arange(prev_len + st, prev_len + en, dtype=torch.long, device=dev).unsqueeze(0).expand(bsz, -1)
            mask_c = (
                mask_2d[:, : prev_len + en]
                if (mask_2d is not None and mask_2d.ndim == 2)
                else {"full_attention": None, "sliding_attention": None, "conv": None}
            )
            if input_ids is not None:
                past_key_values._photon_forced_boundaries = compute_forced_boundaries(
                    input_ids[:, st:en], self.config.text_config, self.config
                )
            else:
                past_key_values._photon_forced_boundaries = None
            past_key_values._photon_cla_shared = {}

            out_c = self.model.language_model(
                attention_mask=mask_c,
                position_ids=pos_c,
                past_key_values=past_key_values,
                inputs_embeds=emb_c,
                use_cache=True,
                **kwargs,
            )
            h_c = out_c.last_hidden_state
            last_hidden = h_c
            if keep_tail:
                tail_h.append(h_c[:, -min(logits_to_keep, h_c.shape[1]) :, :])
            else:
                slice_idx = logits_to_keep if not isinstance(logits_to_keep, int) else slice(None)
                chunk_logits.append(self.lm_head(h_c[:, slice_idx, :]))

        if keep_tail:
            cat_tail = torch.cat(tail_h, dim=1)[:, -logits_to_keep:, :]
            logits = self.lm_head(cat_tail)
        else:
            logits = torch.cat(chunk_logits, dim=1)

        return Lfm3OmniCausalLMOutputWithPast(
            loss=None,
            text_loss=None,
            audio_loss=None,
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=None,
            attentions=None,
            audio_hidden_states=None,
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        out = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        model = out[0] if isinstance(out, tuple) else out
        # Keep FP32 salience chunker regardless of top-level model dtype (e.g. float16)
        for mod in model.modules():
            lc = getattr(mod, "learned_chunker", None)
            if lc is not None:
                lc.float()
        adapter_path = Path(str(pretrained_model_name_or_path)) / "photon_adapters.safetensors"
        if adapter_path.is_file():
            load_photon_adapters(model, adapter_path)
        return out


__all__ = ["PhotonLfm3OmniForConditionalGeneration"]
