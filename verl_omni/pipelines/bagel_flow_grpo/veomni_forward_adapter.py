# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""VeOmni OmniModel forward adapter for BAGEL FlowGRPO RL training.

Wraps VeOmni's multi-module :class:`OmniModel` (text_encoder + siglip_navit +
vae + flow_connector + qwen2_mot) into a single ``nn.Module`` that exposes the
same ``forward(hidden_states, timestep, text_token_ids, latent_pos_ids)``
interface as :class:`BagelForTraining`, so the existing :class:`BagelDiffusion`
training adapter can drive it without changes.

Internally, the adapter converts batch-format RL inputs into the **packed
sequence** format that VeOmni's ``BagelQwen2MoTBackbone._forward_packed_train``
expects, calls the VeOmni sub-modules (which are individually FSDP2-wrapped),
and converts the packed output back to batch format.

The adapter shares parameters with the OmniModel's sub-modules — it does **not**
copy weights.  Calling ``self._backbone(...)`` triggers the FSDP2 hooks on each
``BagelQwen2MoTDecoderLayer`` inside the backbone, exactly as the standard
OmniTrainer forward does.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
from veomni.models.seed_omni.graphs.dispatch import call_graph_endpoint, unwrap_graph_module

logger = logging.getLogger(__name__)

__all__ = ["BagelOmniConfig", "BagelOmniModuleWrapper"]


@dataclass
class BagelOmniConfig:
    """Lightweight config exposing the fields the adapter / engine need."""

    hidden_size: int = 3584
    vocab_size: int = 152064
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 32768
    latent_patch_size: int = 2
    max_latent_size: int = 32
    latent_channel: int = 16
    vae_downsample: int = 8
    start_of_image_id: int = 151652
    end_of_image_id: int = 151653
    head_dim: int = 128
    patch_latent_dim: int = 64

    def save_pretrained(self, save_directory: str, **kwargs) -> None:
        """Save config as JSON, compatible with HF ``PretrainedConfig.save_pretrained``."""
        import json
        import os

        from dataclasses import asdict

        os.makedirs(save_directory, exist_ok=True)
        config_dict = asdict(self)
        config_dict["model_type"] = "bagel_omni"
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)

    @classmethod
    def from_submodule_configs(cls, text_encoder_cfg, flow_connector_cfg, qwen2_mot_cfg) -> "BagelOmniConfig":
        """Build from VeOmni sub-module config objects."""
        hidden_size = int(getattr(qwen2_mot_cfg, "hidden_size", 3584))
        num_attention_heads = int(getattr(qwen2_mot_cfg, "num_attention_heads", 28))
        head_dim = int(getattr(qwen2_mot_cfg, "head_dim", None) or hidden_size // num_attention_heads)
        latent_patch_size = int(getattr(flow_connector_cfg, "latent_patch_size", 2))
        max_latent_size = int(getattr(flow_connector_cfg, "max_latent_size", 32))
        patch_latent_dim = int(getattr(flow_connector_cfg, "patch_latent_dim", latent_patch_size**2 * 16))
        return cls(
            hidden_size=hidden_size,
            vocab_size=int(getattr(qwen2_mot_cfg, "vocab_size", 152064)),
            num_hidden_layers=int(getattr(qwen2_mot_cfg, "num_hidden_layers", 28)),
            num_attention_heads=num_attention_heads,
            num_key_value_heads=int(getattr(qwen2_mot_cfg, "num_key_value_heads", 4)),
            rms_norm_eps=float(getattr(qwen2_mot_cfg, "rms_norm_eps", 1e-6)),
            rope_theta=float(getattr(qwen2_mot_cfg, "rope_theta", 1_000_000.0)),
            max_position_embeddings=int(getattr(qwen2_mot_cfg, "max_position_embeddings", 32768)),
            latent_patch_size=latent_patch_size,
            max_latent_size=max_latent_size,
            patch_latent_dim=patch_latent_dim,
            head_dim=head_dim,
        )


class BagelOmniModuleWrapper(nn.Module):
    """Wraps VeOmni's OmniModel BAGEL sub-modules into a simple forward interface.

    Provides ``forward(hidden_states, timestep, text_token_ids, latent_pos_ids)``
    matching :class:`BagelForTraining`'s interface.  Internally converts to
    packed sequence format, calls VeOmni's ``BagelQwen2MoTBackbone`` (which
    iterates through FSDP2-wrapped decoder layers), and converts the output
    back to batch format.

    Parameters are **shared** (not copied) from the OmniModel's sub-modules, so
    FSDP2 hooks fire correctly when the backbone's layers are called via
    ``__call__``.
    """

    _no_split_modules = ["BagelQwen2MoTDecoderLayer"]
    supports_gradient_checkpointing = True

    def can_generate(self) -> bool:
        return False

    def __init__(self, omni_model: nn.Module, config: BagelOmniConfig):
        super().__init__()
        self.omni = omni_model
        self.config = config

        self._text_encoder = omni_model.get_module("bagel_text_encoder")
        self._flow_connector = omni_model.get_module("bagel_flow_connector")
        self._qwen2_mot = omni_model.get_module("bagel_qwen2_mot")

        embed = getattr(self._text_encoder, "embed_tokens", None)
        if embed is None:
            raise AttributeError(
                "bagel_text_encoder has no 'embed_tokens'. "
                "Ensure the checkpoint was split via veomni's convert_model.py."
            )

    @property
    def embed_tokens(self) -> nn.Embedding:
        return self._text_encoder.embed_tokens

    @property
    def _backbone(self) -> nn.Module:
        return self._qwen2_mot.model

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        text_token_ids: Optional[torch.Tensor],
        latent_pos_ids: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor]:
        """Forward pass returning ``(velocity,)``.

        Args:
            hidden_states: ``(B, L_latent, patch_latent_dim)`` noisy latent patches.
            timestep: ``(B,)`` diffusion timestep.
            text_token_ids: ``(B, L_text)`` token IDs, or ``None`` for CFG unconditional.
            latent_pos_ids: ``(B, L_latent)`` 2-D position indices.

        Returns:
            Tuple of ``(velocity,)`` — shape ``(B, L_latent, patch_latent_dim)``.
        """
        text_attention_mask = kwargs.pop("text_attention_mask", None)
        if text_token_ids is not None and text_attention_mask is not None:
            text_attention_mask = text_attention_mask.to(device=text_token_ids.device, dtype=torch.bool)
            text_lengths = text_attention_mask.sum(dim=-1)
            if text_lengths.numel() > 0:
                text_length = int(text_lengths.max().item())
                if text_length > 0:
                    text_token_ids = text_token_ids[:, :text_length]
                else:
                    text_token_ids = None
                    text_attention_mask = None
            else:
                text_token_ids = None
                text_attention_mask = None

        B = hidden_states.shape[0]
        L_latent = hidden_states.shape[1]
        dev = hidden_states.device
        cfg = self.config

        # 1. Embed text context
        if text_token_ids is not None:
            text_embeds = self.embed_tokens(text_token_ids)
            L_ctx = text_embeds.shape[1]
        else:
            text_embeds = None
            L_ctx = 0

        # 2. SOI / EOI boundary tokens
        soi_ids = torch.full((B, 1), cfg.start_of_image_id, dtype=torch.long, device=dev)
        eoi_ids = torch.full((B, 1), cfg.end_of_image_id, dtype=torch.long, device=dev)
        soi_emb = self.embed_tokens(soi_ids)
        eoi_emb = self.embed_tokens(eoi_ids)

        # 3. Latent projection via flow_connector.embed_latent
        # VeOmni's embed_latent expects packed 2-D inputs (total_tokens, dim)
        # with 1-D position_ids / timesteps (one value per latent token), so
        # flatten the batch dimension here and restore it afterwards for the
        # packed-sequence builder (which iterates per sample).
        packed_latents = hidden_states.reshape(B * L_latent, -1)
        packed_pos_ids = latent_pos_ids.reshape(-1)
        packed_timesteps = timestep.unsqueeze(1).expand(-1, L_latent).reshape(-1)
        # Route embed_latent through wrapped.__call__ so FSDP2 unshard fires
        # (calling the method directly bypasses the FSDP2 pre-forward hook and
        # leaves vae2llm's weight as a sharded DTensor -> addmm mixed-type error).
        fc_raw = unwrap_graph_module(self._flow_connector, module_name="bagel_flow_connector")
        latent_embeds_dict = call_graph_endpoint(
            self._flow_connector,
            fc_raw,
            method="embed_latent",
            kwargs={"latents": packed_latents, "position_ids": packed_pos_ids, "timesteps": packed_timesteps},
        )
        latent_embeds = latent_embeds_dict["latent_embeds"].reshape(B, L_latent, -1)

        # 4. Build packed sequence and per-sample metadata
        (
            packed_sequence,
            sample_lens,
            attention_masks,
            packed_position_ids,
            packed_und_indexes,
            packed_gen_indexes,
            sample_latent_offsets,
        ) = self._build_packed_inputs(
            text_embeds,
            soi_emb,
            latent_embeds,
            eoi_emb,
            L_latent,
            B,
            dev,
        )

        # 5. Run MoT backbone via the qwen2_mot *module*'s __call__ (not the bare
        # backbone) so module-level FSDP2 params (norm / rotary_emb) get unsharded
        # — only the per-layer FSDP2 units would fire if we called self._backbone
        # directly. Route through call_graph_endpoint so the module's `forward`
        # (training-style kwargs) runs under __call__.
        #
        # The engine wraps old_log_prob / ref-logprob in an eval context, which
        # sets backbone.training=False and makes BagelQwen2MoTBackbone.forward
        # dispatch to _forward_packed_inference (generation path, different
        # signature). Force the inner backbone back into train mode for the
        # call so it dispatches to _forward_packed_train (matching our kwargs),
        # and disable gradient checkpointing when grad is disabled (checkpoint
        # requires backward).
        mot_raw = unwrap_graph_module(self._qwen2_mot, module_name="bagel_qwen2_mot")
        inner_backbone = self._backbone
        prev_training = inner_backbone.training
        prev_ckpt = getattr(inner_backbone, "gradient_checkpointing", False)
        if not torch.is_grad_enabled():
            # train(True) recursively sets the decoder layers too — they have the
            # same train/inference dispatch and would otherwise stay in eval mode.
            inner_backbone.train(True)
            inner_backbone.gradient_checkpointing = False
        try:
            mot_out = call_graph_endpoint(
                self._qwen2_mot,
                mot_raw,
                method="forward",
                kwargs={
                    "packed_sequence": packed_sequence,
                    "sample_lens": sample_lens,
                    "attention_mask": attention_masks,
                    "packed_position_ids": packed_position_ids,
                    "packed_und_token_indexes": packed_und_indexes,
                    "packed_gen_token_indexes": packed_gen_indexes,
                },
            )
        finally:
            inner_backbone.train(prev_training)
            inner_backbone.gradient_checkpointing = prev_ckpt
        # BagelQwen2MoT.forward returns {"hidden_states": packed_query_sequence}.
        packed_output = mot_out["hidden_states"] if isinstance(mot_out, dict) else mot_out

        # 6. Extract latent hidden states from packed output
        latent_hidden = self._extract_latent_hidden(
            packed_output,
            sample_latent_offsets,
            L_latent,
            cfg.hidden_size,
            dev,
        )

        # 7. Decode velocity via flow_connector.decode_velocity
        # Route through wrapped.__call__ so FSDP2 unshard fires (same reason as
        # embed_latent above — llm2vae is a sharded Linear).
        velocity_dict = call_graph_endpoint(
            self._flow_connector,
            fc_raw,
            method="decode_velocity",
            kwargs={"hidden_states": latent_hidden},
        )
        velocity = velocity_dict["velocity"]

        return (velocity,)

    # ------------------------------------------------------------------
    #  Packed-sequence construction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_packed_inputs(
        text_embeds: Optional[torch.Tensor],
        soi_emb: torch.Tensor,
        latent_embeds: torch.Tensor,
        eoi_emb: torch.Tensor,
        L_latent: int,
        B: int,
        dev: torch.device,
    ):
        """Convert batch-format embeddings to VeOmni's packed sequence format.

        For each sample *i*, the sequence is:
            [text_i (L_text_i), soi (1), latent_i (L_latent), eoi (1)]

        Returns:
            Tuple of (packed_sequence, sample_lens, attention_masks,
            packed_position_ids, packed_und_indexes, packed_gen_indexes,
            sample_latent_offsets) where ``sample_latent_offsets`` is a list
            of ``(abs_start, abs_end)`` absolute indices into the packed
            sequence for each sample's latent tokens.
        """
        sequences = []
        sample_lens = []
        attention_masks = []
        und_index_lists = []
        gen_index_lists = []
        position_id_lists = []
        sample_latent_offsets = []

        offset = 0
        for i in range(B):
            if text_embeds is not None:
                t_emb = text_embeds[i]
                L_text_i = t_emb.shape[0]
            else:
                t_emb = None
                L_text_i = 0

            soi = soi_emb[i]
            lat = latent_embeds[i]
            eoi = eoi_emb[i]

            parts = []
            if t_emb is not None:
                parts.append(t_emb)
            parts.append(soi)
            parts.append(lat)
            parts.append(eoi)

            seq_i = torch.cat(parts, dim=0)
            L_i = seq_i.shape[0]
            sequences.append(seq_i)
            sample_lens.append(L_i)

            # MoT routing: text + soi + eoi = und pathway, latent = gen pathway
            cur = offset
            pos_cursor = 0

            if L_text_i > 0:
                und_index_lists.extend(range(cur, cur + L_text_i))
                position_id_lists.extend(range(pos_cursor, pos_cursor + L_text_i))
                cur += L_text_i
                pos_cursor = L_text_i

            # soi
            und_index_lists.append(cur)
            position_id_lists.append(pos_cursor)
            cur += 1

            # latent tokens
            gen_start_abs = cur
            gen_index_lists.extend(range(cur, cur + L_latent))
            position_id_lists.extend([pos_cursor] * L_latent)
            cur += L_latent
            gen_end_abs = cur

            # eoi
            und_index_lists.append(cur)
            position_id_lists.append(pos_cursor)
            cur += 1

            sample_latent_offsets.append((gen_start_abs, gen_end_abs))
            offset += L_i

            # Attention mask for this sample
            mask_i = BagelOmniModuleWrapper._build_attention_mask(L_text_i, L_latent, dev)
            attention_masks.append(mask_i)

        packed_sequence = torch.cat(sequences, dim=0)
        packed_und_indexes = torch.tensor(und_index_lists, dtype=torch.long, device=dev)
        packed_gen_indexes = torch.tensor(gen_index_lists, dtype=torch.long, device=dev)
        packed_position_ids = torch.tensor(position_id_lists, dtype=torch.long, device=dev)

        return (
            packed_sequence,
            sample_lens,
            attention_masks,
            packed_position_ids,
            packed_und_indexes,
            packed_gen_indexes,
            sample_latent_offsets,
        )

    @staticmethod
    def _build_attention_mask(L_text: int, L_latent: int, dev: torch.device) -> torch.Tensor:
        """Build per-sample attention mask for BAGEL MoT.

        Layout: [text (L_text), soi (1), latent (L_latent), eoi (1)]
        Total length: L = L_text + 1 + L_latent + 1

        Attention pattern:
        - Text tokens (0..L_text-1): causal among themselves
        - soi, latent, eoi (L_text..L-1): bidirectional to ALL tokens

        Returns:
            ``(L, L)`` bool tensor where True = allowed to attend.
        """
        L = L_text + 1 + L_latent + 1
        mask = torch.zeros(L, L, dtype=torch.bool, device=dev)

        # Text tokens: causal
        if L_text > 0:
            causal = torch.ones(L_text, L_text, dtype=torch.bool, device=dev).tril()
            mask[:L_text, :L_text] = causal

        # soi + latent + eoi: bidirectional to everything
        mask[L_text:, :] = True

        return mask

    @staticmethod
    def _extract_latent_hidden(
        packed_output: torch.Tensor,
        sample_latent_offsets: list[tuple[int, int]],
        L_latent: int,
        hidden_size: int,
        dev: torch.device,
    ) -> torch.Tensor:
        """Extract latent hidden states from packed output and reshape to batch.

        Args:
            packed_output: ``(total_len, hidden_size)`` packed output from backbone.
            sample_latent_offsets: list of ``(abs_start, abs_end)`` per sample.
            L_latent: number of latent tokens per sample.
            hidden_size: hidden dimension.
            dev: target device.

        Returns:
            ``(B, L_latent, hidden_size)`` latent hidden states.
        """
        B = len(sample_latent_offsets)
        batch_hidden = torch.empty(B, L_latent, hidden_size, device=dev, dtype=packed_output.dtype)
        for i, (abs_start, abs_end) in enumerate(sample_latent_offsets):
            batch_hidden[i] = packed_output[abs_start:abs_end]
        return batch_hidden

    # ------------------------------------------------------------------
    #  Gradient checkpointing
    # ------------------------------------------------------------------

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing on the MoT backbone."""
        try:
            unwrapped = self._qwen2_mot
            while hasattr(unwrapped, "module"):
                unwrapped = unwrapped.module
            if hasattr(unwrapped, "gradient_checkpointing_enable"):
                if gradient_checkpointing_kwargs is None:
                    gradient_checkpointing_kwargs = {"use_reentrant": False}
                unwrapped.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        except Exception as e:
            logger.warning("Failed to enable gradient checkpointing on BAGEL MoT: %s", e)

    @property
    def gradient_checkpointing(self) -> bool:
        return getattr(self._backbone, "gradient_checkpointing", False)

    @gradient_checkpointing.setter
    def gradient_checkpointing(self, value: bool):
        self._backbone.gradient_checkpointing = value
