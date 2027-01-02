"""LeWorldModel (LeWM) Adapter for WorldModelLens.

This module contains the adapter for LeWorldModel (Maes et al., 2026), a JEPA trained from pixels
that predicts the next frame embedding from past embeddings and actions.

Wraps a frozen ``stable_worldmodel.wm.lewm.LeWM`` (or compatible ``JEPA``) model
with non-invasive, bit-exact PyTorch hooks across all encoder and predictor stages,
plus mechanistic interpretability primitives:

* **Encoder hooks (15 stages):** ``enc.patch_embed``, ``enc.blocks.{0..11}``,
  ``enc.norm``, ``enc.proj``.
* **Action-encoder hook:** ``act.embed``.
* **Predictor hooks:** ``pred.in_proj``, ``pred.blocks.{0..5}.adaln_cond``,
  ``pred.blocks.{0..5}.adaln_params``, ``pred.blocks.{0..5}.attn_out``,
  ``pred.blocks.{0..5}.mlp_out``, ``pred.blocks.{0..5}.resid_post``,
  ``pred.norm``, ``pred.out_proj``.
* **Logit-Lens:** ``logit_lens(h_l)`` projects any intermediate predictor residual
  stream through frozen ``pred.norm`` + ``output_proj`` + ``pred_proj`` into the
  shared target embedding space.
* **AdaLN Action-Path Patching & Gate Steering:** ``run_adaln_patch(...)`` and
  ``adaln_intervention(...)`` enable layer-selective necessity/sufficiency patching,
  gate-gain scaling (``alpha_l <- eta_l * alpha_l``), and closed-loop CEM evaluation
  under active interventions.

References:
    - Paper: `LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels
      <https://arxiv.org/abs/2603.19312>`__
    - Code: `lucas-maes/le-wm <https://github.com/lucas-maes/le-wm>`__
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from world_model_lens.backends.base_adapter import BaseModelAdapter, WorldModelCapabilities
from world_model_lens.backends.registry import register
from world_model_lens.core.config import WorldModelConfig
from world_model_lens.core.hooked_root import HookedRootModule
from world_model_lens.core.hooks import HookContext, HookPoint, HookRegistry
from world_model_lens.core.types import (
    DynamicsType,
    LatentType,
    ModelPurpose,
    ObservationModality,
    WorldModelFamily,
)


def remap_vit_v4_to_v5_state_dict(
    state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Remap HuggingFace ``ViTModel`` v4 state-dict keys to ``transformers`` v5 naming.

    Verified bit-exact (``max_abs_diff == 0.0``) against a manual v4 ViT forward pass.
    """
    remapped: Dict[str, torch.Tensor] = {}
    for key, val in state_dict.items():
        new_key = key
        if new_key.startswith("encoder.encoder.layer."):
            new_key = new_key.replace("encoder.encoder.layer.", "encoder.layers.", 1)
            new_key = new_key.replace(".attention.attention.query.", ".attention.q_proj.")
            new_key = new_key.replace(".attention.attention.key.", ".attention.k_proj.")
            new_key = new_key.replace(".attention.attention.value.", ".attention.v_proj.")
            new_key = new_key.replace(".attention.output.dense.", ".attention.o_proj.")
            new_key = new_key.replace(".intermediate.dense.", ".mlp.fc1.")
            new_key = new_key.replace(".output.dense.", ".mlp.fc2.")
        remapped[new_key] = val
    return remapped


def _unwrap_tensor(out: Any) -> torch.Tensor:
    """Extract the primary hidden-state tensor from a module output (handles tuples)."""
    if isinstance(out, tuple):
        return out[0]
    return out


@register(
    "lewm",
    WorldModelFamily.JEPA,
    "LeWorldModel (LeWM) action-conditioned temporal JEPA with AdaLN predictor",
    supports_rl=False,
    supports_video=True,
    supports_planning=True,
)
class LeWMAdapter(BaseModelAdapter, HookedRootModule):
    """Hookable WorldModelLens adapter for frozen LeWorldModel checkpoints.

    Wraps the native ``LeWM`` module directly so every forward pass (without hooks)
    is bit-exact with native ``stable_worldmodel`` / ``le-wm`` execution.
    """

    # HookedRootModule defines an abstract __call__. Use PyTorch dispatch.
    __call__ = nn.Module.__call__

    def __init__(
        self,
        model: nn.Module,
        config: Optional[WorldModelConfig] = None,
    ) -> None:
        if config is None:
            config = self._infer_config(model)

        BaseModelAdapter.__init__(self, config)
        HookedRootModule.__init__(self)

        self.model = model
        self.config = config
        self.hooks = HookRegistry()
        self.current_timestep = 0
        self._capabilities = WorldModelCapabilities(
            has_decoder=False,
            has_reward_head=False,
            has_continue_head=False,
            has_actor=False,
            has_critic=False,
            uses_actions=True,
            is_rl_trained=False,
        )

    # Properties avoid registering the same modules twice in state_dict().
    @property
    def _enc_blocks(self) -> nn.ModuleList:
        return self._resolve_encoder_blocks(self.model.encoder)

    @property
    def _pred_blocks(self) -> nn.ModuleList:
        return self.model.predictor.transformer.layers

    @staticmethod
    def _resolve_encoder_blocks(encoder: nn.Module) -> nn.ModuleList:
        if hasattr(encoder, "layers"):
            return encoder.layers  # transformers >= 5.x
        if hasattr(encoder, "encoder") and hasattr(encoder.encoder, "layer"):
            return encoder.encoder.layer  # transformers 4.x
        raise AttributeError(
            f"Unsupported ViT encoder structure on {type(encoder).__name__}; "
            "expected `.layers` (transformers v5) or `.encoder.layer` (transformers v4)."
        )

    @staticmethod
    def _infer_config(model: nn.Module) -> WorldModelConfig:
        enc_cfg = getattr(model.encoder, "config", None)
        d_embed = int(getattr(enc_cfg, "hidden_size", 192))
        enc_depth = int(getattr(enc_cfg, "num_hidden_layers", 12))
        enc_heads = int(getattr(enc_cfg, "num_attention_heads", 3))
        img_size = int(getattr(enc_cfg, "image_size", 224))
        patch_size = int(getattr(enc_cfg, "patch_size", 14))

        pred = model.predictor
        pred_depth = int(getattr(pred, "depth", len(pred.transformer.layers)))
        pred_heads = int(getattr(pred, "heads", 16))
        pred_dim = int(getattr(pred, "hidden_dim", d_embed))

        act_enc = model.action_encoder
        if hasattr(act_enc, "input_dim"):
            d_action = int(act_enc.input_dim)
        else:
            d_action = int(act_enc.patch_embed.in_channels)

        return WorldModelConfig(
            d_h=d_embed,
            d_action=d_action,
            encoder_type="vit",
            backend="lewm",
            encoder_depth=enc_depth,
            latent_type=LatentType.CONTINUOUS,
            dynamics_type=DynamicsType.JEPA,
            model_purpose=ModelPurpose.PLANNING,
            world_model_family=WorldModelFamily.JEPA,
            observation_modality=ObservationModality.PIXEL,
            has_decoder=False,
            has_reward_head=False,
            has_value_head=False,
            has_policy_head=False,
            has_done_head=False,
            d_embed=d_embed,
            n_layers=enc_depth,
            n_heads=enc_heads,
            img_size=img_size,
            patch_size=patch_size,
            num_patches=(img_size // patch_size) ** 2,
            embed_dim=d_embed,
            predictor_embed_dim=pred_dim,
            predictor_depth=pred_depth,
            predictor_heads=pred_heads,
        )

    # ------------------------------------------------------------------
    # Checkpoint loading
    # ------------------------------------------------------------------

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_dir: Union[str, Path],
        device: Union[str, torch.device] = "cpu",
        freeze: bool = True,
        *,
        trust_config: bool = False,
    ) -> "LeWMAdapter":
        """Load a local LeWM state dict.

        Only opt in after reviewing the entire config, including nested
        Hydra targets. Instantiation can execute arbitrary Python code.
        For untrusted configs, construct the model yourself instead.
        """
        if not trust_config:
            raise ValueError("Review config.json before passing trust_config=True")
        from hydra.utils import instantiate

        ckpt_path = Path(ckpt_dir)
        config_path = ckpt_path / "config.json"
        weights_path = ckpt_path / "weights.pt"
        if not config_path.exists() or not weights_path.exists():
            raise FileNotFoundError(
                f"LeWMAdapter.from_checkpoint expected config.json and weights.pt in {ckpt_path}"
            )

        with config_path.open("r", encoding="utf-8") as f:
            raw_cfg = json.load(f)

        if not isinstance(raw_cfg, dict) or raw_cfg.get("_target_") not in {
            "stable_worldmodel.wm.lewm.LeWM",
            "stable_worldmodel.wm.lewm.lewm.LeWM",
        }:
            raise ValueError("Expected a stable_worldmodel LeWM config target")
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        model = instantiate(raw_cfg)

        model_keys = set(model.state_dict().keys())
        if any(k.startswith("encoder.layers.") for k in model_keys) and any(
            k.startswith("encoder.encoder.layer.") for k in state_dict.keys()
        ):
            state_dict = remap_vit_v4_to_v5_state_dict(state_dict)

        model.load_state_dict(state_dict, strict=True)
        model = model.to(device).eval()
        if freeze:
            model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        return cls(model=model)

    # ------------------------------------------------------------------
    # Hook-point inventory
    # ------------------------------------------------------------------

    @property
    def num_encoder_layers(self) -> int:
        return len(self._enc_blocks)

    @property
    def num_predictor_layers(self) -> int:
        return len(self._pred_blocks)

    @property
    def encoder_hook_names(self) -> List[str]:
        return (
            ["enc.patch_embed"]
            + [f"enc.blocks.{i}" for i in range(self.num_encoder_layers)]
            + ["enc.norm", "enc.proj"]
        )

    @property
    def predictor_hook_names(self) -> List[str]:
        names = ["pred.in_proj"]
        for i in range(self.num_predictor_layers):
            names.extend(
                [
                    f"pred.blocks.{i}.adaln_cond",
                    f"pred.blocks.{i}.adaln_params",
                    f"pred.blocks.{i}.attn_out",
                    f"pred.blocks.{i}.mlp_out",
                    f"pred.blocks.{i}.resid_post",
                ]
            )
        names.extend(["pred.norm", "pred.out_proj"])
        return names

    @property
    def predictor_residual_hook_names(self) -> List[str]:
        """Ordered residual-stream checkpoints for layer-wise localization."""
        return (
            ["pred.in_proj"]
            + [f"pred.blocks.{i}.resid_post" for i in range(self.num_predictor_layers)]
            + ["pred.norm", "pred.out_proj"]
        )

    @property
    def hook_point_names(self) -> List[str]:
        return self.encoder_hook_names + ["act.embed"] + self.predictor_hook_names

    def list_hooks(self) -> List[str]:
        return list(self.hook_point_names)

    def _module_for_hook(self, hook_name: str) -> Tuple[nn.Module, str]:
        """Resolve a standardized LeWM hook name to ``(submodule, kind)``.

        ``kind`` is one of ``'post'``, ``'pre'``, or ``'post_pred_proj'``.
        """
        if hook_name == "enc.patch_embed":
            return self.model.encoder.embeddings, "post"
        if hook_name.startswith("enc.blocks."):
            idx = int(hook_name.split(".")[-1])
            return self._enc_blocks[idx], "post"
        if hook_name == "enc.norm":
            return self.model.encoder.layernorm, "post"
        if hook_name == "enc.proj":
            return self.model.projector, "post"
        if hook_name == "act.embed":
            return self.model.action_encoder, "post"
        if hook_name == "pred.in_proj":
            return self.model.predictor.transformer.input_proj, "post"
        if hook_name.startswith("pred.blocks."):
            parts = hook_name.split(".")
            idx = int(parts[2])
            site = parts[3]
            block = self._pred_blocks[idx]
            if site == "adaln_cond":
                return block.adaLN_modulation, "pre"
            if site == "adaln_params":
                return block.adaLN_modulation, "post"
            if site == "attn_out":
                return block.attn, "post"
            if site == "mlp_out":
                return block.mlp, "post"
            if site == "resid_post":
                return block, "post"
        if hook_name == "pred.norm":
            return self.model.predictor.transformer.norm, "post"
        if hook_name == "pred.out_proj":
            return self.model.pred_proj, "post_pred_proj"
        raise KeyError(f"Unknown LeWM hook name '{hook_name}'. Available: {self.hook_point_names}")

    # ------------------------------------------------------------------
    # BaseModelAdapter & native LeWM API
    # ------------------------------------------------------------------

    def encode(
        self,
        obs: torch.Tensor,
        h_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode ``[B, C, H, W]`` or ``[B, T, C, H, W]`` pixels -> ``(emb, emb)``."""
        squeeze_t = False
        if obs.ndim == 4:
            obs = obs.unsqueeze(1)
            squeeze_t = True
        out = self.model.encode({"pixels": obs})["emb"]
        if squeeze_t:
            out = out.squeeze(1)
        return out, out

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, T, d_action]`` normalized action blocks -> ``[B, T, D]``."""
        return self.model.action_encoder(actions)

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """Predict next embeddings ``[B, T, D]`` from state & action embeddings."""
        return self.model.predict(emb, act_emb)

    def transition(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """BaseModelAdapter transition: predicts next embedding from latent history ``z`` & ``action``."""
        if action is None:
            raise ValueError("LeWMAdapter.transition requires an action tensor.")
        squeeze_t = False
        if z.ndim == 2:
            z = z.unsqueeze(1)
            squeeze_t = True
        if action.ndim == 2:
            action = action.unsqueeze(1)
        act_emb = self.encode_actions(action)
        pred = self.predict(z, act_emb)
        if squeeze_t:
            pred = pred.squeeze(1)
        return pred

    def rollout(
        self,
        info: Dict[str, Any],
        action_sequence: torch.Tensor,
        history_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Roll out with a fresh conditioning cursor for each planning call."""
        with self._planning_context(info, action_sequence):
            return self.model.rollout(info, action_sequence, history_size=history_size)

    @contextmanager
    def _planning_context(self, info, candidates):
        previous = getattr(self, "_lewm_plan", None)
        batch, samples = candidates.shape[:2]
        self._lewm_plan = (batch, samples, info["pixels"].shape[2], {})
        try:
            yield
        finally:
            self._lewm_plan = previous

    def get_cost(
        self,
        info_dict: Dict[str, Any],
        action_candidates: torch.Tensor,
    ) -> torch.Tensor:
        """Use native planning or final-frame squared distance on rollout-only LeWM.

        stable-worldmodel 0.1.1 expects candidate actions including history.
        Newer rollout-only models take past actions separately in action_history.
        Goals are shared across candidates for each batch element.
        """
        info = dict(info_dict)
        get_cost = getattr(self.model, "get_cost", None)
        if not callable(get_cost) or callable(getattr(self.model, "criterion", None)):
            # 0.1.1's native goal encoding loses the candidate axis. For B > 1
            # this either fails broadcasting or pairs candidates with other goals.
            goal = info.get("goal_emb")
            if goal is None:
                goal = self.model.encode({"pixels": info["goal"][:, 0]})["emb"]
            if goal.ndim == 3:
                goal = goal.unsqueeze(1)
            if goal.ndim != 4 or goal.shape[0] != action_candidates.shape[0]:
                raise ValueError("Expected goal embeddings [B,H,D] or [B,S,H,D]")
            info["goal_emb"] = goal
        if callable(get_cost):
            with self._planning_context(info, action_candidates):
                return get_cost(info, action_candidates)
        pred = self.rollout(info, action_candidates)["predicted_emb"]
        return (pred[:, :, -1] - info["goal_emb"][:, :, -1].detach()).square().sum(-1)

    def forward(
        self,
        pixels_or_z: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass from either ``pixels [B, T, C, H, W]`` or ``z [B, T, D]`` + ``actions [B, T, d_a]``."""
        if pixels_or_z.ndim == 5:
            z = self.model.encode({"pixels": pixels_or_z})["emb"]
        elif pixels_or_z.ndim == 3:
            z = pixels_or_z
        else:
            raise ValueError(
                f"Expected pixels [B, T, C, H, W] or embeddings [B, T, D], got {tuple(pixels_or_z.shape)}"
            )
        act_emb = self.model.action_encoder(actions)
        return self.model.predict(z, act_emb)

    # ------------------------------------------------------------------
    # Caching & Lens Primitives
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def encode_with_cache(
        self,
        pixels: torch.Tensor,
        hook_names: Optional[Sequence[str]] = None,
        cls_only: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Encode ``[B, C, H, W]`` or ``[B, T, C, H, W]`` pixels and cache encoder stages.

        Args:
            pixels: Image tensor on the model's device.
            hook_names: Subset of ``encoder_hook_names`` (defaults to all 15 stages).
            cls_only: If True, extracts the CLS token ``[:, 0, :]`` for sequence-valued
                ViT stages (``enc.patch_embed``, ``enc.blocks.*``, ``enc.norm``).
        Returns:
            ``(emb, cache)`` where ``emb`` matches native ``encode`` output shape.
        """
        squeeze_t = pixels.ndim == 4
        px5 = pixels.unsqueeze(1) if squeeze_t else pixels
        B, T = px5.shape[:2]

        targets = list(self.encoder_hook_names) if hook_names is None else list(hook_names)
        cache: Dict[str, torch.Tensor] = {}
        handles: List[Any] = []

        def _make_enc_hook(hname: str):
            def _fn(_mod, _inp, out):
                t = _unwrap_tensor(out).detach()
                if cls_only and t.ndim == 3 and hname != "enc.proj":
                    t = t[:, 0, :]
                if not squeeze_t:
                    t = t.reshape(B, T, *t.shape[1:])
                cache[hname] = t

            return _fn

        try:
            for hname in targets:
                mod, kind = self._module_for_hook(hname)
                if kind != "post":
                    raise ValueError(f"Hook '{hname}' is not an encoder post-hook.")
                handles.append(mod.register_forward_hook(_make_enc_hook(hname)))
            emb = self.model.encode({"pixels": px5})["emb"]
            if squeeze_t:
                emb = emb.squeeze(1)
        finally:
            for h in handles:
                h.remove()

        return emb, cache

    @torch.inference_mode()
    def run_with_cache(
        self,
        pixels_or_z: torch.Tensor,
        actions: torch.Tensor,
        hook_names: Optional[Sequence[str]] = None,
        cls_only: bool = True,
        *,
        activation_hook: Optional[Callable[[str, torch.Tensor], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run LeWM forward pass and cache requested encoder/predictor activations.

        Args:
            pixels_or_z: Either raw normalized pixels ``[B, T, C, H, W]`` or
                pre-encoded state embeddings ``[B, T, D]``.
            actions: Normalized action blocks ``[B, T, d_action]``.
            hook_names: List of standardized hook names (defaults to all predictor hooks
                when ``z`` is passed, or all encoder + action + predictor hooks when
                ``pixels`` are passed).
            cls_only: If True, caches CLS token ``[:, 0, :]`` for ViT encoder blocks.
            activation_hook: Optional batch-first WML edit applied before downstream use.
        Returns:
            ``(pred_emb, cache)`` where ``pred_emb`` has shape ``[B, T, D]``.
        """
        has_pixels = pixels_or_z.ndim == 5
        if hook_names is None:
            targets = (
                list(self.hook_point_names)
                if has_pixels
                else ["act.embed"] + list(self.predictor_hook_names)
            )
        else:
            targets = list(hook_names)

        B, T = pixels_or_z.shape[:2]
        cache: Dict[str, torch.Tensor] = {}
        handles: List[Any] = []

        def _make_post_hook(hname: str, is_enc: bool, is_pred_proj: bool):
            def _fn(_mod, _inp, out):
                raw = _unwrap_tensor(out)
                cls = is_enc and cls_only and raw.ndim == 3 and hname != "enc.proj"
                value = raw[:, 0] if cls else raw
                view = value.reshape(B, T, *value.shape[1:]) if is_enc or is_pred_proj else value
                if activation_hook is None:
                    cache[hname] = view.detach()
                    return None
                edited = activation_hook(hname, view).reshape_as(value)
                cache[hname] = edited.reshape_as(view).detach()
                if cls:
                    tokens = raw.clone()
                    tokens[:, 0] = edited
                    edited = tokens
                return (edited, *out[1:]) if isinstance(out, tuple) else edited

            return _fn

        def _make_pre_hook(hname: str):
            def _fn(_mod, inp):
                value = inp[0]
                if activation_hook is not None:
                    value = activation_hook(hname, value)
                cache[hname] = value.detach()
                return (value, *inp[1:])

            return _fn

        try:
            for hname in targets:
                if hname.startswith("enc.") and not has_pixels:
                    continue
                mod, kind = self._module_for_hook(hname)
                if kind == "pre":
                    handles.append(mod.register_forward_pre_hook(_make_pre_hook(hname)))
                else:
                    handles.append(
                        mod.register_forward_hook(
                            _make_post_hook(
                                hname,
                                is_enc=hname.startswith("enc."),
                                is_pred_proj=(kind == "post_pred_proj"),
                            )
                        )
                    )
            pred_emb = self.forward(pixels_or_z, actions)
        finally:
            for h in handles:
                h.remove()

        return pred_emb, cache

    def logit_lens(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """Project any predictor residual-stream tensor into the target embedding space.

        Applies frozen ``predictor.transformer.norm -> output_proj -> pred_proj``.
        For the final predictor block ``h = cache['pred.blocks.<last>.resid_post']``,
        ``logit_lens(h)`` reproduces ``pred_emb`` bit-for-bit.
        """
        orig_shape = hidden_state.shape
        x = self.model.predictor.transformer.norm(hidden_state)
        x = self.model.predictor.transformer.output_proj(x)
        flat = x.reshape(-1, x.shape[-1])
        proj = self.model.pred_proj(flat)
        return proj.reshape(*orig_shape[:-1], proj.shape[-1])

    # ------------------------------------------------------------------
    # Causal AdaLN Action-Path Patching & Gate Steering
    # ------------------------------------------------------------------

    @contextmanager
    def adaln_intervention(
        self,
        cond_override: Optional[Dict[int, torch.Tensor]] = None,
        gate_scales: Optional[Dict[int, float]] = None,
        ablate_layers: Optional[Iterable[int]] = None,
    ):
        """Context manager installing temporary AdaLN interventions on predictor blocks.

        For planning, call adapter.rollout or adapter.get_cost so the timeline
        resets per call. Supply [B, H-1+T, D] or [B*S, H-1+T, D] replacements
        including past actions, in batch-major candidate order. T counts
        future predictions. With stable-worldmodel 0.1.1, the candidate
        tensor already includes past actions. A single time
        step denotes a constant override. Use native get_cost only where available.

        Args:
            cond_override: Mapping ``layer_idx -> tensor`` replacing the AdaLN
                conditioning input ``c`` entering ``block.adaLN_modulation``.
            gate_scales: Mapping ``layer_idx -> eta`` scaling both ``gate_msa`` and
                ``gate_mlp`` outputs of ``block.adaLN_modulation`` by ``eta``.
            ablate_layers: Layer indices whose AdaLN gates (``gate_msa``, ``gate_mlp``)
                are zeroed out (pure skip connection through that block).
        """
        handles: List[Any] = []
        cond_override = cond_override or {}
        combined_scales: Dict[int, float] = dict(gate_scales or {})
        for idx in ablate_layers or ():
            combined_scales[int(idx)] = 0.0

        def _make_cond_pre_hook(replacement: torch.Tensor):
            # Each hook needs its own cursor, including in nested contexts.
            key = object()

            def _pre(_mod, inp):
                c_in = inp[0]
                n, length, dim = c_in.shape
                if replacement.ndim != 3 or replacement.shape[-1] != dim:
                    raise ValueError("Expected conditioning [batch, time, hidden]")
                plan = getattr(self, "_lewm_plan", None)
                end = length
                rep = replacement
                if plan is not None:
                    batch, samples, history, cursors = plan
                    end = cursors.get(key, history)
                    cursors[key] = end + 1
                    if rep.shape[0] == batch and n == batch * samples:
                        rep = rep.repeat_interleave(samples, dim=0)
                if rep.shape[0] not in (1, n):
                    raise ValueError("Conditioning batch does not match candidates")
                if rep.shape[1] == 1:
                    return (rep.expand(n, length, dim),)
                if end < length or rep.shape[1] < end:
                    raise ValueError("Conditioning does not cover the action window")
                return (rep[:, end - length:end].expand(n, length, dim),)

            return _pre

        def _make_gate_post_hook(eta: float):
            def _post(_mod, _inp, out: torch.Tensor):
                # out has shape (..., 6 * D): [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]
                d = out.shape[-1] // 6
                mod_out = out.clone()
                mod_out[..., 2 * d : 3 * d] = mod_out[..., 2 * d : 3 * d] * eta
                mod_out[..., 5 * d : 6 * d] = mod_out[..., 5 * d : 6 * d] * eta
                return mod_out

            return _post

        try:
            for layer_idx, rep in cond_override.items():
                block = self._pred_blocks[int(layer_idx)]
                handles.append(
                    block.adaLN_modulation.register_forward_pre_hook(_make_cond_pre_hook(rep))
                )
            for layer_idx, eta in combined_scales.items():
                block = self._pred_blocks[int(layer_idx)]
                handles.append(
                    block.adaLN_modulation.register_forward_hook(_make_gate_post_hook(float(eta)))
                )
            yield self
        finally:
            for h in handles:
                h.remove()

    @torch.inference_mode()
    def run_adaln_patch(
        self,
        z_hist: torch.Tensor,
        a_base: torch.Tensor,
        a_patch: torch.Tensor,
        patch_layers: Sequence[int],
        gate_scales: Optional[Dict[int, float]] = None,
        hook_names: Optional[Sequence[str]] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Layer-selective AdaLN action-path patching.

        Runs the predictor with unperturbed conditioning ``a_base`` on all layers
        EXCEPT ``patch_layers``, where the AdaLN conditioning vector ``c`` is
        replaced by ``cond_proj(action_encoder(a_patch))``.

        Invariants:
          * ``patch_layers = []`` (and ``gate_scales=None``) is bit-exact with
            running ``a_base`` everywhere.
          * ``patch_layers = [0, 1, 2, 3, 4, 5]`` is bit-exact with running
            ``a_patch`` everywhere.

        Args:
            z_hist: Context embeddings ``[B, T, D]``.
            a_base: Baseline (clamped) normalized action blocks ``[B, T, d_action]``.
            a_patch: Patched (perturbed) normalized action blocks ``[B, T, d_action]``.
            patch_layers: Indices in ``0..num_predictor_layers-1`` receiving ``a_patch``.
            gate_scales: Optional per-layer gate scaling ``{layer_idx: eta}``.
            hook_names: Optional hook names to cache during the patched run.
        Returns:
            ``pred_emb`` if ``hook_names is None``, else ``(pred_emb, cache)``.
        """
        c_patch_raw = self.model.action_encoder(a_patch)
        cond_proj = getattr(self.model.predictor.transformer, "cond_proj", None)
        c_patch = cond_proj(c_patch_raw) if cond_proj is not None else c_patch_raw

        cond_override = {int(l): c_patch for l in patch_layers}
        with self.adaln_intervention(cond_override=cond_override, gate_scales=gate_scales):
            if hook_names is not None:
                return self.run_with_cache(z_hist, a_base, hook_names=hook_names)
            return self.forward(z_hist, a_base)


__all__ = ["LeWMAdapter", "remap_vit_v4_to_v5_state_dict"]
