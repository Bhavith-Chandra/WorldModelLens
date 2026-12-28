"""Self-contained unit tests for LeWMAdapter (WorldModelLens).

Uses a lightweight synthetic LeWM module mirroring ``stable_worldmodel.wm.lewm.LeWM``
so every adapter API, hook point, Logit-Lens projection, and AdaLN intervention runs
fast on CPU in CI with zero external checkpoint dependencies.

Set ``LEWM_CKPT_DIR`` to additionally run parity checks against a real frozen LeWM
checkpoint.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

import world_model_lens as wml
from world_model_lens.backends import LeWMAdapter
from world_model_lens.backends.lewm_adapter import remap_vit_v4_to_v5_state_dict
from world_model_lens.core.config import WorldModelConfig


def _count_active_hooks(module: nn.Module) -> int:
    total = 0
    for m in module.modules():
        total += len(m._forward_hooks) + len(m._forward_pre_hooks)
    return total


# ---------------------------------------------------------------------------
# Lightweight Synthetic LeWM Mirror (for fast, checkpoint-free CI testing)
# ---------------------------------------------------------------------------


class _MockViTEmbeddings(nn.Module):
    def __init__(self, d: int, num_patches: int) -> None:
        super().__init__()
        self.proj = nn.Linear(3 * 4 * 4, d)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.num_patches = num_patches

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        b = pixels.shape[0]
        # Downsample into (b, num_patches, 48)
        pooled = F.adaptive_avg_pool2d(pixels, (4, 4)).reshape(b, 1, -1).expand(b, self.num_patches, -1)
        patches = self.proj(pooled)
        cls = self.cls_token.expand(b, 1, -1)
        return torch.cat([cls, patches], dim=1)


class _MockViTBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.fc(x)


class _MockViTEncoder(nn.Module):
    def __init__(self, d: int = 32, depth: int = 4, num_patches: int = 9) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=d,
            num_hidden_layers=depth,
            num_attention_heads=4,
            image_size=32,
            patch_size=8,
        )
        self.embeddings = _MockViTEmbeddings(d, num_patches)
        self.layers = nn.ModuleList([_MockViTBlock(d) for _ in range(depth)])
        self.layernorm = nn.LayerNorm(d)

    def forward(self, pixels: torch.Tensor, interpolate_pos_encoding: bool = True):
        x = self.embeddings(pixels)
        for blk in self.layers:
            x = blk(x)
        x = self.layernorm(x)
        return SimpleNamespace(last_hidden_state=x)


class _MockAdaLNBlock(nn.Module):
    """Exact AdaLN-zero block modulation contract matching LeWM ConditionalBlock."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
            c
        ).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(self.norm1(x) * (1.0 + scale_msa) + shift_msa)
        x = x + gate_mlp * self.mlp(self.norm2(x) * (1.0 + scale_mlp) + shift_mlp)
        return x


class _MockPredictorTransformer(nn.Module):
    def __init__(self, d: int, depth: int) -> None:
        super().__init__()
        self.input_proj = nn.Identity()
        self.cond_proj = nn.Identity()
        self.layers = nn.ModuleList([_MockAdaLNBlock(d) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.output_proj = nn.Identity()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        c = self.cond_proj(c)
        for blk in self.layers:
            x = blk(x, c)
        return self.output_proj(self.norm(x))


class _MockPredictor(nn.Module):
    def __init__(self, d: int = 32, depth: int = 3, num_frames: int = 3) -> None:
        super().__init__()
        self.depth = depth
        self.heads = 4
        self.hidden_dim = d
        self.num_frames = num_frames
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, d) * 0.02)
        self.transformer = _MockPredictorTransformer(d, depth)

    def forward(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        t = emb.shape[1]
        return self.transformer(emb + self.pos_embedding[:, :t], act_emb)


class _MockActionEncoder(nn.Module):
    def __init__(self, input_dim: int, d: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.net = nn.Linear(input_dim, d)

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        return self.net(actions)


class _MockLeWM(nn.Module):
    """Minimal synthetic LeWM matching stable_worldmodel.wm.lewm.LeWM interfaces."""

    def __init__(
        self,
        d: int = 32,
        enc_depth: int = 4,
        pred_depth: int = 3,
        d_action: int = 6,
    ) -> None:
        super().__init__()
        self.encoder = _MockViTEncoder(d=d, depth=enc_depth)
        self.projector = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.action_encoder = _MockActionEncoder(d_action, d)
        self.predictor = _MockPredictor(d=d, depth=pred_depth)
        self.pred_proj = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))

    def encode(self, info: Dict[str, Any]) -> Dict[str, Any]:
        px = info["pixels"]  # (B, T, C, H, W)
        b, t = px.shape[:2]
        out = self.encoder(px.reshape(b * t, *px.shape[2:])).last_hidden_state[:, 0, :]
        emb = self.projector(out).reshape(b, t, -1)
        return {**info, "emb": emb}

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        b, t, d = emb.shape
        h = self.predictor(emb, act_emb)
        return self.pred_proj(h.reshape(b * t, d)).reshape(b, t, d)

    def rollout(
        self, info: Dict[str, Any], action_sequence: torch.Tensor, history_size: int | None = None
    ) -> Dict[str, Any]:
        b, s, t, _ = action_sequence.shape
        z0 = self.encode({"pixels": info["pixels"][:, 0]})["emb"]  # (B, H, D)
        z = z0.unsqueeze(1).expand(b, s, -1, -1).reshape(b * s, -1, z0.shape[-1])
        act_emb = self.action_encoder(action_sequence.reshape(b * s, t, -1))
        pred = self.predict(z, act_emb[:, : z.shape[1]])
        return {**info, "predicted_emb": pred.reshape(b, s, -1, z0.shape[-1])}

    def get_cost(self, info_dict: Dict[str, Any], action_candidates: torch.Tensor) -> torch.Tensor:
        goal_emb = self.encode({"pixels": info_dict["goal"][:, 0]})["emb"]
        out = self.rollout(info_dict, action_candidates)
        pred = out["predicted_emb"][..., -1, :]
        return ((pred - goal_emb[:, None, -1, :]) ** 2).sum(dim=-1)


# ---------------------------------------------------------------------------
# Fast CI Unit Tests (Zero External Files Required)
# ---------------------------------------------------------------------------


class TestLeWMAdapterUnit(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.raw_model = _MockLeWM(d=32, enc_depth=4, pred_depth=3, d_action=6).eval()
        self.adapter = LeWMAdapter(self.raw_model)

    def test_untrusted_config(self) -> None:
        with self.assertRaisesRegex(ValueError, "trust_config"):
            LeWMAdapter.from_checkpoint("untrusted")

    def test_public_runner(self) -> None:
        from world_model_lens.core.hooks import HookPoint

        wm = wml.HookedWorldModel(adapter=self.adapter, config=self.adapter.config)
        px, actions = torch.randn(3, 3, 32, 32), torch.randn(3, 6)
        with self.assertRaisesRegex(ValueError, "requires actions"):
            wm.run_with_cache(px)
        expected, native = self.adapter.run_with_cache(px[None], actions[None])
        world, latent, cache = wm.run_with_cache(px, actions)
        self.assertEqual(len(world.states), 3)
        for t in range(3):
            torch.testing.assert_close(latent.states[t].z_prior, expected[0, t])
            for name, values in native.items():
                torch.testing.assert_close(cache[name, t], values[0, t])
        hook = HookPoint("act.embed", lambda x, ctx: torch.zeros_like(x), timestep=1)
        _, patched = wm.run_with_hooks(px, actions, fwd_hooks=[hook], return_cache=True)
        self.assertFalse(torch.equal(patched["pred.out_proj", 1], cache["pred.out_proj", 1]))
        torch.testing.assert_close(patched["pred.out_proj", 0], cache["pred.out_proj", 0])
        self.assertEqual(_count_active_hooks(self.raw_model), 0)

    def test_rollout_only_cost(self) -> None:
        info = {"pixels": torch.randn(2, 1, 2, 3, 32, 32),
                "goal": torch.randn(2, 1, 1, 3, 32, 32)}
        actions = torch.randn(2, 3, 4, 6)
        expected = self.adapter.get_cost(info, actions)
        self.raw_model.get_cost = None
        torch.testing.assert_close(self.adapter.get_cost(info, actions), expected)

    def test_short_override_cleans_up(self) -> None:
        with self.assertRaisesRegex(ValueError, "action window"):
            with self.adapter.adaln_intervention(cond_override={0: torch.zeros(1, 2, 32)}):
                self.adapter(torch.zeros(1, 3, 32), torch.zeros(1, 3, 6))
        self.assertEqual(_count_active_hooks(self.raw_model), 0)

    def test_candidate_goal_axis(self) -> None:
        # Reproduce the 0.1.1 criterion: goal_emb must retain a candidate axis.
        model = self.raw_model
        model.criterion = lambda info: None
        info = {"pixels": torch.randn(2, 1, 2, 3, 32, 32),
                "goal": torch.randn(2, 1, 1, 3, 32, 32)}
        actions = torch.randn(2, 3, 4, 6)
        expected = model.get_cost(info, actions)

        def native_cost(data, candidates):
            pred = model.rollout(data, candidates)["predicted_emb"]
            goal = data["goal_emb"][..., -1:, :].expand_as(pred)
            return (pred[:, :, -1] - goal[:, :, -1]).square().sum(-1)

        model.get_cost = native_cost
        torch.testing.assert_close(self.adapter.get_cost(info, actions), expected)
        self.assertNotIn("goal_emb", info)

    def test_window_progression_and_reset(self) -> None:
        info = {"pixels": torch.zeros(2, 1, 2, 3, 32, 32)}
        actions = torch.zeros(2, 3, 3, 6)
        module = self.adapter._pred_blocks[0].adaLN_modulation
        dim = next(m.in_features for m in module.modules() if isinstance(m, nn.Linear))
        rep = torch.arange(8.).reshape(2, 4, 1).expand(2, 4, dim)
        seen = []
        with self.adapter.adaln_intervention(cond_override={0: rep}):
            handle = module.register_forward_pre_hook(lambda m, args: seen.append(args[0]))
            try:
                for _ in range(2):
                    with self.adapter._planning_context(info, actions):
                        for start in range(3):
                            module(torch.zeros(6, 2, dim))
                            expected = rep[:, start:start + 2].repeat_interleave(3, dim=0)
                            torch.testing.assert_close(seen[-1], expected)
            finally:
                handle.remove()
        self.assertEqual(_count_active_hooks(self.raw_model), 0)

    def test_registry_and_config(self) -> None:
        self.assertIn("lewm", wml.REGISTRY)
        self.assertIs(wml.REGISTRY.get("lewm"), LeWMAdapter)
        cfg = WorldModelConfig(backend="lewm")
        self.assertEqual(cfg.backend, "lewm")
        self.assertEqual(self.adapter.config.backend, "lewm")
        self.assertEqual(self.adapter.config.d_embed, 32)
        self.assertEqual(self.adapter.config.d_action, 6)
        self.assertEqual(self.adapter.num_encoder_layers, 4)
        self.assertEqual(self.adapter.num_predictor_layers, 3)

    def test_remap_vit_v4_to_v5_state_dict(self) -> None:
        v4_sd = {
            "encoder.encoder.layer.0.attention.attention.query.weight": torch.ones(2, 2),
            "encoder.encoder.layer.0.attention.attention.key.weight": torch.ones(2, 2),
            "encoder.encoder.layer.0.attention.attention.value.weight": torch.ones(2, 2),
            "encoder.encoder.layer.0.attention.output.dense.weight": torch.ones(2, 2),
            "encoder.encoder.layer.0.intermediate.dense.weight": torch.ones(2, 2),
            "encoder.encoder.layer.0.output.dense.weight": torch.ones(2, 2),
            "projector.0.weight": torch.ones(2, 2),
        }
        v5_sd = remap_vit_v4_to_v5_state_dict(v4_sd)
        expected_keys = {
            "encoder.layers.0.attention.q_proj.weight",
            "encoder.layers.0.attention.k_proj.weight",
            "encoder.layers.0.attention.v_proj.weight",
            "encoder.layers.0.attention.o_proj.weight",
            "encoder.layers.0.mlp.fc1.weight",
            "encoder.layers.0.mlp.fc2.weight",
            "projector.0.weight",
        }
        self.assertEqual(set(v5_sd.keys()), expected_keys)

    def test_forward_parity_hooks_and_logit_lens(self) -> None:
        pixels = torch.randn(2, 3, 3, 32, 32)
        actions = torch.randn(2, 3, 6)

        with torch.inference_mode():
            native_z = self.raw_model.encode({"pixels": pixels})["emb"]
            native_pred = self.raw_model.predict(native_z, self.raw_model.action_encoder(actions))
            adapter_z, _ = self.adapter.encode(pixels)
            adapter_pred = self.adapter.forward(pixels, actions)

        self.assertEqual(torch.max(torch.abs(adapter_z - native_z)).item(), 0.0)
        self.assertEqual(torch.max(torch.abs(adapter_pred - native_pred)).item(), 0.0)

        # Encoder caching (CLS & full tokens)
        emb, enc_cache = self.adapter.encode_with_cache(pixels, cls_only=True)
        self.assertEqual(torch.max(torch.abs(emb - native_z)).item(), 0.0)
        self.assertEqual(set(enc_cache.keys()), set(self.adapter.encoder_hook_names))
        for name, t in enc_cache.items():
            self.assertEqual(tuple(t.shape), (2, 3, 32), msg=f"Bad CLS shape for {name}")
        self.assertEqual(_count_active_hooks(self.raw_model), 0)

        _, enc_full = self.adapter.encode_with_cache(
            pixels[:, :1], hook_names=["enc.patch_embed", "enc.blocks.0", "enc.proj"], cls_only=False
        )
        self.assertEqual(tuple(enc_full["enc.patch_embed"].shape), (2, 1, 10, 32))
        self.assertEqual(tuple(enc_full["enc.blocks.0"].shape), (2, 1, 10, 32))
        self.assertEqual(tuple(enc_full["enc.proj"].shape), (2, 1, 32))
        self.assertEqual(_count_active_hooks(self.raw_model), 0)

        # Predictor caching
        pred, pred_cache = self.adapter.run_with_cache(native_z, actions)
        self.assertEqual(torch.max(torch.abs(pred - native_pred)).item(), 0.0)
        expected = {"act.embed"} | set(self.adapter.predictor_hook_names)
        self.assertEqual(set(pred_cache.keys()), expected)
        self.assertEqual(tuple(pred_cache["pred.blocks.0.adaln_cond"].shape), (2, 3, 32))
        self.assertEqual(tuple(pred_cache["pred.blocks.0.adaln_params"].shape), (2, 3, 6 * 32))
        self.assertEqual(torch.max(torch.abs(pred_cache["pred.out_proj"] - native_pred)).item(), 0.0)
        self.assertEqual(_count_active_hooks(self.raw_model), 0)

        # Logit-Lens exact identity at final residual stream
        with torch.inference_mode():
            lens_last = self.adapter.logit_lens(pred_cache["pred.blocks.2.resid_post"])
        self.assertLess(torch.max(torch.abs(lens_last - native_pred)).item(), 1e-6)

    def test_adaln_patching_and_interventions(self) -> None:
        z_hist = torch.randn(2, 3, 32)
        a_base = torch.randn(2, 3, 6)
        a_patch = a_base.clone()
        a_patch[:, 2, :] += 1.0

        with torch.inference_mode():
            pred_base = self.adapter.forward(z_hist, a_base)
            pred_patch = self.adapter.forward(z_hist, a_patch)

        pred_empty = self.adapter.run_adaln_patch(z_hist, a_base, a_patch, patch_layers=[])
        pred_all = self.adapter.run_adaln_patch(z_hist, a_base, a_patch, patch_layers=[0, 1, 2])
        pred_l1 = self.adapter.run_adaln_patch(z_hist, a_base, a_patch, patch_layers=[1])

        self.assertEqual(torch.max(torch.abs(pred_empty - pred_base)).item(), 0.0)
        self.assertEqual(torch.max(torch.abs(pred_all - pred_patch)).item(), 0.0)
        self.assertGreater(torch.max(torch.abs(pred_l1 - pred_base)).item(), 1e-4)
        self.assertGreater(torch.max(torch.abs(pred_l1 - pred_patch)).item(), 1e-4)

        with torch.inference_mode():
            with self.adapter.adaln_intervention(gate_scales={1: 0.0}):
                out_scale0 = self.adapter.forward(z_hist, a_base)
            with self.adapter.adaln_intervention(ablate_layers=[1]):
                out_ablate = self.adapter.forward(z_hist, a_base)
            with self.adapter.adaln_intervention(gate_scales={1: 1.5}):
                out_boost = self.adapter.forward(z_hist, a_base)

        self.assertEqual(torch.max(torch.abs(out_scale0 - out_ablate)).item(), 0.0)
        self.assertGreater(torch.max(torch.abs(out_scale0 - pred_base)).item(), 1e-4)
        self.assertGreater(torch.max(torch.abs(out_boost - pred_base)).item(), 1e-4)
        self.assertEqual(_count_active_hooks(self.raw_model), 0)

        # Intervention active during get_cost / rollout
        info = {
            "pixels": torch.randn(1, 1, 2, 3, 32, 32),
            "goal": torch.randn(1, 1, 1, 3, 32, 32),
        }
        act_cands = torch.randn(1, 4, 3, 6)
        with torch.inference_mode():
            c_base = self.adapter.get_cost(info, act_cands)
            with self.adapter.adaln_intervention(gate_scales={0: 1.5, 1: 1.5}):
                c_steered = self.adapter.get_cost(info, act_cands)
        self.assertEqual(tuple(c_base.shape), (1, 4))
        self.assertGreater(torch.max(torch.abs(c_base - c_steered)).item(), 1e-4)
        self.assertEqual(_count_active_hooks(self.raw_model), 0)


# ---------------------------------------------------------------------------
# Optional Real Checkpoint Parity Test (runs only when LEWM_CKPT_DIR is set)
# ---------------------------------------------------------------------------


class TestLeWMCheckpointIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        env_path = os.environ.get("LEWM_CKPT_DIR")
        if not env_path or not Path(env_path).exists():
            raise unittest.SkipTest("Set LEWM_CKPT_DIR to run real LeWM checkpoint parity tests.")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.adapter = LeWMAdapter.from_checkpoint(
            env_path, device=device, freeze=True, trust_config=True
        )

    def test_checkpoint_hooks_and_patching_parity(self) -> None:
        device = next(self.adapter.model.parameters()).device
        torch.manual_seed(0)
        px = torch.randn(1, 3, 3, 224, 224, device=device)
        act = torch.randn(1, 3, self.adapter.config.d_action, device=device)

        with torch.inference_mode():
            native_z = self.adapter.model.encode({"pixels": px})["emb"]
            native_pred = self.adapter.model.predict(
                native_z, self.adapter.model.action_encoder(act)
            )

        pred, cache = self.adapter.run_with_cache(px, act)
        self.assertEqual(torch.max(torch.abs(pred - native_pred)).item(), 0.0)
        self.assertEqual(len(self.adapter.encoder_hook_names), 15)
        self.assertEqual(_count_active_hooks(self.adapter.model), 0)

        with torch.inference_mode():
            alt = torch.randn_like(act)
            expected = self.adapter.forward(native_z, alt)
            patched = self.adapter.run_adaln_patch(
                native_z, act, alt, list(range(self.adapter.num_predictor_layers))
            )
            torch.testing.assert_close(patched, expected)
            candidates = torch.randn(1, 2, 5, act.size(-1), device=device)
            pixels = px[:, None, :1].expand(-1, 2, -1, -1, -1, -1)
            def rollout(a):
                return self.adapter.rollout({"pixels": pixels.clone()}, a)["predicted_emb"]

            target = rollout(candidates)
            tr = self.adapter.model.predictor.transformer
            cond = tr.cond_proj(self.adapter.encode_actions(candidates.flatten(0, 1)))
            overrides = dict.fromkeys(range(self.adapter.num_predictor_layers), cond)
            with self.adapter.adaln_intervention(cond_override=overrides):
                actual = rollout(torch.zeros_like(candidates))
            torch.testing.assert_close(actual, target)
        self.assertEqual(_count_active_hooks(self.adapter.model), 0)

        lens_final = self.adapter.logit_lens(cache["pred.blocks.5.resid_post"])
        self.assertLess(torch.max(torch.abs(lens_final - native_pred)).item(), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
