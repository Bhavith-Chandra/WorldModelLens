# World Model Lens

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Docs](https://readthedocs.org/projects/worldmodellens/badge/?version=latest)](https://worldmodellens.readthedocs.io/en/latest/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Coverage](https://codecov.io/gh/Bhavith-Chandra/WorldModelLens/branch/master/graph/badge.svg)](https://codecov.io/gh/Bhavith-Chandra/WorldModelLens)

World Model Lens is a toolkit for applying mechnistic interpretability techniques for analyzing, debugging Dreamer/IRIS/JEPA style world models. 

## Core offerings

World Model Lens provides **production-grade observability** for world model research:

| Use Case | What You Can Do |
|----------|-----------------|
| **Debugging** | Replay failed trajectories, trace error propagation, find bottlenecks |
| **Safety Auditing** | Detect OOD states, hallucinations, belief instability |
| **Mechanistic Understanding** | Causal tracing, circuit discovery, probe for concepts |
| **Benchmarking** | Standardized metrics for disentanglement, probing, causal effects |
| **Research** | Novel MI techniques: SAEs, cross-modal probing, uncertainty estimation |
---

## Supported Models

Every adapter lives in [`world_model_lens/backends/`](world_model_lens/backends/). "Official weights" means the
adapter can load the original authors' released checkpoint, either by name through `ModelHub.load(...)`
or from a file with `from_checkpoint(...)`. The others are architectures you train yourself or load
your own weights into.

| Family | Model | Adapter class | File | Official weights |
|--------|-------|---------------|------|------------------|
| **RSSM / Dreamer** | DreamerV1 | `DreamerV1Adapter` | `dreamerv1.py` | No |
| | DreamerV2 | `DreamerV2Adapter` | `dreamerv2.py` | No |
| | DreamerV3 | `DreamerV3Adapter` | `dreamerv3.py` | Yes |
| | PlaNet | `PlaNetAdapter` | `planet.py` | No |
| | Standalone RSSM (for benchmarking) | `RSSMAdapter` | `rssm.py` | No |
| **JEPA** | I-JEPA | `IJEPAAdapter` | `ijepa_adapter.py` | Yes |
| | V-JEPA | `VJEPAAdapter` | `vjepa_adapter.py` | Yes |
| **Transformer** | IRIS | `IRISAdapter` | `iris.py` | Yes |
| | Decision Transformer | `DecisionTransformerAdapter` | `decision_transformer.py` | No |
| | Minimal transformer (for benchmarking) | `TransformerWorldModelAdapter` | `transformer_world_model.py` | No |
| **Latent planning** | TD-MPC2 | `TDMPC2Adapter` | `tdmpc2.py` | No |
| | Planning model (example) | `PlanningAdapter` | `planning_adapter.py` | No |
| **Contrastive** | CWM / SPR-style | `ContrastiveAdapter` | `contrastive_predictive.py` | No |
| **VAE + RNN** | Ha & Schmidhuber World Models | `HaSchmidhuberWorldModelAdapter` | `ha_schmidhuber.py` | No |
| **Video** | Video prediction model (example) | `VideoWorldModelAdapter` | `video_adapter.py` | No |
| | WorldDreamer-style video model | `VideoWorldModelAdapter` | `video_world_model.py` | No |
| | Diffusion world model | `DiffusionWorldModelAdapter` | `diffusion.py` | No |
| **Domain-specific** | Robotics | `RoboticsAdapter` | `robotics.py` | No |
| | Autonomous driving | `AutonomousDrivingAdapter` | `autonomous_driving.py` | No |
| **Toy models** | Toy video model | `ToyVideoAdapter` | `toy_video_model.py` | No |
| | Toy scientific (latent dynamics) model | `ToyScientificAdapter` | `toy_scientific_model.py` | No |
| **Build your own** | Base class | `BaseModelAdapter` | `base_adapter.py` | — |
| | Generic interface | `WorldModelAdapter` | `generic_adapter.py` | — |
| | Documented template | `CustomAdapter` | `custom_adapter_template.py` | — |

Four backends are registered by name in the backend registry: `ijepa`, `vjepa`, `toy_video` and `toy_scientific`.

**Non-RL world models are first-class citizens.** To write your own adapter, subclass `BaseModelAdapter`
and implement `encode()` and `transition()`. `dynamics()` is optional and mainly used by RL models.

---

## Installation

Requires Python 3.9 or newer. World Model Lens is not on PyPI yet, so install it from source:

```bash
git clone https://github.com/Bhavith-Chandra/WorldModelLens.git
cd WorldModelLens
pip install -e .
```

`torch>=2.0` is installed as a dependency. If you need a specific build (CPU-only or a
particular CUDA version), install PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/).

### Optional Dependencies

Run these from the repo root. Keep the quotes, since some shells treat the brackets as a pattern.

```bash
pip install -e ".[viz]"    # Plotly image export (kaleido)
pip install -e ".[api]"    # FastAPI server
pip install -e ".[docs]"   # build the docs locally
pip install -e ".[dev]"    # tests and linting

# All extras
pip install -e ".[dev,viz,api,docs]"
```

See the [installation guide](https://worldmodellens.readthedocs.io/en/latest/installation.html) for more.

---

## Quick Start

```python
import torch
from world_model_lens import HookedWorldModel
from world_model_lens.hub import ModelHub

# Load a pretrained world model (official DreamerV3 trained on Atari Boxing)
adapter = ModelHub.load("dreamerv3-atari-boxing-size1m", device="cpu")
wm = HookedWorldModel(adapter=adapter, config=adapter.config)

# Run 16 frames through the model and cache every activation
frames = torch.randint(0, 256, (16, 64, 64, 3)).float()  # [T, H, W, C], pixels 0-255
world_traj, latent_traj, cache = wm.run_with_cache(observations=frames)
```

Run `ModelHub.list_available()` to see every model you can load by name.

---

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## Citation

If you use World Model Lens in your research, please cite:

```bibtex
@misc{challagundla2026onelens,
  title         = {One Lens, Many Worlds: A Capability-Typed Interface for World-Model Interpretability},
  author        = {Bhavith Chandra Challagundla and Sanskar Pandey and Param Thakkar and Rishikesh Mallagundla and Yugandhar Reddy Gogireddy and Wenhao Lu and Hindol Roy Choudhury and Shravani Challagundla and Mohamed Deraz Nasr and Spursh Deshpande},
  year          = {2026},
  eprint        = {2606.09936},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2606.09936}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Credits

World Model Lens is inspired by:

- [TransformerLens](https://github.com/neelnanda-io/TransformerLens) — Interpretability for language models
- [Dreamer](https://github.com/danijar/dreamer) — World models for RL
- [TD-MPC](https://github.com/nicklashansen/tdmpc) — Implicit world models
- [IRIS](https://github.com/eloialonso/iris) — Transformer world models
