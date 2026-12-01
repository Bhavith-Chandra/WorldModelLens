# Contributing to World Model Lens

Thanks you for choosing to contribute to World Model Lens. This guide covers how to set up the repo, what gets checked on a pull
request, how we name branches and write PRs, and how to add support for a new architecture.

Please also read our [Code of Conduct](CODE_OF_CONDUCT.md).

- [Contributing with AI agents](#contributing-with-ai-agents)
- [Setup](#setup)
- [Formatting and checks](#formatting-and-checks)
- [Pull requests](#pull-requests)
- [Adding a new backend](#adding-a-new-backend)

---

## Contributing with AI agents

You're welcome to open PRs with the help of an AI coding agent (Claude Code, Codex, Cursor,
Copilot, and so on). If you do, point the agent at this file. The rules below are written so an
agent can follow them directly, and they apply to human contributors too.

**Before writing code**

- Work from an issue. If there isn't one, open one first so the change can be discussed.
- Branch from the latest `master`. Never commit to `master` directly.
- Keep one topic per PR. Don't bundle unrelated cleanups, renames, or formatting of untouched files.

**While writing code**

- Read the code you're changing before you change it, and match the style around it.
- Don't download large model checkpoints in tests. Use the toy adapters (`toy_video`,
  `toy_scientific`) or small randomly initialised configs. Tests that must hit the network get the
  `network` marker (see [Formatting and checks](#formatting-and-checks)).
- Never skip, delete, or loosen a failing test to make CI pass. Find out why it fails. If it was
  already failing before your change, say so in the PR description.
- Don't commit generated files: checkpoints (`.pt`, `.pth`, `.pkl`), images, wandb runs, notebook
  outputs, `__pycache__`, or local config.
- If your change affects how users install or run something, update `README.md` and the docs in
  `docs/` in the same PR.

**Before opening the PR**

- Run every check in [Formatting and checks](#formatting-and-checks) and make sure it passes.
- Fill in the PR description as described in [Pull requests](#pull-requests).
- Say in the description that the PR was written with an AI agent, and which one.
- A human maintainer reviews and merges every PR. Agents should not merge their own PRs.

---

## Setup

You need Python 3.9 or newer and git.

```bash
git clone https://github.com/Bhavith-Chandra/WorldModelLens.git
cd WorldModelLens

python -m venv .venv
source .venv/bin/activate        # Windows (PowerShell): .venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

`[dev]` adds pytest, ruff, black, mypy and flake8 on top of the normal dependencies. Add
`".[dev,docs]"` if you also want to build the documentation.

If you don't have a GPU, install the CPU build of PyTorch first. It's much smaller and is what
CI uses:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

Check that it worked:

```bash
python -c "import world_model_lens; print(world_model_lens.__version__)"
pytest tests/test_smoke.py
```

---

## Formatting and checks

### What CI checks

Every pull request into `master` runs the **Python package** workflow
(`.github/workflows/python-package.yml`) on Python 3.9, 3.10 and 3.11. It does two things, and
both must pass:

1. **A flake8 syntax check.** It fails on syntax errors and undefined names:

   ```bash
   flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
   ```

2. **The test suite:**

   ```bash
   pytest
   ```

Run both locally before you push.

### Tests that need the network

By default `pytest` skips tests marked `network` (set in `pyproject.toml`). These are tests that
download from HuggingFace or another server. Mark any new test like that:

```python
import pytest

@pytest.mark.network
def test_downloads_real_checkpoint():
    ...
```

Run them on purpose with:

```bash
pytest -m network
```

### Style

These aren't enforced by CI yet, but please run them on the files you changed. Settings live in
`pyproject.toml` (line length 100 for both tools).

```bash
ruff check world_model_lens/     # lint
black world_model_lens/          # format
```

Only format the files your PR touches, so the diff stays easy to review.

Write docstrings in [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings)
(`Args:`, `Returns:`, `Raises:`). The API pages on the docs site are built from them.

---

## Pull requests

### Branches

- Base every PR on `master`.
- Use a short, descriptive branch name with a prefix that says what kind of change it is:

  | Prefix | Use it for | Example |
  |--------|------------|---------|
  | `fix/` | Bug fixes | `fix/temporal-patcher` |
  | `feat/` | New features | `feat/mae-comparison` |
  | `docs/` | Documentation only | `docs/contributing-guide` |
  | `refactor/` | Code changes that don't change behaviour | `refactor/hook-registry` |
  | `ci/` | Workflows and tooling | `ci/pin-ubuntu-for-python39` |

- Don't name a branch `master` or `main`.

### The PR description

Write it for a reviewer who hasn't seen your branch. Include:

1. **What and why.** What the PR changes and the problem it solves. Link the issue with
   `Closes #<number>` so it closes on merge.
2. **How you tested it.** The commands you ran and what happened. Paste the end of the `pytest`
   output.
3. **Anything a user will notice.** New features, changed behaviour, or anything that breaks
   existing code. Call breaking changes out clearly.
4. **AI use.** If an agent wrote some or all of it, say which one.

Keep the title short and in plain words, for example "Fix hook removal when two hooks share a
name".

### Reporting bugs and asking for features

Use the issue templates on GitHub: **Bug report** or **Feature request**. For a bug, include the
smallest code that reproduces it, the full error, and your Python and PyTorch versions.

---

## Adding a new backend

A backend (also called an adapter) is the class that lets World Model Lens hook into a particular
world model. All of them live in `world_model_lens/backends/`. Look at an existing adapter close
to your model before you start: `dreamerv3.py` for RSSM models, `ijepa_adapter.py` or
`vjepa_adapter.py` for JEPA models, or `toy_scientific_model.py` for the smallest complete
example. `custom_adapter_template.py` is a heavily commented starting skeleton.

### 1. Write the adapter

Create `world_model_lens/backends/<your_model>.py` with a class that subclasses
`BaseModelAdapter`:

```python
from world_model_lens.backends.base_adapter import BaseModelAdapter


class MyModelAdapter(BaseModelAdapter):
    def __init__(self, config):
        super().__init__(config)
        # build the model's modules here

    def encode(self, obs, h_prev):
        # observation (+ previous hidden state) -> (z_posterior, z_prior_or_repr)
        ...

    def transition(self, h, z, action=None):
        # one step of the dynamics -> next hidden state h
        ...
```

What you have to implement:

| Method | Required? | What it does |
|--------|-----------|--------------|
| `encode(obs, h_prev)` | **Yes** (abstract) | Turns an observation into a latent. Returns `(z_posterior, z_prior_or_repr)`. |
| `transition(h, z, action=None)` | **Yes** (raises if missing) | Steps the hidden state forward one timestep. |
| `initial_state(batch_size, device)` | Usually | Returns `(h_0, z_0)`. The default returns zeros sized from `config.d_h`. |
| `dynamics(h)` | Optional | Prior from the hidden state alone. Mainly for RL models. |
| `decode`, `predict_reward`, `predict_continue`, `actor_forward`, `critic_forward` | Optional | Only if your model has that head. |

If your model has optional heads (a decoder, reward head, actor and so on), set them on
`self._capabilities` in `__init__` so the rest of the library knows they exist.

### 2. Register it

Make the adapter importable and discoverable:

- **Export it** from `world_model_lens/backends/__init__.py`: import the class and add it to
  `__all__`.
- **Register it by name (recommended)** with the decorator from `backends/registry.py`, placed
  directly above the class:

  ```python
  from world_model_lens.backends.registry import register
  from world_model_lens.core.types import WorldModelFamily

  @register("mymodel", WorldModelFamily.DREAMER, "One-line description",
            supports_rl=True, supports_video=False, supports_planning=False)
  class MyModelAdapter(BaseModelAdapter):
      ...
  ```

  Pick the closest family from `WorldModelFamily` in `world_model_lens/core/types.py`.

### 3. Add pretrained weights to ModelHub (only if official weights exist)

If the model's authors released a checkpoint, let people load it by name with
`ModelHub.load("<name>")`. In `world_model_lens/hub/model_hub.py`:

1. Add a `ModelInfo(...)` entry to `ModelHub._MODELS` with the `backend` name, where the file lives
   (`hf_repo_id` + `hf_filename`, or `source_url`), and `coming_soon=False`.
2. Add a branch for your backend in `ModelHub.load()` that turns the downloaded file into your
   adapter. Most adapters do this with a `from_checkpoint(path)` class method.

### 4. Test it

Add `tests/test_<your_model>.py`. At minimum:

- **A forward-pass test** with a small, randomly initialised config. Wrap the adapter in
  `HookedWorldModel`, call `run_with_cache`, and check that the cache holds activations with the
  shapes you expect. `tests/test_vjepa_adapter.py` is a good example.
- **If you added a ModelHub entry**, a test that `ModelHub.load` returns your adapter *without
  downloading anything*. Patch `ModelHub.pull` to return a small local file, as
  `tests/test_vjepa_modelhub.py` does.

Any test that really downloads the official checkpoint must be marked `@pytest.mark.network`.

### 5. Document it

- Add a row for your model to the **Supported Models** table in `README.md`.
- If it's a significant model, add a short page under `docs/` with a usage example.
