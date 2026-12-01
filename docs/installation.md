# Installation

World Model Lens needs **Python 3.9 or newer** (CI tests 3.9, 3.10 and 3.11).

```{note}
World Model Lens is not on PyPI yet, so `pip install world_model_lens` will not work.
Install it from source as shown below.
```

## Install from source

Clone the repository and install it in editable mode from the repo root:

```bash
git clone https://github.com/Bhavith-Chandra/WorldModelLens.git
cd WorldModelLens
pip install -e .
```

Editable mode (`-e`) means changes you make to the code take effect without reinstalling.

To check it worked:

```bash
python -c "import world_model_lens; print(world_model_lens.__version__)"
wml --help
```

### With uv

If you use [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Bhavith-Chandra/WorldModelLens.git
cd WorldModelLens
uv venv --python 3.11
source .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install -e .
```

## PyTorch

`torch>=2.0` is installed automatically as a dependency. If you need a specific build
(CPU-only, or a particular CUDA version), install PyTorch first by following
[pytorch.org](https://pytorch.org/get-started/locally/), then run `pip install -e .`.

## Optional extras

Extras are installed the same way, from the repo root. Keep the quotes: some shells
(like zsh) otherwise treat the brackets as a pattern.

| Extra  | Command                     | What it adds                                         |
|--------|-----------------------------|------------------------------------------------------|
| `viz`  | `pip install -e ".[viz]"`   | Kaleido, for exporting Plotly figures as images      |
| `api`  | `pip install -e ".[api]"`   | FastAPI server, auth, OpenTelemetry and Prometheus   |
| `docs` | `pip install -e ".[docs]"`  | Sphinx and the theme, to build these docs locally    |
| `dev`  | `pip install -e ".[dev]"`   | pytest, ruff, mypy, black, for contributing          |

Install several at once with `pip install -e ".[dev,viz,docs]"`.

## Build the docs locally

```bash
pip install -e ".[docs]"
python -m sphinx -b html docs docs/_build/html
```

Then open `docs/_build/html/index.html` in a browser.

## Getting help

- Bugs and questions: [GitHub Issues](https://github.com/Bhavith-Chandra/WorldModelLens/issues)
- Online docs: [worldmodellens.readthedocs.io](https://worldmodellens.readthedocs.io)
