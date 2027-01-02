"""Every module in the package must import on each supported Python version."""

import importlib
import pathlib

import pytest

import world_model_lens

PACKAGE_ROOT = pathlib.Path(world_model_lens.__file__).parent
MODULES = sorted(
    ".".join(("world_model_lens",) + path.relative_to(PACKAGE_ROOT).with_suffix("").parts).replace(
        ".__init__", ""
    )
    for path in PACKAGE_ROOT.rglob("*.py")
)

KNOWN_BROKEN = {
    "world_model_lens.backends.diffusion": "uses a WorldModelMetadata API that does not exist",
}


def _param(module):
    if module in KNOWN_BROKEN:
        mark = pytest.mark.xfail(reason=KNOWN_BROKEN[module], raises=ImportError, strict=True)
        return pytest.param(module, marks=mark)
    return module


@pytest.mark.parametrize("module", [_param(m) for m in MODULES])
def test_module_imports(module):
    importlib.import_module(module)
