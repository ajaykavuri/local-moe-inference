from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def tiny_ckpt(tmp_path_factory) -> Path:
    from tests.flint_tiny import build

    return build(tmp_path_factory.mktemp("flint-tiny"), seed=0)


@pytest.fixture(scope="session")
def tiny_spec(tiny_ckpt):
    from engine.adapters.flint.spec import load_spec

    return load_spec(tiny_ckpt, "synthetic/flint-tiny", "seed0")


@pytest.fixture(scope="session")
def tiny_manifest(tiny_spec) -> dict:
    from engine.storage.manifest.build import build_manifest

    return build_manifest(tiny_spec)


@pytest.fixture(scope="session")
def tiny_engines(tiny_spec, tiny_manifest):
    from engine.runtime.engine import build_engine

    return {
        "resident": build_engine(tiny_spec, "resident"),
        "offload": build_engine(tiny_spec, "offload", tiny_manifest),
    }


# ----------------------------------------------------------------------------- real checkpoint
@pytest.fixture(scope="session")
def real_spec():
    from engine.adapters.flint.spec import spec_from_config

    try:
        return spec_from_config(REPO / "configs/flint.yaml")
    except Exception as e:  # checkpoint not in the HF cache on this machine
        pytest.skip(f"real Flint checkpoint unavailable: {e}")


@pytest.fixture(scope="session")
def real_manifest(real_spec) -> dict:
    from engine.storage.manifest.build import manifest_path_from_config

    p = manifest_path_from_config(REPO / "configs/flint.yaml")
    if not p.exists():
        pytest.skip("run `python -m engine.storage.manifest.build` first")
    return json.loads(p.read_text())
