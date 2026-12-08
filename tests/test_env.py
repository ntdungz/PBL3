"""Kiểm tra môi trường: thư viện import được và config mặc định đọc được."""
import importlib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

MODULES = [
    "numpy", "networkx", "yaml", "pandas", "skyfield", "sgp4", "pygad",
    "anthropic", "dotenv", "faiss", "sentence_transformers", "matplotlib",
    "satgen",
]


@pytest.mark.parametrize("name", MODULES)
def test_import(name: str) -> None:
    importlib.import_module(name)


def test_default_config_loads() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    assert cfg["llm"]["model"] == "claude-opus-5-5"
    for weights in cfg["weights"]["default"].values():
        assert abs(sum(weights.values()) - 1.0) < 1e-9
