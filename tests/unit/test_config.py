"""Torch-free: config validation and YAML <-> dataclass agreement."""

from dataclasses import fields
from pathlib import Path

import pytest
import yaml

from rina.architecture.config import FoundationConfig

YAML = Path(__file__).resolve().parents[2] / "configs" / "models" / "foundation.yaml"


def test_yaml_keys_equal_dataclass_fields():
    keys = set(yaml.safe_load(YAML.read_text())) - {"status"}
    assert keys == {f.name for f in fields(FoundationConfig)}


def test_yaml_loads_to_canonical_defaults():
    assert FoundationConfig.from_yaml(YAML) == FoundationConfig()


def test_f0_control_flags():
    c = FoundationConfig.f0()
    assert (c.temporal_schedule, c.temporal_backend, c.gate_init, c.embed_std) == (
        "single",
        "reference",
        "default",
        None,
    )
    assert c.depth_states == 1 and FoundationConfig().depth_states == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"temporal_schedule": "x"},
        {"temporal_backend": "x"},
        {"gate_init": "x"},
        {"heads": 3},
        {"chunk_size": 0},
        {"embed_std": -1.0},
        {"experts": 1},
        {"rank": 1000},
    ],
)
def test_invalid_config_rejected(bad):
    with pytest.raises(ValueError):
        FoundationConfig(**bad)


def test_unknown_yaml_key_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("vocab: 8\nmax_loops_target: 4\n")
    with pytest.raises(ValueError):
        FoundationConfig.from_yaml(p)
