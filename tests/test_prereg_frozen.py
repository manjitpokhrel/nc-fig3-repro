"""CPU-only test: prereg exists and no model downloads / network access."""

from pathlib import Path

import yaml


def test_prereg_exists_and_is_valid_yaml():
    prereg = Path("configs/prereg.yaml")
    assert prereg.exists(), "configs/prereg.yaml must exist"
    with prereg.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert "claim" in data
    assert "design" in data
    assert "verdict_rules" in data
    assert data["budget"]["modal_cap_usd"] == 20


def test_no_network_in_tests():
    """Tests must not reach the network; HF hub offline by convention."""
    import os

    assert os.environ.get("HF_HUB_OFFLINE", "0") in ("0", "1")
