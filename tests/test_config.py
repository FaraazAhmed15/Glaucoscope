from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_hardware_config_loads():
    cfg = yaml.safe_load((ROOT / "configs" / "hardware.yaml").read_text())
    assert cfg["segmentation"]["batch_size"] >= 1
    assert cfg["amp"] is True


def test_decision_config_has_all_thresholds():
    cfg = yaml.safe_load((ROOT / "configs" / "decision.yaml").read_text())
    expected = {"prob_high", "prob_low", "vcdr_high", "vcdr_low", "uncertainty_max", "ood_max"}
    assert expected == set(cfg["thresholds"])
