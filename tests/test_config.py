"""Configuration safety checks."""

from pathlib import Path

import pytest

from train import selected_categories
from utils.config import ConfigError, load_config


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs" / "default.yaml"


def test_default_config_is_cpu_bounded():
    config = load_config(DEFAULT)
    assert config.runtime.device == "cpu"
    assert config.runtime.num_workers == 0
    assert config.runtime.batch_size == 1
    assert config.data.image_size == 128
    assert config.data.categories == ("bottle", "hazelnut")
    assert config.model.backbone == "resnet18"
    assert config.model.layers == ("layer2", "layer3")
    assert config.memory.preselect_max >= 1
    assert config.evaluation.validation_ratio == pytest.approx(0.2)
    assert config.evaluation.threshold_policy == "validation_max"
    assert config.evaluation.pro_fpr_limit == pytest.approx(0.3)


def test_wide_resnet_config_stays_off_the_default_file():
    default = load_config(DEFAULT)
    wide = load_config(ROOT / "configs" / "wide_resnet50.yaml")
    assert default.model.backbone == "resnet18"
    assert default.runtime.device == "cpu"
    assert wide.model.backbone == "wide_resnet50_2"
    assert wide.runtime.device == "auto"
    assert wide.model.layers == ("layer2", "layer3")


def test_explicit_category_may_be_any_mvtec_category():
    config = load_config(DEFAULT)
    assert selected_categories(config, ["cable", "zipper"]) == ("cable", "zipper")
    with pytest.raises(ValueError, match="not mvtec categories"):
        selected_categories(config, ["not_a_category"])


def test_config_accepts_every_mvtec_category(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    text = text.replace("    - bottle\n    - hazelnut\n", "    - cable\n    - wood\n", 1)
    path = tmp_path / "cable.yaml"
    path.write_text(text, encoding="utf-8")
    config = load_config(path)
    assert config.data.categories == ("cable", "wood")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("device: cpu", "device: tpu"),
        ("num_workers: 0", "num_workers: 2"),
        ("batch_size: 1", "batch_size: 8"),
        ("    - bottle", "    - not_a_category"),
    ],
)
def test_default_config_rejects_unsafe_edits(tmp_path, old, new):
    path = tmp_path / "edited.yaml"
    path.write_text(DEFAULT.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)
