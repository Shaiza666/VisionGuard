"""MVTec folder scanning without reading pixels into a model."""

from pathlib import Path

import pytest
from PIL import Image

from data.layout import MVTEC_CATEGORIES, DatasetLayoutError, scan_category, summarize_category
from data.visa import VISA_CATEGORIES


def _png(path: Path, color, size=16) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), color).save(path)


def _category(root: Path) -> None:
    _png(root / "bottle" / "train" / "good" / "000.png", (10, 20, 30))
    _png(root / "bottle" / "train" / "good" / "001.png", (20, 30, 40))
    _png(root / "bottle" / "test" / "good" / "000.png", (30, 40, 50))
    _png(root / "bottle" / "test" / "broken_large" / "000.png", (40, 50, 60))
    mask_path = root / "bottle" / "ground_truth" / "broken_large" / "000_mask.png"
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (16, 16), 0).save(mask_path)


def test_category_lists_match_the_public_datasets():
    assert len(MVTEC_CATEGORIES) == 15
    assert len(set(MVTEC_CATEGORIES)) == 15
    assert "metal_nut" in MVTEC_CATEGORIES
    assert "zipper" in MVTEC_CATEGORIES
    assert len(VISA_CATEGORIES) == 12
    assert "pipe_fryum" in VISA_CATEGORIES
    assert set(MVTEC_CATEGORIES).isdisjoint(VISA_CATEGORIES)


def test_scan_counts_nominal_and_anomalous_images(tmp_path):
    _category(tmp_path)
    summary = summarize_category(tmp_path, "bottle")
    assert summary.train_good == 2
    assert summary.test_good == 1
    assert summary.test_anomaly == 1
    assert summary.missing_masks == 0
    assert summary.defect_types == {"broken_large": 1}


def test_missing_category_explains_manual_download(tmp_path):
    with pytest.raises(DatasetLayoutError, match="does not download"):
        scan_category(tmp_path, "hazelnut")


def test_unknown_name_is_not_an_mvtec_category(tmp_path):
    with pytest.raises(ValueError, match="not an MVTec AD category"):
        scan_category(tmp_path, "not_a_category")


def test_cable_uses_the_same_folder_rules(tmp_path):
    _png(tmp_path / "cable" / "train" / "good" / "000.png", (1, 2, 3))
    _png(tmp_path / "cable" / "test" / "good" / "000.png", (4, 5, 6))
    _png(tmp_path / "cable" / "test" / "cut_inner_insulation" / "000.png", (7, 8, 9))
    mask_path = tmp_path / "cable" / "ground_truth" / "cut_inner_insulation" / "000_mask.png"
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (16, 16), 0).save(mask_path)
    summary = summarize_category(tmp_path, "cable")
    assert summary.train_good == 1
    assert summary.test_anomaly == 1
    assert summary.defect_types == {"cut_inner_insulation": 1}


def test_missing_supported_category_explains_manual_download(tmp_path):
    with pytest.raises(DatasetLayoutError, match="does not download"):
        scan_category(tmp_path, "cable")
