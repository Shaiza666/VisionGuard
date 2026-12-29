"""VisA 1-class CSV reader on a tiny synthetic archive."""

from pathlib import Path

import torch
from PIL import Image

import pytest

from data.dataset import VisaDataset
from data.layout import DatasetLayoutError
from data.visa import summarize_visa
from train import apply_dataset_override, main, selected_categories
from utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]


def _png(path: Path, color, mark=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB" if path.suffix.lower() in {".jpg", ".jpeg"} else "L", (12, 12), color)
    if mark is not None:
        image.putpixel((2, 3), mark)
    image.save(path)


def _archive(root: Path) -> None:
    _png(root / "candle/Data/Images/Normal/000.JPG", (1, 2, 3))
    _png(root / "candle/Data/Images/Normal/001.JPG", (2, 3, 4))
    _png(root / "candle/Data/Images/Anomaly/000.JPG", (9, 0, 0))
    _png(root / "candle/Data/Images/Anomaly/train_only.JPG", (8, 8, 8))
    _png(root / "candle/Data/Masks/Anomaly/000.png", 0, mark=7)
    csv_path = root / "split_csv" / "1cls.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text(
        "object,split,label,image,mask \n"
        "candle,train,normal,candle/Data/Images/Normal/000.JPG, \n"
        "candle,train,normal,candle/Data/Images/Normal/001.JPG, \n"
        "candle,train,anomaly,candle/Data/Images/Anomaly/train_only.JPG,candle/Data/Masks/Anomaly/000.png \n"
        "candle,test,normal,candle/Data/Images/Normal/001.JPG, \n"
        "candle,test,anomaly,candle/Data/Images/Anomaly/000.JPG,candle/Data/Masks/Anomaly/000.png \n",
        encoding="utf-8",
    )
    anno = root / "candle" / "image_anno.csv"
    anno.write_text(
        "image,label,mask\n"
        "candle/Data/Images/Anomaly/000.JPG,wax,candle/Data/Masks/Anomaly/000.png\n",
        encoding="utf-8",
    )


def _transform(image):
    import numpy as np

    array = np.asarray(image.resize((32, 32)), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


def test_split_csv_counts_and_skips_train_anomalies(tmp_path):
    _archive(tmp_path)
    summary = summarize_visa(tmp_path, "candle", "split_csv/1cls.csv")
    assert summary.train_good == 2
    assert summary.train_anomaly == 1
    assert summary.test_good == 1
    assert summary.test_anomaly == 1
    assert summary.missing_masks == 0
    assert summary.defect_types == {"wax": 1}


def test_anomaly_mask_is_binary_and_normal_mask_is_empty(tmp_path):
    _archive(tmp_path)
    dataset = VisaDataset(tmp_path, "candle", "test", _transform, image_size=32)
    items = [dataset[index] for index in range(len(dataset))]
    anomaly = next(item for item in items if item["label"] == 1)
    normal = next(item for item in items if item["label"] == 0)
    assert anomaly["defect_type"] == "wax"
    assert anomaly["mask"].shape == (1, 32, 32)
    assert torch.count_nonzero(anomaly["mask"]) > 0
    assert set(torch.unique(anomaly["mask"]).tolist()) <= {0.0, 1.0}
    assert torch.count_nonzero(normal["mask"]) == 0


def test_missing_split_csv_does_not_download(tmp_path):
    with pytest.raises(DatasetLayoutError, match="does not download"):
        summarize_visa(tmp_path, "candle", "split_csv/1cls.csv")


def test_visa_config_and_check_command(tmp_path, capsys):
    _archive(tmp_path)
    text = (ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
    text = text.replace("dataset: mvtec", "dataset: visa", 1)
    text = text.replace("root: datasets/mvtec", f"root: {tmp_path.as_posix()}", 1)
    text = text.replace("    - bottle\n    - hazelnut\n", "    - candle\n", 1)
    path = tmp_path / "visa.yaml"
    path.write_text(text, encoding="utf-8")
    assert main(["--config", str(path), "--check"]) == 0
    captured = capsys.readouterr()
    assert "train_good=2" in captured.out
    assert "defects=[wax=1]" in captured.out


def test_dataset_override_rejects_mvtec_names_for_visa():
    config = load_config(ROOT / "configs" / "visa.yaml")
    assert config.data.dataset == "visa"
    assert config.data.categories == ("candle",)
    switched = apply_dataset_override(load_config(ROOT / "configs" / "default.yaml"), "visa")
    assert switched.data.dataset == "visa"
    assert switched.data.root == load_config(ROOT / "configs" / "default.yaml").data.visa_root
    with pytest.raises(ValueError, match="not visa categories"):
        selected_categories(switched, None)
