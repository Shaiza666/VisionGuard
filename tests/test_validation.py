"""Held-out good images choose the operating threshold."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data.splits import holdout_paths
from evaluation.run import evaluate_category
from evaluation.threshold import threshold_above_reference
from training.memory_bank import build_category_memory
from utils.config import (
    DataConfig,
    EvaluationConfig,
    MemoryConfig,
    ModelConfig,
    OutputConfig,
    ProjectConfig,
    RuntimeConfig,
    ScoringConfig,
)


def test_holdout_is_deterministic_and_leaves_a_fit_image():
    paths = [Path(f"good/{index:03d}.png") for index in range(10)]
    first_fit, first_val = holdout_paths(paths, 0.2, seed=3)
    second_fit, second_val = holdout_paths(list(reversed(paths)), 0.2, seed=3)
    assert [path.name for path in first_fit] == [path.name for path in second_fit]
    assert [path.name for path in first_val] == [path.name for path in second_val]
    assert len(first_val) == 2
    assert len(first_fit) == 8
    assert set(first_fit).isdisjoint(first_val)
    fit, validation = holdout_paths(paths, 0.0, seed=3)
    assert validation == []
    assert len(fit) == 10
    fit, validation = holdout_paths(paths[:1], 0.5, seed=3)
    assert validation == []
    assert len(fit) == 1


def test_threshold_sits_just_above_the_reference_score():
    scores = np.array([0.1, 0.2, 0.2])
    threshold, reference = threshold_above_reference(scores, 100)
    assert reference == pytest.approx(0.2)
    assert threshold == pytest.approx(np.nextafter(np.float64(0.2), np.float64(np.inf)))
    assert np.all(scores < threshold)
    low_threshold, low_reference = threshold_above_reference(scores, 0)
    assert low_reference == pytest.approx(0.1)
    assert low_threshold > low_reference


def _png(path: Path, color) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path)


def _tree(root: Path, train_count: int) -> None:
    for index in range(train_count):
        _png(root / "bottle" / "train" / "good" / f"{index:03d}.png", (20 + index, 40, 60))
    _png(root / "bottle" / "test" / "good" / "000.png", (20, 40, 60))
    _png(root / "bottle" / "test" / "broken" / "000.png", (200, 20, 20))
    mask = Image.new("L", (64, 64), 0)
    mask.paste(255, (8, 8, 20, 20))
    mask_path = root / "bottle" / "ground_truth" / "broken" / "000_mask.png"
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(mask_path)


def _config(root: Path, reports: Path, ratio: float, policy: str = "validation_max") -> ProjectConfig:
    return ProjectConfig(
        seed=1,
        runtime=RuntimeConfig(device="cpu", num_workers=0, batch_size=1),
        data=DataConfig(
            root=root,
            categories=("bottle",),
            image_size=64,
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
        model=ModelConfig(
            backbone="resnet18",
            weights="none",
            layers=("layer2", "layer3"),
            neighborhood=3,
        ),
        memory=MemoryConfig(
            coreset_ratio=1.0,
            max_bank_size=32,
            preselect_max=64,
            patches_per_image=4,
            query_chunk=8,
            bank_chunk=8,
        ),
        scoring=ScoringConfig(score_neighbors=1, heatmap_smooth_sigma=0),
        evaluation=EvaluationConfig(
            max_pixels=100000,
            save_examples=0,
            validation_ratio=ratio,
            threshold_policy=policy,
        ),
        output=OutputConfig(directory=reports),
    )


def test_validation_threshold_is_not_fit_on_the_test_split(tmp_path):
    root = tmp_path / "mvtec"
    _tree(root, 4)
    config = _config(root, tmp_path / "reports", ratio=0.5)
    _destination, metadata = build_category_memory(config, "bottle")
    assert metadata["train_images"] == 2
    assert len(metadata["validation_images"]) == 2
    assert metadata["train_good_available"] == 4
    report = evaluate_category(config, "bottle")
    image = report["image_metrics"]
    pixel = report["pixel_metrics"]
    assert image["threshold_source"] == "validation_good_holdout"
    assert pixel["threshold_source"] == "validation_good_holdout"
    assert image["threshold"] > image["threshold_reference"]
    assert pixel["threshold"] > pixel["threshold_reference"]
    assert image["auroc"] is not None
    assert report["pro"]["pro"] is not None
    assert report["timings"]["eval_seconds"] >= 0
    csv_text = (tmp_path / "reports" / "evaluation" / "bottle.csv").read_text(encoding="utf-8")
    assert "image_auroc" in csv_text.splitlines()[0]
    assert "validation_good_holdout" in csv_text
    assert "test split" not in image["threshold_note"] or "not taken from the test split" in image["threshold_note"]
    oracle = evaluate_category(
        replace(
            config,
            evaluation=replace(config.evaluation, threshold_policy="oracle_f1_on_test"),
        ),
        "bottle",
    )
    assert oracle["image_metrics"]["threshold_source"] == "f1_max_on_this_split"
    assert "optimistic" in oracle["image_metrics"]["threshold_note"]


def test_missing_holdout_does_not_fall_back_to_the_test_split(tmp_path):
    root = tmp_path / "mvtec"
    _tree(root, 2)
    config = _config(root, tmp_path / "reports", ratio=0.0)
    build_category_memory(config, "bottle")
    report = evaluate_category(config, "bottle")
    image = report["image_metrics"]
    assert image["auroc"] is not None
    assert image["f1"] is None
    assert image["confusion_matrix"] is None
    assert image["threshold_source"] == "validation_holdout_missing"
