"""Comparison grid and the flat metrics export."""

from pathlib import Path

import csv

from compare import run_grid
from evaluation.export import COLUMNS, flat_metrics
from tests.test_validation import _config, _tree


def test_flat_row_keeps_measured_fields_and_blanks_nothing_invented():
    row = flat_metrics(
        {
            "category": "bottle",
            "backbone": "resnet18",
            "image_metrics": {
                "auroc": 0.5,
                "f1": None,
                "threshold_source": "validation_holdout_missing",
                "confusion_matrix": None,
            },
            "pixel_metrics": {"auroc": 0.25},
            "pro": {"pro": 0.5, "fpr_limit": 0.3, "regions": 2},
            "config": {"seed": 4, "data": {"dataset": "mvtec", "image_size": 64}, "memory": {"coreset_ratio": 0.1}},
            "timings": {"eval_seconds": 1.5, "build_seconds": 2.5},
            "environment": {"device": "cpu"},
            "train_images": 3,
            "validation_image_count": 1,
            "memory_patches": 8,
        }
    )
    assert row["image_auroc"] == 0.5
    assert row["image_f1"] is None
    assert row["pro"] == 0.5
    assert row["image_tp"] is None
    assert set(COLUMNS).issuperset(row)


def test_failed_cell_is_recorded_without_a_score(tmp_path):
    config = _config(tmp_path / "missing", tmp_path / "reports", ratio=0.0)
    rows = run_grid(config, ("bottle",), ("resnet18",), (0.5,), tmp_path / "grid")
    assert rows[0]["status"] == "error"
    assert rows[0]["image_auroc"] is None
    assert rows[0]["pro"] is None
    text = (tmp_path / "grid" / "results.csv").read_text(encoding="utf-8")
    assert text.splitlines()[0].split(",")[0] == "status"
    payload = __import__("json").loads((tmp_path / "grid" / "results.json").read_text(encoding="utf-8"))
    assert payload["runs"][0]["status"] == "error"
    assert payload["seed"] == config.seed


def test_grid_writes_one_measured_row(tmp_path):
    root = tmp_path / "mvtec"
    _tree(root, 4)
    config = _config(root, tmp_path / "unused", ratio=0.5)
    output = tmp_path / "grid"
    rows = run_grid(config, ("bottle",), ("resnet18",), (1.0,), output)
    assert rows[0]["status"] == "ok"
    assert rows[0]["backbone"] == "resnet18"
    assert rows[0]["coreset_ratio"] == 1.0
    assert rows[0]["seed"] == 1
    assert rows[0]["image_auroc"] is not None
    assert rows[0]["pro"] is not None
    assert rows[0]["image_threshold_source"] == "validation_good_holdout"
    assert rows[0]["eval_seconds"] >= 0
    with (output / "results.csv").open(encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    assert table[0]["category"] == "bottle"
    assert table[0]["image_auroc"] != ""
    assert table[0]["pro"] != ""
