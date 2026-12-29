"""Flat CSV and JSON rows for one evaluation report."""

from __future__ import annotations

import csv
import platform
from pathlib import Path


COLUMNS = (
    "status",
    "error",
    "category",
    "dataset",
    "backbone",
    "weights",
    "image_size",
    "coreset_ratio",
    "seed",
    "device",
    "image_auroc",
    "image_precision",
    "image_recall",
    "image_f1",
    "image_threshold",
    "image_threshold_source",
    "image_tp",
    "image_fp",
    "image_tn",
    "image_fn",
    "pixel_auroc",
    "pixel_precision",
    "pixel_recall",
    "pixel_f1",
    "pixel_threshold",
    "pixel_threshold_source",
    "pixel_auroc_subsampled",
    "pro",
    "pro_fpr_limit",
    "pro_regions",
    "eval_seconds",
    "build_seconds",
    "train_images",
    "validation_images",
    "memory_patches",
)


def flat_metrics(report: dict) -> dict:
    """One row of measured fields. Missing values stay None."""
    image = report.get("image_metrics") or {}
    pixel = report.get("pixel_metrics") or {}
    pro = report.get("pro") or {}
    counts = ((image.get("confusion_matrix") or {}).get("counts") or {})
    config = report.get("config") or {}
    timings = report.get("timings") or {}
    environment = report.get("environment") or {}
    return {
        "status": report.get("status", "ok"),
        "error": report.get("error", ""),
        "category": report.get("category"),
        "dataset": _dig(config, "data", "dataset"),
        "backbone": report.get("backbone") or _dig(config, "model", "backbone"),
        "weights": report.get("weights") or _dig(config, "model", "weights"),
        "image_size": report.get("image_size") or _dig(config, "data", "image_size"),
        "coreset_ratio": report.get("coreset_ratio") or _dig(config, "memory", "coreset_ratio"),
        "seed": report.get("seed") if report.get("seed") is not None else config.get("seed"),
        "device": environment.get("device"),
        "image_auroc": image.get("auroc"),
        "image_precision": image.get("precision"),
        "image_recall": image.get("recall"),
        "image_f1": image.get("f1"),
        "image_threshold": image.get("threshold"),
        "image_threshold_source": image.get("threshold_source"),
        "image_tp": counts.get("tp"),
        "image_fp": counts.get("fp"),
        "image_tn": counts.get("tn"),
        "image_fn": counts.get("fn"),
        "pixel_auroc": pixel.get("auroc"),
        "pixel_precision": pixel.get("precision"),
        "pixel_recall": pixel.get("recall"),
        "pixel_f1": pixel.get("f1"),
        "pixel_threshold": pixel.get("threshold"),
        "pixel_threshold_source": pixel.get("threshold_source"),
        "pixel_auroc_subsampled": report.get("pixel_auroc_subsampled"),
        "pro": pro.get("pro"),
        "pro_fpr_limit": pro.get("fpr_limit"),
        "pro_regions": pro.get("regions"),
        "eval_seconds": timings.get("eval_seconds"),
        "build_seconds": timings.get("build_seconds"),
        "train_images": report.get("train_images"),
        "validation_images": report.get("validation_image_count"),
        "memory_patches": report.get("memory_patches"),
    }


def write_metrics_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in COLUMNS})


def runtime_facts(device: str) -> dict:
    """Hardware and library versions for a report. No detection scores."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": _cpu_model() or platform.processor(),
        "torch": _torch_version(),
        "cuda_available": _cuda_available(),
        "device": device,
    }


def _dig(mapping: dict, *keys: str):
    current = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10g}"
    return value


def _torch_version() -> str:
    import torch

    return torch.__version__


def _cuda_available() -> bool:
    import torch

    return bool(torch.cuda.is_available())


def _cpu_model() -> str:
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return ""
    for line in text.splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return ""
