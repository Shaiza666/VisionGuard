"""Evaluate one saved memory bank on the local MVTec test split."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from data.dataset import collate_test_batch, open_anomaly_dataset
from data.transforms import build_image_transform
from evaluation.export import flat_metrics, runtime_facts, write_metrics_csv
from evaluation.metrics import auroc, au_pro, decision_summary, stratified_subsample
from evaluation.threshold import threshold_above_reference
from inference.predict import load_detector, tensor_to_uint8
from training.log import RunLog
from utils.config import ProjectConfig, config_to_dict
from visualization.heatmap import heatmap_image, overlay_anomaly


DISCLAIMER = (
    "These numbers were measured by this local run. They are not published "
    "PatchCore results and they are not calibrated probabilities."
)


def evaluate_category(config: ProjectConfig, category: str) -> dict:
    started = time.perf_counter()
    detector, metadata = load_detector(config, category)
    transform = build_image_transform(
        config.data.image_size, config.data.mean, config.data.std
    )
    dataset = open_anomaly_dataset(config, category, "test", transform)
    loader = DataLoader(
        dataset,
        batch_size=config.runtime.batch_size,
        shuffle=False,
        num_workers=config.runtime.num_workers,
        pin_memory=False,
        collate_fn=collate_test_batch,
    )
    image_labels: list[int] = []
    image_scores: list[float] = []
    pixel_labels: list[np.ndarray] = []
    pixel_scores: list[np.ndarray] = []
    anomaly_maps: list[np.ndarray] = []
    ground_truth_masks: list[np.ndarray] = []
    by_defect: dict[str, list[float]] = defaultdict(list)
    defect_names: list[str] = []
    saved = 0
    figure_dir = config.output.directory / "figures" / category
    log = RunLog(config.output.directory / "logs", category, "evaluation")
    seen = 0
    operating = _operating_point(config, detector, transform, metadata, log)

    for batch in loader:
        predictions = detector.score_batch(batch["image"])
        labels = batch["label"].tolist()
        masks = batch["mask"]
        for index, prediction in enumerate(predictions):
            label = int(labels[index])
            image_labels.append(label)
            image_scores.append(prediction.image_score)
            by_defect[batch["defect_type"][index]].append(prediction.image_score)
            defect_names.append(batch["defect_type"][index])
            mask = masks[index, 0].numpy()
            pixel_labels.append(mask.astype(np.uint8).reshape(-1))
            pixel_scores.append(prediction.anomaly_map.reshape(-1))
            anomaly_maps.append(np.asarray(prediction.anomaly_map, dtype=np.float64))
            ground_truth_masks.append(mask)
            if saved < config.evaluation.save_examples:
                _save_example(
                    figure_dir,
                    seen,
                    batch["image"][index],
                    prediction.anomaly_map,
                    config.data.mean,
                    config.data.std,
                    batch["defect_type"][index],
                    prediction.image_score,
                )
                saved += 1
            seen += 1
            if seen % 10 == 0 or seen == len(dataset):
                message = f"[{category}] scored {seen}/{len(dataset)} test images"
                print(message, flush=True)
                log.write(message)

    label_array = np.asarray(image_labels, dtype=np.int64)
    score_array = np.asarray(image_scores, dtype=np.float64)
    flat_labels = np.concatenate(pixel_labels)
    flat_scores = np.concatenate(pixel_scores)
    sampled_labels, sampled_scores, subsampled = stratified_subsample(
        flat_labels, flat_scores, config.evaluation.max_pixels, config.seed
    )
    image_metrics = _summarise(
        label_array,
        score_array,
        operating,
        operating["image_threshold"],
        operating["image_note"],
        operating["image_reference"],
    )
    pixel_metrics = _summarise(
        sampled_labels,
        sampled_scores,
        operating,
        operating["pixel_threshold"],
        operating["pixel_note"],
        operating["pixel_reference"],
    )
    report = {
        "project": "VisionGuard",
        "category": category,
        "disclaimer": DISCLAIMER,
        "test_images": int(label_array.size),
        "test_anomalies": int(np.sum(label_array == 1)),
        "test_good": int(np.sum(label_array == 0)),
        "image_metrics": image_metrics,
        "pixel_metrics": pixel_metrics,
        "pixel_auroc_subsampled": subsampled,
        "pixel_count_used": int(sampled_labels.size),
        "pro": _pro_summary(anomaly_maps, ground_truth_masks, config.evaluation.pro_fpr_limit),
        "pro_note": (
            "pro.pro is the area under the per-region overlap curve from FPR 0 to "
            "pro.fpr_limit, divided by that limit. Regions are 8-connected components "
            "of the ground-truth mask and contribute equally. Good test images are "
            "included. This does not use the pixel-AUROC subsample."
        ),
        "pixel_metrics_note": (
            "Pixel metrics use the upsampled anomaly map and the resized ground-truth mask. "
            "If pixel_auroc_subsampled is true, pixel metrics were computed on a stratified "
            "subset and are not a full-resolution measurement."
        ),
        "threshold_policy": operating["policy"],
        "per_defect": _per_defect(defect_names, label_array, score_array, operating),
        "memory_patches": int(metadata["patches_after_coreset"]),
        "image_size": int(metadata["image_size"]),
        "backbone": metadata["backbone"],
        "weights": metadata["weights"],
        "coreset_ratio": metadata.get("coreset_ratio"),
        "seed": config.seed,
        "train_images": metadata.get("train_images"),
        "validation_image_count": len(metadata.get("validation_images") or []),
        "dataset": config.data.dataset,
        "mean_image_score_by_defect": {
            name: float(np.mean(values)) for name, values in sorted(by_defect.items())
        },
        "heatmap_smooth_sigma": config.scoring.heatmap_smooth_sigma,
        "score_neighbors": config.scoring.score_neighbors,
        "example_figures": saved,
        "figure_note": (
            "PNG heatmaps and overlays are min-max colored per image for display. "
            "The accompanying JSON stores the raw image score."
        ),
        "timings": {
            "eval_seconds": round(time.perf_counter() - started, 4),
            "build_seconds": metadata.get("build_seconds"),
        },
        "config": config_to_dict(config),
        "environment": runtime_facts(str(detector.device)),
    }
    destination = config.output.directory / "evaluation"
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / f"{category}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_path = destination / f"{category}.csv"
    write_metrics_csv([flat_metrics(report)], csv_path)
    print(json.dumps(report, indent=2), flush=True)
    print(f"[{category}] wrote {report_path}", flush=True)
    print(f"[{category}] wrote {csv_path}", flush=True)
    log.write(f"[{category}] wrote {report_path}")
    log.write(f"[{category}] wrote {csv_path}")
    return report


def _operating_point(config, detector, transform, metadata: dict, log) -> dict:
    """Choose the cutoff used for precision, recall, F1, and the confusion matrix."""
    percentile = config.evaluation.validation_percentile
    if config.evaluation.image_threshold is not None:
        note = (
            "The threshold comes from evaluation.image_threshold in the config. "
            "The same number is applied to image scores and to pixel scores."
        )
        return {
            "mode": "numeric",
            "policy": "configured_threshold",
            "image_threshold": float(config.evaluation.image_threshold),
            "pixel_threshold": float(config.evaluation.image_threshold),
            "image_note": note,
            "pixel_note": note,
            "image_reference": None,
            "pixel_reference": None,
            "validation_images": 0,
        }
    if config.evaluation.threshold_policy == "oracle_f1_on_test":
        note = (
            "The threshold maximizes F1 on the same labels used for the report. "
            "It is an optimistic oracle summary, not a threshold chosen on held-out data."
        )
        return {
            "mode": "oracle",
            "policy": "oracle_f1_on_test",
            "image_threshold": None,
            "pixel_threshold": None,
            "image_note": note,
            "pixel_note": note,
            "image_reference": None,
            "pixel_reference": None,
            "validation_images": 0,
        }
    relative_paths = list(metadata.get("validation_images") or [])
    if not relative_paths:
        return {
            "mode": "missing",
            "policy": "validation_max",
            "image_threshold": None,
            "pixel_threshold": None,
            "image_note": _MISSING_HOLDOUT,
            "pixel_note": _MISSING_HOLDOUT,
            "image_reference": None,
            "pixel_reference": None,
            "validation_images": 0,
        }
    image_scores, pixel_scores = _score_validation(
        detector, transform, config.data.root, relative_paths
    )
    image_threshold, image_reference = threshold_above_reference(image_scores, percentile)
    pixel_threshold, pixel_reference = threshold_above_reference(pixel_scores, percentile)
    count = len(relative_paths)
    message = (
        f"[{metadata.get('category')}] validation threshold from {count} held-out good images, "
        f"percentile {percentile:g}, image reference {image_reference:.6f}, "
        f"pixel reference {pixel_reference:.6f}."
    )
    print(message, flush=True)
    log.write(message)
    image_note = (
        f"The threshold is the next floating-point value above the {percentile:g}th percentile "
        f"of image scores on {count} good images held out of the memory bank. "
        "Those images were not used to build the bank and were not taken from the test split."
    )
    pixel_note = (
        f"The threshold is the next floating-point value above the {percentile:g}th percentile "
        "of pixel scores on the same held-out good images."
    )
    return {
        "mode": "numeric",
        "policy": "validation_max",
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "image_note": image_note,
        "pixel_note": pixel_note,
        "image_reference": image_reference,
        "pixel_reference": pixel_reference,
        "validation_images": count,
        "percentile": percentile,
    }


def _score_validation(detector, transform, root: Path, relative_paths: list[str]):
    image_scores = []
    pixels = []
    for relative in relative_paths:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(
                "A validation image recorded in the memory bank is missing: "
                f"{path}. Rebuild the bank or restore that file."
            )
        with Image.open(path) as image:
            tensor = transform(image.convert("RGB")).unsqueeze(0)
        prediction = detector.score_batch(tensor)[0]
        image_scores.append(prediction.image_score)
        pixels.append(np.asarray(prediction.anomaly_map, dtype=np.float64).ravel())
    return np.asarray(image_scores, dtype=np.float64), np.concatenate(pixels)


def _summarise(labels, scores, operating: dict, threshold, note: str, reference):
    if operating["mode"] == "oracle":
        summary = decision_summary(labels, scores, None)
        summary["threshold_note"] = note
        summary["threshold_reference"] = None
        return summary
    if operating["mode"] == "missing":
        return _without_threshold(labels, scores, note)
    summary = decision_summary(labels, scores, threshold)
    summary["threshold_source"] = "validation_good_holdout" if operating["policy"] == "validation_max" else "configured_threshold"
    summary["threshold_note"] = note
    summary["threshold_reference"] = reference
    summary["validation_images"] = operating["validation_images"]
    if operating["policy"] == "validation_max":
        summary["validation_percentile"] = operating["percentile"]
    return summary


def _without_threshold(labels, scores, note: str) -> dict:
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positive = int(np.sum(labels == 1)) if labels.size else 0
    negative = int(np.sum(labels == 0)) if labels.size else 0
    if positive == 0 or negative == 0:
        return decision_summary(labels, scores)
    return {
        "auroc": auroc(labels, scores),
        "precision": None,
        "recall": None,
        "f1": None,
        "threshold": None,
        "threshold_source": "validation_holdout_missing",
        "threshold_note": note,
        "threshold_reference": None,
        "confusion_matrix": None,
        "unavailable_reason": (
            "Precision, recall, F1, and the confusion matrix were not computed because "
            "this memory bank has no held-out good images. Image and pixel AUROC do not "
            "use a threshold. Rebuild with evaluation.validation_ratio greater than 0, "
            "or set evaluation.threshold_policy to oracle_f1_on_test to label an optimistic cutoff."
        ),
    }


_MISSING_HOLDOUT = (
    "No held-out good training images are recorded for this memory bank. "
    "Precision, recall, F1, and the confusion matrix are left empty instead of "
    "being fit on the test split."
)


def _pro_summary(anomaly_maps, ground_truth_masks, fpr_limit: float) -> dict:
    try:
        summary = au_pro(anomaly_maps, ground_truth_masks, fpr_limit)
    except ValueError as exc:
        return {
            "pro": None,
            "fpr_limit": float(fpr_limit),
            "regions": None,
            "ok_pixels": None,
            "connectivity": 8,
            "normalization": "trapezoid_integral_divided_by_fpr_limit",
            "unavailable_reason": str(exc),
        }
    summary["unavailable_reason"] = None
    return summary


def _per_defect(defect_names: list[str], labels: np.ndarray, scores: np.ndarray, operating: dict) -> dict:
    """Compare each defect folder with the normal test images.

    A defect folder contains only anomalous images, so AUROC inside that folder
    alone is impossible. The comparison below uses the category's normal test
    images as the negative class.
    """
    names = np.asarray(defect_names)
    good = labels == 0
    if int(np.sum(good)) == 0:
        return {
            "unavailable_reason": "No normal test images were available, so per-defect metrics cannot be calculated."
        }
    results = {}
    for name in sorted(set(names.tolist())):
        if name == "good":
            continue
        chosen = names == name
        subset_labels = np.concatenate([np.zeros(int(np.sum(good)), dtype=np.int64), np.ones(int(np.sum(chosen)), dtype=np.int64)])
        subset_scores = np.concatenate([scores[good], scores[chosen]])
        summary = _summarise(
            subset_labels,
            subset_scores,
            operating,
            operating["image_threshold"],
            operating["image_note"],
            operating["image_reference"],
        )
        summary["images"] = int(np.sum(chosen))
        results[name] = summary
    return results


def _save_example(folder, index, image, anomaly_map, mean, std, defect_type, score) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rgb = tensor_to_uint8(image, mean, std)
    overlay, raw_min, raw_max = overlay_anomaly(rgb, anomaly_map)
    heat = heatmap_image(anomaly_map)
    stem = f"{index:03d}_{defect_type}"
    Image.fromarray(rgb).save(folder / f"{stem}_image.png")
    heat.save(folder / f"{stem}_heatmap.png")
    overlay.save(folder / f"{stem}_overlay.png")
    (folder / f"{stem}.json").write_text(
        json.dumps(
            {
                "defect_type": defect_type,
                "image_score": score,
                "map_min": raw_min,
                "map_max": raw_max,
                "display": "Overlay colors are min-max normalized for this image only.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
