"""Read a local VisA category from its 1-class split CSV.

VisA is not laid out like MVTec AD. The archive keeps images under
``<category>/Data/Images/Normal`` and ``<category>/Data/Images/Anomaly``,
and anomaly masks under ``<category>/Data/Masks/Anomaly``. The file
``split_csv/1cls.csv`` (columns ``object,split,label,image,mask``) says
which files are train or test. Normal rows leave the mask cell empty.

This reader turns those rows into the same ``Sample`` records the MVTec
scanner produces. It does not download VisA and it does not copy the
archive into MVTec folders.
"""

from __future__ import annotations

import csv
from pathlib import Path

from data.layout import CategorySummary, DatasetLayoutError, Sample


VISA_CATEGORIES = (
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
)
OFFICIAL_VISA_URL = "https://github.com/amazon-science/spot-diff"
VISA_REGISTRY_URL = "https://registry.opendata.aws/visa/"
_NORMAL_LABELS = {"normal", "good", "ok"}
_ANOMALY_LABELS = {"anomaly", "anomalous", "bad", "defective"}


def summarize_visa(root: Path, category: str, split_csv: str) -> CategorySummary:
    samples, train_anomaly = _samples_and_train_anomalies(root, category, split_csv)
    train = [sample for sample in samples if sample.defect_type == "train/good"]
    test_good = [sample for sample in samples if sample.label == 0 and sample.defect_type != "train/good"]
    test_anomaly = [sample for sample in samples if sample.label == 1]
    counts: dict[str, int] = {}
    missing = 0
    for sample in test_anomaly:
        counts[sample.defect_type] = counts.get(sample.defect_type, 0) + 1
        if sample.mask_path is None or not sample.mask_path.is_file():
            missing += 1
    return CategorySummary(
        category=category,
        train_good=len(train),
        test_good=len(test_good),
        test_anomaly=len(test_anomaly),
        defect_types=counts,
        missing_masks=missing,
        train_anomaly=train_anomaly,
    )


def visa_samples(root: Path, category: str, split: str, split_csv: str) -> list[Sample]:
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'.")
    samples, _train_anomaly = _samples_and_train_anomalies(root, category, split_csv)
    if split == "train":
        return [sample for sample in samples if sample.defect_type == "train/good"]
    return [sample for sample in samples if sample.defect_type != "train/good"]


def _samples_and_train_anomalies(
    root: Path, category: str, split_csv: str
) -> tuple[list[Sample], int]:
    validate_visa_category(category)
    table = _read_split_csv(_csv_path(root, split_csv))
    rows = [row for row in table if row["object"] == category]
    if not rows:
        raise DatasetLayoutError(
            f"No rows for category {category!r} in {_csv_path(root, split_csv)}."
        )
    defects = _defect_names(root, category)
    samples: list[Sample] = []
    train_anomaly = 0
    missing_files: list[str] = []
    for row in rows:
        image_path = _resolve_relative(root, row["image"])
        if image_path is None:
            raise DatasetLayoutError(
                f"VisA row for {category!r} has an empty image path in {_csv_path(root, split_csv)}."
            )
        if not image_path.is_file():
            missing_files.append(row["image"])
            continue
        label_name = row["label"]
        if label_name in _NORMAL_LABELS:
            label = 0
        elif label_name in _ANOMALY_LABELS:
            label = 1
        else:
            raise DatasetLayoutError(
                f"VisA label {label_name!r} is neither normal nor anomaly ({row['image']})."
            )
        if row["split"] not in ("train", "test"):
            raise DatasetLayoutError(
                f"VisA split {row['split']!r} is not 'train' or 'test' ({row['image']})."
            )
        mask_path = _resolve_relative(root, row["mask"]) if row["mask"] else None
        if row["split"] == "train" and label == 1:
            train_anomaly += 1
            continue
        if row["split"] == "train":
            samples.append(
                Sample(path=image_path, defect_type="train/good", label=0, mask_path=None)
            )
            continue
        if label == 0:
            samples.append(Sample(path=image_path, defect_type="good", label=0, mask_path=None))
            continue
        defect = defects.get(row["image"]) or defects.get(image_path.name) or "anomaly"
        samples.append(
            Sample(path=image_path, defect_type=defect, label=1, mask_path=mask_path)
        )
    if missing_files:
        preview = missing_files[0]
        raise DatasetLayoutError(
            f"{len(missing_files)} VisA image(s) listed for {category!r} are not on disk. "
            f"First missing path: {preview}. VisionGuard does not download VisA.\n"
            f"See {OFFICIAL_VISA_URL} and confirm the license at {VISA_REGISTRY_URL}."
        )
    samples.sort(key=lambda sample: sample.path.as_posix())
    train = [sample for sample in samples if sample.defect_type == "train/good"]
    test = [sample for sample in samples if sample.defect_type != "train/good"]
    if not train:
        raise DatasetLayoutError(f"No normal training images for VisA category {category!r}.")
    if not any(sample.label == 0 for sample in test):
        raise DatasetLayoutError(f"No normal test images for VisA category {category!r}.")
    if not any(sample.label == 1 for sample in test):
        raise DatasetLayoutError(f"No anomalous test images for VisA category {category!r}.")
    return samples, train_anomaly


def validate_visa_category(category: str) -> None:
    if category not in VISA_CATEGORIES:
        allowed = ", ".join(VISA_CATEGORIES)
        raise ValueError(f"Category {category!r} is not a VisA category. Supported: {allowed}.")


def _csv_path(root: Path, split_csv: str) -> Path:
    path = Path(split_csv)
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise DatasetLayoutError(
            f"Could not find the VisA split CSV: {path}\n"
            "VisionGuard does not download datasets.\n"
            f"The 1-class split used by Zou et al. is split_csv/1cls.csv in the archive "
            f"described at {OFFICIAL_VISA_URL}.\n"
            f"Confirm the current license at {VISA_REGISTRY_URL} before downloading. "
            "The registry text has described VisA as CC BY 4.0; check that text rather than "
            "relying on this message."
        )
    return path


def _read_split_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise DatasetLayoutError(f"{path} has no header row.")
        lookup = {name.strip().lower(): name for name in reader.fieldnames}
        columns = {
            "object": _column(path, lookup, "object", "category", "class"),
            "split": _column(path, lookup, "split", "set"),
            "label": _column(path, lookup, "label"),
            "image": _column(path, lookup, "image", "image_path", "img"),
            "mask": _column(path, lookup, "mask", "mask_path"),
        }
        rows = []
        for raw in reader:
            item = {role: (raw.get(source) or "").strip() for role, source in columns.items()}
            if not item["object"] and not item["image"]:
                continue
            rows.append(item)
        return rows


def _column(path: Path, lookup: dict[str, str], *aliases: str) -> str:
    for alias in aliases:
        if alias in lookup:
            return lookup[alias]
    joined = ", ".join(aliases)
    raise DatasetLayoutError(f"{path} is missing a column. Expected one of: {joined}.")


def _resolve_relative(root: Path, value: str) -> Path | None:
    text = value.strip().replace("\\", "/").lstrip("/")
    if not text:
        return None
    return root / text


def _defect_names(root: Path, category: str) -> dict[str, str]:
    """Optional ``image_anno.csv`` map from image path or file name to a defect name.

    The 1-class split itself has no defect folder. When this file is absent,
    every anomalous test image is reported as defect type ``anomaly``.
    """
    path = root / category / "image_anno.csv"
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return {}
        lookup = {name.strip().lower(): name for name in reader.fieldnames}
        if "image" not in lookup or "label" not in lookup:
            return {}
        names: dict[str, str] = {}
        for raw in reader:
            image = (raw.get(lookup["image"]) or "").strip().replace("\\", "/").lstrip("/")
            label = (raw.get(lookup["label"]) or "").strip()
            if not image or not label or label.lower() in _NORMAL_LABELS:
                continue
            names[image] = label
            names[Path(image).name] = label
        return names
