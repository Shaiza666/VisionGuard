"""Compare backbones and coreset ratios on one or more categories.

Each cell builds its own memory bank and evaluates it. The seed is reset
before every cell. Results are written as CSV and JSON. A cell that cannot
run is recorded with status "error" and does not invent a score.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from evaluation.export import flat_metrics, runtime_facts, write_metrics_csv
from train import apply_dataset_override, selected_categories
from utils.config import load_config
from utils.device import resolve_device
from utils.seed import set_seed


BACKBONES = ("resnet18", "wide_resnet50_2")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", choices=("mvtec", "visa"))
    parser.add_argument("--category", action="append", dest="categories")
    parser.add_argument("--backbone", action="append", dest="backbones")
    parser.add_argument("--coreset-ratio", action="append", dest="coreset_ratios", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", default="reports/comparisons")
    return parser.parse_args(argv)


def run_grid(config, categories, backbones, ratios, output: Path) -> list[dict]:
    """Run every combination and return the flat rows, also written under ``output``."""
    rows = []
    for backbone in backbones:
        if backbone not in BACKBONES:
            raise ValueError(f"Unknown backbone {backbone!r}.")
        for ratio in ratios:
            if not 0 < float(ratio) <= 1:
                raise ValueError(f"coreset ratio {ratio} must be in (0, 1].")
            for category in categories:
                rows.append(_one_cell(config, category, backbone, float(ratio), output))
                _write_summary(output, rows, config)
    return rows


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = apply_dataset_override(load_config(args.config), args.dataset)
    if args.seed is not None:
        config = replace(config, seed=args.seed)
    categories = selected_categories(config, args.categories)
    backbones = tuple(args.backbones or (config.model.backbone,))
    ratios = tuple(args.coreset_ratios or (config.memory.coreset_ratio,))
    output = Path(args.output)
    if not output.is_absolute():
        from utils.config import project_root

        output = project_root() / output
    rows = run_grid(config, categories, backbones, ratios, output)
    failed = [row for row in rows if row.get("status") != "ok"]
    print(f"wrote {output / 'results.csv'}", flush=True)
    return 1 if failed else 0


def _one_cell(config, category: str, backbone: str, ratio: float, output: Path) -> dict:
    from evaluation.run import evaluate_category
    from training.memory_bank import build_category_memory

    run_dir = output / "runs" / f"{backbone}__coreset_{_slug(ratio)}__{category}"
    variant = replace(
        config,
        model=replace(config.model, backbone=backbone),
        memory=replace(config.memory, coreset_ratio=ratio),
        data=replace(config.data, categories=(category,)),
        output=replace(config.output, directory=run_dir),
    )
    set_seed(variant.seed)
    try:
        build_category_memory(variant, category)
        report = evaluate_category(variant, category)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        return {
            "status": "error",
            "error": str(exc),
            "category": category,
            "dataset": variant.data.dataset,
            "backbone": backbone,
            "weights": variant.model.weights,
            "coreset_ratio": ratio,
            "seed": variant.seed,
            "image_auroc": None,
            "pixel_auroc": None,
            "pro": None,
            "image_f1": None,
        }
    row = flat_metrics(report)
    row["status"] = "ok"
    row["error"] = ""
    return row


def _write_summary(output: Path, rows: list[dict], config) -> None:
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "project": "VisionGuard",
        "kind": "comparison",
        "seed": config.seed,
        "environment": runtime_facts(str(resolve_device(config.runtime.device))),
        "runs": rows,
        "note": (
            "Each row is one local run. status error means that cell did not produce a score. "
            "AUROC does not use a threshold. F1 uses the threshold policy in that cell's config."
        ),
    }
    (output / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_metrics_csv(rows, output / "results.csv")


def _slug(ratio: float) -> str:
    return f"{ratio:.6g}".replace(".", "p")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
