"""Build a nominal memory bank for one or more MVTec categories."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from data.layout import MVTEC_CATEGORIES, summarize_category
from data.visa import VISA_CATEGORIES, summarize_visa
from utils.config import load_config
from utils.seed import set_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--dataset",
        choices=("mvtec", "visa"),
        help="Override data.dataset. The matching root from the config is used.",
    )
    parser.add_argument(
        "--category",
        action="append",
        dest="categories",
        help="Repeat to select categories. Defaults to every category in the config.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Count local images and exit. Does not load weights or build a memory bank.",
    )
    return parser.parse_args(argv)


def categories_for(dataset: str) -> tuple[str, ...]:
    if dataset == "mvtec":
        return MVTEC_CATEGORIES
    if dataset == "visa":
        return VISA_CATEGORIES
    raise ValueError(f"Unknown dataset {dataset!r}.")


def apply_dataset_override(config, dataset: str | None):
    """Point ``config`` at MVTec or VisA without editing the file."""
    if dataset is None or dataset == config.data.dataset:
        return config
    if dataset == "visa":
        root = config.data.visa_root or config.data.root
    elif dataset == "mvtec":
        root = config.data.mvtec_root or config.data.root
    else:
        raise ValueError("dataset must be 'mvtec' or 'visa'.")
    return replace(config, data=replace(config.data, dataset=dataset, root=root))


def summarize_configured(config, category: str):
    if config.data.dataset == "visa":
        return summarize_visa(config.data.root, category, config.data.visa_split_csv)
    if config.data.dataset == "mvtec":
        return summarize_category(config.data.root, category)
    raise ValueError(f"Unknown dataset {config.data.dataset!r}.")


def selected_categories(config, requested: list[str] | None) -> tuple[str, ...]:
    """Categories to run.

    With no ``--category``, the list in the config is used. An explicit
    ``--category`` may name any category of the active dataset, including one
    that is not in that default list.
    """
    allowed = categories_for(config.data.dataset)
    names = config.data.categories if not requested else tuple(requested)
    unknown = [category for category in names if category not in allowed]
    if unknown:
        joined = ", ".join(allowed)
        raise ValueError(
            f"Categories {unknown} are not {config.data.dataset} categories. Supported: {joined}."
        )
    return names


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = apply_dataset_override(load_config(args.config), args.dataset)
    categories = selected_categories(config, args.categories)
    if args.check:
        for category in categories:
            summary = summarize_configured(config, category)
            print(summary.render(), flush=True)
        return 0

    set_seed(config.seed)
    from training.memory_bank import build_category_memory

    for category in categories:
        build_category_memory(config, category)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
