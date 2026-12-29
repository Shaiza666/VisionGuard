"""Deterministic holdout of defect-free training images."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def holdout_paths(paths: list[Path], ratio: float, seed: int) -> tuple[list[Path], list[Path]]:
    """Split paths into ``(fit, validation)``.

    ``ratio`` is the fraction kept out of the memory bank. The draw is
    seeded and the input is sorted by path first, so the same files and seed
    always produce the same split. Fewer than two images, or a ratio of 0,
    keeps every image in the fit set.
    """
    ordered = sorted((Path(path) for path in paths), key=lambda path: path.as_posix())
    if ratio < 0 or ratio >= 1:
        raise ValueError("validation_ratio must be in the interval [0, 1).")
    if ratio == 0 or len(ordered) < 2:
        return ordered, []
    count = int(round(len(ordered) * ratio))
    count = min(max(count, 1), len(ordered) - 1)
    rng = np.random.default_rng(seed)
    chosen = {int(index) for index in rng.choice(len(ordered), size=count, replace=False)}
    fit = [ordered[index] for index in range(len(ordered)) if index not in chosen]
    validation = [ordered[index] for index in range(len(ordered)) if index in chosen]
    return fit, validation
