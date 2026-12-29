"""Thresholds taken from held-out good images."""

from __future__ import annotations

import numpy as np


def threshold_above_reference(scores, percentile: float) -> tuple[float, float]:
    """Return ``(threshold, reference)`` from normal scores only.

    ``reference`` is the requested percentile of ``scores``. The threshold is
    the next floating-point value above that reference, so a later comparison
    of ``score >= threshold`` accepts every score at or below the reference.
    Percentile 100 is the maximum and percentile 0 is the minimum.
    """
    values = np.asarray(scores, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("No validation scores are available.")
    if not np.isfinite(values).all():
        raise ValueError("Validation scores must be finite.")
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise ValueError("percentile must be a number.")
    if not 0 <= float(percentile) <= 100:
        raise ValueError("percentile must be between 0 and 100.")
    if float(percentile) >= 100:
        reference = float(np.max(values))
    elif float(percentile) <= 0:
        reference = float(np.min(values))
    else:
        reference = float(np.percentile(values, float(percentile)))
    return float(np.nextafter(np.float64(reference), np.float64(np.inf))), reference
