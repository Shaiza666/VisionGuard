"""Per-region overlap on masks small enough to check by hand."""

import numpy as np
import pytest

from evaluation.metrics import au_pro, label_regions


def test_diagonal_touching_pixels_are_one_region():
    labels, count = label_regions(np.array([[1, 0], [0, 1]]))
    assert count == 1
    assert labels[0, 0] == labels[1, 1]


def test_separated_pixels_are_two_regions():
    mask = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1]])
    _labels, count = label_regions(mask)
    assert count == 2


def test_perfect_localisation_scores_one():
    mask = np.array([[1, 1], [0, 0]])
    scores = np.array([[0.9, 0.8], [0.2, 0.1]], dtype=np.float64)
    result = au_pro([scores], [mask])
    assert result["regions"] == 1
    assert result["pro"] == pytest.approx(1.0)
    assert result["fpr_limit"] == pytest.approx(0.3)


def test_defect_scored_below_every_normal_pixel_scores_zero():
    mask = np.array([[1, 0], [0, 0]])
    scores = np.array([[0.1, 0.9], [0.2, 0.3]], dtype=np.float64)
    assert au_pro([scores], [mask])["pro"] == pytest.approx(0.0)


def test_half_of_one_region_before_the_fpr_limit():
    # One region of two pixels. Score 0.8 is inside the region and 0.2 is the
    # other defect pixel. A normal pixel at 0.5 sits between them, so only
    # half the region is covered on the whole FPR range below 0.3.
    # Integral of PRO 0.5 from FPR 0 to 0.3, divided by 0.3, is 0.5.
    mask = np.array([[1, 1, 0, 0]])
    scores = np.array([[0.8, 0.2, 0.5, 0.1]], dtype=np.float64)
    result = au_pro([scores], [mask], fpr_limit=0.3)
    assert result["regions"] == 1
    assert result["ok_pixels"] == 2
    assert result["pro"] == pytest.approx(0.5)


def test_two_regions_give_the_unweighted_mean():
    # Region A at (0, 0) scores 0.9. Region B at (2, 2) scores 0.05.
    # One normal pixel scores 0.4 and the other six normal pixels score 0.
    # Both regions are fully covered once FPR reaches 1/7, and PRO stays 1
    # after that. The normalised integral to 0.3 is 16/21.
    mask = np.zeros((3, 3), dtype=np.uint8)
    mask[0, 0] = 1
    mask[2, 2] = 1
    scores = np.zeros((3, 3), dtype=np.float64)
    scores[0, 0] = 0.9
    scores[0, 1] = 0.4
    scores[2, 2] = 0.05
    result = au_pro([scores], [mask])
    assert result["regions"] == 2
    assert result["ok_pixels"] == 7
    assert result["pro"] == pytest.approx(16 / 21)


def test_pro_requires_a_region_and_a_normal_pixel():
    with pytest.raises(ValueError, match="ground-truth region"):
        au_pro([np.zeros((2, 2))], [np.zeros((2, 2))])
    with pytest.raises(ValueError, match="normal pixel"):
        au_pro([np.ones((2, 2))], [np.ones((2, 2))])
