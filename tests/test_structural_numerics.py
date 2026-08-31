"""Numerical reliability of the sensitivity-rank engine.

A structural-identifiability tool is only as trustworthy as its finite
differences. These tests pin the failure mode that motivated RELATIVE_STEP:

An exactly degenerate model has identical Jacobian columns. When the degenerate
parameters have unequal magnitudes the relative step gives them unequal absolute
steps, so those columns differ at O(h^2) rather than cancelling exactly. That
truncation floor competes directly with DEGENERACY_TOLERANCE, and if the floor
sits above the tolerance the model is reported as identifiable -- a false
negative on the one thing the engine is for.
"""

from __future__ import annotations

import numpy as np
import pytest

from cry4a.structural import (
    DEGENERACY_TOLERANCE,
    RELATIVE_STEP,
    analyze_model,
)

_TIMES = np.linspace(0.0, 1.0, 50)


def _sum_only_model(params: np.ndarray) -> np.ndarray:
    """Depends on the two parameters only through their sum: exactly degenerate."""
    return np.exp(-(params[0] + params[1]) * _TIMES)


def test_exact_degeneracy_is_detected_with_unequal_parameter_magnitudes() -> None:
    """The regression case: unequal magnitudes must not hide a real degeneracy."""
    # Act
    report = analyze_model(_sum_only_model, np.array([1.0, 2.0]), ("k_a", "k_b"))

    # Assert
    assert report.rank == 1
    assert report.is_degenerate
    assert report.singular_value_ratios[1] < DEGENERACY_TOLERANCE


@pytest.mark.parametrize("second", [2.0, 7.0, 13.0, 250.0])
def test_detection_is_robust_across_magnitude_ratios(second: float) -> None:
    """Degeneracy detection must not depend on how the parameters are scaled."""
    # Act
    report = analyze_model(_sum_only_model, np.array([1.0, second]), ("k_a", "k_b"))

    # Assert
    assert report.rank == 1, f"missed degeneracy at ratio 1:{second}"


def test_equal_magnitudes_degenerate_by_exact_cancellation() -> None:
    """With equal steps the columns cancel bitwise, far below any tolerance."""
    # Act
    report = analyze_model(_sum_only_model, np.array([2.0, 2.0]), ("k_a", "k_b"))

    # Assert
    assert report.rank == 1
    assert report.singular_value_ratios[1] < 1e-14


def test_step_size_floor_is_documented_and_respected() -> None:
    """Too large a step raises the truncation floor above the tolerance.

    This is the defect that set the default: at rel_step = 1e-4 the floor is
    ~6e-10, above DEGENERACY_TOLERANCE, so the degeneracy is missed. Kept as a
    test so the default cannot be raised back without the failure resurfacing.
    """
    # Act
    too_coarse = analyze_model(
        _sum_only_model, np.array([1.0, 2.0]), ("k_a", "k_b"), rel_step=1e-4
    )
    shipped = analyze_model(
        _sum_only_model, np.array([1.0, 2.0]), ("k_a", "k_b"), rel_step=RELATIVE_STEP
    )

    # Assert
    assert too_coarse.rank == 2, "the historical defect should still reproduce"
    assert shipped.rank == 1
    assert RELATIVE_STEP <= 1e-5


def test_a_genuinely_identifiable_model_is_not_called_degenerate() -> None:
    """The tighter step must not manufacture false positives."""
    # Arrange
    def two_rates(params: np.ndarray) -> np.ndarray:
        return params[0] * np.exp(-params[1] * _TIMES)

    # Act
    report = analyze_model(two_rates, np.array([2.0, 3.0]), ("A", "k"))

    # Assert
    assert report.rank == 2
    assert not report.is_degenerate
