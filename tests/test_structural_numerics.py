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

def _first_significant(direction: np.ndarray, threshold: float = 1e-6) -> float:
    """The component the sign convention keys on: first above a relative cut."""
    magnitudes = np.abs(direction)
    peak = magnitudes.max() or 1.0
    return float(direction[np.argmax(magnitudes > threshold * peak)])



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


def test_null_direction_sign_is_canonical() -> None:
    """Singular-vector signs must not depend on the BLAS implementation.

    An SVD fixes singular vectors only up to sign, and LAPACK's choice differs
    between macOS Accelerate and OpenBLAS. This surfaced as a CI failure where
    the same degeneracy reported '+0.707*k_a -0.707*k_b' locally and
    '-0.707*k_a +0.707*k_b' on Linux -- identical physics, different string.
    """
    # Act
    report = analyze_model(_sum_only_model, np.array([1.0, 2.0]), ("k_a", "k_b"))
    direction = report.degenerate_directions[0]

    # Assert -- first significant component positive
    assert _first_significant(direction) > 0.0
    assert report.describe_direction(direction) == "+0.707*k_a -0.707*k_b"


def test_canonical_sign_holds_for_every_reported_direction() -> None:
    """The convention applies to all null directions, not just the first."""
    # Arrange -- three parameters, only one combination constrained
    times = np.linspace(0.0, 1.0, 40)

    def one_combination(params: np.ndarray) -> np.ndarray:
        return np.exp(-(params[0] + params[1] + params[2]) * times)

    # Act
    report = analyze_model(
        one_combination, np.array([1.0, 1.0, 1.0]), ("k_a", "k_b", "k_c")
    )

    # Assert
    assert report.rank == 1
    assert len(report.degenerate_directions) == 2
    for direction in report.degenerate_directions:
        assert _first_significant(direction) > 0.0


def test_canonicalisation_is_invariant_to_input_sign() -> None:
    """The property that was broken, tested independently of the local BLAS.

    A platform's LAPACK may hand back v or -v. Canonicalisation must map both to
    the same output, including for antisymmetric directions whose components are
    equal in magnitude -- the case where "largest magnitude" is ill-defined and
    the first attempt at this function failed on Linux CI.
    """
    # Arrange
    from cry4a.structural import _canonical_signs

    cases = [
        np.array([[0.7071067811865476, -0.7071067811865475]]),   # near-tie, as LAPACK returns it
        np.array([[-0.7071067811865475, 0.7071067811865476]]),   # the other platform's sign
        np.array([[0.0, 1.0]]),
        np.array([[1e-18, -1.0]]),                                # negligible leading component
        np.array([[0.577, 0.577, -0.577]]),
    ]

    # Act / Assert
    for vectors in cases:
        forward = _canonical_signs(vectors.copy())
        flipped = _canonical_signs(-vectors.copy())
        assert forward == pytest.approx(flipped, abs=1e-15), (
            f"sign canonicalisation not invariant for {vectors}"
        )


def test_canonicalisation_picks_the_first_significant_component() -> None:
    """A negligible leading component must not decide the sign."""
    # Arrange
    from cry4a.structural import _canonical_signs

    # Act -- the 1e-18 entry is below threshold, so the -1.0 entry decides
    result = _canonical_signs(np.array([[1e-18, -1.0]]))

    # Assert
    assert result[0, 1] > 0.0
