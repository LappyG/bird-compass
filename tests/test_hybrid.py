"""Tests for the hybrid radical-pair / magnetite mechanism class (M5).

Mechanism source: P. J. Hore, "A hybrid compass mechanism combining radical
pairs and magnetite crystals", PNAS 123(8) e2524093123 (19 Feb 2026),
https://doi.org/10.1073/pnas.2524093123

The physics implemented here is the dipolar field of a single-domain particle
whose moment tracks the ambient field. Hore's quoted 3-6 mT range at the radical
pair is reproduced by the exact dipole magnitude B0*sqrt(1 + 3 cos^2 theta),
which spans a factor of two between perpendicular and parallel geometry.

NOTE: the qualitative signatures are tested; no attempt is made to reproduce
figures from the paper quantitatively. See README.md for the data contract.
"""

from __future__ import annotations

import numpy as np
import pytest

from cry4a.hybrid import (
    HybridAmplification,
    amplification_factor,
    dipolar_field,
    local_field,
)
from cry4a.mechanisms import State, build_mechanism
from cry4a.observables import (
    compass_contrast_vs_applied_field,
    singlet_yield_vs_orientation,
)
from cry4a.spin import B_EARTH


# ---------------------------------------------------------------------------
# Dipolar amplification physics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "theta,expected_ratio",
    [(0.0, 2.0), (np.pi / 2, 1.0), (np.pi, 2.0)],
)
def test_dipole_magnitude_matches_closed_form(theta: float, expected_ratio: float) -> None:
    """|B_dip| = B0 sqrt(1 + 3cos^2 theta): 2*B0 axial, B0 equatorial."""
    # Arrange
    b0 = 3.0e-3

    # Act
    magnitude = np.linalg.norm(dipolar_field(b0, theta))

    # Assert
    assert magnitude == pytest.approx(b0 * expected_ratio, rel=1e-12)


def test_dipole_magnitude_closed_form_over_full_sweep() -> None:
    """The vector construction must agree with sqrt(1 + 3cos^2 theta) everywhere."""
    # Arrange
    b0 = 3.0e-3
    thetas = np.linspace(0.0, np.pi, 37)

    # Act
    numeric = np.array([np.linalg.norm(dipolar_field(b0, t)) for t in thetas])
    analytic = b0 * np.sqrt(1.0 + 3.0 * np.cos(thetas) ** 2)

    # Assert
    assert np.abs(numeric - analytic).max() < 1e-15


def test_amplification_spans_hore_range() -> None:
    """B0 = 3 mT reproduces the paper's 3-6 mT window, i.e. 60-120x geomagnetic."""
    # Arrange
    amplification = HybridAmplification(b0_T=3.0e-3)

    # Act
    factors = [
        amplification_factor(amplification, theta, B_EARTH)
        for theta in (np.pi / 2, 0.0)
    ]

    # Assert
    assert factors[0] == pytest.approx(60.0, rel=0.02)
    assert factors[1] == pytest.approx(120.0, rel=0.02)


def test_local_field_reduces_to_applied_when_particle_absent() -> None:
    """B0 -> 0 must recover the bare applied field: M5 is nested inside the standard model."""
    # Arrange
    amplification = HybridAmplification(b0_T=0.0)
    applied = 50e-6

    # Act
    magnitude, direction = local_field(amplification, theta_rad=0.7, applied_T=applied)

    # Assert
    assert magnitude == pytest.approx(applied, rel=1e-12)
    assert direction == pytest.approx((np.sin(0.7), 0.0, np.cos(0.7)), abs=1e-12)


def test_local_field_is_orientation_dependent_in_magnitude() -> None:
    """The compass signal lives in the field MAGNITUDE, not its direction.

    This is the qualitative departure from the standard model, where directional
    information enters only through anisotropic hyperfine coupling.
    """
    # Arrange
    amplification = HybridAmplification(b0_T=3.0e-3)

    # Act
    axial, _ = local_field(amplification, theta_rad=0.0, applied_T=B_EARTH)
    equatorial, _ = local_field(amplification, theta_rad=np.pi / 2, applied_T=B_EARTH)

    # Assert
    assert axial / equatorial == pytest.approx(2.0, rel=0.05)


# ---------------------------------------------------------------------------
# M5 as a mechanism class
# ---------------------------------------------------------------------------


def test_m5_builds_and_carries_amplification() -> None:
    """M5 is a frozen mechanism class with a magnetite amplification stage."""
    # Arrange / Act
    config = build_mechanism("M5")

    # Assert
    assert config.name == "M5"
    assert config.amplification is not None
    assert config.amplification.b0_T > 0.0


def test_m5_shares_kinetics_with_m3() -> None:
    """M5 differs from M3 only in the field stage, isolating the mechanism difference."""
    # Arrange / Act
    m3, m5 = build_mechanism("M3"), build_mechanism("M5")

    # Assert
    assert m5.states == m3.states
    assert m5.rates == m3.rates
    assert m3.amplification is None


def test_m5_observables_are_finite() -> None:
    """Every M5 observable must be finite over the default window."""
    # Arrange
    from cry4a.simulate import run_simulation

    config = build_mechanism("M5")

    # Act
    result = run_simulation(config)

    # Assert
    for state in config.states:
        assert np.all(np.isfinite(result["populations"][state]))
    assert np.all(np.isfinite(result["singlet_yield_vs_field"]))
    assert np.isfinite(result["magnetic_field_effect"])


_SWEEP_T = np.linspace(1.0e-3, 10.0e-3, 46)
"""Applied-field window over which Hore contrasts the two mechanisms."""


def _sharpness(contrast: np.ndarray) -> float:
    """Peak-to-median ratio: how localized the applied-field response is."""
    return float(np.abs(contrast).max() / np.median(np.abs(contrast)))


def test_hybrid_contrast_is_sharply_peaked_near_the_dipolar_scale() -> None:
    """Hore's discriminator: the hybrid predicts a localized feature near B0.

    At theta = 90 deg the dipolar field opposes the applied field, so the total
    cancels at B_app = B0 while the axial pair sits at B_app + 2*B0. That
    cancellation produces a sharp, sign-changing feature centred on B0.
    """
    # Arrange
    config = build_mechanism("M5")

    # Act
    contrast = compass_contrast_vs_applied_field(config, _SWEEP_T)
    peak_field = _SWEEP_T[np.argmax(np.abs(contrast))]

    # Assert
    assert _SWEEP_T[0] < peak_field < _SWEEP_T[-1]
    assert peak_field == pytest.approx(config.amplification.b0_T, rel=0.25)
    assert _sharpness(contrast) > 10.0


def test_standard_mechanism_response_is_smooth_across_the_same_window() -> None:
    """M3 varies gently over 1-10 mT, so the two shapes are cleanly separable."""
    # Act
    standard = compass_contrast_vs_applied_field(build_mechanism("M3"), _SWEEP_T)
    hybrid = compass_contrast_vs_applied_field(build_mechanism("M5"), _SWEEP_T)

    # Assert
    assert _sharpness(standard) < 3.0
    assert _sharpness(hybrid) > 5.0 * _sharpness(standard)


def test_m5_reduces_to_m3_when_amplification_vanishes() -> None:
    """M5 is nested inside M3: with b0_T = 0 the two are identical observables.

    Recorded deliberately -- nested classes make mechanism *classification*
    ill-posed near the boundary, so recovery must be framed by effect size.
    """
    # Arrange

    fields = np.linspace(1.0e-3, 10.0e-3, 19)
    collapsed = build_mechanism("M5", amplification=HybridAmplification(b0_T=0.0))

    # Act
    hybrid = compass_contrast_vs_applied_field(collapsed, fields)
    standard = compass_contrast_vs_applied_field(build_mechanism("M3"), fields)

    # Assert
    assert np.abs(hybrid - standard).max() < 1e-12


def test_m5_singlet_yield_stays_physical() -> None:
    """Singlet yield must lie in [0, 1] across the amplified orientation sweep."""
    # Arrange

    config = build_mechanism("M5")
    thetas = np.linspace(0.0, np.pi, 13)

    # Act
    yields = singlet_yield_vs_orientation(config, thetas)

    # Assert
    assert np.all(yields >= 0.0)
    assert np.all(yields <= 1.0)
