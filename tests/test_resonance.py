"""Tests for the analytic resonance / linewidth layer used for measurement design.

This module deliberately does NOT simulate ODMR. Producing an ODMR signal would
require per-radical g-tensors and a difference drive, because with a single
gyromagnetic ratio the only expressible RF operator is gamma*B1*(S1x+S2x), which
commutes with P_S exactly and is therefore invisible to the singlet yield (see
test_total_spin_drive_cannot_produce_odmr below).

What IS computable without any spin dynamics is the resonance condition and the
linewidth budget -- and that is enough to answer a measurement-design question:
which parameters can a given set of ODMR measurements identify at all?

Empirical anchors:
  - Golesworthy et al., J. Chem. Phys. 159, 105102 (2023), doi 10.1063/5.0166675
    r_STD ~ 3-6e7 s^-1 in avian cryptochrome.
  - MagLOV, Nature 649, 1172-1179 (2026), doi 10.1038/s41586-025-09971-3
    ODMR linewidth ~80 MHz, per-cell sensitivity eta_0 = 26 uT/sqrt(Hz).
"""

from __future__ import annotations

import numpy as np
import pytest

from cry4a.identifiability import analyze_jacobian, finite_difference_jacobian
from cry4a.resonance import (
    G_FREE,
    MU_B_OVER_H,
    dephasing_for_fwhm,
    equivalent_field_offset,
    g_shift_frequency,
    homogeneous_fwhm,
    resonance_frequency,
    resonance_jacobian,
)
from cry4a.spin import pair_operators

_MAGLOV_FIELD_T = 21.6e-3
_MAGLOV_LINEWIDTH_HZ = 80.0e6
_MAGLOV_ETA_T_PER_RTHZ = 26.0e-6
_TRP_G_ISO, _TYROSYL_G_ISO = 2.0028, 2.0047


# ---------------------------------------------------------------------------
# Why this module contains no ODMR simulation
# ---------------------------------------------------------------------------


def test_total_spin_drive_cannot_produce_odmr() -> None:
    """A single-gyromagnetic-ratio Hamiltonian admits no ODMR-active RF operator.

    [P_S, S1x + S2x] = 0 exactly, so a total-spin drive cannot change the singlet
    yield at any frequency or power. Only a DIFFERENCE drive couples S to T,
    and that requires per-radical g-tensors.
    """
    # Arrange
    ops = pair_operators()
    total_drive = ops.S1[0] + ops.S2[0]
    difference_drive = ops.S1[0] - ops.S2[0]

    # Act
    commutator = ops.singlet @ total_drive - total_drive @ ops.singlet

    # Assert
    assert np.linalg.norm(commutator) == 0.0
    assert np.linalg.norm(ops.singlet @ difference_drive - difference_drive @ ops.singlet) > 0.1


# ---------------------------------------------------------------------------
# Resonance condition
# ---------------------------------------------------------------------------


def test_resonance_frequency_reproduces_maglov_operating_point() -> None:
    """g_free at 21.6 mT must land on MagLOV's reported ~604 MHz drive."""
    # Act
    frequency = resonance_frequency(G_FREE, _MAGLOV_FIELD_T)

    # Assert
    assert frequency == pytest.approx(604.0e6, rel=0.01)


def test_g_shift_between_tryptophan_and_tyrosyl_is_tiny_against_the_line() -> None:
    """Trp vs tyrosyl shifts the resonance by <1% of MagLOV's 80 MHz linewidth."""
    # Arrange
    delta_g = _TYROSYL_G_ISO - _TRP_G_ISO

    # Act
    shift = g_shift_frequency(delta_g, _MAGLOV_FIELD_T)

    # Assert
    assert shift == pytest.approx(0.57e6, rel=0.1)
    assert shift / _MAGLOV_LINEWIDTH_HZ < 0.01


def test_g_shift_is_degenerate_with_a_sub_noise_floor_field_offset() -> None:
    """The whole Trp/tyrosyl g difference is mimicked by a field offset below
    MagLOV's own per-cell sensitivity -- so a single-field measurement cannot
    tell them apart even in principle."""
    # Arrange
    delta_g = _TYROSYL_G_ISO - _TRP_G_ISO

    # Act
    offset = equivalent_field_offset(delta_g, _TRP_G_ISO, _MAGLOV_FIELD_T)

    # Assert
    assert offset < _MAGLOV_ETA_T_PER_RTHZ


# ---------------------------------------------------------------------------
# Linewidth budget: the student's own STD result, applied
# ---------------------------------------------------------------------------


def test_measured_cryptochrome_dephasing_gives_a_narrow_homogeneous_line() -> None:
    """r_STD = 3-6e7 s^-1 implies only 9.5-19.1 MHz of homogeneous width."""
    # Act
    widths = [homogeneous_fwhm(r) for r in (3.0e7, 6.0e7)]

    # Assert
    assert widths[0] == pytest.approx(9.55e6, rel=0.01)
    assert widths[1] == pytest.approx(19.1e6, rel=0.01)


def test_observed_linewidth_would_need_far_faster_dephasing() -> None:
    """Explaining 80 MHz homogeneously needs r_STD ~2.5e8 s^-1, 4-8x the measured
    cryptochrome range -- so the observed line is not dephasing-limited."""
    # Act
    required = dephasing_for_fwhm(_MAGLOV_LINEWIDTH_HZ)

    # Assert
    assert required == pytest.approx(2.51e8, rel=0.01)
    assert required / 6.0e7 > 4.0


@pytest.mark.parametrize(
    "system,linewidth_Hz",
    [
        ("MagLOV", 80.0e6),      # Nature 649, 1172-1179 (2026)
        ("iLOV", 72.5e6),        # Meng et al., Nat. Biotechnol. (2026), 70-75 MHz
        ("CraCry", 100.0e6),     # Meng et al., Nat. Biotechnol. (2026), 95-105 MHz
    ],
)
def test_every_measured_flavoprotein_linewidth_exceeds_the_dephasing_bound(
    system: str, linewidth_Hz: float
) -> None:
    """All three published flavoprotein ODMR linewidths sit far above the width
    that measured singlet-triplet dephasing can account for.

    Meng et al. additionally showed uniformly 15N-labelled iLOV keeps the same
    ~70 MHz width, so nitrogen hyperfine is excluded as the dominant cause --
    though not hyperfine in general, since 15N substitution leaves the flavin
    proton couplings untouched.
    """
    # Act
    required = dephasing_for_fwhm(linewidth_Hz)

    # Assert
    assert required > 6.0e7, f"{system} would be explicable by measured dephasing"
    assert homogeneous_fwhm(6.0e7) < linewidth_Hz


def test_linewidth_round_trips() -> None:
    """dephasing_for_fwhm must invert homogeneous_fwhm."""
    # Arrange
    rate = 4.5e7

    # Act / Assert
    assert dephasing_for_fwhm(homogeneous_fwhm(rate)) == pytest.approx(rate, rel=1e-12)


@pytest.mark.parametrize("bad", [-1.0, 0.0])
def test_linewidth_helpers_reject_non_positive_input(bad: float) -> None:
    with pytest.raises(ValueError):
        homogeneous_fwhm(bad)
    with pytest.raises(ValueError):
        dephasing_for_fwhm(bad)


# ---------------------------------------------------------------------------
# The measurement-design result: what breaks the degeneracy
# ---------------------------------------------------------------------------


def test_single_field_odmr_cannot_identify_g_and_field_offset() -> None:
    """One static field gives a rank-1 Jacobian in (g, field offset).

    This is the structural statement behind "the published single-field ODMR
    observable is uninformative about donor identity".
    """
    # Arrange
    params = np.array([_TRP_G_ISO, 0.0])

    # Act
    jacobian = finite_difference_jacobian(
        lambda p: resonance_jacobian(p, (_MAGLOV_FIELD_T,)), params
    )
    report = analyze_jacobian(jacobian, ("g", "field_offset"))

    # Assert
    assert report.rank == 1
    assert report.is_degenerate


def test_two_static_fields_restore_identifiability() -> None:
    """Measuring at two static fields makes (g, field offset) identifiable.

    This is the concrete rank-restoring measurement recommendation, and it costs
    one extra field setting rather than a new instrument.
    """
    # Arrange
    params = np.array([_TRP_G_ISO, 0.0])

    # Act
    jacobian = finite_difference_jacobian(
        lambda p: resonance_jacobian(p, (_MAGLOV_FIELD_T, 2.0 * _MAGLOV_FIELD_T)), params
    )
    report = analyze_jacobian(jacobian, ("g", "field_offset"))

    # Assert
    assert report.rank == 2
    assert not report.is_degenerate


def test_null_direction_matches_the_analytic_prediction() -> None:
    """The flat direction must satisfy dg/g = -dB/B, the analytic degeneracy."""
    # Arrange
    params = np.array([_TRP_G_ISO, 0.0])

    # Act
    jacobian = finite_difference_jacobian(
        lambda p: resonance_jacobian(p, (_MAGLOV_FIELD_T,)), params
    )
    report = analyze_jacobian(jacobian, ("g", "field_offset"))
    direction = report.degenerate_directions[0]
    ratio = (direction[0] / _TRP_G_ISO) / (direction[1] / _MAGLOV_FIELD_T)

    # Assert
    assert ratio == pytest.approx(-1.0, rel=1e-6)
