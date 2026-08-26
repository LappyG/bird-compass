"""Analytic resonance conditions and linewidth budget for measurement design.

This module contains NO spin dynamics and deliberately does not simulate ODMR.

Why not: an ODMR-active RF term must couple the singlet to the triplet manifold.
With a single gyromagnetic ratio the only expressible drive is the total-spin
operator gamma*B1*(S1x + S2x), and [P_S, S1x + S2x] = 0 exactly, so it cannot
change the singlet yield at any frequency or power. A difference drive
(S1x - S2x) does couple S to T, but it requires per-radical g-tensors, which
would mean rewriting the Hamiltonian layer in spin.py. Simulating the observed
~80 MHz envelope would additionally need the full FMN plus donor nuclear
manifold (12-20 nuclei, Liouville dimension 1e8-1e12), which is far beyond
dense propagation. MolSpin and RadicalPy already cover that ground.

What needs none of that is the resonance condition itself. It is enough to state
which parameters a given set of ODMR measurements can identify -- which is a
measurement-design question, not a simulation question.

Empirical anchors:
  Golesworthy et al., J. Chem. Phys. 159, 105102 (2023), doi 10.1063/5.0166675
    r_STD ~ 3-6e7 s^-1 in avian cryptochrome.
  MagLOV, Nature 649, 1172-1179 (2026), doi 10.1038/s41586-025-09971-3
    ODMR linewidth ~80 MHz at ~604 MHz drive, B0 = 21.6 mT,
    per-cell sensitivity eta_0 = 26 uT/sqrt(Hz).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

MU_B_OVER_H: float = 13.996244936e9
"""Bohr magneton divided by Planck's constant, Hz/T."""

G_FREE: float = 2.00231930436
"""Free-electron g-factor."""


def resonance_frequency(g_factor: float, field_T: float) -> float:
    """ODMR resonance frequency nu = g * (mu_B / h) * B, in Hz."""
    return g_factor * MU_B_OVER_H * field_T


def g_shift_frequency(delta_g: float, field_T: float) -> float:
    """Frequency shift produced by a g-factor difference at a given field, in Hz."""
    return abs(delta_g) * MU_B_OVER_H * field_T


def equivalent_field_offset(delta_g: float, g_factor: float, field_T: float) -> float:
    """Static-field offset that exactly mimics a g-factor difference, in tesla.

    Setting d(nu) = 0 in nu = g (mu_B/h) B gives dB = -B dg / g. A single-field
    ODMR measurement therefore cannot separate a change in g from a change in B:
    the two enter only through their product.
    """
    if g_factor <= 0.0:
        raise ValueError(f"g_factor must be positive, got {g_factor}")
    return abs(field_T * delta_g / g_factor)


def homogeneous_fwhm(r_std: float) -> float:
    """Lorentzian FWHM in Hz implied by singlet-triplet dephasing at rate r_std.

    Coherence decaying as exp(-t / T2) with T2 = 1 / r_std gives a full width at
    half maximum of 1 / (pi * T2) = r_std / pi in ordinary frequency.
    """
    if r_std <= 0.0:
        raise ValueError(f"r_std must be positive, got {r_std}")
    return r_std / np.pi


def dephasing_for_fwhm(fwhm_Hz: float) -> float:
    """Dephasing rate in s^-1 needed to explain a linewidth homogeneously."""
    if fwhm_Hz <= 0.0:
        raise ValueError(f"fwhm_Hz must be positive, got {fwhm_Hz}")
    return float(np.pi * fwhm_Hz)


def resonance_jacobian(
    params: np.ndarray, fields_T: Sequence[float]
) -> np.ndarray:
    """Resonance frequencies at each static field for params = (g, field_offset).

    Shaped as an observable vector so it can be handed straight to
    cry4a.identifiability.finite_difference_jacobian. A single field yields a
    rank-1 Jacobian in (g, field_offset); two distinct fields restore full rank.
    """
    g_factor, field_offset = float(params[0]), float(params[1])
    return np.array(
        [resonance_frequency(g_factor, field + field_offset) for field in fields_T],
        dtype=float,
    )
