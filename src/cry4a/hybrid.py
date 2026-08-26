"""Magnetite-amplified field stage for the hybrid compass mechanism (M5).

Mechanism source: P. J. Hore, "A hybrid compass mechanism combining radical
pairs and magnetite crystals", PNAS 123(8) e2524093123 (19 Feb 2026),
https://doi.org/10.1073/pnas.2524093123

A single-domain magnetite particle carries a moment that tracks the ambient
field direction n. A radical pair sitting at displacement r from the particle
centre therefore experiences

    B_local = B_applied * n  +  B0 * [3 (n . r_hat) r_hat  -  n]

with B0 = mu0 * m / (4 pi |r|^3) the dipolar scale at the pair.

Everything is expressed in the MOLECULAR frame: the particle-pair axis r_hat is
fixed (both sit in the same cell structure) and taken as +z, while the ambient
field direction n swings to polar angle theta as the bird turns. Keeping the
frame attached to the molecule is what makes this composable with the fixed
hyperfine tensors in spin.py, and it is why B0 -> 0 recovers the unamplified
mechanism exactly rather than losing the orientation dependence.

The dipolar term alone has magnitude B0 * sqrt(1 + 3 cos^2 theta), spanning a
factor of two between equatorial and axial geometry -- which is what makes
B0 = 3 mT reproduce the paper's quoted 3-6 mT window at the radical pair.

The consequence that matters for identifiability: directional information is
encoded in the field MAGNITUDE at the radical pair, whereas the standard
mechanism encodes it in the field DIRECTION relative to anisotropic hyperfine
tensors. The two leave different fingerprints in an applied-field sweep.

B0 here is a PLACEHOLDER geometric parameter, not a measured quantity; it stands
in for particle moment and pair-particle distance. See README.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_PAIR_AXIS = np.array([0.0, 0.0, 1.0])
"""Particle-to-pair displacement direction, fixed in the molecular frame."""


def ambient_direction(theta_rad: float) -> np.ndarray:
    """Unit ambient-field direction at polar angle theta from the particle-pair axis."""
    return np.array([np.sin(theta_rad), 0.0, np.cos(theta_rad)])


@dataclass(frozen=True)
class HybridAmplification:
    """Dipolar field scale B0 (tesla) produced by the particle at the radical pair."""

    b0_T: float = 3.0e-3

    def __post_init__(self) -> None:
        if self.b0_T < 0.0:
            raise ValueError(f"b0_T must be non-negative, got {self.b0_T}")


def dipolar_field(b0_T: float, theta_rad: float) -> np.ndarray:
    """Dipolar field vector (tesla) at the pair, in the molecular frame.

    The particle-pair axis is +z; the ambient field sits at polar angle theta.
    """
    ambient = ambient_direction(theta_rad)
    projection = float(np.dot(ambient, _PAIR_AXIS))
    return b0_T * (3.0 * projection * _PAIR_AXIS - ambient)


def local_field(
    amplification: HybridAmplification,
    theta_rad: float,
    applied_T: float,
) -> tuple[float, tuple[float, float, float]]:
    """Total field at the radical pair: (magnitude in tesla, unit direction).

    With b0_T = 0 this returns the bare applied field at angle theta, so the
    unamplified mechanism is recovered exactly.
    """
    total = applied_T * ambient_direction(theta_rad) + dipolar_field(
        amplification.b0_T, theta_rad
    )
    magnitude = float(np.linalg.norm(total))
    if magnitude == 0.0:
        return 0.0, (0.0, 0.0, 1.0)

    unit = total / magnitude
    return magnitude, (float(unit[0]), float(unit[1]), float(unit[2]))


def amplification_factor(
    amplification: HybridAmplification, theta_rad: float, reference_T: float
) -> float:
    """Ratio of the local field magnitude to a reference (typically geomagnetic) field."""
    if reference_T <= 0.0:
        raise ValueError(f"reference_T must be positive, got {reference_T}")
    magnitude, _ = local_field(amplification, theta_rad, reference_T)
    return magnitude / reference_T
