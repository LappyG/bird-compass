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
from typing import Sequence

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


def _dipolar_vector(b0_T: float, ambient_unit: np.ndarray) -> np.ndarray:
    projection = float(np.dot(ambient_unit, _PAIR_AXIS))
    return b0_T * (3.0 * projection * _PAIR_AXIS - ambient_unit)


def dipolar_field(b0_T: float, theta_rad: float) -> np.ndarray:
    """Dipolar field vector (tesla) at the pair, in the molecular frame.

    The particle-pair axis is +z; the ambient field sits at polar angle theta.
    """
    return _dipolar_vector(b0_T, ambient_direction(theta_rad))


def local_field_vector(
    amplification: HybridAmplification,
    direction: Sequence[float],
    applied_T: float,
) -> tuple[float, tuple[float, float, float]]:
    """Total field at the pair for an arbitrary 3D ambient direction: (magnitude, unit direction)."""
    axis = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        raise ValueError("field direction must be a non-zero vector")
    ambient = axis / norm

    total = applied_T * ambient + _dipolar_vector(amplification.b0_T, ambient)
    magnitude = float(np.linalg.norm(total))
    if magnitude == 0.0:
        return 0.0, (0.0, 0.0, 1.0)

    unit = total / magnitude
    return magnitude, (float(unit[0]), float(unit[1]), float(unit[2]))


def local_field(
    amplification: HybridAmplification,
    theta_rad: float,
    applied_T: float,
) -> tuple[float, tuple[float, float, float]]:
    """Total field at the radical pair: (magnitude in tesla, unit direction).

    With b0_T = 0 this returns the bare applied field at angle theta, so the
    unamplified mechanism is recovered exactly.
    """
    return local_field_vector(amplification, ambient_direction(theta_rad), applied_T)


def amplification_factor(
    amplification: HybridAmplification, theta_rad: float, reference_T: float
) -> float:
    """Ratio of the local field magnitude to a reference (typically geomagnetic) field."""
    if reference_T <= 0.0:
        raise ValueError(f"reference_T must be positive, got {reference_T}")
    magnitude, _ = local_field(amplification, theta_rad, reference_T)
    return magnitude / reference_T


def b0_grid_gaussian(
    mean_b0_T: float,
    sigma_b0_T: float,
    n_points: int = 21,
    n_sigma: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature grid and normalized weights for a truncated-Gaussian B0 spread.

    Models particle-to-pair distance or moment disorder around `mean_b0_T`,
    clipped to non-negative dipolar scales (b0_T >= 0).
    """
    if mean_b0_T < 0.0:
        raise ValueError(f"mean_b0_T must be non-negative, got {mean_b0_T}")
    if sigma_b0_T < 0.0:
        raise ValueError(f"sigma_b0_T must be non-negative, got {sigma_b0_T}")
    if n_points < 1:
        raise ValueError(f"n_points must be at least 1, got {n_points}")
    if n_sigma <= 0.0:
        raise ValueError(f"n_sigma must be positive, got {n_sigma}")

    if sigma_b0_T == 0.0 or n_points == 1:
        return np.array([float(mean_b0_T)], dtype=float), np.array([1.0], dtype=float)

    low = max(0.0, mean_b0_T - n_sigma * sigma_b0_T)
    high = mean_b0_T + n_sigma * sigma_b0_T
    grid = np.linspace(low, high, n_points, dtype=float)
    weights = np.exp(-0.5 * ((grid - mean_b0_T) / sigma_b0_T) ** 2)
    weights /= float(np.sum(weights))
    return grid, weights


def b0_grid_lognormal(
    median_b0_T: float,
    rel_sigma: float,
    n_points: int = 21,
    n_sigma: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature grid and normalized weights for a log-normal B0 distribution.

    Because dipolar field scales as 1/r^3, particle-pair distance jitter maps to
    a skewed, strictly positive B0 spread. Uses log-standard-deviation
    sigma_ln = sqrt(ln(1 + rel_sigma^2)) over evenly spaced log-grid points.
    """
    if median_b0_T < 0.0:
        raise ValueError(f"median_b0_T must be non-negative, got {median_b0_T}")
    if rel_sigma < 0.0:
        raise ValueError(f"rel_sigma must be non-negative, got {rel_sigma}")
    if n_points < 1:
        raise ValueError(f"n_points must be at least 1, got {n_points}")
    if n_sigma <= 0.0:
        raise ValueError(f"n_sigma must be positive, got {n_sigma}")

    if rel_sigma == 0.0 or n_points == 1:
        return np.array([float(median_b0_T)], dtype=float), np.array([1.0], dtype=float)
    if median_b0_T == 0.0:
        raise ValueError("median_b0_T must be positive when rel_sigma > 0")

    sigma_ln = float(np.sqrt(np.log1p(rel_sigma**2)))
    mu_ln = float(np.log(median_b0_T))
    log_grid = np.linspace(
        mu_ln - n_sigma * sigma_ln, mu_ln + n_sigma * sigma_ln, n_points, dtype=float
    )
    weights = np.exp(-0.5 * ((log_grid - mu_ln) / sigma_ln) ** 2)
    weights /= float(np.sum(weights))
    return np.exp(log_grid), weights


def angular_grid_gaussian(
    sigma_theta_rad: float,
    n_points: int = 9,
    n_sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic quadrature grid for particle-axis angular disorder (radians)."""
    if sigma_theta_rad < 0.0:
        raise ValueError(f"sigma_theta_rad must be non-negative, got {sigma_theta_rad}")
    if n_points < 1:
        raise ValueError(f"n_points must be at least 1, got {n_points}")
    if n_sigma <= 0.0:
        raise ValueError(f"n_sigma must be positive, got {n_sigma}")

    if sigma_theta_rad == 0.0 or n_points == 1:
        return np.array([0.0], dtype=float), np.array([1.0], dtype=float)

    span = n_sigma * sigma_theta_rad
    grid = np.linspace(-span, span, n_points, dtype=float)
    weights = np.exp(-0.5 * (grid / sigma_theta_rad) ** 2)
    weights /= float(np.sum(weights))
    return grid, weights
