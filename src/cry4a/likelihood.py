"""Nonlinear profile-likelihood and nested-model effect-size auditing.

Complements local SVD/FIM rank analysis in `cry4a.structural` by profiling
the full nonlinear chi-squared surface across parameter bounds using
`scipy.optimize`. Kept separate so `cry4a.structural` remains numpy-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import minimize

CHI2_95_1DOF: float = 3.8414588206441205
"""1-DOF chi-squared threshold for a 95% profile-likelihood interval."""


@dataclass(frozen=True, eq=False)
class ProfileLikelihoodReport:
    """1-D profile likelihood scan across fixed values of one target parameter."""

    parameter_name: str
    grid: np.ndarray
    chi2_values: np.ndarray
    delta_chi2: np.ndarray
    threshold: float
    is_lower_unbounded: bool
    is_upper_unbounded: bool

    @property
    def is_practically_identifiable(self) -> bool:
        return not self.is_lower_unbounded and not self.is_upper_unbounded

    @property
    def confidence_interval(self) -> tuple[float, float]:
        inside = self.grid[self.delta_chi2 <= self.threshold]
        if inside.size == 0:
            return (np.nan, np.nan)
        low = -np.inf if self.is_lower_unbounded else float(inside[0])
        high = np.inf if self.is_upper_unbounded else float(inside[-1])
        return (low, high)


def profile_likelihood(
    forward: Callable[[np.ndarray], np.ndarray],
    data: np.ndarray,
    noise_std: float | np.ndarray,
    baseline: np.ndarray,
    parameter_index: int,
    grid: Sequence[float],
    *,
    bounds: Sequence[tuple[float, float]] | None = None,
    parameter_name: str = "theta",
    log_space: bool = False,
    threshold: float = CHI2_95_1DOF,
) -> ProfileLikelihoodReport:
    """Compute a 1-D profile likelihood over `grid` for `baseline[parameter_index]`."""
    baseline = np.asarray(baseline, dtype=float)
    data = np.asarray(data, dtype=float)
    sigma = np.asarray(noise_std, dtype=float)
    if sigma.ndim == 0:
        if float(sigma) <= 0.0:
            raise ValueError("noise_std must be positive")
    elif np.any(sigma <= 0.0):
        raise ValueError("all noise_std values must be positive")

    grid_arr = np.asarray(grid, dtype=float)
    if grid_arr.ndim != 1 or grid_arr.size < 3:
        raise ValueError("grid must be a 1-D sequence of at least 3 values")
    if not (0 <= parameter_index < baseline.size):
        raise ValueError(f"parameter_index {parameter_index} out of range")
    if log_space and (np.any(baseline <= 0.0) or np.any(grid_arr <= 0.0)):
        raise ValueError("log_space profile requires strictly positive values")

    nuisance_idx = [i for i in range(baseline.size) if i != parameter_index]
    opt_bounds: list[tuple[float | None, float | None]] | None = None
    if bounds is not None:
        if len(bounds) != baseline.size:
            raise ValueError("bounds length must match baseline size")
        opt_bounds = []
        for idx in nuisance_idx:
            lo, hi = bounds[idx]
            if log_space:
                if lo <= 0.0:
                    raise ValueError("log_space bounds must be positive")
                opt_bounds.append((float(np.log(lo)), float(np.log(hi))))
            else:
                opt_bounds.append((float(lo), float(hi)))

    def chi2_for(full_params: np.ndarray) -> float:
        pred = np.asarray(forward(full_params), dtype=float)
        residuals = (pred - data) / sigma
        return float(np.sum(residuals**2))

    chi2_vals = np.empty(grid_arr.size, dtype=float)
    x0_nuisance = (
        np.log(baseline[nuisance_idx]) if log_space else baseline[nuisance_idx].copy()
    )

    for g_idx, target_val in enumerate(grid_arr):
        if not nuisance_idx:
            chi2_vals[g_idx] = chi2_for(np.array([float(target_val)], dtype=float))
            continue

        def objective(u: np.ndarray) -> float:
            full = baseline.copy()
            full[parameter_index] = float(target_val)
            full[nuisance_idx] = np.exp(u) if log_space else u
            return chi2_for(full)

        res = minimize(
            objective,
            x0_nuisance,
            method="L-BFGS-B",
            bounds=opt_bounds,
            options={"ftol": 1e-14, "gtol": 1e-12},
        )
        chi2_vals[g_idx] = float(res.fun)
        x0_nuisance = res.x

    delta = chi2_vals - float(np.min(chi2_vals))
    return ProfileLikelihoodReport(
        parameter_name=parameter_name,
        grid=grid_arr,
        chi2_values=chi2_vals,
        delta_chi2=delta,
        threshold=float(threshold),
        is_lower_unbounded=bool(delta[0] <= threshold),
        is_upper_unbounded=bool(delta[-1] <= threshold),
    )


@dataclass(frozen=True)
class NestedEffectAudit:
    """Effect-size distinguishability between a nested null and alternative model."""

    delta_chi2_per_shot: float
    target_chi2: float
    required_repeats: float

    @property
    def is_distinguishable(self) -> bool:
        return np.isfinite(self.required_repeats)


def nested_effect_size_audit(
    null_observable: np.ndarray,
    alt_observable: np.ndarray,
    noise_std: float | np.ndarray,
    *,
    target_chi2: float = 9.0,
) -> NestedEffectAudit:
    """Quantify repeats needed to separate an alternative model from its nested limit.

    Default `target_chi2 = 9.0` corresponds to 3-sigma separation in 1-DOF chi^2.
    """
    null_arr = np.asarray(null_observable, dtype=float)
    alt_arr = np.asarray(alt_observable, dtype=float)
    if null_arr.shape != alt_arr.shape:
        raise ValueError("null_observable and alt_observable must have identical shape")
    sigma = np.asarray(noise_std, dtype=float)
    if np.any(sigma <= 0.0):
        raise ValueError("noise_std must be positive")

    delta_chi2 = float(np.sum(((alt_arr - null_arr) / sigma) ** 2))
    repeats = np.inf if delta_chi2 == 0.0 else float(target_chi2 / delta_chi2)
    return NestedEffectAudit(
        delta_chi2_per_shot=delta_chi2,
        target_chi2=float(target_chi2),
        required_repeats=repeats,
    )
