"""Radical-pair adapter over the domain-general structural identifiability engine.

The engine itself lives in cry4a.structural and imports only numpy. This module
binds it to the mechanism graph: it varies named rate constants on a
MechanismConfig and analyses the resulting weighted observable.

Re-exported here for backward compatibility; new domain-general code should
import from cry4a.structural directly.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Sequence

import numpy as np

from cry4a.mechanisms import MechanismConfig
from cry4a.observables import weighted_observable
from cry4a.structural import (
    DEGENERACY_TOLERANCE,
    RELATIVE_STEP as _RELATIVE_STEP,
    FisherReport,
    GlobalIdentifiabilityReport,
    IdentifiabilityReport,
    JacobianMethod,
    OptimalDesignReport,
    analyze_fisher,
    analyze_jacobian,
    analyze_model,
    analyze_model_fisher,
    complex_step_jacobian,
    finite_difference_jacobian,
    fisher_information,
    global_identifiability_sweep,
    select_optimal_design,
)

__all__ = [
    "DEGENERACY_TOLERANCE",
    "FisherReport",
    "GlobalIdentifiabilityReport",
    "IdentifiabilityReport",
    "OptimalDesignReport",
    "analyze_fisher",
    "analyze_jacobian",
    "analyze_mechanism",
    "analyze_mechanism_fisher",
    "analyze_model",
    "analyze_model_fisher",
    "complex_step_jacobian",
    "finite_difference_jacobian",
    "fisher_information",
    "global_identifiability_sweep",
    "select_optimal_design",
]


def _mechanism_model(
    config: MechanismConfig,
    parameter_names: Sequence[str],
    times: np.ndarray,
    observable: Callable[[MechanismConfig, np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    known = set(vars(config.rates))
    unknown = [name for name in parameter_names if name not in known]
    if unknown:
        raise ValueError(f"Unknown parameter(s) {unknown}; expected from {sorted(known)}")

    baseline = np.array(
        [getattr(config.rates, name) for name in parameter_names], dtype=float
    )
    readout = weighted_observable if observable is None else observable

    def forward(values: np.ndarray) -> np.ndarray:
        rates = replace(
            config.rates, **{name: float(v) for name, v in zip(parameter_names, values)}
        )
        return readout(replace(config, rates=rates), times)

    return baseline, forward


def analyze_mechanism(
    config: MechanismConfig,
    parameter_names: Sequence[str],
    times: np.ndarray,
    tolerance: float = DEGENERACY_TOLERANCE,
    rel_step: float = _RELATIVE_STEP,
    log_space: bool = False,
    observable: Callable[[MechanismConfig, np.ndarray], np.ndarray] | None = None,
    method: JacobianMethod = "finite_difference",
) -> IdentifiabilityReport:
    """Rank analysis of an observable with respect to the named rates."""
    if method != "finite_difference":
        raise ValueError(
            "analyze_mechanism only supports method='finite_difference' because "
            "MechanismConfig rates and kinetic propagators are real-valued"
        )
    baseline, forward = _mechanism_model(
        config, parameter_names, times, observable=observable
    )
    return analyze_model(
        forward,
        baseline,
        parameter_names,
        tolerance=tolerance,
        rel_step=rel_step,
        log_space=log_space,
        method=method,
    )


def analyze_mechanism_fisher(
    config: MechanismConfig,
    parameter_names: Sequence[str],
    times: np.ndarray,
    noise_std: float | np.ndarray = 1.0,
    *,
    covariance: np.ndarray | None = None,
    tolerance: float = DEGENERACY_TOLERANCE,
    rel_step: float = _RELATIVE_STEP,
    log_space: bool = False,
    observable: Callable[[MechanismConfig, np.ndarray], np.ndarray] | None = None,
    method: JacobianMethod = "finite_difference",
) -> FisherReport:
    """Fisher-information and Cramer-Rao analysis on a mechanism configuration."""
    if method != "finite_difference":
        raise ValueError(
            "analyze_mechanism_fisher only supports method='finite_difference' because "
            "MechanismConfig rates and kinetic propagators are real-valued"
        )
    baseline, forward = _mechanism_model(
        config, parameter_names, times, observable=observable
    )
    return analyze_model_fisher(
        forward,
        baseline,
        parameter_names,
        noise_std=noise_std,
        covariance=covariance,
        tolerance=tolerance,
        rel_step=rel_step,
        log_space=log_space,
        method=method,
    )
