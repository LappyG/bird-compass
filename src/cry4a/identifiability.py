"""Radical-pair adapter over the domain-general structural identifiability engine.

The engine itself lives in cry4a.structural and imports only numpy. This module
binds it to the mechanism graph: it varies named rate constants on a
MechanismConfig and analyses the resulting weighted observable.

Re-exported here for backward compatibility; new domain-general code should
import from cry4a.structural directly.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np

from cry4a.mechanisms import MechanismConfig
from cry4a.observables import weighted_observable
from cry4a.structural import (
    DEGENERACY_TOLERANCE,
    RELATIVE_STEP as _RELATIVE_STEP,
    IdentifiabilityReport,
    analyze_jacobian,
    analyze_model,
    finite_difference_jacobian,
)

__all__ = [
    "DEGENERACY_TOLERANCE",
    "IdentifiabilityReport",
    "analyze_jacobian",
    "analyze_mechanism",
    "analyze_model",
    "finite_difference_jacobian",
]


def analyze_mechanism(
    config: MechanismConfig,
    parameter_names: Sequence[str],
    times: np.ndarray,
    tolerance: float = DEGENERACY_TOLERANCE,
    rel_step: float = _RELATIVE_STEP,
) -> IdentifiabilityReport:
    """Rank analysis of the weighted observable with respect to the named rates."""
    known = set(vars(config.rates))
    unknown = [name for name in parameter_names if name not in known]
    if unknown:
        raise ValueError(f"Unknown parameter(s) {unknown}; expected from {sorted(known)}")

    baseline = np.array(
        [getattr(config.rates, name) for name in parameter_names], dtype=float
    )

    def observable(values: np.ndarray) -> np.ndarray:
        rates = replace(
            config.rates, **{name: float(v) for name, v in zip(parameter_names, values)}
        )
        return weighted_observable(replace(config, rates=rates), times)

    jacobian = finite_difference_jacobian(observable, baseline, rel_step=rel_step)
    return analyze_jacobian(jacobian, parameter_names, tolerance=tolerance)
