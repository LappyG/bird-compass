"""Structural identifiability by sensitivity-rank analysis. Domain-general.

This module has NO dependency on cry4a, radical pairs, or spin physics -- it
imports only numpy. It operates on any forward model expressed as a callable
mapping a parameter vector to an observable vector, which makes it portable to
any dissipative kinetic or quantum model.

Method: build the Jacobian of the observable with respect to the parameters by
central finite differences, then take its singular value decomposition. A
singular value whose ratio to the largest falls below DEGENERACY_TOLERANCE marks
a direction in parameter space that no measurement of that observable can
constrain -- a structural, not merely practical, non-identifiability. The
corresponding right singular vector names the offending parameter combination.

Verified against three independent problems:
  - Textbook pharmacokinetics: bioavailability F and volume V enter oral
    concentration only as F/V, giving rank 3/4 with a null direction mixing F
    and V; adding an intravenous reference arm restores rank 4/4.
  - Radical-pair kinetics: two first-order loss channels to an unobserved
    product are exactly degenerate (rank 1/2, ratio ~3e-17) and separate once
    the product carries observable weight.
  - Magnetic resonance: g-factor and static-field offset enter a single-field
    resonance only through their product (rank 1/2); two distinct fields restore
    rank 2/2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

DEGENERACY_TOLERANCE: float = 1e-10
"""Singular-value ratio below which a direction counts as exactly degenerate."""

_SIGN_THRESHOLD: float = 1e-6
"""Relative magnitude above which a component counts for the sign convention."""

RELATIVE_STEP: float = 1e-5
"""Default central-difference step, relative to each parameter's magnitude.

Chosen near the optimum for central differences, h ~ eps^(1/3) ~ 6e-6, where
truncation error O(h^2) and roundoff error O(eps/h) balance. The choice is not
cosmetic: it sets the smallest singular-value ratio the method can resolve, and
therefore whether DEGENERACY_TOLERANCE is reachable at all.

An exactly degenerate model whose degenerate parameters have unequal magnitudes
gets unequal absolute steps, so its identical Jacobian columns differ at O(h^2).
At the previous default of 1e-4 that floor was ~6e-10, ABOVE the 1e-10 tolerance,
which reported such a model as identifiable -- a false negative on precisely what
this module exists to detect. See test_step_size_floor in tests/test_structural_numerics.py.
"""


def finite_difference_jacobian(
    function: Callable[[np.ndarray], np.ndarray],
    params: np.ndarray,
    rel_step: float = RELATIVE_STEP,
) -> np.ndarray:
    """Central-difference Jacobian; rows are observable samples, columns parameters."""
    params = np.asarray(params, dtype=float)
    if params.ndim != 1 or params.size == 0:
        raise ValueError("params must be a non-empty 1-D vector")

    scale = float(np.max(np.abs(params))) if np.any(params) else 1.0
    columns = []
    for index in range(params.size):
        magnitude = abs(params[index]) if params[index] != 0.0 else scale
        step = rel_step * magnitude
        forward = params.copy()
        backward = params.copy()
        forward[index] += step
        backward[index] -= step
        columns.append(
            (np.asarray(function(forward)) - np.asarray(function(backward))) / (2.0 * step)
        )

    return np.column_stack(columns)


def _canonical_signs(right_vectors: np.ndarray) -> np.ndarray:
    """Fix the arbitrary sign of each singular vector so output is reproducible.

    An SVD determines singular vectors only up to sign: v and -v span the same
    direction, and LAPACK's choice varies between BLAS implementations. Without
    canonicalisation the same degeneracy is reported as "+0.707*k_a -0.707*k_b"
    on one platform and "-0.707*k_a +0.707*k_b" on another -- identical physics,
    different string. That is a real problem for a tool whose null directions get
    quoted in papers and pinned in tests.

    Convention: the FIRST component of significant magnitude is made positive.

    "First significant" rather than "largest" is deliberate. An antisymmetric
    direction such as (0.707, -0.707) has two components of equal magnitude, and
    which one floating-point arithmetic reports as marginally larger varies by
    platform -- picking the largest therefore reintroduces exactly the
    non-determinism this function exists to remove. Thresholding and taking the
    first index is invariant to that.
    """
    if right_vectors.size == 0:
        return right_vectors

    magnitudes = np.abs(right_vectors)
    peak = magnitudes.max(axis=1, keepdims=True)
    significant = magnitudes > _SIGN_THRESHOLD * np.where(peak > 0.0, peak, 1.0)
    leading = np.argmax(significant, axis=1)

    signs = np.sign(right_vectors[np.arange(right_vectors.shape[0]), leading])
    signs[signs == 0.0] = 1.0
    return right_vectors * signs[:, np.newaxis]


@dataclass(frozen=True, eq=False)
class IdentifiabilityReport:
    """Outcome of a rank analysis on one observable and one parameter subset."""

    parameter_names: tuple[str, ...]
    singular_values: np.ndarray
    singular_value_ratios: np.ndarray
    rank: int
    degenerate_directions: tuple[np.ndarray, ...]
    tolerance: float

    @property
    def is_degenerate(self) -> bool:
        return self.rank < len(self.parameter_names)

    def describe_direction(self, direction: np.ndarray) -> str:
        """Render a null direction as a signed combination of parameter names."""
        terms = [
            f"{value:+.3f}*{name}"
            for name, value in zip(self.parameter_names, direction)
            if abs(value) > 1e-8
        ]
        return " ".join(terms)


def analyze_jacobian(
    jacobian: np.ndarray,
    parameter_names: Sequence[str],
    tolerance: float = DEGENERACY_TOLERANCE,
) -> IdentifiabilityReport:
    """Singular-value decomposition of a sensitivity matrix into an identifiability report.

    `full_matrices=True` is required so that an underdetermined Jacobian (fewer
    observable samples than parameters) still reports its null directions. A
    1 x 2 sensitivity matrix has a genuine second singular value of zero, and the
    corresponding right singular vector is the flat direction we care about; the
    economy-size decomposition would silently omit it.
    """
    jacobian = np.atleast_2d(np.asarray(jacobian, dtype=float))
    names = tuple(parameter_names)
    parameter_count = jacobian.shape[1]
    if parameter_count != len(names):
        raise ValueError(
            f"jacobian has {parameter_count} columns but "
            f"{len(names)} parameter names were given"
        )

    _, computed, right_vectors = np.linalg.svd(jacobian, full_matrices=True)
    right_vectors = _canonical_signs(right_vectors)

    # Pad to one singular value per parameter: directions beyond the economy-size
    # decomposition are unconstrained by construction, not merely small.
    singular_values = np.zeros(parameter_count, dtype=float)
    singular_values[: computed.size] = computed

    largest = singular_values[0] if singular_values.size else 0.0
    ratios = (
        singular_values / largest if largest > 0.0 else np.zeros_like(singular_values)
    )
    degenerate = ratios < tolerance

    return IdentifiabilityReport(
        parameter_names=names,
        singular_values=singular_values,
        singular_value_ratios=ratios,
        rank=int(np.count_nonzero(~degenerate)),
        degenerate_directions=tuple(right_vectors[i] for i in np.flatnonzero(degenerate)),
        tolerance=tolerance,
    )


def log_sensitivity_jacobian(
    function: Callable[[np.ndarray], np.ndarray],
    params: np.ndarray,
    rel_step: float = RELATIVE_STEP,
) -> np.ndarray:
    """Jacobian with respect to log-parameters: columns are k * dy/dk.

    For rate constants spanning orders of magnitude this is the meaningful
    sensitivity. An absolute Jacobian can declare a very slow rate identifiable
    even when it cannot be measured, because dy/dk saturates at a non-zero
    constant as k -> 0 (d/dk of exp(-k t) tends to -t). The log-sensitivity
    k * dy/dk instead vanishes linearly in k, which is the behaviour that
    matches "this rate leaves no signature in the observation window".

    All parameters must be strictly positive.
    """
    params = np.asarray(params, dtype=float)
    if np.any(params <= 0.0):
        raise ValueError("log-sensitivity requires strictly positive parameters")

    jacobian = finite_difference_jacobian(function, params, rel_step=rel_step)
    return jacobian * params[np.newaxis, :]


def analyze_model(
    function: Callable[[np.ndarray], np.ndarray],
    params: np.ndarray,
    parameter_names: Sequence[str],
    tolerance: float = DEGENERACY_TOLERANCE,
    rel_step: float = RELATIVE_STEP,
    log_space: bool = False,
) -> IdentifiabilityReport:
    """Rank analysis of any forward model: params -> observable vector.

    Set `log_space=True` to analyse sensitivity to log-parameters, which is the
    appropriate choice for rate constants; see log_sensitivity_jacobian.
    """
    builder = log_sensitivity_jacobian if log_space else finite_difference_jacobian
    return analyze_jacobian(
        builder(function, params, rel_step=rel_step),
        parameter_names,
        tolerance=tolerance,
    )
