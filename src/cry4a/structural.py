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
from typing import Any, Callable, Literal, Sequence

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

COMPLEX_STEP: float = 1e-20
"""Default imaginary perturbation for complex-step differentiation."""

JacobianMethod = Literal["finite_difference", "complex_step"]
DesignCriterion = Literal["D", "E", "A"]
SamplerKind = Literal["halton", "uniform"]


def _parameter_scales(params: np.ndarray) -> np.ndarray:
    params = np.asarray(params, dtype=float)
    if params.ndim != 1 or params.size == 0:
        raise ValueError("params must be a non-empty 1-D vector")
    fallback = float(np.max(np.abs(params))) if np.any(params) else 1.0
    return np.where(params != 0.0, np.abs(params), fallback)


def finite_difference_jacobian(
    function: Callable[[np.ndarray], np.ndarray],
    params: np.ndarray,
    rel_step: float = RELATIVE_STEP,
) -> np.ndarray:
    """Central-difference Jacobian; rows are observable samples, columns parameters."""
    params = np.asarray(params, dtype=float)
    scales = _parameter_scales(params)
    columns = []
    for index in range(params.size):
        step = rel_step * float(scales[index])
        forward = params.copy()
        backward = params.copy()
        forward[index] += step
        backward[index] -= step
        columns.append(
            (np.asarray(function(forward)) - np.asarray(function(backward))) / (2.0 * step)
        )

    return np.column_stack(columns)


def complex_step_jacobian(
    function: Callable[[np.ndarray], np.ndarray],
    params: np.ndarray,
    rel_step: float = COMPLEX_STEP,
) -> np.ndarray:
    """Complex-step Jacobian: Im[f(x + i*h*e_j)] / h, free of subtractive cancellation.

    Requires `function` to accept complex-valued parameter arrays and remain
    analytic on the real axis. Eliminates the O(h^2) finite-difference step
    floor altogether.
    """
    params = np.asarray(params, dtype=float)
    scales = _parameter_scales(params)
    columns = []
    for index in range(params.size):
        step = rel_step * float(scales[index])
        perturbed = params.astype(complex)
        perturbed[index] += 1j * step
        raw = np.asarray(function(perturbed))
        if not np.iscomplexobj(raw):
            raise TypeError(
                "complex_step_jacobian requires `function` to preserve complex arithmetic; "
                f"received non-complex dtype {raw.dtype}"
            )
        columns.append(np.imag(raw) / step)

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


def _compute_jacobian(
    function: Callable[[np.ndarray], np.ndarray],
    params: np.ndarray,
    rel_step: float | None = None,
    method: JacobianMethod = "finite_difference",
    log_space: bool = False,
) -> np.ndarray:
    if method == "finite_difference":
        step = RELATIVE_STEP if rel_step is None else rel_step
        builder = finite_difference_jacobian
    elif method == "complex_step":
        step = COMPLEX_STEP if rel_step is None else rel_step
        builder = complex_step_jacobian
    else:
        raise ValueError(
            f"Unknown Jacobian method {method!r}; expected 'finite_difference' or 'complex_step'"
        )

    params = np.asarray(params, dtype=float)
    if log_space and np.any(params <= 0.0):
        raise ValueError("log-sensitivity requires strictly positive parameters")

    jacobian = builder(function, params, rel_step=step)
    return jacobian * params[np.newaxis, :] if log_space else jacobian


def log_sensitivity_jacobian(
    function: Callable[[np.ndarray], np.ndarray],
    params: np.ndarray,
    rel_step: float = RELATIVE_STEP,
    method: JacobianMethod = "finite_difference",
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
    return _compute_jacobian(
        function, params, rel_step=rel_step, method=method, log_space=True
    )


def analyze_model(
    function: Callable[[np.ndarray], np.ndarray],
    params: np.ndarray,
    parameter_names: Sequence[str],
    tolerance: float = DEGENERACY_TOLERANCE,
    rel_step: float | None = None,
    log_space: bool = False,
    method: JacobianMethod = "finite_difference",
) -> IdentifiabilityReport:
    """Rank analysis of any forward model: params -> observable vector.

    Set `log_space=True` to analyse sensitivity to log-parameters, which is the
    appropriate choice for rate constants; see log_sensitivity_jacobian.
    """
    jacobian = _compute_jacobian(
        function,
        params,
        rel_step=rel_step,
        method=method,
        log_space=log_space,
    )
    return analyze_jacobian(jacobian, parameter_names, tolerance=tolerance)


def _whiten_jacobian(
    jacobian: np.ndarray,
    noise_std: float | np.ndarray = 1.0,
    covariance: np.ndarray | None = None,
) -> np.ndarray:
    """Return Sigma^(-1/2) J so that the Fisher matrix equals whitened.T @ whitened."""
    jacobian = np.atleast_2d(np.asarray(jacobian, dtype=float))
    n_obs = jacobian.shape[0]

    if covariance is not None:
        cov = np.atleast_2d(np.asarray(covariance, dtype=float))
        if cov.shape != (n_obs, n_obs):
            raise ValueError(
                f"covariance shape {cov.shape} does not match {n_obs} observations"
            )
        if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-15):
            raise ValueError("covariance matrix must be symmetric")
        try:
            chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as exc:
            raise ValueError("covariance matrix must be positive definite") from exc
        return np.linalg.solve(chol, jacobian)

    sigma = np.asarray(noise_std, dtype=float)
    if sigma.ndim == 0:
        if not np.isfinite(sigma) or float(sigma) <= 0.0:
            raise ValueError(f"noise_std must be positive and finite, got {noise_std}")
        return jacobian / float(sigma)

    if sigma.ndim != 1 or sigma.size != n_obs:
        raise ValueError(
            f"noise_std must be a scalar or 1-D vector of length {n_obs}, got shape {sigma.shape}"
        )
    if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0.0):
        raise ValueError("all noise_std entries must be positive and finite")
    return jacobian / sigma[:, np.newaxis]


def fisher_information(
    jacobian: np.ndarray,
    noise_std: float | np.ndarray = 1.0,
    *,
    covariance: np.ndarray | None = None,
) -> np.ndarray:
    """Fisher Information Matrix I = J^T Sigma^{-1} J under Gaussian/diagonal noise."""
    whitened = _whiten_jacobian(jacobian, noise_std=noise_std, covariance=covariance)
    fim = whitened.T @ whitened
    return 0.5 * (fim + fim.T)


def shot_noise_std(
    signal: np.ndarray,
    total_counts: float = 1.0,
    dark_floor: float = 0.0,
) -> np.ndarray:
    """Poisson photon/event noise standard deviation in normalized signal units.

    For expected counts N_i = total_counts * max(signal_i, 0) + dark_floor,
    returns sigma_i = sqrt(N_i) / total_counts.
    """
    if total_counts <= 0.0 or not np.isfinite(total_counts):
        raise ValueError(f"total_counts must be positive and finite, got {total_counts}")
    if dark_floor < 0.0 or not np.isfinite(dark_floor):
        raise ValueError(f"dark_floor must be non-negative and finite, got {dark_floor}")

    values = np.asarray(signal, dtype=float)
    expected_counts = total_counts * np.maximum(values, 0.0) + dark_floor
    if np.any(expected_counts <= 0.0):
        raise ValueError(
            "expected counts must be strictly positive; provide positive dark_floor"
        )
    return np.sqrt(expected_counts) / float(total_counts)


@dataclass(frozen=True, eq=False)
class FisherReport:
    """Practical identifiability and Cramer-Rao lower bounds from a Fisher matrix."""

    parameter_names: tuple[str, ...]
    fisher_matrix: np.ndarray
    eigenvalues: np.ndarray
    singular_value_ratios: np.ndarray
    condition_number: float
    rank: int
    cramer_rao_std: np.ndarray
    degenerate_directions: tuple[np.ndarray, ...]
    tolerance: float

    @property
    def is_degenerate(self) -> bool:
        return self.rank < len(self.parameter_names)

    @property
    def log_determinant(self) -> float:
        if self.is_degenerate:
            return -np.inf
        return float(np.sum(np.log(self.eigenvalues)))

    @property
    def e_optimality(self) -> float:
        if self.is_degenerate:
            return 0.0
        return float(self.eigenvalues[-1]) if self.eigenvalues.size else 0.0

    @property
    def a_optimality(self) -> float:
        if self.is_degenerate:
            return np.inf
        return float(np.sum(self.cramer_rao_std**2))

    def required_repeats(self, target_std: float | np.ndarray) -> np.ndarray:
        """Number of independent repeats needed to reach `target_std` per parameter."""
        target = np.asarray(target_std, dtype=float)
        if np.any(target <= 0.0):
            raise ValueError("target_std must be strictly positive")
        return (self.cramer_rao_std / target) ** 2


def _fisher_report_from_whitened(
    whitened: np.ndarray,
    parameter_names: Sequence[str],
    tolerance: float = DEGENERACY_TOLERANCE,
) -> FisherReport:
    """Build FisherReport directly from SVD of Sigma^{-1/2} J to avoid squaring kappa."""
    names = tuple(parameter_names)
    parameter_count = whitened.shape[1]
    if parameter_count != len(names):
        raise ValueError(
            f"jacobian has {parameter_count} columns but "
            f"{len(names)} parameter names were given"
        )

    _, computed, right_vectors = np.linalg.svd(whitened, full_matrices=True)
    right_vectors = _canonical_signs(right_vectors)

    singular_values = np.zeros(parameter_count, dtype=float)
    singular_values[: computed.size] = computed

    largest = singular_values[0] if singular_values.size else 0.0
    ratios = (
        singular_values / largest if largest > 0.0 else np.zeros_like(singular_values)
    )
    degenerate = ratios < tolerance
    identifiable = ~degenerate

    rank = int(np.count_nonzero(identifiable))
    eigenvalues = singular_values**2
    condition = (
        float(largest / singular_values[-1])
        if parameter_count > 0 and not np.any(degenerate) and singular_values[-1] > 0.0
        else np.inf
    )

    # Exact CRLB: finite only for parameters orthogonal to every null direction.
    crlb = np.full(parameter_count, np.inf, dtype=float)
    if rank > 0:
        active_vectors = right_vectors[identifiable]
        active_sv = singular_values[identifiable]
        variances = np.sum((active_vectors / active_sv[:, np.newaxis]) ** 2, axis=0)
        if np.any(degenerate):
            null_support = np.max(np.abs(right_vectors[degenerate]), axis=0)
            constrained = null_support <= 1e-8
        else:
            constrained = np.ones(parameter_count, dtype=bool)
        crlb[constrained] = np.sqrt(variances[constrained])

    fim = whitened.T @ whitened
    fim = 0.5 * (fim + fim.T)

    return FisherReport(
        parameter_names=names,
        fisher_matrix=fim,
        eigenvalues=eigenvalues,
        singular_value_ratios=ratios,
        condition_number=condition,
        rank=rank,
        cramer_rao_std=crlb,
        degenerate_directions=tuple(right_vectors[i] for i in np.flatnonzero(degenerate)),
        tolerance=tolerance,
    )


def analyze_fisher(
    jacobian: np.ndarray,
    parameter_names: Sequence[str],
    noise_std: float | np.ndarray = 1.0,
    *,
    covariance: np.ndarray | None = None,
    tolerance: float = DEGENERACY_TOLERANCE,
) -> FisherReport:
    """Practical identifiability and Cramer-Rao bounds from a Jacobian and noise model."""
    whitened = _whiten_jacobian(jacobian, noise_std=noise_std, covariance=covariance)
    return _fisher_report_from_whitened(whitened, parameter_names, tolerance=tolerance)


def analyze_model_fisher(
    function: Callable[[np.ndarray], np.ndarray],
    params: np.ndarray,
    parameter_names: Sequence[str],
    noise_std: float | np.ndarray = 1.0,
    *,
    covariance: np.ndarray | None = None,
    tolerance: float = DEGENERACY_TOLERANCE,
    rel_step: float | None = None,
    log_space: bool = False,
    method: JacobianMethod = "finite_difference",
) -> FisherReport:
    """Compute the Fisher Information Matrix and Cramer-Rao bounds for a forward model.

    With `log_space=True`, `cramer_rao_std` reports the fractional/log-parameter
    standard error sigma(ln k) ~= sigma(k) / k.
    """
    jacobian = _compute_jacobian(
        function,
        params,
        rel_step=rel_step,
        method=method,
        log_space=log_space,
    )
    return analyze_fisher(
        jacobian,
        parameter_names,
        noise_std=noise_std,
        covariance=covariance,
        tolerance=tolerance,
    )


@dataclass(frozen=True, eq=False)
class OptimalDesignReport:
    """Result of greedy D-, E-, or A-optimal experiment selection."""

    selected_indices: tuple[int, ...]
    selected_candidates: tuple[Any, ...]
    criterion: DesignCriterion
    score: float
    fisher_report: FisherReport


def _design_objective(
    whitened: np.ndarray,
    criterion: DesignCriterion,
    tolerance: float,
) -> tuple[int, float]:
    """Rank-first design objective so greedy selection builds full rank before refining."""
    singular_values = np.linalg.svd(whitened, compute_uv=False)
    largest = singular_values[0] if singular_values.size else 0.0
    if largest == 0.0:
        return 0, -np.inf

    active = singular_values[singular_values / largest >= tolerance]
    rank = int(active.size)
    eigs = active**2
    if criterion == "D":
        return rank, float(np.sum(np.log(eigs)))
    if criterion == "E":
        return rank, float(eigs[-1])
    if criterion == "A":
        return rank, -float(np.sum(1.0 / eigs))
    raise ValueError(f"Unknown design criterion {criterion!r}; expected 'D', 'E', or 'A'")


def select_optimal_design(
    candidates: Sequence[Any],
    jacobian_fn: Callable[[Any], np.ndarray],
    parameter_names: Sequence[str],
    budget: int,
    *,
    criterion: DesignCriterion = "D",
    noise_std: float | np.ndarray = 1.0,
    tolerance: float = DEGENERACY_TOLERANCE,
) -> OptimalDesignReport:
    """Greedily choose `budget` candidate settings maximizing Fisher information.

    `jacobian_fn(candidate)` returns the sensitivity matrix at one candidate
    design point; independent candidates combine additively in the Fisher matrix
    via stacked whitened Jacobians.
    """
    if budget < 1 or budget > len(candidates):
        raise ValueError(
            f"budget must be between 1 and {len(candidates)}, got {budget}"
        )
    if criterion not in ("D", "E", "A"):
        raise ValueError(f"Unknown design criterion {criterion!r}; expected 'D', 'E', or 'A'")

    whitened_candidates = [
        _whiten_jacobian(jacobian_fn(candidate), noise_std=noise_std)
        for candidate in candidates
    ]
    n_params = len(parameter_names)
    for idx, mat in enumerate(whitened_candidates):
        if mat.shape[1] != n_params:
            raise ValueError(
                f"candidate {idx} jacobian has {mat.shape[1]} columns, expected {n_params}"
            )

    selected: list[int] = []
    remaining = list(range(len(candidates)))
    stacked = np.empty((0, n_params), dtype=float)

    for _ in range(budget):
        best_idx = remaining[0]
        best_key = (-1, -np.inf)
        for idx in remaining:
            trial = (
                whitened_candidates[idx]
                if stacked.size == 0
                else np.vstack((stacked, whitened_candidates[idx]))
            )
            key = _design_objective(trial, criterion, tolerance)
            if key > best_key:
                best_key = key
                best_idx = idx
        selected.append(best_idx)
        remaining.remove(best_idx)
        stacked = (
            whitened_candidates[best_idx]
            if stacked.size == 0
            else np.vstack((stacked, whitened_candidates[best_idx]))
        )

    final_report = _fisher_report_from_whitened(
        stacked, parameter_names, tolerance=tolerance
    )
    if criterion == "D":
        final_score = final_report.log_determinant
    elif criterion == "E":
        final_score = final_report.e_optimality
    else:
        final_score = -final_report.a_optimality

    return OptimalDesignReport(
        selected_indices=tuple(selected),
        selected_candidates=tuple(candidates[i] for i in selected),
        criterion=criterion,
        score=float(final_score),
        fisher_report=final_report,
    )


def _primes(count: int) -> list[int]:
    primes: list[int] = []
    candidate = 2
    while len(primes) < count:
        if all(candidate % p != 0 for p in primes):
            primes.append(candidate)
        candidate += 1
    return primes


def _halton_sequence(n_samples: int, dim: int) -> np.ndarray:
    """Deterministic low-discrepancy Halton points in [0, 1)^dim."""
    points = np.empty((n_samples, dim), dtype=float)
    for d, base in enumerate(_primes(dim)):
        for i in range(n_samples):
            value = 0.0
            factor = 1.0 / base
            index = i + 1
            while index > 0:
                value += factor * (index % base)
                index //= base
                factor /= base
            points[i, d] = value
    return points


@dataclass(frozen=True, eq=False)
class GlobalIdentifiabilityReport:
    """Summary of identifiability across a multi-point parameter-domain sweep."""

    parameter_names: tuple[str, ...]
    samples: np.ndarray
    ranks: np.ndarray
    min_singular_value_ratios: np.ndarray
    min_rank: int
    max_rank: int
    reports: tuple[IdentifiabilityReport, ...]

    @property
    def is_everywhere_full_rank(self) -> bool:
        return self.min_rank == len(self.parameter_names)

    @property
    def is_everywhere_degenerate(self) -> bool:
        return self.max_rank < len(self.parameter_names)


def global_identifiability_sweep(
    function: Callable[[np.ndarray], np.ndarray],
    bounds: Sequence[tuple[float, float]],
    parameter_names: Sequence[str],
    *,
    n_samples: int = 32,
    sampler: SamplerKind = "halton",
    seed: int = 0,
    tolerance: float = DEGENERACY_TOLERANCE,
    rel_step: float | None = None,
    log_space: bool = False,
    method: JacobianMethod = "finite_difference",
) -> GlobalIdentifiabilityReport:
    """Evaluate local Jacobian rank across parameter space to detect domain-wide limits."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    names = tuple(parameter_names)
    if len(bounds) != len(names):
        raise ValueError(
            f"expected {len(names)} parameter bounds, got {len(bounds)}"
        )

    bounds_array = np.asarray(bounds, dtype=float)
    if bounds_array.ndim != 2 or bounds_array.shape[1] != 2:
        raise ValueError("bounds must be a sequence of (low, high) pairs")
    lows, highs = bounds_array[:, 0], bounds_array[:, 1]
    if np.any(highs < lows):
        raise ValueError("each bound must satisfy low <= high")
    if log_space and np.any(lows <= 0.0):
        raise ValueError("log_space sweep requires strictly positive lower bounds")

    if sampler == "halton":
        unit = _halton_sequence(n_samples, len(names))
    elif sampler == "uniform":
        unit = np.random.default_rng(seed).random((n_samples, len(names)))
    else:
        raise ValueError(f"Unknown sampler {sampler!r}; expected 'halton' or 'uniform'")

    if log_space:
        samples = np.exp(
            np.log(lows)[np.newaxis, :]
            + unit * (np.log(highs) - np.log(lows))[np.newaxis, :]
        )
    else:
        samples = lows[np.newaxis, :] + unit * (highs - lows)[np.newaxis, :]

    reports = tuple(
        analyze_model(
            function,
            sample,
            names,
            tolerance=tolerance,
            rel_step=rel_step,
            log_space=log_space,
            method=method,
        )
        for sample in samples
    )
    ranks = np.array([report.rank for report in reports], dtype=int)
    min_ratios = np.array(
        [
            float(report.singular_value_ratios[-1]) if report.singular_value_ratios.size else 0.0
            for report in reports
        ],
        dtype=float,
    )

    return GlobalIdentifiabilityReport(
        parameter_names=names,
        samples=samples,
        ranks=ranks,
        min_singular_value_ratios=min_ratios,
        min_rank=int(ranks.min()),
        max_rank=int(ranks.max()),
        reports=reports,
    )
