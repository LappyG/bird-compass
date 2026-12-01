"""Bayesian MCMC posterior inference, Laplace calibration, and Bayes factors.

Exposes posterior ridges, multi-modal / flat non-identifiable manifolds, and
calibrated Bayes-factor detection limits near nested boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from cry4a.provenance import (
    MeasurementKind,
    ProvenanceConditions,
    ProvenanceManifest,
    ProvenanceRecord,
)
from cry4a.structural import finite_difference_jacobian, fisher_information


@dataclass(frozen=True, eq=False)
class PosteriorSummary:
    """MCMC posterior summary alongside Laplace-calibrated precision."""

    parameter_names: tuple[str, ...]
    samples: np.ndarray
    acceptance_rate: float
    posterior_mean: np.ndarray
    posterior_std: np.ndarray
    credible_intervals_95: np.ndarray
    effective_sample_size: np.ndarray
    laplace_std: np.ndarray
    log_space: bool


def _estimate_ess(chain: np.ndarray) -> np.ndarray:
    """Batch-means / lag-autocorrelation ESS estimate per parameter."""
    n = chain.shape[0]
    ess = np.empty(chain.shape[1], dtype=float)
    for col in range(chain.shape[1]):
        x = chain[:, col] - np.mean(chain[:, col])
        var = float(np.dot(x, x))
        if var <= 0.0:
            ess[col] = float(n)
            continue
        max_lag = min(n // 3, 50)
        tau = 1.0
        for lag in range(1, max_lag):
            acf = float(np.dot(x[:-lag], x[lag:])) / var
            if acf <= 0.0:
                break
            tau += 2.0 * acf
        ess[col] = max(1.0, float(n) / tau)
    return ess


def run_mcmc_posterior(
    forward: Callable[[np.ndarray], np.ndarray],
    data: np.ndarray,
    noise_std: float | np.ndarray,
    prior_mean: Sequence[float],
    prior_std: Sequence[float],
    parameter_names: Sequence[str],
    *,
    n_steps: int = 1600,
    burn_in: int = 400,
    seed: int = 0,
    log_space: bool = False,
    bounds: Sequence[tuple[float, float]] | None = None,
    initial_params: Sequence[float] | None = None,
    adapt_proposal: bool = True,
) -> PosteriorSummary:
    """Adaptive Metropolis-Hastings sampler in linear or log parameter space.

    When `log_space=True`, `prior_mean` is in linear parameter units (transformed
    via `np.log`), while `prior_std` is the Gaussian std in log-parameter units
    (natural log), matching `log_sensitivity_jacobian`.

    When `adapt_proposal=True`, step scale and empirical proposal covariance are
    adapted strictly during `burn_in` and then frozen for the stationary sampling
    phase so detailed balance is preserved.
    """
    if n_steps <= burn_in:
        raise ValueError("n_steps must exceed burn_in")
    names = tuple(parameter_names)
    n_dim = len(names)
    p_mean = np.asarray(prior_mean, dtype=float)
    p_std = np.asarray(prior_std, dtype=float)
    data_arr = np.asarray(data, dtype=float)
    sigma = np.asarray(noise_std, dtype=float)

    if p_mean.size != n_dim or p_std.size != n_dim:
        raise ValueError("prior_mean, prior_std, and parameter_names must have equal length")
    if np.any(p_std <= 0.0):
        raise ValueError("prior_std must be strictly positive")

    mu_u = np.log(p_mean) if log_space else p_mean.copy()
    if bounds is not None:
        lo_u = np.array(
            [np.log(b[0]) if log_space else b[0] for b in bounds], dtype=float
        )
        hi_u = np.array(
            [np.log(b[1]) if log_space else b[1] for b in bounds], dtype=float
        )
    else:
        lo_u = np.full(n_dim, -np.inf)
        hi_u = np.full(n_dim, np.inf)

    def to_params(u: np.ndarray) -> np.ndarray:
        return np.exp(u) if log_space else u

    def log_post(u: np.ndarray) -> float:
        if np.any(u < lo_u) or np.any(u > hi_u):
            return -np.inf
        pred = np.asarray(forward(to_params(u)), dtype=float)
        ll = -0.5 * float(np.sum(((pred - data_arr) / sigma) ** 2))
        lp = -0.5 * float(np.sum(((u - mu_u) / p_std) ** 2))
        return ll + lp

    if initial_params is not None:
        init_arr = np.asarray(initial_params, dtype=float)
        if init_arr.size != n_dim:
            raise ValueError("initial_params must match parameter_names length")
        u_init = np.log(init_arr) if log_space else init_arr.copy()
    else:
        u_init = mu_u.copy()
    u_init = np.clip(u_init, lo_u + 1e-12 * np.where(np.isfinite(lo_u), 1.0, 0.0),
                     hi_u - 1e-12 * np.where(np.isfinite(hi_u), 1.0, 0.0))

    # Laplace posterior precision at starting center for calibration & initial proposal scaling.
    p_init = to_params(u_init)
    jac = finite_difference_jacobian(forward, p_init)
    if log_space:
        jac = jac * p_init[np.newaxis, :]
    fim = fisher_information(jac, noise_std=noise_std)
    prior_prec = np.diag(1.0 / (p_std**2))
    laplace_cov = np.linalg.inv(prior_prec + fim)
    laplace_std = np.sqrt(np.diag(laplace_cov))

    base_cov = laplace_cov + 1e-12 * np.eye(n_dim)
    step_scale = 2.38 / np.sqrt(n_dim)
    log_scale = float(np.log(step_scale))
    prop_chol = np.exp(log_scale) * np.linalg.cholesky(base_cov)

    rng = np.random.default_rng(seed)
    u_curr = u_init.copy()
    lp_curr = log_post(u_curr)
    chain_u = np.empty((n_steps, n_dim), dtype=float)
    accepted = 0
    adapt_window = max(25, min(100, burn_in // 4)) if burn_in > 0 else 0
    window_acc = 0

    for step in range(n_steps):
        u_prop = u_curr + prop_chol @ rng.normal(size=n_dim)
        lp_prop = log_post(u_prop)
        accept = np.isfinite(lp_prop) and np.log(rng.random()) < (lp_prop - lp_curr)
        if accept:
            u_curr = u_prop
            lp_curr = lp_prop
            accepted += 1
            if step < burn_in:
                window_acc += 1
        chain_u[step] = u_curr

        if adapt_proposal and step < burn_in and adapt_window > 0:
            # Robbins-Monro scale update every step and covariance refresh periodically during burn-in.
            gamma = 0.5 / ((step + 10.0) ** 0.6)
            log_scale = float(np.clip(log_scale + gamma * ((1.0 if accept else 0.0) - 0.30), -6.0, 4.0))
            if (step + 1) % adapt_window == 0:
                start_idx = max(0, (step + 1) // 2)
                hist = chain_u[start_idx : step + 1]
                if hist.shape[0] >= max(10, 4 * n_dim):
                    emp_cov = np.cov(hist, rowvar=False, ddof=1)
                    emp_cov = np.atleast_2d(emp_cov)
                    if np.all(np.isfinite(emp_cov)) and np.all(np.linalg.eigvalsh(emp_cov) > 1e-14):
                        base_cov = 0.9 * emp_cov + 0.1 * laplace_cov + 1e-12 * np.eye(n_dim)
                # Reset log_scale toward 2.38/sqrt(d) after refreshing covariance, or shrink if stuck.
                if window_acc == 0:
                    log_scale = max(-6.0, log_scale - 0.7)
                elif (step + 1) == burn_in:
                    # Freeze final adapted proposal at the end of burn-in.
                    pass
                prop_chol = np.exp(log_scale) * np.linalg.cholesky(base_cov)
                window_acc = 0
            elif (step + 1) == burn_in:
                prop_chol = np.exp(log_scale) * np.linalg.cholesky(base_cov)

    kept_u = chain_u[burn_in:]
    samples = np.exp(kept_u) if log_space else kept_u
    return PosteriorSummary(
        parameter_names=names,
        samples=samples,
        acceptance_rate=float(accepted / n_steps),
        posterior_mean=np.mean(samples, axis=0),
        posterior_std=np.std(samples, axis=0, ddof=1),
        credible_intervals_95=np.percentile(samples, [2.5, 97.5], axis=0).T,
        effective_sample_size=_estimate_ess(kept_u),
        laplace_std=laplace_std,
        log_space=log_space,
    )


@dataclass(frozen=True)
class BayesFactorReport:
    """BIC-calibrated Bayes factor comparing a nested null vs alternative model."""

    log_bayes_factor_10: float
    bayes_factor_10: float
    delta_chi2: float
    verdict: str


def bayes_factor_nested(
    null_prediction: np.ndarray,
    alt_prediction: np.ndarray,
    data: np.ndarray,
    noise_std: float | np.ndarray,
    *,
    extra_params: int = 1,
) -> BayesFactorReport:
    """Laplace/BIC-calibrated Bayes factor BF_10 for nested model comparison."""
    null_arr = np.asarray(null_prediction, dtype=float)
    alt_arr = np.asarray(alt_prediction, dtype=float)
    data_arr = np.asarray(data, dtype=float)
    sigma = np.asarray(noise_std, dtype=float)
    n_obs = data_arr.size

    chi2_null = float(np.sum(((null_arr - data_arr) / sigma) ** 2))
    chi2_alt = float(np.sum(((alt_arr - data_arr) / sigma) ** 2))
    delta_chi2 = chi2_null - chi2_alt
    log_bf = 0.5 * delta_chi2 - 0.5 * extra_params * float(np.log(max(n_obs, 1)))

    if log_bf > 3.0:
        verdict = "strong_alt"
    elif log_bf < -1.0:
        verdict = "favors_null"
    else:
        verdict = "inconclusive"

    capped = float(np.clip(log_bf, -700.0, 700.0))
    return BayesFactorReport(
        log_bayes_factor_10=float(log_bf),
        bayes_factor_10=float(np.exp(capped)),
        delta_chi2=delta_chi2,
        verdict=verdict,
    )


def build_synthetic_twin_record(
    name: str,
    value: float,
    unit: str,
    doi: str,
    source_location: str,
    uncertainty: float,
    source_model: str,
    conditions: ProvenanceConditions,
) -> ProvenanceManifest:
    """Construct a provenance-guarded synthetic-twin manifest tied to a published benchmark."""
    record = ProvenanceRecord(
        name=name,
        value=float(value),
        unit=unit,
        doi=doi,
        source_location=source_location,
        kind=MeasurementKind.SYNTHETIC_TWIN,
        conditions=conditions,
        uncertainty=float(uncertainty),
        source_model=source_model,
    )
    return ProvenanceManifest(records=(record,), allow_mixed_kinds=False)
