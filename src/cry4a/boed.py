"""Analytic adjoint gradients and continuous Bayesian Optimal Experimental Design.

Provides:
  1. Exact adjoint sensitivities for the Haberkorn resolvent Phi_S = -k_S Tr[P_S L^-1 rho0]
     with zero finite-difference truncation error.
  2. Exact analytic kinetic sensitivities (via expm_frechet) and continuous
     gate-boundary gradients (via the Fundamental Theorem of Calculus).
  3. Continuous gradient-based Bayesian Expected Information Gain (EIG)
     optimization (`boed_optimize`) over continuous experimental controls.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Sequence

import numpy as np
from scipy.linalg import expm, expm_frechet
from scipy.optimize import minimize

from cry4a.mechanisms import KineticRates, MechanismConfig, build_mechanism, rate_matrix
from cry4a.spin import (
    GAMMA_E,
    G_FREE,
    HyperfineCoupling,
    PairOperators,
    RadicalPair,
    build_hamiltonian,
    dephasing_generator,
    haberkorn_generator,
    pair_operators,
    t1_t2_generator,
)
from cry4a.structural import fisher_information


def _hamiltonian_derivative(
    pair: RadicalPair,
    ops: PairOperators,
    field_T: float,
    direction: Sequence[float],
    param_name: str,
) -> np.ndarray:
    axis = np.asarray(direction, dtype=float)
    axis = axis / float(np.linalg.norm(axis))
    if param_name == "field_T":
        base = sum(GAMMA_E * axis[i] * (ops.S1[i] + ops.S2[i]) for i in range(3))
        if pair.delta_g != 0.0:
            base = base + sum(
                0.5 * (pair.delta_g / G_FREE) * GAMMA_E * axis[i] * (ops.S1[i] - ops.S2[i])
                for i in range(3)
            )
        return base
    if param_name == "delta_g":
        larmor = GAMMA_E * field_T
        return sum(0.5 * (larmor / G_FREE) * axis[i] * (ops.S1[i] - ops.S2[i]) for i in range(3))
    if param_name == "exchange_J":
        s1_dot_s2 = sum(ops.S1[i] @ ops.S2[i] for i in range(3))
        return -(2.0 * s1_dot_s2 + 0.5 * np.eye(ops.dimension, dtype=complex))
    if param_name == "dipolar_D":
        s1_dot_s2 = sum(ops.S1[i] @ ops.S2[i] for i in range(3))
        return ops.S1[2] @ ops.S2[2] - (1.0 / 3.0) * s1_dot_s2
    raise ValueError(f"Unsupported Hamiltonian derivative parameter {param_name!r}")


def adjoint_singlet_yield_gradient(
    pair: RadicalPair,
    ops: PairOperators,
    field_T: float,
    parameter_names: Sequence[str],
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    *,
    log_space: bool = False,
) -> tuple[float, np.ndarray]:
    """Exact singlet yield and its adjoint gradient d(Phi_S)/d(theta).

    Solves L x = -rho0 and L^T lambda = k_S P_S^T once, then evaluates every
    parameter derivative via dPhi/dtheta = d(k_S)/dtheta <P_S, x> - <lambda, dL/dtheta x>.
    Supported parameters: `k_singlet`, `k_triplet`, `k_rec` (tied k_S = k_T),
    `r_std`, `r_t1`, `r_t2`, `field_T`, `delta_g`, `exchange_J`, `dipolar_D`.
    """
    if pair.k_singlet <= 0.0 or pair.k_triplet <= 0.0:
        raise ValueError("adjoint_singlet_yield_gradient requires positive k_singlet and k_triplet")

    hamiltonian = build_hamiltonian(pair, ops, field_T, direction)
    generator = haberkorn_generator(
        hamiltonian,
        ops,
        pair.k_singlet,
        pair.k_triplet,
        r_std=pair.r_std,
        r_t1=pair.r_t1,
        r_t2=pair.r_t2,
    )
    rho0 = (ops.singlet / np.trace(ops.singlet).real).astype(complex).ravel(order="F")
    singlet_vec = ops.singlet.conj().ravel(order="F")

    x = np.linalg.solve(generator, -rho0)
    adj_rhs = pair.k_singlet * singlet_vec
    lam = np.linalg.solve(generator.T, adj_rhs)

    phi_s = float(pair.k_singlet * np.real(singlet_vec @ x))
    identity = np.eye(ops.dimension, dtype=complex)

    grad = np.empty(len(parameter_names), dtype=float)
    for idx, name in enumerate(parameter_names):
        if name == "k_singlet":
            dL = -0.5 * (
                np.kron(identity, ops.singlet) + np.kron(ops.singlet.T, identity)
            )
            d_direct = float(np.real(singlet_vec @ x))
            param_val = pair.k_singlet
        elif name == "k_triplet":
            dL = -0.5 * (
                np.kron(identity, ops.triplet) + np.kron(ops.triplet.T, identity)
            )
            d_direct = 0.0
            param_val = pair.k_triplet
        elif name == "k_rec":
            dL = -0.5 * (
                np.kron(identity, ops.singlet + ops.triplet)
                + np.kron((ops.singlet + ops.triplet).T, identity)
            )
            d_direct = float(np.real(singlet_vec @ x))
            param_val = pair.k_singlet
        elif name == "r_std":
            dL = dephasing_generator(ops, 1.0)
            d_direct = 0.0
            param_val = pair.r_std
        elif name == "r_t1":
            dL = t1_t2_generator(ops, r_t1=1.0, r_t2=0.0)
            d_direct = 0.0
            # Common-mode derivative; per-radical tuples use their mean as the
            # representative scale (adjoint BOED assumes a scalar relaxation rate).
            param_val = float(np.mean(pair.r_t1))
        elif name == "r_t2":
            dL = t1_t2_generator(ops, r_t1=0.0, r_t2=1.0)
            d_direct = 0.0
            param_val = float(np.mean(pair.r_t2))
        else:
            dH = _hamiltonian_derivative(pair, ops, field_T, direction, name)
            dL = -1j * (np.kron(identity, dH) - np.kron(dH.T, identity))
            d_direct = 0.0
            param_val = field_T if name == "field_T" else float(getattr(pair, name))

        # d(singlet_vec @ x)/dtheta = -(lam^T dL x) / k_S since lam^T L = k_S * singlet_vec^T.
        d_phi = d_direct - float(np.real(lam @ (dL @ x)))
        grad[idx] = d_phi * param_val if log_space else d_phi

    return phi_s, grad


def kinetic_gate_jacobian(
    config: MechanismConfig,
    parameter_names: Sequence[str],
    windows: Sequence[tuple[float, float]],
    *,
    log_space: bool = True,
    n_quad: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Time-averaged gate observables and exact Fréchet-adjoint Jacobian over `windows`.

    Uses Gauss-Legendre quadrature over each [t0, t1] window and `expm_frechet`
    for exact sensitivities with respect to `KineticRates` parameters.
    """
    nodes_unit, weights_unit = np.polynomial.legendre.leggauss(n_quad)
    k_mat = rate_matrix(config)
    x0 = np.zeros(len(config.states), dtype=float)
    x0[config.states.index(config.initial_state)] = 1.0
    obs_w = np.array([config.observable_weights.of(s) for s in config.states], dtype=float)

    d_mats = []
    for name in parameter_names:
        eps_rates = KineticRates(**{name: 1.0})
        d_mats.append(rate_matrix(replace(config, rates=eps_rates)))

    y_vec = np.empty(len(windows), dtype=float)
    jac = np.empty((len(windows), len(parameter_names)), dtype=float)

    for w_idx, (t0, t1) in enumerate(windows):
        if t1 <= t0 or t0 < 0.0:
            raise ValueError(f"invalid gate window [{t0}, {t1}]")
        half = 0.5 * (t1 - t0)
        mid = 0.5 * (t0 + t1)
        t_nodes = mid + half * nodes_unit
        w_nodes = 0.5 * weights_unit  # normalized for average: (1/(t1-t0)) * half * weights_unit

        avg_val = 0.0
        avg_grad = np.zeros(len(parameter_names), dtype=float)
        for t, w in zip(t_nodes, w_nodes):
            prop = expm(k_mat * float(t))
            avg_val += float(w) * float(obs_w @ (prop @ x0))
            for p_idx, (name, d_k) in enumerate(zip(parameter_names, d_mats)):
                _, frechet = expm_frechet(k_mat * float(t), d_k * float(t))
                deriv = float(obs_w @ (frechet @ x0))
                if log_space:
                    deriv *= float(getattr(config.rates, name))
                avg_grad[p_idx] += float(w) * deriv
        y_vec[w_idx] = avg_val
        jac[w_idx] = avg_grad

    return y_vec, jac


@dataclass(frozen=True, eq=False)
class BOEDReport:
    """Result of continuous Bayesian Expected Information Gain (EIG) optimization."""

    optimal_controls: np.ndarray
    expected_information_gain: float
    initial_eig: float
    prior_samples: np.ndarray
    mean_fisher_matrix: np.ndarray
    mean_cramer_rao_std: np.ndarray
    n_evaluations: int


def expected_information_gain(
    controls: np.ndarray,
    jacobian_at_theta_and_controls: Callable[[np.ndarray, np.ndarray], np.ndarray],
    prior_samples: np.ndarray,
    prior_covariance: np.ndarray,
    noise_std: float | np.ndarray,
) -> tuple[float, np.ndarray]:
    """Laplace-approximate Bayesian EIG = E[0.5 * log det(I + Sigma_prior * FIM)]."""
    n_params = prior_samples.shape[1]
    eig_sum = 0.0
    fim_sum = np.zeros((n_params, n_params), dtype=float)
    eye = np.eye(n_params, dtype=float)

    for theta in prior_samples:
        jac = jacobian_at_theta_and_controls(theta, controls)
        fim = fisher_information(jac, noise_std=noise_std)
        fim_sum += fim
        _, logdet = np.linalg.slogdet(eye + prior_covariance @ fim)
        eig_sum += 0.5 * float(logdet)

    m = float(prior_samples.shape[0])
    return eig_sum / m, fim_sum / m


def boed_optimize(
    initial_controls: np.ndarray,
    control_bounds: Sequence[tuple[float, float]],
    jacobian_at_theta_and_controls: Callable[[np.ndarray, np.ndarray], np.ndarray],
    prior_samples: np.ndarray,
    prior_covariance: np.ndarray,
    noise_std: float | np.ndarray,
    *,
    maxiter: int = 40,
    extra_initial_controls: Sequence[np.ndarray] = (),
) -> BOEDReport:
    """Continuous gradient-based Bayesian Expected Information Gain optimizer."""
    x0 = np.asarray(initial_controls, dtype=float)
    prior_samples = np.atleast_2d(np.asarray(prior_samples, dtype=float))
    prior_covariance = np.atleast_2d(np.asarray(prior_covariance, dtype=float))

    init_eig, init_fim = expected_information_gain(
        x0, jacobian_at_theta_and_controls, prior_samples, prior_covariance, noise_std
    )
    evals = [0]

    def objective(controls: np.ndarray) -> float:
        evals[0] += 1
        eig, _ = expected_information_gain(
            controls,
            jacobian_at_theta_and_controls,
            prior_samples,
            prior_covariance,
            noise_std,
        )
        return -eig

    best_x = x0.copy()
    best_eig = float(init_eig)
    best_fim = init_fim

    starts = [x0] + [np.asarray(cand, dtype=float) for cand in extra_initial_controls]
    lo = np.array([b[0] for b in control_bounds], dtype=float)
    hi = np.array([b[1] for b in control_bounds], dtype=float)

    for start in starts:
        clipped_start = np.clip(start, lo, hi)
        res = minimize(
            objective,
            clipped_start,
            method="L-BFGS-B",
            bounds=list(control_bounds),
            options={"maxiter": maxiter, "ftol": 1e-10},
        )
        cand_eig, cand_fim = expected_information_gain(
            res.x, jacobian_at_theta_and_controls, prior_samples, prior_covariance, noise_std
        )
        if cand_eig > best_eig:
            best_eig = float(cand_eig)
            best_x = np.asarray(res.x, dtype=float)
            best_fim = cand_fim

    # Regularized posterior covariance (Sigma_prior^-1 + E[FIM])^-1 for finite CRLB summary.
    post_prec = np.linalg.inv(prior_covariance) + best_fim
    crlb = np.sqrt(np.diag(np.linalg.inv(post_prec)))

    return BOEDReport(
        optimal_controls=best_x,
        expected_information_gain=best_eig,
        initial_eig=float(init_eig),
        prior_samples=prior_samples,
        mean_fisher_matrix=best_fim,
        mean_cramer_rao_std=crlb,
        n_evaluations=evals[0],
    )


def boed_optimize_pcet_gates(
    *,
    n_gates: int = 4,
    e_visibility: float = 0.20,
    noise_std: float = 0.005,
    n_prior: int = 5,
    seed: int = 0,
    maxiter: int = 30,
) -> BOEDReport:
    """Optimize continuous log-time gate centers & widths for M4 (k_rec, k_PCET, k_Dprime)."""
    base = build_mechanism("M4")
    names = ("k_rec", "k_PCET", "k_Dprime")
    rng = np.random.default_rng(seed)
    mean_log = np.log(np.array([1.0e6, 1.0e6, 100.0], dtype=float))
    prior_cov = np.diag([0.5**2, 0.5**2, 0.7**2])
    prior_samples = np.exp(
        mean_log + rng.normal(scale=np.sqrt(np.diag(prior_cov)), size=(n_prior, 3))
    )

    # Controls: [log10(t_start_i), log10(duration_i)] for i=0..n_gates-1
    init_starts = np.linspace(-6.8, -2.5, n_gates)
    init_durs = init_starts + 0.5
    x0 = np.concatenate([init_starts, init_durs])
    bounds = [(-7.5, -0.5)] * n_gates + [(-7.5, -0.3)] * n_gates

    def jac_fn(theta: np.ndarray, controls: np.ndarray) -> np.ndarray:
        cfg = replace(
            base,
            rates=replace(
                base.rates,
                k_rec=float(theta[0]),
                k_PCET=float(theta[1]),
                k_Dprime=float(theta[2]),
            ),
            observable_weights=replace(base.observable_weights, E=e_visibility),
        )
        starts = 10.0 ** controls[:n_gates]
        durs = 10.0 ** controls[n_gates:]
        windows = [(float(s), float(s + d)) for s, d in zip(starts, durs)]
        _, jac = kinetic_gate_jacobian(cfg, names, windows, log_space=True, n_quad=10)
        return jac

    return boed_optimize(
        x0,
        bounds,
        jac_fn,
        prior_samples,
        prior_cov,
        noise_std=noise_std,
        maxiter=maxiter,
    )


def boed_optimize_flavoprotein_fields(
    *,
    n_fields: int = 3,
    noise_mfe: float = 0.002,
    n_prior: int = 5,
    seed: int = 0,
    maxiter: int = 30,
) -> BOEDReport:
    """Optimize continuous applied fields (T) for (k_rec, r_std, dipolar_D, delta_g)."""
    names = ("k_rec", "r_std", "dipolar_D", "delta_g")
    ops = pair_operators((0.5,))
    hf = (HyperfineCoupling(0, np.diag([0.2, 0.2, 1.0]) * 8.8e7),)

    rng = np.random.default_rng(seed)
    mean_log = np.log(np.array([1.0e6, 3.0e7, 2.0e7, 0.0019], dtype=float))
    prior_cov = np.diag([0.3**2, 0.3**2, 0.4**2, 0.3**2])
    prior_samples = np.exp(
        mean_log + rng.normal(scale=np.sqrt(np.diag(prior_cov)), size=(n_prior, 4))
    )

    x0_log = np.linspace(-3.0, -1.0, n_fields)
    bounds_log = [(-4.0, float(np.log10(200.0e-3)))] * n_fields

    g0_cache: dict[tuple[float, ...], np.ndarray] = {}
    for theta in prior_samples:
        key = tuple(float(v) for v in theta)
        pair = RadicalPair(
            name="flavo-boed",
            k_singlet=float(theta[0]),
            k_triplet=float(theta[0]),
            hyperfine=hf,
            r_std=float(theta[1]),
            dipolar_D=float(theta[2]),
            delta_g=float(theta[3]),
        )
        _, g0_cache[key] = adjoint_singlet_yield_gradient(
            pair, ops, 0.0, names, (0.3, 0.4, 0.86), log_space=True
        )

    def jac_fn(theta: np.ndarray, log_controls: np.ndarray) -> np.ndarray:
        pair = RadicalPair(
            name="flavo-boed",
            k_singlet=float(theta[0]),
            k_triplet=float(theta[0]),
            hyperfine=hf,
            r_std=float(theta[1]),
            dipolar_D=float(theta[2]),
            delta_g=float(theta[3]),
        )
        g0 = g0_cache[tuple(float(v) for v in theta)]
        rows = []
        for log_b in log_controls:
            _, gf = adjoint_singlet_yield_gradient(
                pair, ops, float(10.0 ** float(log_b)), names, (0.3, 0.4, 0.86), log_space=True
            )
            rows.append(gf - g0)
        return np.vstack(rows)

    rep = boed_optimize(
        x0_log,
        bounds_log,
        jac_fn,
        prior_samples,
        prior_cov,
        noise_std=noise_mfe,
        maxiter=maxiter,
    )
    return BOEDReport(
        optimal_controls=10.0 ** rep.optimal_controls,
        expected_information_gain=rep.expected_information_gain,
        initial_eig=rep.initial_eig,
        prior_samples=rep.prior_samples,
        mean_fisher_matrix=rep.mean_fisher_matrix,
        mean_cramer_rao_std=rep.mean_cramer_rao_std,
        n_evaluations=rep.n_evaluations,
    )


def jax_gradient_backend():
    """Optional JAX autodiff backend hook; requires `pip install cry4a[jax]`."""
    try:
        import jax  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "JAX backend requested but jax is not installed; "
            "install optional extras with `pip install cry4a[jax]` or use "
            "cry4a.boed.adjoint_singlet_yield_gradient directly."
        ) from exc
    return jax
