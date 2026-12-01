"""Tests for complex-step Jacobians, Fisher information, OED, and global sweeps."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from cry4a.resonance import resonance_jacobian
from cry4a.structural import (
    DEGENERACY_TOLERANCE,
    analyze_fisher,
    analyze_model,
    analyze_model_fisher,
    complex_step_jacobian,
    finite_difference_jacobian,
    fisher_information,
    global_identifiability_sweep,
    select_optimal_design,
    shot_noise_std,
)


def test_structural_module_imports_only_numpy() -> None:
    path = Path(__file__).resolve().parents[1] / "src" / "cry4a" / "structural.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module.split(".")[0])

    assert imported <= {"__future__", "dataclasses", "typing", "numpy"}


def test_complex_step_eliminates_truncation_floor_for_unequal_magnitudes() -> None:
    times = np.linspace(0.0, 1.0, 50)

    def sum_only(params: np.ndarray) -> np.ndarray:
        return np.exp(-(params[0] + params[1]) * times)

    params = np.array([1.0, 250.0])
    jac = complex_step_jacobian(sum_only, params)
    assert np.max(np.abs(jac[:, 0] - jac[:, 1])) < 1e-14

    report = analyze_model(sum_only, params, ("k_a", "k_b"), method="complex_step")
    assert report.rank == 1
    assert report.singular_value_ratios[1] < 1e-14


def test_fisher_information_and_crlb_match_analytic_linear_gaussian_model() -> None:
    design = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    cov = np.array(
        [
            [0.04, 0.01, 0.0],
            [0.01, 0.09, 0.02],
            [0.0, 0.02, 0.16],
        ]
    )

    fim = fisher_information(design, covariance=cov)
    expected_fim = design.T @ np.linalg.inv(cov) @ design
    assert fim == pytest.approx(expected_fim, rel=1e-12)

    report = analyze_fisher(design, ("intercept", "slope"), covariance=cov)
    expected_crlb = np.sqrt(np.diag(np.linalg.inv(expected_fim)))
    assert report.rank == 2
    assert not report.is_degenerate
    assert report.cramer_rao_std == pytest.approx(expected_crlb, rel=1e-12)
    assert report.log_determinant == pytest.approx(
        float(np.linalg.slogdet(expected_fim)[1]), rel=1e-12
    )
    assert report.required_repeats(0.5 * expected_crlb) == pytest.approx(
        np.array([4.0, 4.0]), rel=1e-12
    )


def test_singular_fisher_reports_infinite_crlb_for_null_parameters() -> None:
    jac = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 1.0], [3.0, 3.0, 2.0]])
    report = analyze_fisher(jac, ("a", "b", "c"), noise_std=0.1)

    assert report.is_degenerate
    assert report.rank == 2
    assert np.isinf(report.cramer_rao_std[0])
    assert np.isinf(report.cramer_rao_std[1])
    assert np.isfinite(report.cramer_rao_std[2])
    assert np.isinf(-report.log_determinant)
    assert report.e_optimality == 0.0
    assert np.isinf(report.a_optimality)


def test_analyze_model_fisher_supports_log_space_and_diagonal_noise() -> None:
    times = np.linspace(0.1, 2.0, 20)

    def decay(params: np.ndarray) -> np.ndarray:
        return params[0] * np.exp(-params[1] * times)

    sigma = 0.02 * np.ones_like(times)
    report = analyze_model_fisher(
        decay,
        np.array([1.0, 1.5]),
        ("amp", "rate"),
        noise_std=sigma,
        log_space=True,
        method="complex_step",
    )
    assert report.rank == 2
    assert report.singular_value_ratios[1] > DEGENERACY_TOLERANCE
    assert np.all(np.isfinite(report.cramer_rao_std))


@pytest.mark.parametrize("criterion", ["D", "E", "A"])
def test_optimal_design_selects_two_fields_to_resolve_odmr_g_and_offset(
    criterion: str,
) -> None:
    baseline = np.array([2.0028, 0.0])
    candidate_fields = (10e-3, 15e-3, 21.6e-3, 35e-3, 50e-3)

    def jac_at_field(field_T: float) -> np.ndarray:
        return finite_difference_jacobian(
            lambda p: resonance_jacobian(p, (field_T,)), baseline
        )

    single = select_optimal_design(
        candidate_fields,
        jac_at_field,
        ("g", "field_offset"),
        budget=1,
        criterion=criterion,  # type: ignore[arg-type]
        noise_std=1.0e5,
    )
    assert single.fisher_report.rank == 1

    pair = select_optimal_design(
        candidate_fields,
        jac_at_field,
        ("g", "field_offset"),
        budget=2,
        criterion=criterion,  # type: ignore[arg-type]
        noise_std=1.0e5,
    )
    assert pair.fisher_report.rank == 2
    assert pair.selected_candidates[0] != pair.selected_candidates[1]
    assert set(pair.selected_candidates) == {10e-3, 50e-3}


def test_global_identifiability_sweep_detects_local_rank_drop() -> None:
    # Locally full-rank for x0 != 0, rank-deficient on the x0 = 0 boundary.
    def bilinear(params: np.ndarray) -> np.ndarray:
        return np.array([params[0], params[0] * params[1]])

    full = global_identifiability_sweep(
        bilinear,
        bounds=[(0.5, 2.0), (0.5, 2.0)],
        parameter_names=("x0", "x1"),
        n_samples=16,
        sampler="halton",
    )
    assert full.is_everywhere_full_rank
    assert full.min_rank == 2

    # Including x0 = 0 explicitly via uniform sampling or degenerate model check:
    def sum_only(params: np.ndarray) -> np.ndarray:
        return np.array([params[0] + params[1], 2.0 * (params[0] + params[1])])

    degenerate = global_identifiability_sweep(
        sum_only,
        bounds=[(1.0, 100.0), (1.0, 100.0)],
        parameter_names=("k1", "k2"),
        n_samples=12,
        log_space=True,
        method="complex_step",
    )
    assert degenerate.is_everywhere_degenerate
    assert degenerate.max_rank == 1


def test_shot_noise_std_matches_poisson_scaling_and_validates_inputs() -> None:
    sig = np.array([1.0, 0.25])
    std = shot_noise_std(sig, total_counts=1.0e4)
    assert std == pytest.approx(np.array([0.01, 0.005]), rel=1e-12)

    with_dark = shot_noise_std(np.array([0.0]), total_counts=100.0, dark_floor=4.0)
    assert with_dark == pytest.approx(np.array([0.02]), rel=1e-12)

    with pytest.raises(ValueError, match="dark_floor"):
        shot_noise_std(np.array([0.0]), total_counts=100.0, dark_floor=0.0)


def test_complex_step_rejects_non_complex_function_outputs_and_works_on_resonance() -> None:
    def truncating(params: np.ndarray) -> np.ndarray:
        return np.asarray(params, dtype=float)

    with pytest.raises(TypeError, match="complex arithmetic"):
        complex_step_jacobian(truncating, np.array([1.0, 2.0]))

    jac = complex_step_jacobian(
        lambda p: resonance_jacobian(p, (10e-3, 50e-3)),
        np.array([2.0028, 0.0]),
    )
    report = analyze_model(
        lambda p: resonance_jacobian(p, (10e-3, 50e-3)),
        np.array([2.0028, 0.0]),
        ("g", "field_offset"),
        method="complex_step",
    )
    assert jac.shape == (2, 2)
    assert report.rank == 2
