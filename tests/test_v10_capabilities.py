"""Tests for v1.0 coherent hopping, T1/T2 relaxation, BOED, MCMC, adapters, and Atlas."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cry4a.adapters import MolSpinOutputAdapter, RadicalPyAdapter
from cry4a.boed import (
    adjoint_singlet_yield_gradient,
    boed_optimize_flavoprotein_fields,
    boed_optimize_pcet_gates,
    kinetic_gate_jacobian,
)
from cry4a.coherent import (
    coherent_hopping_kinetics,
    coherent_singlet_yield,
    coherent_time_resolved_b_half,
)
from cry4a.inference import (
    bayes_factor_nested,
    build_synthetic_twin_record,
    run_mcmc_posterior,
)
from cry4a.mechanisms import KineticRates, State, build_mechanism
from cry4a.provenance import MeasurementKind, ProvenanceConditions, ProvenanceManifest
from cry4a.reproduce import run_reproduction
from cry4a.resonance import resonance_jacobian
from cry4a.spin import (
    B_EARTH,
    HyperfineCoupling,
    RadicalPair,
    build_hamiltonian,
    haberkorn_generator,
    pair_operators,
    singlet_probability,
    singlet_yield,
    t1_t2_generator,
)
from cry4a.structural import finite_difference_jacobian


def test_t1_and_t2_generators_preserve_trace_and_match_sparse_solver() -> None:
    ops = pair_operators()
    gen_t1 = t1_t2_generator(ops, r_t1=2.0e6, r_t2=0.0)
    gen_t2 = t1_t2_generator(ops, r_t1=0.0, r_t2=5.0e6)
    eye_vec = np.eye(ops.dimension, dtype=complex).ravel(order="F")
    assert np.max(np.abs(eye_vec @ gen_t1)) < 1e-12
    assert np.max(np.abs(eye_vec @ gen_t2)) < 1e-12

    pair = RadicalPair(
        name="relax",
        k_singlet=1.0e6,
        k_triplet=2.0e6,
        r_std=1.0e7,
        r_t1=2.0e6,
        r_t2=5.0e6,
        hyperfine=(HyperfineCoupling(0, np.diag([0.2, 0.2, 1.0]) * 8.8e7),),
    )
    ops1 = pair_operators(pair.nuclear_spins)
    h1 = build_hamiltonian(pair, ops1, B_EARTH)
    y_dense = singlet_yield(
        h1, ops1, pair.k_singlet, pair.k_triplet, pair.r_std, r_t1=pair.r_t1, r_t2=pair.r_t2
    )
    y_sparse = singlet_yield(
        h1,
        ops1,
        pair.k_singlet,
        pair.k_triplet,
        pair.r_std,
        sparse=True,
        r_t1=pair.r_t1,
        r_t2=pair.r_t2,
    )
    assert y_sparse == pytest.approx(y_dense, rel=1e-11, abs=1e-12)

    # Trace check on full Haberkorn + T1/T2 generator with kS=kT=0.
    gen0 = haberkorn_generator(h1, ops1, 0.0, 0.0, r_std=1e7, r_t1=2e6, r_t2=5e6)
    eye1 = np.eye(ops1.dimension, dtype=complex).ravel(order="F")
    assert np.max(np.abs(eye1 @ gen0)) < 1e-9


def test_coherent_hopping_matches_decoupled_limit_and_carries_coherence() -> None:
    # 1. Decoupled limit k_CD = k_DC = 0 matches single-pair dynamics exactly.
    m3 = build_mechanism("M3")
    decoupled = replace(
        m3, rates=KineticRates(k_CD=0.0, k_DC=0.0, k_C=1.0e6, k_rec=1.0e6)
    )
    times = np.linspace(0.0, 2.0e-6, 41)
    kin = coherent_hopping_kinetics(decoupled, times, field_T=B_EARTH)

    pair_c = decoupled.pair_of(State.C)
    ops_c = pair_operators(pair_c.nuclear_spins)
    p_s_single = singlet_probability(
        build_hamiltonian(pair_c, ops_c, B_EARTH), ops_c, 1.0e6, 1.0e6, times
    )
    assert kin["singlet_probabilities"][State.C] == pytest.approx(p_s_single, abs=1e-10)
    assert np.max(np.abs(kin["populations"][State.D])) == 0.0

    # 2. Coupled M3 carries spin coherence into RP_D and computes finite B_1/2(t).
    y_m3 = coherent_singlet_yield(m3, field_T=B_EARTH)
    assert 0.0 < y_m3 < 1.0
    b_half = coherent_time_resolved_b_half(m3, times, (0.0, 50e-6, 500e-6, 3.0e-3))
    assert b_half.shape == (41,)
    assert np.any(np.isfinite(b_half))


def test_analytic_adjoint_and_continuous_boed_optimize_eig() -> None:
    pair = RadicalPair(
        name="adj",
        k_singlet=1.2e6,
        k_triplet=1.8e6,
        r_std=3.0e7,
        r_t1=2.0e6,
        r_t2=5.0e6,
        exchange_J=1.0e7,
        dipolar_D=-4.0e6,
        delta_g=0.002,
        hyperfine=(HyperfineCoupling(0, np.diag([0.2, 0.2, 1.0]) * 8.8e7),),
    )
    ops = pair_operators(pair.nuclear_spins)
    names = (
        "k_singlet",
        "k_triplet",
        "r_std",
        "r_t1",
        "r_t2",
        "field_T",
        "delta_g",
        "exchange_J",
        "dipolar_D",
    )
    _, grad_adj = adjoint_singlet_yield_gradient(
        pair, ops, 20e-3, names, (0.3, 0.4, 0.86), log_space=True
    )
    base = np.array(
        [
            pair.k_singlet,
            pair.k_triplet,
            pair.r_std,
            pair.r_t1,
            pair.r_t2,
            20e-3,
            pair.delta_g,
            pair.exchange_J,
            pair.dipolar_D,
        ]
    )

    def fd_fn(p: np.ndarray) -> np.ndarray:
        pr = RadicalPair(
            name="fd",
            k_singlet=p[0],
            k_triplet=p[1],
            r_std=p[2],
            r_t1=p[3],
            r_t2=p[4],
            delta_g=p[6],
            exchange_J=p[7],
            dipolar_D=p[8],
            hyperfine=pair.hyperfine,
        )
        return np.array(
            [
                singlet_yield(
                    build_hamiltonian(pr, ops, p[5], (0.3, 0.4, 0.86)),
                    ops,
                    p[0],
                    p[1],
                    p[2],
                    r_t1=p[3],
                    r_t2=p[4],
                )
            ]
        )

    grad_fd = finite_difference_jacobian(fd_fn, base)[0] * base
    assert grad_adj == pytest.approx(grad_fd, rel=1e-5, abs=1e-9)

    # Kinetic gate Jacobian check
    m4 = build_mechanism("M4")
    _, k_jac = kinetic_gate_jacobian(
        m4, ("k_rec", "k_PCET"), ((0.0, 5e-7), (5e-7, 2e-6)), log_space=True
    )
    assert k_jac.shape == (2, 2)
    assert k_jac[:, 0] == pytest.approx(k_jac[:, 1], abs=1e-10)

    rep_pcet = boed_optimize_pcet_gates(n_gates=4, n_prior=3, maxiter=10)
    assert rep_pcet.expected_information_gain >= rep_pcet.initial_eig
    rep_flavo = boed_optimize_flavoprotein_fields(n_fields=3, n_prior=3, maxiter=10)
    assert rep_flavo.expected_information_gain >= rep_flavo.initial_eig


def test_mcmc_posterior_bayes_factor_and_synthetic_twin_provenance() -> None:
    rng = np.random.default_rng(0)
    true_p = np.array([2.0028, 0.0])
    sigma = 1.0e5

    obs_1f = resonance_jacobian(true_p, (21.6e-3,)) + rng.normal(0.0, sigma, size=1)
    post_1f = run_mcmc_posterior(
        lambda p: resonance_jacobian(p, (21.6e-3,)),
        obs_1f,
        sigma,
        prior_mean=[2.0028, 0.0],
        prior_std=[0.005, 5e-4],
        parameter_names=("g", "field_offset"),
        n_steps=600,
        burn_in=200,
        seed=0,
    )
    obs_2f = resonance_jacobian(true_p, (10e-3, 50e-3)) + rng.normal(
        0.0, sigma, size=2
    )
    post_2f = run_mcmc_posterior(
        lambda p: resonance_jacobian(p, (10e-3, 50e-3)),
        obs_2f,
        sigma,
        prior_mean=[2.0028, 0.0],
        prior_std=[0.005, 5e-4],
        parameter_names=("g", "field_offset"),
        n_steps=600,
        burn_in=200,
        seed=1,
    )
    assert post_2f.posterior_std[0] < post_1f.posterior_std[0]

    bf_null = bayes_factor_nested(
        np.array([1.0, 2.0, 3.0]),
        np.array([1.0, 2.0, 3.0]),
        np.array([1.0, 2.0, 3.0]),
        noise_std=0.01,
        extra_params=1,
    )
    assert bf_null.log_bayes_factor_10 < 0.0

    twin = build_synthetic_twin_record(
        "maglov_odmr_twin",
        604.0e6,
        "Hz",
        "10.1038/s41586-025-09971-3",
        "synthetic twin calibrated to 21.6 mT operating point",
        1.0e5,
        "resonance_jacobian + Gaussian noise",
        ProvenanceConditions(species="MagLOV", field_T=21.6e-3),
    )
    assert twin.kinds() == {MeasurementKind.SYNTHETIC_TWIN}
    with pytest.raises(ValueError, match="must not be merged"):
        ProvenanceManifest(records=twin.records + (replace(twin.records[0], kind=MeasurementKind.RAW),))


def test_radicalpy_and_molspin_adapters(tmp_path: Path) -> None:
    rp_adapter = RadicalPyAdapter(
        ("k1", "k2"),
        lambda p: np.exp(-(p["k1"] + p["k2"]) * np.linspace(0.0, 1.0, 10)),
    )
    assert rp_adapter.analyze_identifiability([1.0, 2.0]).rank == 1
    assert np.all(np.isinf(rp_adapter.analyze_fisher([1.0, 2.0], 0.01).cramer_rao_std))

    # MolSpin table sweep over two parameters
    entries = []
    for k1 in (1.0, 2.0):
        for k2 in (1.0, 3.0):
            p = tmp_path / f"mol_{k1}_{k2}.dat"
            t = np.linspace(0.0, 1.0, 6)
            y = np.exp(-k1 * t) + 0.5 * np.exp(-k2 * t)
            lines = ["# MolSpin test table", "time singlet_yield"]
            lines += [f"{ti:.4f} {yi:.8f}" for ti, yi in zip(t, y)]
            p.write_text("\n".join(lines), encoding="utf-8")
            entries.append(([k1, k2], p))

    ms_adapter = MolSpinOutputAdapter.from_sweep_files(
        entries, ("k1", "k2"), observable_column="singlet_yield"
    )
    assert ms_adapter.analyze_identifiability([1.5, 2.0]).rank == 2


def test_v10_reproduce_generates_atlas_files(tmp_path: Path) -> None:
    summary = run_reproduction(output_dir=tmp_path)
    assert summary["version"] == "1.1.0"
    assert (tmp_path / "v10_summary.json").is_file()
    assert (tmp_path / "v10_report.html").is_file()
    assert summary["continuous_boed"]["pcet_optimal_eig"] >= summary["continuous_boed"]["pcet_initial_eig"]
    assert summary["relaxation_identifiability"]["rank"] == 3
