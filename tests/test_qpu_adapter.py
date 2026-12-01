"""Tests for the QPU circuit compiler (OpenQASM 3.0 & statevector parity)."""

from __future__ import annotations

import numpy as np
import pytest

from cry4a.adapters.qpu import compile_radical_pair_to_qpu, qpu_singlet_yield_from_curve
from cry4a.spin import (
    B_EARTH,
    HyperfineCoupling,
    RadicalPair,
    build_hamiltonian,
    pair_operators,
    singlet_probability,
    singlet_yield,
)


def test_qpu_compiled_trotter_circuit_matches_exact_spin_dynamics() -> None:
    # Mix spin-1/2 (1H) and spin-1 (14N) nuclei with exchange, dipolar, and delta_g.
    pair = RadicalPair(
        name="qpu-parity",
        k_singlet=1.0e6,
        k_triplet=1.0e6,
        hyperfine=(
            HyperfineCoupling(0, np.diag([0.2, 0.2, 1.0]) * 6.0e7, spin=0.5),
            HyperfineCoupling(1, np.diag([0.3, 0.5, 1.0]) * 4.0e7, spin=1.0),
        ),
        exchange_J=8.0e6,
        dipolar_D=-3.0e6,
        delta_g=0.002,
    )
    spec = compile_radical_pair_to_qpu(pair, B_EARTH, direction=(0.3, 0.4, 0.86))
    # 2 electron qubits + 1 qubit (1H) + 2 qubits (14N) = 5 qubits
    assert spec.n_qubits == 5

    # Compare unitary-only P_S(t) from Trotterized QPU circuit against exact Liouvillian at k=0.
    ops = pair_operators(pair.nuclear_spins)
    h_exact = build_hamiltonian(pair, ops, B_EARTH, (0.3, 0.4, 0.86))
    times = np.linspace(0.0, 2.0e-7, 5)
    p_exact = singlet_probability(h_exact, ops, 0.0, 0.0, times)
    p_qpu = np.array(
        [
            spec.simulate_statevector_singlet_prob(
                t,
                n_trotter_steps=spec.recommend_trotter_steps(t, max_phase_per_step=0.15),
                order=2,
            )
            for t in times
        ]
    )
    assert p_qpu == pytest.approx(p_exact, abs=1e-4)


def test_qpu_singlet_yield_and_openqasm3_generation() -> None:
    pair = RadicalPair(
        name="qpu-yield",
        k_singlet=1.0e6,
        k_triplet=1.0e6,
        hyperfine=(HyperfineCoupling(0, np.diag([0.2, 0.2, 1.0]) * 8.8e7, spin=0.5),),
    )
    spec = compile_radical_pair_to_qpu(pair, B_EARTH)
    assert spec.n_qubits == 3

    times = np.linspace(0.0, 10.0e-6, 201)
    p_unitary = np.array(
        [
            spec.simulate_statevector_singlet_prob(
                t,
                n_trotter_steps=spec.recommend_trotter_steps(t, max_phase_per_step=0.3),
                order=2,
            )
            for t in times
        ]
    )
    phi_qpu = qpu_singlet_yield_from_curve(pair, times, p_unitary)
    ops = pair_operators(pair.nuclear_spins)
    phi_exact = singlet_yield(build_hamiltonian(pair, ops, B_EARTH), ops, 1.0e6, 1.0e6)
    assert phi_qpu == pytest.approx(phi_exact, abs=2e-3)

    qasm = spec.to_openqasm3(
        1.0e-7,
        n_trotter_steps=4,
        order=2,
        dephasing_jump_steps=(2,),
        rng_seed=7,
    )
    assert "OPENQASM 3.0;" in qasm
    assert "qubit[3] q;" in qasm
    assert "c_singlet[0] = measure q[0];" in qasm
    assert "rz(" in qasm
