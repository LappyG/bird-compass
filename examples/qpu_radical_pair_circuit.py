#!/usr/bin/env python3
"""Example: compile a RadicalPair to OpenQASM 3.0 (and optional Qiskit) for a QPU."""

from __future__ import annotations

import numpy as np

from cry4a.adapters.qpu import compile_radical_pair_to_qpu, qpu_singlet_yield_from_curve
from cry4a.spin import B_EARTH, HyperfineCoupling, RadicalPair


def main() -> None:
    pair = RadicalPair(
        name="ErCry4-3nuc-QPU",
        k_singlet=1.0e6,
        k_triplet=1.0e6,
        hyperfine=(
            HyperfineCoupling(0, np.diag([0.2, 0.2, 1.0]) * 8.8e7, spin=0.5),
            HyperfineCoupling(0, np.diag([0.1, 0.1, 0.8]) * 4.4e7, spin=1.0),
            HyperfineCoupling(1, np.diag([0.3, 0.3, 0.9]) * 6.0e7, spin=0.5),
        ),
    )
    spec = compile_radical_pair_to_qpu(pair, B_EARTH)
    print(f"Compiled {spec.pair_name}: {spec.n_qubits} qubits, {len(spec.pauli_terms)} Pauli terms")

    qasm = spec.to_openqasm3(
        time_s=1.0e-7,
        n_trotter_steps=4,
        order=2,
        dephasing_jump_steps=(2,),
        rng_seed=0,
    )
    print("\n--- OpenQASM 3.0 preview (first 30 lines) ---")
    print("\n".join(qasm.splitlines()[:30]))

    times = np.linspace(0.0, 2.0e-6, 41)
    probs = np.array(
        [
            spec.simulate_statevector_singlet_prob(
                t, n_trotter_steps=spec.recommend_trotter_steps(t, max_phase_per_step=0.25), order=2
            )
            for t in times
        ]
    )
    print("\nUnitary statevector P_S(t):", np.round(probs, 4).tolist())
    print("Decayed yield estimate (0..2 us):", round(qpu_singlet_yield_from_curve(pair, times, probs), 5))


if __name__ == "__main__":
    main()
