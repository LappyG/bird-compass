"""Quantum-computer circuit compiler (OpenQASM 3.0 & optional Qiskit) for RadicalPair.

Compiles a Haberkorn spin Hamiltonian (electrons + spin-1/2 and spin-1 nuclei)
into first- or second-order Suzuki-Trotter Pauli-rotation circuits with:
  - Bell-state singlet preparation |Psi^-> = (|01> - |10>) / sqrt(2)
  - Exact computational-basis nuclear-state sampling for the maximally mixed
    nuclear trace (zero ancilla overhead)
  - Bell-basis singlet projection readout (outcome '11' == P_S)
  - Optional OpenQASM 3.0 mid-circuit Bell projective measurements for r_STD
    singlet-triplet dephasing jumps
  - Built-in numpy statevector verifier for small-N circuit validation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from cry4a.spin import GAMMA_E, G_FREE, RadicalPair, spin_matrices

_PAULI_1Q: dict[str, np.ndarray] = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex),
}


@dataclass(frozen=True)
class PauliTerm:
    """One Hermitian Pauli string term `coeff * prod_q P_q` in rad/s."""

    coeff: float
    paulis: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class QPUCircuitSpec:
    """Hardware-agnostic compiled Hamiltonian and qubit layout for a RadicalPair."""

    pair_name: str
    n_qubits: int
    electron_qubits: tuple[int, int]
    nuclear_qubit_groups: tuple[tuple[int, ...], ...]
    nuclear_spins: tuple[float, ...]
    pauli_terms: tuple[PauliTerm, ...]

    def recommend_trotter_steps(
        self, time_s: float, *, max_phase_per_step: float = 0.25
    ) -> int:
        """Compute minimum Suzuki-Trotter steps keeping sum(|c_P|)*dt <= max_phase_per_step."""
        if time_s <= 0.0:
            return 1
        h_one_norm = sum(abs(t.coeff) for t in self.pauli_terms)
        return max(1, int(np.ceil(h_one_norm * float(time_s) / float(max_phase_per_step))))

    def to_openqasm3(
        self,
        time_s: float,
        *,
        n_trotter_steps: int = 10,
        order: int = 2,
        nuclear_bits: Sequence[int] | None = None,
        dephasing_jump_steps: Sequence[int] = (),
        rng_seed: int | None = None,
    ) -> str:
        """Emit an OpenQASM 3.0 circuit propagating `time_s` via Suzuki-Trotter."""
        if time_s < 0.0:
            raise ValueError(f"time_s must be non-negative, got {time_s}")
        if n_trotter_steps < 1:
            raise ValueError(f"n_trotter_steps must be >= 1, got {n_trotter_steps}")
        if order not in (1, 2):
            raise ValueError(f"Suzuki-Trotter order must be 1 or 2, got {order}")

        bits = self._resolve_nuclear_bits(nuclear_bits, rng_seed)
        jump_set = set(int(s) for s in dephasing_jump_steps)

        lines = [
            "OPENQASM 3.0;",
            'include "stdgates.inc";',
            f"qubit[{self.n_qubits}] q;",
            "bit[2] c_singlet;",
            "",
            "// Prepare electron singlet |Psi^-> = (|01> - |10>) / sqrt(2)",
            "x q[0];",
            "x q[1];",
            "h q[0];",
            "cx q[0], q[1];",
        ]

        # Prepare computational basis state for the nuclear register.
        for q_idx, bit_val in zip(self._all_nuclear_qubits(), bits):
            if bit_val:
                lines.append(f"x q[{q_idx}];")

        if time_s > 0.0:
            dt = float(time_s) / float(n_trotter_steps)
            for step_idx in range(n_trotter_steps):
                if order == 1:
                    for term in self.pauli_terms:
                        lines.extend(_pauli_exp_qasm(term, dt))
                else:
                    for term in self.pauli_terms:
                        lines.extend(_pauli_exp_qasm(term, 0.5 * dt))
                    for term in reversed(self.pauli_terms):
                        lines.extend(_pauli_exp_qasm(term, 0.5 * dt))
                if (step_idx + 1) in jump_set:
                    lines.extend(
                        [
                            "// Mid-circuit projective S/T dephasing jump",
                            "cx q[0], q[1];",
                            "h q[0];",
                            "c_singlet[0] = measure q[0];",
                            "c_singlet[1] = measure q[1];",
                            "h q[0];",
                            "cx q[0], q[1];",
                        ]
                    )

        lines.extend(
            [
                "",
                "// Uncompute Bell basis: outcome '11' projects onto P_S",
                "cx q[0], q[1];",
                "h q[0];",
                "c_singlet[0] = measure q[0];",
                "c_singlet[1] = measure q[1];",
            ]
        )
        return "\n".join(lines) + "\n"

    def to_qiskit(
        self,
        time_s: float,
        *,
        n_trotter_steps: int = 10,
        order: int = 2,
        nuclear_bits: Sequence[int] | None = None,
        dephasing_jump_steps: Sequence[int] = (),
        rng_seed: int | None = None,
    ):
        """Build a `qiskit.QuantumCircuit` (requires optional `qiskit` package)."""
        try:
            from qiskit import qasm3  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "qiskit is required for to_qiskit(); install with `pip install qiskit` "
                "or emit OpenQASM 3.0 directly via to_openqasm3()."
            ) from exc
        src = self.to_openqasm3(
            time_s,
            n_trotter_steps=n_trotter_steps,
            order=order,
            nuclear_bits=nuclear_bits,
            dephasing_jump_steps=dephasing_jump_steps,
            rng_seed=rng_seed,
        )
        return qasm3.loads(src)

    def _all_nuclear_qubits(self) -> tuple[int, ...]:
        return tuple(q for grp in self.nuclear_qubit_groups for q in grp)

    def sample_nuclear_basis_bits(self, rng: np.random.Generator) -> tuple[int, ...]:
        """Sample one valid nuclear computational basis bitstring uniformly."""
        bits: list[int] = []
        for spin in self.nuclear_spins:
            if np.isclose(spin, 0.5):
                bits.append(int(rng.integers(0, 2)))
            elif np.isclose(spin, 1.0):
                # Physical spin-1 states encoded as 00 (+1), 01 (0), 10 (-1); 11 unused.
                choice = int(rng.integers(0, 3))
                bits.extend([(choice >> 1) & 1, choice & 1])
            else:
                raise ValueError(f"Unsupported nuclear spin {spin} for QPU encoding")
        return tuple(bits)

    def _resolve_nuclear_bits(
        self, nuclear_bits: Sequence[int] | None, rng_seed: int | None
    ) -> tuple[int, ...]:
        n_nuc_q = len(self._all_nuclear_qubits())
        if nuclear_bits is not None:
            if len(nuclear_bits) != n_nuc_q:
                raise ValueError(
                    f"Expected {n_nuc_q} nuclear bits, got {len(nuclear_bits)}"
                )
            return tuple(int(bool(b)) for b in nuclear_bits)
        rng = np.random.default_rng(0 if rng_seed is None else rng_seed)
        return self.sample_nuclear_basis_bits(rng)

    def simulate_statevector_singlet_prob(
        self,
        time_s: float,
        *,
        n_trotter_steps: int = 10,
        order: int = 2,
        n_nuclear_samples: int = 32,
        seed: int = 0,
    ) -> float:
        """Exact statevector verification of the Trotterized circuit (small N <= 5)."""
        if self.n_qubits > 12:
            raise ValueError(
                f"Local numpy statevector simulator capped at 12 qubits (got {self.n_qubits})"
            )
        dim = 1 << self.n_qubits
        term_mats = [_pauli_term_matrix(t, self.n_qubits) for t in self.pauli_terms]

        if time_s > 0.0:
            dt = float(time_s) / float(n_trotter_steps)
            step_unitary = np.eye(dim, dtype=complex)
            if order == 1:
                for mat in term_mats:
                    step_unitary = _expm_hermitian_pauli(mat, dt) @ step_unitary
            else:
                for mat in term_mats:
                    step_unitary = _expm_hermitian_pauli(mat, 0.5 * dt) @ step_unitary
                for mat in reversed(term_mats):
                    step_unitary = _expm_hermitian_pauli(mat, 0.5 * dt) @ step_unitary
            u_total = np.linalg.matrix_power(step_unitary, n_trotter_steps)
        else:
            u_total = np.eye(dim, dtype=complex)

        # Build singlet projector P_S on electron qubits (0, 1): |Psi^-> = (|01> - |10>)/sqrt(2).
        # Qubit 0 is most-significant bit in big-endian Kronecker ordering used here.
        psi_s = np.zeros(4, dtype=complex)
        psi_s[1] = 1.0 / np.sqrt(2.0)
        psi_s[2] = -1.0 / np.sqrt(2.0)
        p_s_2q = np.outer(psi_s, psi_s.conj())
        nuc_dim_full = 1 << (self.n_qubits - 2)
        p_s_full = np.kron(p_s_2q, np.eye(nuc_dim_full, dtype=complex))

        # Enumerate all physical nuclear basis states if small, else Monte Carlo sample.
        all_phys = _all_physical_nuclear_indices(self.nuclear_spins)
        if len(all_phys) <= n_nuclear_samples:
            chosen = all_phys
        else:
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, len(all_phys), size=n_nuclear_samples)
            chosen = [all_phys[int(i)] for i in idx]

        probs = []
        for nuc_idx in chosen:
            state = np.zeros(dim, dtype=complex)
            # |01>_e x |nuc_idx> and |10>_e x |nuc_idx>
            state[(1 * nuc_dim_full) + nuc_idx] = 1.0 / np.sqrt(2.0)
            state[(2 * nuc_dim_full) + nuc_idx] = -1.0 / np.sqrt(2.0)
            evolved = u_total @ state
            probs.append(float(np.real(np.vdot(evolved, p_s_full @ evolved))))
        return float(np.mean(probs))


def _all_physical_nuclear_indices(nuclear_spins: Sequence[float]) -> list[int]:
    indices = [0]
    for spin in nuclear_spins:
        if np.isclose(spin, 0.5):
            indices = [((idx << 1) | b) for idx in indices for b in (0, 1)]
        elif np.isclose(spin, 1.0):
            indices = [((idx << 2) | b) for idx in indices for b in (0, 1, 2)]
        else:
            raise ValueError(f"Unsupported nuclear spin {spin}")
    return indices


def _spin1_pauli_decomposition() -> tuple[list[tuple[float, tuple[str, str]]], ...]:
    """Decompose 3x3 spin-1 operators (embedded in top-left of 4x4) into 2-qubit Paulis."""
    mats_3 = spin_matrices(1.0)
    decomps: list[list[tuple[float, tuple[str, str]]]] = []
    labels = ("I", "X", "Y", "Z")
    for op3 in mats_3:
        op4 = np.zeros((4, 4), dtype=complex)
        op4[:3, :3] = op3
        terms: list[tuple[float, tuple[str, str]]] = []
        for p0 in labels:
            for p1 in labels:
                if p0 == "I" and p1 == "I":
                    continue
                basis = np.kron(_PAULI_1Q[p0], _PAULI_1Q[p1])
                coeff = 0.25 * float(np.real(np.trace(op4 @ basis)))
                if abs(coeff) > 1e-12:
                    terms.append((coeff, (p0, p1)))
        decomps.append(terms)
    return tuple(decomps)


_SPIN1_PAULIS = _spin1_pauli_decomposition()


def _pauli_exp_qasm(term: PauliTerm, dt: float) -> list[str]:
    """Exact OpenQASM 3.0 circuit for `exp(-i * term.coeff * dt * P)`."""
    theta = 2.0 * term.coeff * dt
    if abs(theta) < 1e-15 or not term.paulis:
        return []

    active = [(q, p) for q, p in term.paulis if p != "I"]
    if not active:
        return []
    if len(active) == 1:
        q, p = active[0]
        gate = {"X": "rx", "Y": "ry", "Z": "rz"}[p]
        return [f"{gate}({theta:.12g}) q[{q}];"]

    lines: list[str] = []
    # Basis change X/Y -> Z
    for q, p in active:
        if p == "X":
            lines.append(f"h q[{q}];")
        elif p == "Y":
            lines.append(f"sdg q[{q}];")
            lines.append(f"h q[{q}];")
    # CNOT ladder onto last qubit
    for idx in range(len(active) - 1):
        lines.append(f"cx q[{active[idx][0]}], q[{active[idx + 1][0]}];")
    target_q = active[-1][0]
    lines.append(f"rz({theta:.12g}) q[{target_q}];")
    for idx in range(len(active) - 2, -1, -1):
        lines.append(f"cx q[{active[idx][0]}], q[{active[idx + 1][0]}];")
    for q, p in active:
        if p == "X":
            lines.append(f"h q[{q}];")
        elif p == "Y":
            lines.append(f"h q[{q}];")
            lines.append(f"s q[{q}];")
    return lines


def _pauli_term_matrix(term: PauliTerm, n_qubits: int) -> np.ndarray:
    p_map = dict(term.paulis)
    mat = np.array([[1.0 + 0.0j]])
    for q in range(n_qubits):
        mat = np.kron(mat, _PAULI_1Q[p_map.get(q, "I")])
    return term.coeff * mat


def _expm_hermitian_pauli(mat: np.ndarray, dt: float) -> np.ndarray:
    """Fast exact `exp(-i * dt * mat)` via eigendecomposition for small verification."""
    vals, vecs = np.linalg.eigh(mat)
    return (vecs * np.exp(-1j * dt * vals)) @ vecs.conj().T


def compile_radical_pair_to_qpu(
    pair: RadicalPair,
    field_T: float,
    *,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
) -> QPUCircuitSpec:
    """Compile a `RadicalPair` spin Hamiltonian into Pauli terms for QPU execution."""
    axis = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        raise ValueError("direction must be non-zero")
    axis = axis / norm

    pauli_labels = ("X", "Y", "Z")
    terms: dict[tuple[tuple[int, str], ...], float] = {}

    def add_term(paulis: Sequence[tuple[int, str]], coeff: float) -> None:
        if abs(coeff) < 1e-15:
            return
        cleaned = tuple(sorted((q, p) for q, p in paulis if p != "I"))
        if not cleaned:
            return
        terms[cleaned] = terms.get(cleaned, 0.0) + float(coeff)

    # Electron Zeeman terms: S_i = 0.5 * sigma_i
    larmor = GAMMA_E * float(field_T)
    if larmor != 0.0:
        diff = 0.5 * (pair.delta_g / G_FREE) * larmor
        for i, p_lbl in enumerate(pauli_labels):
            if axis[i] != 0.0:
                add_term(((0, p_lbl),), 0.5 * (larmor + diff) * axis[i])
                add_term(((1, p_lbl),), 0.5 * (larmor - diff) * axis[i])

    # Electron-electron exchange & dipolar couplings
    if pair.exchange_J != 0.0:
        for p_lbl in pauli_labels:
            add_term(((0, p_lbl), (1, p_lbl)), -0.5 * pair.exchange_J)
    if pair.dipolar_D != 0.0:
        add_term(((0, "X"), (1, "X")), -pair.dipolar_D / 12.0)
        add_term(((0, "Y"), (1, "Y")), -pair.dipolar_D / 12.0)
        add_term(((0, "Z"), (1, "Z")), pair.dipolar_D / 6.0)

    # Nuclear qubit allocation and hyperfine terms
    next_q = 2
    nuc_groups: list[tuple[int, ...]] = []
    for coupling in pair.hyperfine:
        e_q = int(coupling.radical)
        if np.isclose(coupling.spin, 0.5):
            nq = next_q
            next_q += 1
            nuc_groups.append((nq,))
            for i, ep in enumerate(pauli_labels):
                for j, np_lbl in enumerate(pauli_labels):
                    val = float(coupling.tensor[i, j])
                    if val != 0.0:
                        add_term(((e_q, ep), (nq, np_lbl)), 0.25 * val)
        elif np.isclose(coupling.spin, 1.0):
            nq0, nq1 = next_q, next_q + 1
            next_q += 2
            nuc_groups.append((nq0, nq1))
            for i, ep in enumerate(pauli_labels):
                for j in range(3):
                    val = float(coupling.tensor[i, j])
                    if val != 0.0:
                        for c_p, (p0, p1) in _SPIN1_PAULIS[j]:
                            add_term(((e_q, ep), (nq0, p0), (nq1, p1)), 0.5 * val * c_p)
        else:
            raise ValueError(
                f"QPU compiler supports spin 1/2 and 1 nuclei, got {coupling.spin}"
            )

    compiled_terms = tuple(
        PauliTerm(coeff=c, paulis=p)
        for p, c in sorted(terms.items())
        if abs(c) > 1e-15
    )
    return QPUCircuitSpec(
        pair_name=pair.name,
        n_qubits=next_q,
        electron_qubits=(0, 1),
        nuclear_qubit_groups=tuple(nuc_groups),
        nuclear_spins=pair.nuclear_spins,
        pauli_terms=compiled_terms,
    )


def qpu_singlet_yield_from_curve(
    pair: RadicalPair, times: np.ndarray, singlet_probs: np.ndarray
) -> float:
    """Integrate hardware-measured P_S(t) curve into singlet yield (k_S == k_T)."""
    if not np.isclose(pair.k_singlet, pair.k_triplet):
        raise ValueError(
            "Pure-unitary QPU yield weighting requires k_singlet == k_triplet; "
            "asymmetric decay requires ancilla-based non-unitary circuits."
        )
    times_arr = np.asarray(times, dtype=float)
    probs_arr = np.asarray(singlet_probs, dtype=float)
    weighted = np.exp(-pair.k_singlet * times_arr) * probs_arr
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(pair.k_singlet * trapezoid(weighted, times_arr))
