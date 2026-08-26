"""Haberkorn spin dynamics for a two-electron radical pair with optional nuclei.

Master equation:  drho/dt = -i[H, rho] - {K, rho} + L_STD(rho)
with  K = 1/2 (k_S P_S + k_T P_T)
and   L_STD(rho) = r_STD (P_S rho P_S + P_T rho P_T - rho)

Singlet-born initial state:  rho0 = P_S / Tr(P_S)
Singlet yield:  Phi_S = k_S * integral Tr(P_S rho) dt

L_STD is singlet-triplet dephasing: a Lindblad dissipator with projective jump
operators sqrt(r_STD) P_S and sqrt(r_STD) P_T, hence completely positive and
trace preserving. It destroys coherence between the singlet and triplet
manifolds while leaving populations within each manifold untouched, because
P_S rho P_S and P_T rho P_T are annihilated by the equivalent form
-r_STD (P_S rho P_T + P_T rho P_S).

CONVENTION: singlet-triplet coherences decay as exp(-r_STD * t). Published
dephasing rates differ by factors of two between conventions; check any imported
value against this definition. Empirical anchor: Golesworthy et al., J. Chem.
Phys. 159, 105102 (2023), r_STD ~ 3-6 x 10^7 s^-1.

All rates are angular frequencies in rad/s; magnetic fields are in tesla.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.linalg import expm

GAMMA_E: float = 1.760859630e11
"""Electron gyromagnetic ratio, rad s^-1 T^-1."""

B_EARTH: float = 50e-6
"""Geomagnetic field strength used as the default, tesla."""

_ELECTRON_SUBSYSTEMS = 2


def spin_matrices(spin: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cartesian spin operators (Sx, Sy, Sz) for a single spin of quantum number `spin`."""
    dimension = int(round(2.0 * spin + 1.0))
    if dimension < 2:
        raise ValueError(f"spin must be at least 1/2, got {spin}")

    projections = np.array([spin - i for i in range(dimension)])
    raising = np.zeros((dimension, dimension), dtype=complex)
    for i in range(1, dimension):
        m = projections[i]
        raising[i - 1, i] = np.sqrt(spin * (spin + 1.0) - m * (m + 1.0))
    lowering = raising.conj().T

    return (
        0.5 * (raising + lowering),
        -0.5j * (raising - lowering),
        np.diag(projections).astype(complex),
    )


def uniform_step(times: np.ndarray) -> float:
    """Validate a uniform time grid starting at t=0 and return its step."""
    grid = np.asarray(times, dtype=float)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError("times must be a 1-D grid with at least two points")
    if grid[0] != 0.0:
        raise ValueError("times must start at t = 0")
    steps = np.diff(grid)
    if steps[0] <= 0.0:
        raise ValueError("times must be strictly increasing")
    if not np.allclose(steps, steps[0], rtol=1e-12, atol=0.0):
        raise ValueError("times must be uniformly spaced")
    return float(steps[0])


def _embed(operator: np.ndarray, index: int, dimensions: Sequence[int]) -> np.ndarray:
    """Lift a single-subsystem operator into the full tensor-product space."""
    factors = [np.eye(d, dtype=complex) for d in dimensions]
    factors[index] = operator
    embedded = factors[0]
    for factor in factors[1:]:
        embedded = np.kron(embedded, factor)
    return embedded


@dataclass(frozen=True, eq=False)
class PairOperators:
    """Spin operators and singlet/triplet projectors for one radical pair."""

    S1: tuple[np.ndarray, np.ndarray, np.ndarray]
    S2: tuple[np.ndarray, np.ndarray, np.ndarray]
    nuclei: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]
    singlet: np.ndarray
    triplet: np.ndarray
    dimension: int


def pair_operators(nuclear_spins: Sequence[float] = ()) -> PairOperators:
    """Build operators for two electrons plus `nuclear_spins` nuclei."""
    dimensions = [2, 2] + [int(round(2.0 * s + 1.0)) for s in nuclear_spins]
    electron = spin_matrices(0.5)

    first = tuple(_embed(op, 0, dimensions) for op in electron)
    second = tuple(_embed(op, 1, dimensions) for op in electron)
    nuclei = tuple(
        tuple(_embed(op, _ELECTRON_SUBSYSTEMS + k, dimensions) for op in spin_matrices(s))
        for k, s in enumerate(nuclear_spins)
    )

    total = int(np.prod(dimensions))
    scalar_product = sum(first[i] @ second[i] for i in range(3))
    singlet = 0.25 * np.eye(total, dtype=complex) - scalar_product

    return PairOperators(
        S1=first,  # type: ignore[arg-type]
        S2=second,  # type: ignore[arg-type]
        nuclei=nuclei,
        singlet=singlet,
        triplet=np.eye(total, dtype=complex) - singlet,
        dimension=total,
    )


@dataclass(frozen=True, eq=False)
class HyperfineCoupling:
    """A 3x3 hyperfine tensor (rad/s) coupling one nucleus to `radical` (0 or 1)."""

    radical: int
    tensor: np.ndarray
    spin: float = 0.5

    def __post_init__(self) -> None:
        if self.radical not in (0, 1):
            raise ValueError(f"radical index must be 0 or 1, got {self.radical}")
        tensor = np.asarray(self.tensor, dtype=float)
        if tensor.shape != (3, 3):
            raise ValueError(f"hyperfine tensor must be 3x3, got {tensor.shape}")
        frozen = tensor.copy()
        frozen.setflags(write=False)
        object.__setattr__(self, "tensor", frozen)


@dataclass(frozen=True, eq=False)
class RadicalPair:
    """Spin specification of a single radical-pair state in the mechanism graph."""

    name: str
    k_singlet: float
    k_triplet: float
    hyperfine: tuple[HyperfineCoupling, ...] = field(default=())
    r_std: float = 0.0
    """Singlet-triplet dephasing rate, s^-1. Zero reproduces plain Haberkorn."""

    def __post_init__(self) -> None:
        if self.k_singlet < 0.0 or self.k_triplet < 0.0:
            raise ValueError("recombination rates must be non-negative")
        if self.r_std < 0.0:
            raise ValueError(f"r_std must be non-negative, got {self.r_std}")

    @property
    def nuclear_spins(self) -> tuple[float, ...]:
        return tuple(coupling.spin for coupling in self.hyperfine)


def build_hamiltonian(
    pair: RadicalPair,
    ops: PairOperators,
    field_T: float,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Zeeman + hyperfine Hamiltonian with the field along `direction` (radical frame)."""
    axis = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(axis)
    if norm == 0.0:
        raise ValueError("field direction must be a non-zero vector")
    axis = axis / norm

    larmor = GAMMA_E * field_T
    hamiltonian = sum(
        larmor * axis[i] * (ops.S1[i] + ops.S2[i]) for i in range(3)
    )

    electrons = (ops.S1, ops.S2)
    for nucleus_index, coupling in enumerate(pair.hyperfine):
        electron = electrons[coupling.radical]
        nucleus = ops.nuclei[nucleus_index]
        for i in range(3):
            for j in range(3):
                if coupling.tensor[i, j] != 0.0:
                    hamiltonian = hamiltonian + coupling.tensor[i, j] * (
                        electron[i] @ nucleus[j]
                    )

    return hamiltonian


def dephasing_generator(ops: PairOperators, r_std: float) -> np.ndarray:
    """Vectorised singlet-triplet dephasing dissipator, column-stacked convention.

    vec(A rho B) = (B.T kron A) vec(rho), so the Lindblad form
    r (P_S rho P_S + P_T rho P_T - rho) becomes the matrix below.
    """
    if r_std < 0.0:
        raise ValueError(f"r_std must be non-negative, got {r_std}")
    if r_std == 0.0:
        return np.zeros((ops.dimension**2, ops.dimension**2), dtype=complex)

    return r_std * (
        np.kron(ops.singlet.T, ops.singlet)
        + np.kron(ops.triplet.T, ops.triplet)
        - np.eye(ops.dimension**2, dtype=complex)
    )


def haberkorn_generator(
    hamiltonian: np.ndarray,
    ops: PairOperators,
    k_singlet: float,
    k_triplet: float,
    r_std: float = 0.0,
) -> np.ndarray:
    """Vectorised Liouvillian L with vec(rho) column-stacked: d vec(rho)/dt = L vec(rho)."""
    identity = np.eye(ops.dimension, dtype=complex)
    recombination = 0.5 * (k_singlet * ops.singlet + k_triplet * ops.triplet)
    coherent = -1j * (
        np.kron(identity, hamiltonian) - np.kron(hamiltonian.T, identity)
    )
    decay = np.kron(identity, recombination) + np.kron(recombination.T, identity)
    return coherent - decay + dephasing_generator(ops, r_std)


def _singlet_born_state(ops: PairOperators) -> np.ndarray:
    return (ops.singlet / np.trace(ops.singlet).real).astype(complex)


def singlet_probability(
    hamiltonian: np.ndarray,
    ops: PairOperators,
    k_singlet: float,
    k_triplet: float,
    times: np.ndarray,
    r_std: float = 0.0,
) -> np.ndarray:
    """Tr[P_S rho(t)] for a singlet-born pair, on a uniform grid starting at t=0."""
    times = np.asarray(times, dtype=float)
    step = uniform_step(times)

    generator = haberkorn_generator(hamiltonian, ops, k_singlet, k_triplet, r_std)
    propagator = expm(generator * step)

    state = _singlet_born_state(ops).ravel(order="F")
    probabilities = np.empty(times.size, dtype=float)
    for index in range(times.size):
        density = state.reshape((ops.dimension, ops.dimension), order="F")
        probabilities[index] = np.trace(ops.singlet @ density).real
        if index + 1 < times.size:
            state = propagator @ state
    return probabilities


def singlet_yield(
    hamiltonian: np.ndarray,
    ops: PairOperators,
    k_singlet: float,
    k_triplet: float,
    r_std: float = 0.0,
) -> float:
    """Phi_S = k_S * integral_0^inf Tr[P_S rho] dt, evaluated exactly as -k_S Tr[P_S L^-1 rho0].

    Requires both recombination rates to be positive so the Liouvillian is
    invertible; dephasing alone has a kernel and cannot make it so.
    """
    if k_singlet <= 0.0 or k_triplet <= 0.0:
        raise ValueError(
            "singlet_yield requires positive k_singlet and k_triplet; "
            "integrate singlet_probability over a finite window instead"
        )

    generator = haberkorn_generator(hamiltonian, ops, k_singlet, k_triplet, r_std)
    initial = _singlet_born_state(ops).ravel(order="F")
    integrated = np.linalg.solve(generator, -initial)
    density = integrated.reshape((ops.dimension, ops.dimension), order="F")
    return float(k_singlet * np.trace(ops.singlet @ density).real)
