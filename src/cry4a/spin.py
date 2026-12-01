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
from scipy import sparse as sp
from scipy.linalg import expm
from scipy.sparse import linalg as spla

GAMMA_E: float = 1.760859630e11
"""Electron gyromagnetic ratio, rad s^-1 T^-1."""

G_FREE: float = 2.00231930436
"""Free-electron g-factor."""

B_EARTH: float = 50e-6
"""Geomagnetic field strength used as the default, tesla."""

_ELECTRON_SUBSYSTEMS = 2


def _spin_dimension(spin: float) -> int:
    """Return Hilbert-space dimension 2*spin + 1, validating a half-integer spin >= 1/2."""
    if isinstance(spin, bool) or not np.isfinite(spin) or spin < 0.5:
        raise ValueError(f"spin must be a half-integer at least 1/2, got {spin}")
    twice_spin = 2.0 * float(spin)
    if not np.isclose(twice_spin, round(twice_spin), rtol=0.0, atol=1e-12):
        raise ValueError(f"spin must be a half-integer (multiple of 1/2), got {spin}")
    return int(round(twice_spin)) + 1


def spin_matrices(spin: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cartesian spin operators (Sx, Sy, Sz) for a single spin of quantum number `spin`."""
    dimension = _spin_dimension(spin)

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
    dimensions = [2, 2] + [_spin_dimension(s) for s in nuclear_spins]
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
        _spin_dimension(self.spin)
        tensor = np.asarray(self.tensor, dtype=float)
        if tensor.shape != (3, 3):
            raise ValueError(f"hyperfine tensor must be 3x3, got {tensor.shape}")
        frozen = tensor.copy()
        frozen.setflags(write=False)
        object.__setattr__(self, "tensor", frozen)


@dataclass(frozen=True, eq=False)
class RadicalPair:
    """Spin specification of a single radical-pair state in the mechanism graph.

    Optional electron-electron and g-asymmetry couplings (all zero by default):
      - `exchange_J` (rad/s): H_ex = -J (2 S1.S2 + I/2), splitting E_S - E_T = 2J.
      - `dipolar_D` (rad/s): axial H_D = D (S1z S2z - (1/3) S1.S2).
      - `delta_g`: difference g1 - g2 around G_FREE, adding (delta_g / (2 G_FREE)) * gamma_e B.(S1 - S2).
    """

    name: str
    k_singlet: float
    k_triplet: float
    hyperfine: tuple[HyperfineCoupling, ...] = field(default=())
    r_std: float = 0.0
    """Singlet-triplet dephasing rate, s^-1. Zero reproduces plain Haberkorn."""
    r_t1: float | tuple[float, float] = 0.0
    """Electron spin-lattice relaxation rate 1/T1, s^-1.

    A scalar applies to both radicals; a 2-tuple gives (radical 0, radical 1).
    """
    r_t2: float | tuple[float, float] = 0.0
    """Electron pure spin-dephasing rate 1/T2*, s^-1 (scalar or per-radical pair)."""
    exchange_J: float = 0.0
    """Isotropic exchange coupling J in rad/s."""
    dipolar_D: float = 0.0
    """Axial electron-electron dipolar coupling D in rad/s."""
    delta_g: float = 0.0
    """Isotropic g-factor difference g1 - g2 (dimensionless)."""

    def __post_init__(self) -> None:
        if self.k_singlet < 0.0 or self.k_triplet < 0.0:
            raise ValueError("recombination rates must be non-negative")
        if self.r_std < 0.0 or not np.isfinite(self.r_std):
            raise ValueError(f"r_std must be non-negative and finite, got {self.r_std}")
        for rate_attr in ("r_t1", "r_t2"):
            for rate in pair_relaxation_rates(getattr(self, rate_attr), rate_attr):
                if rate < 0.0 or not np.isfinite(rate):
                    raise ValueError(
                        f"{rate_attr} must be non-negative and finite, got {getattr(self, rate_attr)}"
                    )
        for attr in ("exchange_J", "dipolar_D", "delta_g"):
            if not np.isfinite(getattr(self, attr)):
                raise ValueError(f"{attr} must be finite, got {getattr(self, attr)}")

    @property
    def nuclear_spins(self) -> tuple[float, ...]:
        return tuple(coupling.spin for coupling in self.hyperfine)


def build_hamiltonian(
    pair: RadicalPair,
    ops: PairOperators,
    field_T: float,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Zeeman + hyperfine + optional exchange/dipolar/delta-g Hamiltonian."""
    axis = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(axis)
    if norm == 0.0:
        raise ValueError("field direction must be a non-zero vector")
    axis = axis / norm

    larmor = GAMMA_E * field_T
    hamiltonian = sum(
        larmor * axis[i] * (ops.S1[i] + ops.S2[i]) for i in range(3)
    )
    if pair.delta_g != 0.0:
        diff_larmor = 0.5 * (pair.delta_g / G_FREE) * larmor
        hamiltonian = hamiltonian + sum(
            diff_larmor * axis[i] * (ops.S1[i] - ops.S2[i]) for i in range(3)
        )

    if pair.exchange_J != 0.0 or pair.dipolar_D != 0.0:
        s1_dot_s2 = sum(ops.S1[i] @ ops.S2[i] for i in range(3))
        if pair.exchange_J != 0.0:
            identity = np.eye(ops.dimension, dtype=complex)
            hamiltonian = hamiltonian - pair.exchange_J * (2.0 * s1_dot_s2 + 0.5 * identity)
        if pair.dipolar_D != 0.0:
            hamiltonian = hamiltonian + pair.dipolar_D * (
                ops.S1[2] @ ops.S2[2] - (1.0 / 3.0) * s1_dot_s2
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


def _lindblad_superoperator(jump: np.ndarray, identity: np.ndarray) -> np.ndarray:
    """Column-stacked Lindblad dissipator L rho L^dag - 1/2 {L^dag L, rho}."""
    ldag_l = jump.conj().T @ jump
    return (
        np.kron(jump.conj(), jump)
        - 0.5 * (np.kron(identity, ldag_l) + np.kron(ldag_l.T, identity))
    )


def pair_relaxation_rates(
    value: float | tuple[float, float], name: str = "rate"
) -> tuple[float, float]:
    """Normalise a scalar-or-per-radical relaxation rate to a 2-tuple."""
    if np.isscalar(value):
        rate = float(value)
        return (rate, rate)
    rates = tuple(float(v) for v in value)
    if len(rates) != 2:
        raise ValueError(f"{name} must be a scalar or a (radical0, radical1) pair")
    return rates  # type: ignore[return-value]


def t1_t2_generator(
    ops: PairOperators,
    r_t1: float | tuple[float, float] = 0.0,
    r_t2: float | tuple[float, float] = 0.0,
) -> np.ndarray:
    """CPTP electron T1 (spin-lattice) and T2* (pure phase) relaxation superoperator.

    ``r_t1`` and ``r_t2`` accept either one scalar (both radicals) or a
    ``(radical 0, radical 1)`` pair.
    """
    rates_t1 = pair_relaxation_rates(r_t1, "r_t1")
    rates_t2 = pair_relaxation_rates(r_t2, "r_t2")
    if any(rate < 0.0 for rate in rates_t1 + rates_t2):
        raise ValueError(
            f"relaxation rates must be non-negative, got r_t1={r_t1}, r_t2={r_t2}"
        )
    if not any(rates_t1) and not any(rates_t2):
        return np.zeros((ops.dimension**2, ops.dimension**2), dtype=complex)

    identity = np.eye(ops.dimension, dtype=complex)
    gen = np.zeros((ops.dimension**2, ops.dimension**2), dtype=complex)
    for electron, rate_t1, rate_t2 in zip((ops.S1, ops.S2), rates_t1, rates_t2):
        if rate_t1 > 0.0:
            s_plus = electron[0] + 1j * electron[1]
            s_minus = electron[0] - 1j * electron[1]
            pref = np.sqrt(0.5 * rate_t1)
            gen = gen + _lindblad_superoperator(pref * s_plus, identity)
            gen = gen + _lindblad_superoperator(pref * s_minus, identity)
        if rate_t2 > 0.0:
            gen = gen + _lindblad_superoperator(np.sqrt(2.0 * rate_t2) * electron[2], identity)
    return gen


def haberkorn_generator(
    hamiltonian: np.ndarray,
    ops: PairOperators,
    k_singlet: float,
    k_triplet: float,
    r_std: float = 0.0,
    r_t1: float | tuple[float, float] = 0.0,
    r_t2: float | tuple[float, float] = 0.0,
) -> np.ndarray:
    """Vectorised Liouvillian L with vec(rho) column-stacked: d vec(rho)/dt = L vec(rho)."""
    identity = np.eye(ops.dimension, dtype=complex)
    recombination = 0.5 * (k_singlet * ops.singlet + k_triplet * ops.triplet)
    coherent = -1j * (
        np.kron(identity, hamiltonian) - np.kron(hamiltonian.T, identity)
    )
    decay = np.kron(identity, recombination) + np.kron(recombination.T, identity)
    return (
        coherent
        - decay
        + dephasing_generator(ops, r_std)
        + t1_t2_generator(ops, r_t1=r_t1, r_t2=r_t2)
    )


def haberkorn_sparse_generator(
    hamiltonian: np.ndarray,
    ops: PairOperators,
    k_singlet: float,
    k_triplet: float,
    r_std: float = 0.0,
    r_t1: float | tuple[float, float] = 0.0,
    r_t2: float | tuple[float, float] = 0.0,
) -> sp.csc_matrix:
    """Sparse CSC Liouvillian L avoiding dense d^2 x d^2 memory allocation."""
    rates_t1 = pair_relaxation_rates(r_t1, "r_t1")
    rates_t2 = pair_relaxation_rates(r_t2, "r_t2")
    if r_std < 0.0 or any(rate < 0.0 for rate in rates_t1 + rates_t2):
        raise ValueError("relaxation rates must be non-negative")

    dim = ops.dimension
    identity = sp.eye(dim, dtype=complex, format="csc")
    h_sp = sp.csc_matrix(hamiltonian, dtype=complex)
    s_sp = sp.csc_matrix(ops.singlet, dtype=complex)
    t_sp = sp.csc_matrix(ops.triplet, dtype=complex)

    recombination = 0.5 * (k_singlet * s_sp + k_triplet * t_sp)
    coherent = -1j * (
        sp.kron(identity, h_sp, format="csc")
        - sp.kron(h_sp.transpose(), identity, format="csc")
    )
    decay = sp.kron(identity, recombination, format="csc") + sp.kron(
        recombination.transpose(), identity, format="csc"
    )
    generator = coherent - decay

    if r_std > 0.0:
        liouville_eye = sp.eye(dim**2, dtype=complex, format="csc")
        dephasing = r_std * (
            sp.kron(s_sp.transpose(), s_sp, format="csc")
            + sp.kron(t_sp.transpose(), t_sp, format="csc")
            - liouville_eye
        )
        generator = generator + dephasing

    if any(rates_t1) or any(rates_t2):
        generator = generator + sp.csc_matrix(t1_t2_generator(ops, r_t1=r_t1, r_t2=r_t2))

    return generator.tocsc()


def _singlet_born_state(ops: PairOperators) -> np.ndarray:
    return (ops.singlet / np.trace(ops.singlet).real).astype(complex)


def singlet_probability(
    hamiltonian: np.ndarray,
    ops: PairOperators,
    k_singlet: float,
    k_triplet: float,
    times: np.ndarray,
    r_std: float = 0.0,
    sparse: bool = False,
    r_t1: float | tuple[float, float] = 0.0,
    r_t2: float | tuple[float, float] = 0.0,
) -> np.ndarray:
    """Tr[P_S rho(t)] for a singlet-born pair, on a uniform grid starting at t=0."""
    times = np.asarray(times, dtype=float)
    step = uniform_step(times)

    initial = _singlet_born_state(ops).ravel(order="F")
    singlet_vec = ops.singlet.conj().ravel(order="F")

    if sparse:
        generator = haberkorn_sparse_generator(
            hamiltonian, ops, k_singlet, k_triplet, r_std, r_t1=r_t1, r_t2=r_t2
        )
        states = spla.expm_multiply(
            generator, initial, start=0.0, stop=float(times[-1]), num=times.size, endpoint=True
        )
        return np.real(states @ singlet_vec)

    generator = haberkorn_generator(
        hamiltonian, ops, k_singlet, k_triplet, r_std, r_t1=r_t1, r_t2=r_t2
    )
    propagator = expm(generator * step)

    state = initial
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
    sparse: bool = False,
    r_t1: float | tuple[float, float] = 0.0,
    r_t2: float | tuple[float, float] = 0.0,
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

    initial = _singlet_born_state(ops).ravel(order="F")
    if sparse:
        generator = haberkorn_sparse_generator(
            hamiltonian, ops, k_singlet, k_triplet, r_std, r_t1=r_t1, r_t2=r_t2
        )
        integrated = spla.spsolve(generator, -initial)
    else:
        generator = haberkorn_generator(
            hamiltonian, ops, k_singlet, k_triplet, r_std, r_t1=r_t1, r_t2=r_t2
        )
        integrated = np.linalg.solve(generator, -initial)

    density = integrated.reshape((ops.dimension, ops.dimension), order="F")
    return float(k_singlet * np.trace(ops.singlet @ density).real)


# ---------------------------------------------------------------------------
# Scalable multi-nucleus solvers: Schulten-Wolynes & Hilbert-space SSE
# ---------------------------------------------------------------------------


def _batched_haberkorn_generator(
    hamiltonians: np.ndarray,
    ops: PairOperators,
    k_singlet: float,
    k_triplet: float,
    r_std: float,
) -> np.ndarray:
    """Build batched (N, 16, 16) Liouvillians for the 2-electron subspace."""
    if r_std < 0.0:
        raise ValueError(f"r_std must be non-negative, got {r_std}")
    n_batch = hamiltonians.shape[0]
    dim = ops.dimension
    eye = np.eye(dim, dtype=complex)[np.newaxis, :, :]
    h_t = np.swapaxes(hamiltonians, 1, 2)
    coherent = -1j * (np.kron(eye, hamiltonians) - np.kron(h_t, eye))

    recombination = 0.5 * (k_singlet * ops.singlet + k_triplet * ops.triplet)
    decay = (
        np.kron(np.eye(dim, dtype=complex), recombination)
        + np.kron(recombination.T, np.eye(dim, dtype=complex))
    )
    dephasing = dephasing_generator(ops, r_std)
    return coherent + (dephasing - decay)[np.newaxis, :, :]


def _sample_sw_hamiltonians(
    pair: RadicalPair,
    ops: PairOperators,
    field_T: float,
    direction: Sequence[float],
    n_samples: int,
    seed: int,
) -> np.ndarray:
    """Sample N 4x4 electron Hamiltonians under Schulten-Wolynes nuclear fields."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1, got {n_samples}")
    base_pair = RadicalPair(
        name=pair.name,
        k_singlet=pair.k_singlet,
        k_triplet=pair.k_triplet,
        hyperfine=(),
        r_std=pair.r_std,
        exchange_J=pair.exchange_J,
        dipolar_D=pair.dipolar_D,
        delta_g=pair.delta_g,
    )
    base_h = build_hamiltonian(base_pair, ops, field_T, direction)
    if not pair.hyperfine:
        return np.broadcast_to(base_h, (n_samples, ops.dimension, ops.dimension)).copy()

    rng = np.random.default_rng(seed)
    eff_fields = np.zeros((2, n_samples, 3), dtype=float)
    for coupling in pair.hyperfine:
        vec = rng.normal(size=(n_samples, 3))
        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        length = float(np.sqrt(coupling.spin * (coupling.spin + 1.0)))
        classical_spin = (vec / norms) * length
        eff_fields[coupling.radical] += classical_spin @ coupling.tensor.T

    s1 = np.stack(ops.S1, axis=0)  # (3, 4, 4)
    s2 = np.stack(ops.S2, axis=0)  # (3, 4, 4)
    h_hf = np.einsum("ni,ijk->njk", eff_fields[0], s1) + np.einsum(
        "ni,ijk->njk", eff_fields[1], s2
    )
    return base_h[np.newaxis, :, :] + h_hf


def schulten_wolynes_yield(
    pair: RadicalPair,
    field_T: float,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    n_samples: int = 2000,
    seed: int = 0,
) -> float:
    """Semiclassical Schulten-Wolynes singlet yield in O(n_samples * 16^3) time.

    Replaces quantum nuclei with classical vectors of length sqrt(I(I+1)),
    scaling cleanly to 10-30+ nuclei while including exchange, dipolar, and
    delta-g couplings as well as singlet-triplet dephasing.
    """
    if pair.k_singlet <= 0.0 or pair.k_triplet <= 0.0:
        raise ValueError("schulten_wolynes_yield requires positive k_singlet and k_triplet")

    ops = pair_operators()
    h_batch = _sample_sw_hamiltonians(pair, ops, field_T, direction, n_samples, seed)
    l_batch = _batched_haberkorn_generator(
        h_batch, ops, pair.k_singlet, pair.k_triplet, pair.r_std
    )
    initial = _singlet_born_state(ops).ravel(order="F")
    rhs = np.broadcast_to(-initial, (n_samples, ops.dimension**2))
    integrated = np.linalg.solve(l_batch, rhs[:, :, np.newaxis])[..., 0]
    singlet_vec = ops.singlet.conj().ravel(order="F")
    yields = pair.k_singlet * np.real(integrated @ singlet_vec)
    return float(np.mean(yields))


def schulten_wolynes_probability(
    pair: RadicalPair,
    field_T: float,
    times: np.ndarray,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    n_samples: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """Semiclassical Schulten-Wolynes Tr[P_S rho(t)] averaged over classical nuclei."""
    times = np.asarray(times, dtype=float)
    step = uniform_step(times)
    ops = pair_operators()
    h_batch = _sample_sw_hamiltonians(pair, ops, field_T, direction, n_samples, seed)
    l_batch = _batched_haberkorn_generator(
        h_batch, ops, pair.k_singlet, pair.k_triplet, pair.r_std
    )
    propagators = expm(l_batch * step)

    states = np.broadcast_to(
        _singlet_born_state(ops).ravel(order="F"), (n_samples, ops.dimension**2)
    ).copy()
    singlet_vec = ops.singlet.conj().ravel(order="F")

    probabilities = np.empty(times.size, dtype=float)
    for idx in range(times.size):
        probabilities[idx] = float(np.mean(np.real(states @ singlet_vec)))
        if idx + 1 < times.size:
            states = np.einsum("nij,nj->ni", propagators, states)
    return probabilities


@dataclass(frozen=True, eq=False)
class SparsePairOperators:
    """Sparse CSR spin operators in Hilbert space of dimension d = 4 prod(2I+1)."""

    S1: tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]
    S2: tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]
    nuclei: tuple[tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix], ...]
    singlet: sp.csr_matrix
    triplet: sp.csr_matrix
    dimension: int
    nuclear_dimension: int


def _sparse_embed(
    operator: sp.csr_matrix, index: int, dimensions: Sequence[int]
) -> sp.csr_matrix:
    left = int(np.prod(dimensions[:index])) if index > 0 else 1
    right = int(np.prod(dimensions[index + 1 :])) if index + 1 < len(dimensions) else 1
    result = operator
    if left > 1:
        result = sp.kron(sp.eye(left, dtype=complex, format="csr"), result, format="csr")
    if right > 1:
        result = sp.kron(result, sp.eye(right, dtype=complex, format="csr"), format="csr")
    return result.tocsr()


def sparse_pair_operators(nuclear_spins: Sequence[float] = ()) -> SparsePairOperators:
    """Build sparse CSR Hilbert operators without allocating dense d x d arrays."""
    nuc_dims = [_spin_dimension(s) for s in nuclear_spins]
    dimensions = [2, 2] + nuc_dims
    electron = tuple(sp.csr_matrix(op) for op in spin_matrices(0.5))

    first = tuple(_sparse_embed(op, 0, dimensions) for op in electron)
    second = tuple(_sparse_embed(op, 1, dimensions) for op in electron)
    nuclei = tuple(
        tuple(
            _sparse_embed(sp.csr_matrix(op), _ELECTRON_SUBSYSTEMS + k, dimensions)
            for op in spin_matrices(s)
        )
        for k, s in enumerate(nuclear_spins)
    )

    total = int(np.prod(dimensions))
    nuc_dim = int(np.prod(nuc_dims)) if nuc_dims else 1
    scalar_product = first[0] @ second[0] + first[1] @ second[1] + first[2] @ second[2]
    singlet = (0.25 * sp.eye(total, dtype=complex, format="csr") - scalar_product).tocsr()
    triplet = (sp.eye(total, dtype=complex, format="csr") - singlet).tocsr()

    return SparsePairOperators(
        S1=first,  # type: ignore[arg-type]
        S2=second,  # type: ignore[arg-type]
        nuclei=nuclei,
        singlet=singlet,
        triplet=triplet,
        dimension=total,
        nuclear_dimension=nuc_dim,
    )


def build_sparse_hamiltonian(
    pair: RadicalPair,
    ops: SparsePairOperators,
    field_T: float,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
) -> sp.csr_matrix:
    """Build sparse CSR Hilbert-space Hamiltonian for 10+ nucleus systems."""
    axis = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        raise ValueError("field direction must be a non-zero vector")
    axis = axis / norm

    larmor = GAMMA_E * field_T
    hamiltonian = sp.csr_matrix((ops.dimension, ops.dimension), dtype=complex)
    for i in range(3):
        if axis[i] != 0.0 and larmor != 0.0:
            hamiltonian = hamiltonian + (larmor * axis[i]) * (ops.S1[i] + ops.S2[i])
    if pair.delta_g != 0.0 and larmor != 0.0:
        diff_larmor = 0.5 * (pair.delta_g / G_FREE) * larmor
        for i in range(3):
            if axis[i] != 0.0:
                hamiltonian = hamiltonian + (diff_larmor * axis[i]) * (
                    ops.S1[i] - ops.S2[i]
                )

    if pair.exchange_J != 0.0 or pair.dipolar_D != 0.0:
        s1_dot_s2 = ops.S1[0] @ ops.S2[0] + ops.S1[1] @ ops.S2[1] + ops.S1[2] @ ops.S2[2]
        if pair.exchange_J != 0.0:
            identity = sp.eye(ops.dimension, dtype=complex, format="csr")
            hamiltonian = hamiltonian - pair.exchange_J * (2.0 * s1_dot_s2 + 0.5 * identity)
        if pair.dipolar_D != 0.0:
            hamiltonian = hamiltonian + pair.dipolar_D * (
                ops.S1[2] @ ops.S2[2] - (1.0 / 3.0) * s1_dot_s2
            )

    electrons = (ops.S1, ops.S2)
    for nucleus_index, coupling in enumerate(pair.hyperfine):
        electron = electrons[coupling.radical]
        nucleus = ops.nuclei[nucleus_index]
        for i in range(3):
            for j in range(3):
                val = coupling.tensor[i, j]
                if val != 0.0:
                    hamiltonian = hamiltonian + val * (electron[i] @ nucleus[j])

    return hamiltonian.tocsr()


def _singlet_random_phase_states(
    ops: SparsePairOperators, n_trajectories: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample random-phase singlet-born wavefunctions |S> x |chi_nuc> (shape d x N)."""
    nuc_dim = ops.nuclear_dimension
    phases = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=(nuc_dim, n_trajectories)))
    nuc_states = phases / np.sqrt(nuc_dim)
    # |S> in 4-D (|uu>, |ud>, |du>, |dd>) is [0, 1/sqrt(2), -1/sqrt(2), 0].
    psi = np.zeros((4, nuc_dim, n_trajectories), dtype=complex)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    psi[1] = inv_sqrt2 * nuc_states
    psi[2] = -inv_sqrt2 * nuc_states
    return psi.reshape((ops.dimension, n_trajectories))


def _rk4_step_matrix(generator: sp.csr_matrix, psi: np.ndarray, dt: float) -> np.ndarray:
    k1 = generator @ psi
    k2 = generator @ (psi + 0.5 * dt * k1)
    k3 = generator @ (psi + 0.5 * dt * k2)
    k4 = generator @ (psi + dt * k3)
    return psi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def sse_singlet_probability(
    pair: RadicalPair,
    field_T: float,
    times: np.ndarray,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    n_trajectories: int = 256,
    seed: int = 0,
    substeps: int = 1,
) -> np.ndarray:
    """Hilbert-space Stochastic Schrodinger Equation for Tr[P_S rho(t)].

    Uses random-phase singlet-born states and exact norm-preserving Poisson
    projective jumps onto P_S / P_T at constant rate r_std, operating purely on
    d-dimensional state vectors rather than d^2 Liouvillians.
    """
    if n_trajectories < 1:
        raise ValueError(f"n_trajectories must be at least 1, got {n_trajectories}")
    if substeps < 1:
        raise ValueError(f"substeps must be at least 1, got {substeps}")
    times = np.asarray(times, dtype=float)
    step = uniform_step(times)

    ops = sparse_pair_operators(pair.nuclear_spins)
    hamiltonian = build_sparse_hamiltonian(pair, ops, field_T, direction)
    eff_generator = (
        -1j * hamiltonian
        - 0.5 * (pair.k_singlet * ops.singlet + pair.k_triplet * ops.triplet)
    ).tocsr()

    rng = np.random.default_rng(seed)
    psi = _singlet_random_phase_states(ops, n_trajectories, rng)

    probabilities = np.empty(times.size, dtype=float)
    p_s_psi = ops.singlet @ psi
    probabilities[0] = float(np.mean(np.sum(np.abs(p_s_psi) ** 2, axis=0)))

    if pair.r_std == 0.0:
        # Without dephasing, propagate trajectory batches in single Krylov passes.
        max_elems = 32_000_000
        batch_size = max(1, min(n_trajectories, max_elems // (times.size * ops.dimension)))
        weighted_sum = np.zeros(times.size, dtype=float)
        for start in range(0, n_trajectories, batch_size):
            stop = min(n_trajectories, start + batch_size)
            chunk = spla.expm_multiply(
                eff_generator,
                psi[:, start:stop],
                start=0.0,
                stop=float(times[-1]),
                num=times.size,
                endpoint=True,
            )
            for idx in range(times.size):
                p_s_chunk = ops.singlet @ chunk[idx]
                weighted_sum[idx] += float(np.sum(np.abs(p_s_chunk) ** 2))
        return weighted_sum / n_trajectories

    # Adaptive RK4 substeps keep stability even at large fields/hyperfine scales.
    h_bound = float(spla.norm(eff_generator, ord=np.inf))
    min_substeps = max(substeps, int(np.ceil(step * max(h_bound, pair.r_std) / 0.25)))
    dt = step / min_substeps
    jump_prob = 1.0 - np.exp(-pair.r_std * dt)

    for idx in range(1, times.size):
        for _ in range(min_substeps):
            psi = _rk4_step_matrix(eff_generator, psi, dt)
            jump_mask = rng.random(n_trajectories) < jump_prob
            if np.any(jump_mask):
                sub = psi[:, jump_mask]
                norm_sq = np.sum(np.abs(sub) ** 2, axis=0)
                s_proj = ops.singlet @ sub
                s_sq = np.sum(np.abs(s_proj) ** 2, axis=0)
                p_singlet = np.where(norm_sq > 0.0, s_sq / np.where(norm_sq > 0.0, norm_sq, 1.0), 0.5)
                choose_s = rng.random(sub.shape[1]) < p_singlet

                projected = np.where(choose_s[np.newaxis, :], s_proj, sub - s_proj)
                proj_sq = np.sum(np.abs(projected) ** 2, axis=0)
                scale = np.where(
                    proj_sq > 0.0,
                    np.sqrt(norm_sq / np.where(proj_sq > 0.0, proj_sq, 1.0)),
                    0.0,
                )
                psi[:, jump_mask] = projected * scale[np.newaxis, :]

        p_s_psi = ops.singlet @ psi
        probabilities[idx] = float(np.mean(np.sum(np.abs(p_s_psi) ** 2, axis=0)))

    return probabilities


def sse_singlet_yield(
    pair: RadicalPair,
    field_T: float,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    n_trajectories: int = 256,
    seed: int = 0,
    n_time_steps: int = 201,
) -> float:
    """Hilbert-space SSE estimate of Phi_S = k_S * integral_0^inf Tr[P_S rho] dt."""
    if pair.k_singlet <= 0.0 or pair.k_triplet <= 0.0:
        raise ValueError("sse_singlet_yield requires positive k_singlet and k_triplet")

    k_min = min(pair.k_singlet, pair.k_triplet)
    t_max = 12.0 / k_min
    times = np.linspace(0.0, t_max, n_time_steps)
    probs = sse_singlet_probability(
        pair,
        field_T,
        times,
        direction=direction,
        n_trajectories=n_trajectories,
        seed=seed,
    )
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(pair.k_singlet * trapezoid(probs, times))


def fibonacci_sphere_directions(n_orientations: int) -> np.ndarray:
    """Return `n_orientations` quasi-uniform unit vectors on S^2 via Fibonacci lattice."""
    if n_orientations < 1:
        raise ValueError(f"n_orientations must be at least 1, got {n_orientations}")
    if n_orientations == 1:
        return np.array([[0.0, 0.0, 1.0]], dtype=float)
    indices = np.arange(n_orientations, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / float(n_orientations))
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    theta = golden_angle * np.arange(n_orientations, dtype=float)
    sin_phi = np.sin(phi)
    return np.column_stack(
        [sin_phi * np.cos(theta), sin_phi * np.sin(theta), np.cos(phi)]
    )


def powder_singlet_yield(
    pair: RadicalPair,
    field_T: float,
    *,
    n_orientations: int = 32,
    use_sse: bool = False,
    n_trajectories: int = 256,
    seed: int = 0,
    n_time_steps: int = 201,
) -> float:
    """Isotropic orientational (powder) average of singlet yield over S^2."""
    dirs = fibonacci_sphere_directions(n_orientations)
    if use_sse:
        vals = [
            sse_singlet_yield(
                pair,
                field_T,
                direction=tuple(float(x) for x in d),
                n_trajectories=n_trajectories,
                seed=seed + idx,
                n_time_steps=n_time_steps,
            )
            for idx, d in enumerate(dirs)
        ]
        return float(np.mean(vals))

    ops = pair_operators(pair.nuclear_spins)
    vals = [
        singlet_yield(
            build_hamiltonian(pair, ops, field_T, tuple(float(x) for x in d)),
            ops,
            pair.k_singlet,
            pair.k_triplet,
            r_std=pair.r_std,
            r_t1=pair.r_t1,
            r_t2=pair.r_t2,
            sparse=(ops.dimension >= 64),
        )
        for d in dirs
    ]
    return float(np.mean(vals))
