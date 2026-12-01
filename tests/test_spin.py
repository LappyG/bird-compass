"""Haberkorn spin dynamics validated against closed-form results."""

import numpy as np
import pytest

from cry4a.spin import (
    B_EARTH,
    GAMMA_E,
    HyperfineCoupling,
    RadicalPair,
    build_hamiltonian,
    fibonacci_sphere_directions,
    pair_operators,
    powder_singlet_yield,
    singlet_probability,
    singlet_yield,
    spin_matrices,
)

ISOTROPIC_A = 1.0e8
AXIAL_A = 2.0e8


def test_singlet_probability_matches_cos_squared_without_decay() -> None:
    # Arrange
    ops = pair_operators()
    omega = 5.0e6
    hamiltonian = omega * ops.S1[2]
    times = np.linspace(0.0, 3.0e-6, 501)

    # Act
    populations = singlet_probability(hamiltonian, ops, 0.0, 0.0, times)

    # Assert
    assert np.abs(populations - np.cos(0.5 * omega * times) ** 2).max() < 1e-9


@pytest.mark.parametrize("omega,rate", [(5.0e6, 1.0e7), (5.0e7, 1.0e7), (0.0, 1.0e7)])
def test_singlet_yield_matches_analytic_equal_rates(omega: float, rate: float) -> None:
    """kS = kT = k with S-T0 mixing at Omega: Phi_S = (1/2)(1 + k^2/(k^2+Omega^2))."""
    # Arrange
    ops = pair_operators()
    hamiltonian = omega * ops.S1[2]

    # Act
    yield_value = singlet_yield(hamiltonian, ops, rate, rate)

    # Assert
    expected = 0.5 * (1.0 + rate**2 / (rate**2 + omega**2))
    assert abs(yield_value - expected) < 1e-9


def test_singlet_probability_decays_under_equal_rates() -> None:
    # Arrange
    ops = pair_operators()
    rate = 1.0e7
    times = np.linspace(0.0, 1.0e-6, 201)

    # Act
    populations = singlet_probability(0.0 * ops.S1[2], ops, rate, rate, times)

    # Assert
    assert np.all(np.diff(populations) <= 1e-12)
    assert np.allclose(populations, np.exp(-rate * times), atol=1e-9)


def test_singlet_yield_requires_positive_decay_rates() -> None:
    ops = pair_operators()
    with pytest.raises(ValueError, match="positive"):
        singlet_yield(0.0 * ops.S1[2], ops, 0.0, 1.0e7)


def test_isotropic_hyperfine_gives_orientation_invariant_yield() -> None:
    # Arrange
    pair = RadicalPair(
        name="test",
        hyperfine=(HyperfineCoupling(radical=0, tensor=np.eye(3) * ISOTROPIC_A),),
        k_singlet=5.0e6,
        k_triplet=5.0e6,
    )
    ops = pair_operators(pair.nuclear_spins)
    directions = [(0.0, 0.0, 1.0), (np.sqrt(0.5), 0.0, np.sqrt(0.5)), (1.0, 0.0, 0.0)]

    # Act
    yields = [
        singlet_yield(
            build_hamiltonian(pair, ops, B_EARTH, direction),
            ops,
            pair.k_singlet,
            pair.k_triplet,
        )
        for direction in directions
    ]

    # Assert
    assert max(yields) - min(yields) < 1e-9


def test_axial_hyperfine_gives_orientation_dependent_yield() -> None:
    """The compass mechanism: an anisotropic tensor makes the yield direction-dependent."""
    # Arrange
    pair = RadicalPair(
        name="test",
        hyperfine=(
            HyperfineCoupling(radical=0, tensor=np.diag([0.0, 0.0, AXIAL_A])),
        ),
        k_singlet=5.0e6,
        k_triplet=5.0e6,
    )
    ops = pair_operators(pair.nuclear_spins)

    # Act
    parallel = singlet_yield(
        build_hamiltonian(pair, ops, B_EARTH, (0.0, 0.0, 1.0)), ops, 5.0e6, 5.0e6
    )
    perpendicular = singlet_yield(
        build_hamiltonian(pair, ops, B_EARTH, (1.0, 0.0, 0.0)), ops, 5.0e6, 5.0e6
    )

    # Assert
    assert abs(parallel - perpendicular) > 1e-3


def test_zeeman_splitting_uses_electron_gyromagnetic_ratio() -> None:
    # Arrange
    pair = RadicalPair(name="test", hyperfine=(), k_singlet=1.0e6, k_triplet=1.0e6)
    ops = pair_operators()

    # Act
    hamiltonian = build_hamiltonian(pair, ops, B_EARTH, (0.0, 0.0, 1.0))

    # Assert
    expected = GAMMA_E * B_EARTH * (ops.S1[2] + ops.S2[2])
    assert np.abs(hamiltonian - expected).max() < 1e-6


def test_hyperfine_tensor_must_be_three_by_three() -> None:
    with pytest.raises(ValueError, match="3x3"):
        HyperfineCoupling(radical=0, tensor=np.eye(2))


def test_hyperfine_radical_index_must_be_zero_or_one() -> None:
    with pytest.raises(ValueError, match="radical"):
        HyperfineCoupling(radical=2, tensor=np.eye(3))


def test_hyperfine_tensor_is_immutable() -> None:
    coupling = HyperfineCoupling(radical=0, tensor=np.eye(3))
    with pytest.raises(ValueError):
        coupling.tensor[0, 0] = 1.0


def test_singlet_projector_is_idempotent_with_nuclei() -> None:
    ops = pair_operators((0.5, 1.0))
    assert np.abs(ops.singlet @ ops.singlet - ops.singlet).max() < 1e-12
    assert np.abs(ops.singlet + ops.triplet - np.eye(ops.dimension)).max() < 1e-12


@pytest.mark.parametrize("bad_spin", [0.0, -0.5, 0.7, 1.2, True, np.nan, np.inf])
def test_invalid_spin_quantum_numbers_are_rejected(bad_spin: float) -> None:
    with pytest.raises(ValueError, match="half-integer"):
        spin_matrices(bad_spin)
    with pytest.raises(ValueError, match="half-integer"):
        pair_operators((bad_spin,))
    with pytest.raises(ValueError, match="half-integer"):
        HyperfineCoupling(radical=0, tensor=np.eye(3), spin=bad_spin)


def test_sparse_and_dense_solvers_agree_with_nuclei_and_dephasing() -> None:
    pair = RadicalPair(
        name="sparse-check",
        k_singlet=1.0e6,
        k_triplet=2.0e6,
        hyperfine=(HyperfineCoupling(radical=0, tensor=np.diag([0.2, 0.2, 1.0]) * 8.8e7, spin=1.0),),
        r_std=3.0e7,
        exchange_J=1.5e7,
        dipolar_D=-5.0e6,
        delta_g=0.002,
    )
    ops = pair_operators(pair.nuclear_spins)
    hamiltonian = build_hamiltonian(pair, ops, 20.0e-3, (0.3, 0.4, 0.86))
    times = np.linspace(0.0, 1.0e-6, 51)

    yield_dense = singlet_yield(
        hamiltonian, ops, pair.k_singlet, pair.k_triplet, pair.r_std, sparse=False
    )
    yield_sparse = singlet_yield(
        hamiltonian, ops, pair.k_singlet, pair.k_triplet, pair.r_std, sparse=True
    )
    assert yield_sparse == pytest.approx(yield_dense, rel=1e-10, abs=1e-11)

    traj_dense = singlet_probability(
        hamiltonian, ops, pair.k_singlet, pair.k_triplet, times, pair.r_std, sparse=False
    )
    traj_sparse = singlet_probability(
        hamiltonian, ops, pair.k_singlet, pair.k_triplet, times, pair.r_std, sparse=True
    )
    assert traj_sparse == pytest.approx(traj_dense, rel=1e-9, abs=1e-10)


def test_delta_g_drives_high_field_st0_mixing_and_exchange_suppresses_it() -> None:
    # No hyperfine couplings: only delta_g can mix S and T0 at high field.
    ops = pair_operators()
    pair_dg = RadicalPair(
        name="delta-g",
        k_singlet=1.0e6,
        k_triplet=1.0e6,
        delta_g=0.002,
    )
    pair_dg_large_j = RadicalPair(
        name="delta-g-j",
        k_singlet=1.0e6,
        k_triplet=1.0e6,
        delta_g=0.002,
        exchange_J=1.0e9,
    )
    h_dg = build_hamiltonian(pair_dg, ops, 100.0e-3)
    h_dg_j = build_hamiltonian(pair_dg_large_j, ops, 100.0e-3)

    phi_dg = singlet_yield(h_dg, ops, 1.0e6, 1.0e6)
    phi_dg_j = singlet_yield(h_dg_j, ops, 1.0e6, 1.0e6)
    assert phi_dg < 0.9
    assert phi_dg_j > phi_dg


def test_dipolar_d_breaks_triplet_degeneracy_and_shifts_high_spin_mixing() -> None:
    ops = pair_operators()
    pair_d = RadicalPair(name="dipolar", k_singlet=1.0e6, k_triplet=1.0e6, dipolar_D=2.0e7)
    h_d = build_hamiltonian(pair_d, ops, 0.0)
    # Triplet eigenvalues split into -2/3 D (m=0) and +1/3 D (m=+-1), leaving singlet at 0.
    eigvals = np.sort(np.linalg.eigvalsh(h_d))
    assert eigvals == pytest.approx(
        np.sort([0.0, -2.0e7 / 3.0, 1.0e7 / 3.0, 1.0e7 / 3.0]),
        abs=1e-6,
    )


def test_powder_singlet_yield_matches_isotropic_limit_and_sse() -> None:
    dirs = fibonacci_sphere_directions(32)
    assert dirs.shape == (32, 3)
    assert np.linalg.norm(dirs, axis=1) == pytest.approx(np.ones(32), abs=1e-12)
    assert np.mean(dirs, axis=0) == pytest.approx(np.zeros(3), abs=0.05)

    iso_pair = RadicalPair(
        name="iso",
        k_singlet=1.0e6,
        k_triplet=1.0e6,
        hyperfine=(HyperfineCoupling(radical=0, tensor=np.eye(3) * 8.8e7),),
    )
    ops = pair_operators(iso_pair.nuclear_spins)
    exact_z = singlet_yield(build_hamiltonian(iso_pair, ops, B_EARTH), ops, 1.0e6, 1.0e6)
    exact_powder = powder_singlet_yield(iso_pair, B_EARTH, n_orientations=16, use_sse=False)
    assert exact_powder == pytest.approx(exact_z, abs=1e-10)

    aniso_pair = RadicalPair(
        name="aniso",
        k_singlet=1.0e6,
        k_triplet=1.0e6,
        hyperfine=(HyperfineCoupling(radical=0, tensor=np.diag([0.2, 0.2, 1.0]) * 8.8e7),),
    )
    powder_exact_aniso = powder_singlet_yield(aniso_pair, B_EARTH, n_orientations=16, use_sse=False)
    powder_sse_aniso = powder_singlet_yield(
        aniso_pair, B_EARTH, n_orientations=16, use_sse=True, n_trajectories=64, seed=42
    )
    assert powder_sse_aniso == pytest.approx(powder_exact_aniso, abs=2e-3)
