"""Haberkorn spin dynamics validated against closed-form results."""

import numpy as np
import pytest

from cry4a.spin import (
    B_EARTH,
    GAMMA_E,
    HyperfineCoupling,
    RadicalPair,
    build_hamiltonian,
    pair_operators,
    singlet_probability,
    singlet_yield,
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
