"""Tests for singlet-triplet dephasing (STD) in the Haberkorn Liouvillian.

Empirical anchor: Golesworthy et al., "Singlet-triplet dephasing in radical
pairs in avian cryptochromes leads to time-dependent magnetic field effects",
J. Chem. Phys. 159, 105102 (2023), https://doi.org/10.1063/5.0166675
-- r_STD ~ 3-6 x 10^7 s^-1, with B_1/2 inflated above hyperfine expectations
and drifting upward with pump-probe delay.

CONVENTION: r_std is defined so that singlet-triplet coherences decay as
exp(-r_std * t). Published rates carry differing factor-of-two conventions; any
imported value must be checked against this definition before use.
"""

from __future__ import annotations

import numpy as np
import pytest

from cry4a.spin import (
    RadicalPair,
    build_hamiltonian,
    haberkorn_generator,
    pair_operators,
    singlet_probability,
    singlet_yield,
)

_R_STD_LITERATURE = 4.5e7
"""Mid-range Golesworthy 2023 value, rad/s. PLACEHOLDER pending convention check."""


# ---------------------------------------------------------------------------
# Structure: the dissipator must be a well-behaved addition
# ---------------------------------------------------------------------------


def test_zero_dephasing_reproduces_plain_haberkorn() -> None:
    """r_std = 0 must leave the Liouvillian bit-for-bit unchanged."""
    # Arrange
    ops = pair_operators()
    hamiltonian = 5.0e6 * ops.S1[2]

    # Act
    plain = haberkorn_generator(hamiltonian, ops, 1.0e6, 1.0e6)
    with_zero = haberkorn_generator(hamiltonian, ops, 1.0e6, 1.0e6, r_std=0.0)

    # Assert
    assert np.array_equal(plain, with_zero)


def test_dephasing_conserves_population_without_recombination() -> None:
    """The dissipator is trace-preserving: no population is created or destroyed."""
    # Arrange
    ops = pair_operators()
    hamiltonian = 5.0e6 * ops.S1[2]
    times = np.linspace(0.0, 2.0e-6, 200)

    # Act
    generator = haberkorn_generator(hamiltonian, ops, 0.0, 0.0, r_std=_R_STD_LITERATURE)
    traces = []
    from scipy.linalg import expm

    propagator = expm(generator * (times[1] - times[0]))
    state = (ops.singlet / np.trace(ops.singlet).real).astype(complex).ravel(order="F")
    for _ in times:
        density = state.reshape((ops.dimension, ops.dimension), order="F")
        traces.append(np.trace(density).real)
        state = propagator @ state

    # Assert
    assert np.abs(np.array(traces) - 1.0).max() < 1e-10


def test_negative_dephasing_is_rejected() -> None:
    """A negative dephasing rate is unphysical and must fail loudly."""
    # Arrange
    ops = pair_operators()

    # Act / Assert
    with pytest.raises(ValueError, match="r_std"):
        haberkorn_generator(0.0 * ops.S1[2], ops, 1.0e6, 1.0e6, r_std=-1.0)


def test_radical_pair_rejects_negative_dephasing() -> None:
    """The same guard applies at the mechanism-configuration boundary."""
    # Act / Assert
    with pytest.raises(ValueError, match="r_std"):
        RadicalPair(name="bad", k_singlet=1.0e6, k_triplet=1.0e6, r_std=-1.0)


# ---------------------------------------------------------------------------
# Physics: damping, equilibration, and the Zeno limit
# ---------------------------------------------------------------------------


def test_dephasing_damps_the_st0_oscillation() -> None:
    """Without dephasing P_S oscillates undamped; with it the swings shrink."""
    # Arrange
    ops = pair_operators()
    omega = 5.0e6
    hamiltonian = omega * ops.S1[2]
    times = np.linspace(0.0, 4.0e-6, 800)

    # Act
    undamped = singlet_probability(hamiltonian, ops, 0.0, 0.0, times)
    damped = singlet_probability(hamiltonian, ops, 0.0, 0.0, times, r_std=2.0e6)

    # Assert
    late = times >= 3.0e-6
    assert np.ptp(undamped[late]) > 0.9
    assert np.ptp(damped[late]) < 0.5 * np.ptp(undamped[late])


def test_dephasing_drives_equal_singlet_triplet_mixing() -> None:
    """S and T0 are the only coupled levels, so P_S must relax to 1/2."""
    # Arrange
    ops = pair_operators()
    hamiltonian = 5.0e6 * ops.S1[2]
    times = np.linspace(0.0, 5.0e-5, 500)

    # Act
    probabilities = singlet_probability(
        hamiltonian, ops, 0.0, 0.0, times, r_std=_R_STD_LITERATURE
    )

    # Assert
    assert probabilities[-1] == pytest.approx(0.5, abs=1e-3)


def test_strong_dephasing_matches_analytic_zeno_rate() -> None:
    """Quantum Zeno limit: for r >> Omega, P_S(t) = (1/2)(1 + exp(-Omega^2 t / r)).

    Coherent S-T0 coupling has matrix element Omega/2, so the incoherent transfer
    rate is 2*(Omega/2)^2 / r, and relaxation toward equal populations runs at
    twice that. This validates the dissipator against independent physics.
    """
    # Arrange
    ops = pair_operators()
    omega, r_std = 1.0e6, 1.0e8
    hamiltonian = omega * ops.S1[2]
    times = np.linspace(0.0, 3.0e-4, 400)

    # Act
    numeric = singlet_probability(hamiltonian, ops, 0.0, 0.0, times, r_std=r_std)
    analytic = 0.5 * (1.0 + np.exp(-(omega**2) * times / r_std))

    # Assert
    assert np.abs(numeric - analytic).max() < 2.0e-3


def test_zeno_suppression_is_non_monotonic_in_dephasing_rate() -> None:
    """Equilibration is fastest when r ~ Omega; very fast dephasing freezes the pair.

    Measured as the mean late-time distance from the equilibrium value of 1/2.
    Slow dephasing leaves an undamped oscillation, matched dephasing equilibrates,
    and very fast dephasing pins the pair in its singlet-born state (Zeno).

    This is why r_STD cannot be treated as a nuisance parameter: the sensitivity
    of every magnetic observable to it changes sign across this maximum.
    """
    # Arrange
    ops = pair_operators()
    omega = 1.0e7
    hamiltonian = omega * ops.S1[2]
    times = np.linspace(0.0, 1.0e-6, 300)
    late = times >= 5.0e-7

    # Act
    deviation = [
        float(
            np.mean(
                np.abs(
                    singlet_probability(hamiltonian, ops, 0.0, 0.0, times, r_std=r)[late]
                    - 0.5
                )
            )
        )
        for r in (1.0e5, 1.0e7, 1.0e10)
    ]

    # Assert
    assert deviation[1] < deviation[0]
    assert deviation[1] < deviation[2]


# ---------------------------------------------------------------------------
# Consequences for the thesis claims
# ---------------------------------------------------------------------------


def test_dephasing_suppresses_the_magnetic_field_effect() -> None:
    """Realistic r_STD must measurably shrink the field effect on singlet yield."""
    # Arrange
    from cry4a.spin import B_EARTH, GAMMA_E, HyperfineCoupling

    tensor = np.diag([0.2, 0.2, 1.0]) * 8.8e7
    pair = RadicalPair(
        name="test",
        k_singlet=1.0e6,
        k_triplet=1.0e6,
        hyperfine=(HyperfineCoupling(radical=0, tensor=tensor),),
    )
    ops = pair_operators(pair.nuclear_spins)

    def effect(r_std: float) -> float:
        zero = singlet_yield(
            build_hamiltonian(pair, ops, 0.0), ops, 1.0e6, 1.0e6, r_std=r_std
        )
        applied = singlet_yield(
            build_hamiltonian(pair, ops, B_EARTH), ops, 1.0e6, 1.0e6, r_std=r_std
        )
        return abs(applied - zero)

    # Act
    coherent, dephased = effect(0.0), effect(_R_STD_LITERATURE)

    # Assert
    assert coherent > 0.0
    assert dephased < coherent


def test_measured_dephasing_costs_most_of_the_field_effect() -> None:
    """At the measured r_STD the MFE retains well under a fifth of its coherent size.

    Quantifies why identifiability computed without dephasing is optimistic.
    """
    # Arrange
    from cry4a.mechanisms import R_STD_LITERATURE_RANGE, build_mechanism
    from cry4a.observables import magnetic_field_effect

    # Act
    coherent = magnetic_field_effect(build_mechanism("M3"))
    retained = [
        magnetic_field_effect(build_mechanism("M3", r_std=r)) / coherent
        for r in R_STD_LITERATURE_RANGE
    ]

    # Assert
    assert all(0.0 < value < 0.2 for value in retained)
    assert retained[1] < retained[0]


def test_dephasing_erodes_the_hybrid_shape_discriminator() -> None:
    """The sharp M5 feature that separates it from M3 is washed out by measured STD.

    This is a practical-identifiability result: the mechanisms stay structurally
    distinct, but the shape statistic that separates them loses its margin.
    """
    # Arrange
    from cry4a.mechanisms import build_mechanism
    from cry4a.observables import compass_contrast_vs_applied_field

    fields = np.linspace(1.0e-3, 10.0e-3, 46)

    def separation(r_std: float) -> float:
        def sharpness(values: np.ndarray) -> float:
            return float(np.abs(values).max() / np.median(np.abs(values)))

        hybrid = compass_contrast_vs_applied_field(
            build_mechanism("M5", r_std=r_std), fields
        )
        standard = compass_contrast_vs_applied_field(
            build_mechanism("M3", r_std=r_std), fields
        )
        return sharpness(hybrid) / sharpness(standard)

    # Act
    coherent, dephased = separation(0.0), separation(_R_STD_LITERATURE)

    # Assert
    assert coherent > 10.0
    assert dephased < 3.0


def test_h2_degeneracy_is_invariant_under_dephasing() -> None:
    """H2 lives in the kinetic layer, so spin dephasing cannot touch it.

    The counterpart to the erosion above: kinetic degeneracies are robust,
    spin-based discrimination is not.
    """
    # Arrange
    from cry4a.identifiability import analyze_mechanism
    from cry4a.mechanisms import build_mechanism
    from cry4a.simulate import default_times

    grid = default_times()

    # Act
    ratios = [
        analyze_mechanism(
            build_mechanism("M4", r_std=r), ("k_rec", "k_PCET"), grid
        ).singular_value_ratios[1]
        for r in (0.0, _R_STD_LITERATURE, 1.0e9)
    ]

    # Assert
    assert all(ratio < 1e-10 for ratio in ratios)
    assert ratios[0] == pytest.approx(ratios[1], rel=1e-9)
    assert ratios[0] == pytest.approx(ratios[2], rel=1e-9)
