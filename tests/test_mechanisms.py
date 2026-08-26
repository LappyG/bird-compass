"""Mechanism-class definitions M1-M4 and the kinetic graph they induce."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from cry4a.mechanisms import (
    MECHANISM_NAMES,
    ObservableWeights,
    State,
    build_mechanism,
    rate_matrix,
)
from cry4a.observables import population_kinetics, weighted_observable

TIMES = np.linspace(0.0, 2.0e-6, 400)


def test_mechanism_names_cover_m1_to_m5() -> None:
    assert MECHANISM_NAMES == ("M1", "M2", "M3", "M4", "M5")


@pytest.mark.parametrize(
    "name,expected",
    [
        ("M1", (State.C,)),
        ("M2", (State.D,)),
        ("M3", (State.C, State.D)),
        ("M4", (State.C, State.D, State.DPRIME, State.E)),
        ("M5", (State.C, State.D)),
    ],
)
def test_mechanism_states(name: str, expected: tuple[State, ...]) -> None:
    assert build_mechanism(name).states == expected


def test_unknown_mechanism_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown mechanism"):
        build_mechanism("M9")


def test_m1_and_m2_have_no_hole_transfer() -> None:
    for name in ("M1", "M2"):
        rates = build_mechanism(name).rates
        assert rates.k_CD == 0.0
        assert rates.k_DC == 0.0


def test_m3_has_hole_transfer_but_no_proton_coupled_branches() -> None:
    rates = build_mechanism("M3").rates
    assert rates.k_CD > 0.0
    assert rates.k_DC > 0.0
    assert rates.k_PCET == 0.0
    assert rates.k_deprot == 0.0


def test_m4_carries_both_proton_coupled_branches() -> None:
    rates = build_mechanism("M4").rates
    assert rates.k_PCET > 0.0
    assert rates.k_deprot > 0.0
    assert rates.k_E > 0.0


def test_rate_matrix_columns_are_non_positive_sums() -> None:
    """Every column sums to -(loss to unmodelled sinks), so population can only leave."""
    matrix = rate_matrix(build_mechanism("M4"))
    assert np.all(matrix.sum(axis=0) <= 1e-12)


def test_rate_matrix_offdiagonals_are_non_negative() -> None:
    matrix = rate_matrix(build_mechanism("M4"))
    off_diagonal = matrix - np.diag(np.diag(matrix))
    assert np.all(off_diagonal >= 0.0)


def test_pcet_feeds_e_and_deprotonation_feeds_dprime() -> None:
    config = build_mechanism("M4")
    matrix = rate_matrix(config)
    index = {state: i for i, state in enumerate(config.states)}
    assert matrix[index[State.E], index[State.D]] == config.rates.k_PCET
    assert matrix[index[State.DPRIME], index[State.D]] == config.rates.k_deprot


@pytest.mark.parametrize("name", MECHANISM_NAMES)
def test_total_population_decays_monotonically(name: str) -> None:
    # Arrange
    config = build_mechanism(name)

    # Act
    populations = population_kinetics(config, TIMES)
    total = sum(populations.values())

    # Assert
    assert np.all(np.diff(total) <= 1e-12)
    assert total.min() >= 0.0
    assert abs(total[0] - 1.0) < 1e-12


@pytest.mark.parametrize("name", MECHANISM_NAMES)
def test_populations_are_finite_and_non_negative(name: str) -> None:
    populations = population_kinetics(build_mechanism(name), TIMES)
    for values in populations.values():
        assert np.all(np.isfinite(values))
        assert values.min() >= -1e-12


def test_e_state_is_invisible_by_default() -> None:
    """H2's precondition: the PCET product carries no observable weight unless asked."""
    assert build_mechanism("M4").observable_weights.E == 0.0


def test_weighted_observable_ignores_invisible_states() -> None:
    # Arrange
    config = build_mechanism("M4")
    populations = population_kinetics(config, TIMES)

    # Act
    observable = weighted_observable(config, TIMES)

    # Assert
    visible = populations[State.C] + populations[State.D] + populations[State.DPRIME]
    assert np.abs(observable - visible).max() < 1e-12


def test_making_e_visible_raises_the_observable() -> None:
    config = build_mechanism("M4")
    visible_config = replace(
        config, observable_weights=replace(config.observable_weights, E=0.05)
    )
    assert weighted_observable(visible_config, TIMES).max() >= weighted_observable(
        config, TIMES
    ).max()


def test_observable_weights_are_immutable() -> None:
    weights = ObservableWeights()
    with pytest.raises(FrozenInstanceError):
        weights.E = 1.0  # type: ignore[misc]
