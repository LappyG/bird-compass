"""H2: structural non-identifiability of D-state recombination vs PCET.

The degeneracy is exact when the PCET product RP_E is observationally invisible
(red-team review G3) and breaks as soon as RP_E carries observable weight (G2).
"""

from dataclasses import replace

import numpy as np
import pytest

from cry4a.identifiability import (
    DEGENERACY_TOLERANCE,
    analyze_mechanism,
    analyze_mechanism_fisher,
    finite_difference_jacobian,
)
from cry4a.mechanisms import build_mechanism
from cry4a.observables import gated_observable

TIMES = np.linspace(0.0, 2.0e-6, 400)
D_LOSS_PARAMETERS = ("k_rec", "k_PCET")


def _m4_with_visible_e(weight: float):
    config = build_mechanism("M4")
    return replace(
        config, observable_weights=replace(config.observable_weights, E=weight)
    )


def test_finite_difference_jacobian_matches_known_derivative() -> None:
    # Arrange
    def quadratic(params: np.ndarray) -> np.ndarray:
        return np.array([params[0] ** 2, 3.0 * params[1]])

    # Act
    jacobian = finite_difference_jacobian(quadratic, np.array([2.0, 5.0]))

    # Assert
    expected = np.array([[4.0, 0.0], [0.0, 3.0]])
    assert np.abs(jacobian - expected).max() < 1e-6


def test_krec_and_kpcet_are_exactly_degenerate_when_e_is_invisible() -> None:
    # Arrange
    config = build_mechanism("M4")

    # Act
    report = analyze_mechanism(config, D_LOSS_PARAMETERS, TIMES)

    # Assert
    assert report.is_degenerate
    assert report.rank == 1
    assert report.singular_value_ratios[1] < DEGENERACY_TOLERANCE


def test_degenerate_direction_is_the_krec_minus_kpcet_axis() -> None:
    # Arrange
    config = build_mechanism("M4")

    # Act
    report = analyze_mechanism(config, D_LOSS_PARAMETERS, TIMES)
    direction = report.degenerate_directions[0]

    # Assert
    assert abs(abs(direction[0]) - abs(direction[1])) < 1e-6
    assert direction[0] * direction[1] < 0.0


def test_degeneracy_breaks_when_e_carries_observable_weight() -> None:
    # Arrange
    config = _m4_with_visible_e(0.05)

    # Act
    report = analyze_mechanism(config, D_LOSS_PARAMETERS, TIMES)

    # Assert
    assert not report.is_degenerate
    assert report.rank == 2
    assert report.singular_value_ratios[1] > DEGENERACY_TOLERANCE


def test_observable_is_invariant_under_rate_swap_when_e_is_invisible() -> None:
    """The trajectory itself is unchanged, not merely its derivative."""
    # Arrange
    from cry4a.observables import weighted_observable

    config = build_mechanism("M4")
    total = config.rates.k_rec + config.rates.k_PCET
    splits = [(total, 0.0), (0.75 * total, 0.25 * total), (0.0, total)]

    # Act
    trajectories = [
        weighted_observable(
            replace(config, rates=replace(config.rates, k_rec=rec, k_PCET=pcet)), TIMES
        )
        for rec, pcet in splits
    ]

    # Assert
    for trajectory in trajectories[1:]:
        assert np.abs(trajectories[0] - trajectory).max() < 1e-12


def test_rate_swap_changes_the_observable_when_e_is_visible() -> None:
    # Arrange
    from cry4a.observables import weighted_observable

    config = _m4_with_visible_e(0.05)
    total = config.rates.k_rec + config.rates.k_PCET

    # Act
    high_rec = weighted_observable(
        replace(config, rates=replace(config.rates, k_rec=0.75 * total, k_PCET=0.25 * total)),
        TIMES,
    )
    low_rec = weighted_observable(
        replace(config, rates=replace(config.rates, k_rec=0.25 * total, k_PCET=0.75 * total)),
        TIMES,
    )

    # Assert
    assert np.abs(high_rec - low_rec).max() > 1e-3


@pytest.mark.parametrize("weight", [0.0, 0.05, 0.5, 1.0])
def test_degeneracy_flag_tracks_e_visibility(weight: float) -> None:
    report = analyze_mechanism(_m4_with_visible_e(weight), D_LOSS_PARAMETERS, TIMES)
    assert report.is_degenerate == (weight == 0.0)


def test_m3_has_no_degenerate_loss_pair() -> None:
    """Without a PCET branch, C-loss and D-recombination are separately identifiable."""
    report = analyze_mechanism(build_mechanism("M3"), ("k_C", "k_rec"), TIMES)
    assert not report.is_degenerate


def test_report_lists_parameter_names_in_order() -> None:
    report = analyze_mechanism(build_mechanism("M4"), D_LOSS_PARAMETERS, TIMES)
    assert report.parameter_names == D_LOSS_PARAMETERS
    assert report.singular_values.shape == (2,)


def test_unknown_parameter_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown parameter"):
        analyze_mechanism(build_mechanism("M4"), ("k_nonexistent",), TIMES)


def test_analyze_mechanism_supports_log_space_and_custom_observable() -> None:
    visible = _m4_with_visible_e(0.05)

    one_gate = analyze_mechanism(
        visible,
        D_LOSS_PARAMETERS,
        TIMES,
        log_space=True,
        observable=lambda cfg, t: gated_observable(cfg, t, gates=1),
    )
    two_gates = analyze_mechanism(
        visible,
        D_LOSS_PARAMETERS,
        TIMES,
        log_space=True,
        observable=lambda cfg, t: gated_observable(cfg, t, gates=2),
    )
    assert one_gate.rank == 1
    assert two_gates.rank == 2


def test_analyze_mechanism_fisher_bounds_pcet_branch_when_gated_and_visible() -> None:
    invisible = build_mechanism("M4")
    visible = _m4_with_visible_e(0.05)

    fisher_invisible = analyze_mechanism_fisher(
        invisible, D_LOSS_PARAMETERS, TIMES, noise_std=1e-3, log_space=True
    )
    assert fisher_invisible.is_degenerate
    assert np.all(np.isinf(fisher_invisible.cramer_rao_std))

    fisher_visible = analyze_mechanism_fisher(
        visible,
        D_LOSS_PARAMETERS,
        TIMES,
        noise_std=1e-3,
        log_space=True,
        observable=lambda cfg, t: gated_observable(cfg, t, gates=2),
    )
    assert fisher_visible.rank == 2
    assert np.all(np.isfinite(fisher_visible.cramer_rao_std))


def test_analyze_mechanism_rejects_complex_step_method() -> None:
    config = build_mechanism("M4")
    with pytest.raises(ValueError, match="finite_difference"):
        analyze_mechanism(config, D_LOSS_PARAMETERS, TIMES, method="complex_step")
    with pytest.raises(ValueError, match="finite_difference"):
        analyze_mechanism_fisher(
            config, D_LOSS_PARAMETERS, TIMES, method="complex_step"
        )
