"""Identifiability under a photostationary (accumulated) observable.

The flavoprotein ODMR experiments do not measure a microsecond transient. Meng
et al., Nat. Biotechnol. (2026), arXiv:2504.16566, report that the ODMR contrast
builds over ~0.5-1 s, attributed to accumulation of long-lived states formed by
"redox or (de)protonation reactions" which "decay on the timescale of
milliseconds to seconds". The measurement is therefore an integral over many
excitation cycles, not a time-resolved trace.

That distinction has teeth. A fully accumulated readout collapses a time series
to a single number, and these tests quantify what survives.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from cry4a.mechanisms import build_mechanism
from cry4a.observables import (
    gated_observable,
    integrated_observable,
    weighted_observable,
)
from cry4a.simulate import default_times
from cry4a.structural import analyze_jacobian, finite_difference_jacobian

_TIMES = default_times()
_KINETIC_PARAMS = ("k_CD", "k_DC", "k_C", "k_rec")
_D_LOSS_PARAMS = ("k_rec", "k_PCET")


def _rank(config, params, gates: int | None) -> int:
    """Rank of the sensitivity matrix; gates=None means the time-resolved trace."""
    baseline = np.array([getattr(config.rates, name) for name in params], dtype=float)

    def observable(values: np.ndarray) -> np.ndarray:
        rates = replace(
            config.rates, **{n: float(v) for n, v in zip(params, values)}
        )
        updated = replace(config, rates=rates)
        if gates is None:
            return weighted_observable(updated, _TIMES)
        return gated_observable(updated, _TIMES, gates)

    jacobian = finite_difference_jacobian(observable, baseline)
    return analyze_jacobian(jacobian, params).rank


# ---------------------------------------------------------------------------
# The observable itself
# ---------------------------------------------------------------------------


def test_integrated_observable_is_the_trapezoid_of_the_trace() -> None:
    """The accumulated scalar must equal the integral of the time-resolved signal."""
    # Arrange
    config = build_mechanism("M4")
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    # Act
    accumulated = integrated_observable(config, _TIMES)

    # Assert
    assert accumulated == pytest.approx(
        trapezoid(weighted_observable(config, _TIMES), _TIMES), rel=1e-12
    )


def test_one_gate_reproduces_the_fully_accumulated_scalar() -> None:
    """gates=1 is the photostationary limit."""
    # Arrange
    config = build_mechanism("M4")

    # Act
    gated = gated_observable(config, _TIMES, 1)

    # Assert
    assert gated.shape == (1,)
    assert gated[0] == pytest.approx(integrated_observable(config, _TIMES), rel=1e-12)


def test_gates_partition_the_total_integral() -> None:
    """Partial integrals must sum to the whole, for any number of gates."""
    # Arrange
    config = build_mechanism("M4")
    total = integrated_observable(config, _TIMES)

    # Act / Assert
    for gates in (2, 5, 10):
        assert gated_observable(config, _TIMES, gates).sum() == pytest.approx(
            total, rel=1e-9
        )


@pytest.mark.parametrize("bad", [0, -3])
def test_non_positive_gate_counts_are_rejected(bad: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        gated_observable(build_mechanism("M4"), _TIMES, bad)


def test_too_many_gates_for_the_grid_is_rejected() -> None:
    """Requesting more gates than samples cannot produce distinct windows."""
    with pytest.raises(ValueError, match="too many"):
        gated_observable(build_mechanism("M4"), _TIMES, _TIMES.size + 10)


# ---------------------------------------------------------------------------
# What accumulation costs: rank = min(gates, parameters)
# ---------------------------------------------------------------------------


def test_full_accumulation_collapses_four_identifiable_rates_to_one() -> None:
    """Time-resolved gives rank 4/4; a single accumulated number gives 1/4."""
    # Arrange
    config = build_mechanism("M4")

    # Act
    resolved = _rank(config, _KINETIC_PARAMS, gates=None)
    accumulated = _rank(config, _KINETIC_PARAMS, gates=1)

    # Assert
    assert resolved == 4
    assert accumulated == 1


@pytest.mark.parametrize("gates,expected", [(1, 1), (2, 2), (3, 3), (4, 4), (8, 4)])
def test_rank_equals_the_number_of_gates_until_it_saturates(
    gates: int, expected: int
) -> None:
    """Each additional readout window buys exactly one more identifiable direction.

    A concrete measurement-design rule: to identify n rate constants from a
    gated readout you need at least n independent gates.
    """
    # Act / Assert
    assert _rank(build_mechanism("M4"), _KINETIC_PARAMS, gates) == expected


# ---------------------------------------------------------------------------
# Consequence for H2's falsification route
# ---------------------------------------------------------------------------


def test_h2_degeneracy_survives_any_amount_of_gating_when_the_product_is_invisible() -> None:
    """With RP_E unobserved the degeneracy is structural: no readout scheme helps."""
    # Arrange
    config = build_mechanism("M4")

    # Act / Assert
    for gates in (None, 1, 4, 20):
        assert _rank(config, _D_LOSS_PARAMS, gates) == 1


def test_making_the_pcet_product_visible_is_not_enough_without_time_resolution() -> None:
    """The falsification route for H2 needs RP_E visible AND a resolved readout.

    This is the substantive finding of this module: a fully accumulated
    photostationary measurement cannot separate k_rec from k_PCET even when the
    PCET product carries observable weight. Two gates suffice.
    """
    # Arrange
    visible = build_mechanism("M4")
    visible = replace(
        visible, observable_weights=replace(visible.observable_weights, E=0.05)
    )

    # Act
    accumulated = _rank(visible, _D_LOSS_PARAMS, gates=1)
    two_gates = _rank(visible, _D_LOSS_PARAMS, gates=2)
    resolved = _rank(visible, _D_LOSS_PARAMS, gates=None)

    # Assert
    assert accumulated == 1, "accumulation should hide the recovered direction"
    assert two_gates == 2
    assert resolved == 2
