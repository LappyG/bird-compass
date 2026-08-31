"""Log-parameter sensitivity, and the observation-window matching rule.

Rate constants span orders of magnitude, so the meaningful sensitivity is
d(observable)/d(ln k) = k * dy/dk rather than dy/dk. The distinction is not
cosmetic: dy/dk saturates at a non-zero constant as k -> 0, because d/dk of
exp(-k t) tends to -t. An absolute Jacobian therefore reports a rate as
identifiable even when it is far too slow to leave any signature in the
observation window. The log-sensitivity vanishes linearly in k instead, which is
the behaviour that matches physical intuition.

The consequence is a measurement-design rule: a rate is well determined only when
k * T is of order one, and conditioning degrades in BOTH directions -- fast rates
finish before the first sample, slow rates never move.

This bears directly on `k_Dprime`. Meng et al. (Nat. Biotechnol. 2026) infer that
the long-lived states formed by (de)protonation decay on millisecond-to-second
timescales. A rate that slow is practically unmeasurable in this package's
default 2 microsecond window.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from cry4a.mechanisms import build_mechanism
from cry4a.observables import weighted_observable
from cry4a.simulate import default_times
from cry4a.structural import (
    analyze_model,
    finite_difference_jacobian,
    log_sensitivity_jacobian,
)

_PARAMS = ("k_rec", "k_Dprime")


def _report(k_dprime: float, window_s: float, log_space: bool = True):
    config = build_mechanism("M4")
    config = replace(config, rates=replace(config.rates, k_Dprime=k_dprime))
    times = np.linspace(0.0, window_s, 400)

    def observable(values: np.ndarray) -> np.ndarray:
        rates = replace(
            config.rates, **{n: float(v) for n, v in zip(_PARAMS, values)}
        )
        return weighted_observable(replace(config, rates=rates), times)

    baseline = np.array([config.rates.k_rec, k_dprime], dtype=float)
    return analyze_model(observable, baseline, _PARAMS, log_space=log_space)


# ---------------------------------------------------------------------------
# The log-sensitivity Jacobian
# ---------------------------------------------------------------------------


def test_log_jacobian_is_the_absolute_jacobian_scaled_by_the_parameters() -> None:
    """Column j of the log Jacobian must equal params[j] times column j."""
    # Arrange
    params = np.array([2.0, 5.0])

    def model(p: np.ndarray) -> np.ndarray:
        return np.array([p[0] ** 2, p[0] * p[1], np.exp(-p[1])])

    # Act
    absolute = finite_difference_jacobian(model, params)
    logarithmic = log_sensitivity_jacobian(model, params)

    # Assert
    assert logarithmic == pytest.approx(absolute * params[np.newaxis, :], rel=1e-10)


@pytest.mark.parametrize("bad", [np.array([1.0, 0.0]), np.array([-1.0, 2.0])])
def test_log_sensitivity_requires_positive_parameters(bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        log_sensitivity_jacobian(lambda p: p, bad)


def test_absolute_sensitivity_hides_what_log_sensitivity_reveals() -> None:
    """The motivating case: an unmeasurably slow rate looks fine in absolute terms.

    At 1 s^-1 in a 2 microsecond window the state does not decay at all, yet the
    absolute Jacobian still reports a healthy singular-value ratio. The log
    Jacobian correctly collapses.
    """
    # Act
    absolute = _report(1.0, 2.0e-6, log_space=False)
    logarithmic = _report(1.0, 2.0e-6, log_space=True)

    # Assert
    assert absolute.singular_value_ratios[1] > 1e-2
    assert logarithmic.singular_value_ratios[1] < 1e-5


# ---------------------------------------------------------------------------
# The window-matching rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_dprime", [1.0e4, 1.0e2, 1.0e0])
def test_log_sensitivity_falls_linearly_with_the_rate(k_dprime: float) -> None:
    """In the k*T << 1 regime, conditioning is proportional to k.

    Each decade of slowing costs exactly one decade of sensitivity, so the loss
    is predictable rather than a cliff.
    """
    # Act
    ratio = _report(k_dprime, 2.0e-6).singular_value_ratios[1]

    # Assert -- ratio/k is constant across three decades
    assert ratio / k_dprime == pytest.approx(6.5e-7, rel=0.1)


def test_millisecond_lifetimes_are_unmeasurable_in_the_default_window() -> None:
    """A 10 ms deprotonated-state lifetime leaves almost no trace in 2 us.

    This is the quantified version of the k_Dprime caveat: adopting the
    literature-inferred ms-to-s range REQUIRES lengthening the observation
    window, or the rate simply is not in the data.
    """
    # Arrange
    default_window = default_times()[-1]

    # Act
    short = _report(1.0e2, default_window).singular_value_ratios[1]
    matched = _report(1.0e2, 2.0).singular_value_ratios[1]

    # Assert
    assert short < 1e-4, "should be practically unidentifiable"
    assert matched > 1e-2, "a matched window should recover it"
    assert matched / short > 1e3


def test_rates_far_faster_than_the_window_are_also_lost() -> None:
    """Conditioning degrades in both directions, not just for slow rates.

    A 2 microsecond lifetime observed over 2 seconds has finished decaying before
    the first sample, so the rank collapses outright.
    """
    # Act
    matched = _report(5.0e5, 2.0e-6)
    far_too_slow_a_window = _report(5.0e5, 2.0)

    # Assert
    assert matched.rank == 2
    assert far_too_slow_a_window.rank < 2


def test_the_default_configuration_is_internally_consistent() -> None:
    """The shipped k_Dprime and the shipped window satisfy k*T ~ 1."""
    # Arrange
    config = build_mechanism("M4")
    window = default_times()[-1]

    # Act
    product = config.rates.k_Dprime * window

    # Assert
    assert 0.1 < product < 10.0
