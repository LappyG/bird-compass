"""Every headline number quoted in README.md, asserted against the code.

A public README that quotes figures will drift from the code that produced them.
These tests pin the five documented results so a change in the physics, or in the
numerics underneath it, fails here rather than silently making the documentation
wrong.

Added after a finite-difference step-size fix (RELATIVE_STEP 1e-4 -> 1e-5) that
could have shifted every Jacobian-derived figure. It did not, but only because
the degeneracies involved either cancel exactly or have large rank margins. That
was luck, not robustness, so the numbers are now guarded.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from cry4a.hybrid import HybridAmplification
from cry4a.identifiability import analyze_mechanism
from cry4a.mechanisms import build_mechanism
from cry4a.observables import (
    compass_contrast_vs_applied_field,
    gated_observable,
    magnetic_field_effect,
    weighted_observable,
)
from cry4a.resonance import (
    G_FREE,
    dephasing_for_fwhm,
    equivalent_field_offset,
    g_shift_frequency,
    homogeneous_fwhm,
    resonance_frequency,
)
from cry4a.simulate import HYBRID_SWEEP_T, default_times
from cry4a.structural import analyze_jacobian, analyze_model, finite_difference_jacobian

_TIMES = default_times()
_SWEEP = np.linspace(1.0e-3, 10.0e-3, 46)
_MAGLOV_FIELD_T = 21.6e-3


def _sharpness(values: np.ndarray) -> float:
    return float(np.abs(values).max() / np.median(np.abs(values)))


# --- Result 1: H2 ----------------------------------------------------------


def test_h2_degeneracy_figures() -> None:
    """README: ratios=[1.000e+00 3.986e-17] rank=1/2, null +0.707/-0.707."""
    config = build_mechanism("M4")
    report = analyze_mechanism(config, ("k_rec", "k_PCET"), _TIMES)

    assert report.rank == 1
    assert report.singular_value_ratios[1] == pytest.approx(3.986e-17, rel=0.05)
    assert report.describe_direction(report.degenerate_directions[0]) == (
        "+0.707*k_rec -0.707*k_PCET"
    )


def test_h2_breaks_at_five_percent_visibility() -> None:
    """README: RP_E at 5% gives ratios=[1. 0.009] rank=2/2."""
    config = build_mechanism("M4")
    visible = replace(
        config, observable_weights=replace(config.observable_weights, E=0.05)
    )
    report = analyze_mechanism(visible, ("k_rec", "k_PCET"), _TIMES)

    assert report.rank == 2
    assert report.singular_value_ratios[1] == pytest.approx(0.009, rel=0.06)


# --- Result 2: hybrid compass ---------------------------------------------


@pytest.mark.parametrize(
    "field_T,expected",
    [
        (2.8e-3, +1.478014e-01),
        (3.0e-3, +1.245492e-01),
        (3.2e-3, +1.478028e-01),
        (10.0e-3, -5.947867e-03),
    ],
)
def test_hybrid_contrast_table(field_T: float, expected: float) -> None:
    """README quotes these four rows of the M5 compass-contrast table."""
    contrast = compass_contrast_vs_applied_field(build_mechanism("M5"), (field_T,))
    assert contrast[0] == pytest.approx(expected, rel=1e-4)


def test_cli_sharpness_figures() -> None:
    """README: peak/median sharpness M5 24.8 vs M3 1.6 on the CLI grid."""
    hybrid = compass_contrast_vs_applied_field(build_mechanism("M5"), HYBRID_SWEEP_T)
    standard = compass_contrast_vs_applied_field(build_mechanism("M3"), HYBRID_SWEEP_T)

    assert _sharpness(hybrid) == pytest.approx(24.8, rel=0.02)
    assert _sharpness(standard) == pytest.approx(1.6, rel=0.05)


def test_m5_is_nested_in_m3_to_machine_precision() -> None:
    """README warns the classes are strictly nested; b0 -> 0 must be exact."""
    collapsed = build_mechanism("M5", amplification=HybridAmplification(b0_T=0.0))
    difference = np.abs(
        compass_contrast_vs_applied_field(collapsed, _SWEEP)
        - compass_contrast_vs_applied_field(build_mechanism("M3"), _SWEEP)
    ).max()
    assert difference < 1e-12


# --- Result 3: dephasing --------------------------------------------------


@pytest.mark.parametrize("r_std,retained", [(3.0e7, 12.1), (6.0e7, 5.6)])
def test_mfe_retained_percentages(r_std: float, retained: float) -> None:
    """README table: MFE retained 12.1% at 3e7, 5.6% at 6e7."""
    coherent = magnetic_field_effect(build_mechanism("M3"))
    dephased = magnetic_field_effect(build_mechanism("M3", r_std=r_std))
    assert 100.0 * dephased / coherent == pytest.approx(retained, rel=0.02)


@pytest.mark.parametrize("r_std,separation", [(0.0, 20.7), (6.0e7, 1.4)])
def test_discriminator_separation(r_std: float, separation: float) -> None:
    """README table: M5-vs-M3 separation 20.7x coherent, 1.4x at 6e7."""
    hybrid = compass_contrast_vs_applied_field(
        build_mechanism("M5", r_std=r_std), _SWEEP
    )
    standard = compass_contrast_vs_applied_field(
        build_mechanism("M3", r_std=r_std), _SWEEP
    )
    ratio = _sharpness(hybrid) / _sharpness(standard)
    assert ratio == pytest.approx(separation, rel=0.03)


def test_h2_is_invariant_under_dephasing() -> None:
    """README: identical singular values at r_STD = 0, 4.5e7 and 1e9."""
    ratios = [
        analyze_mechanism(
            build_mechanism("M4", r_std=r), ("k_rec", "k_PCET"), _TIMES
        ).singular_value_ratios[1]
        for r in (0.0, 4.5e7, 1.0e9)
    ]
    assert ratios[0] == pytest.approx(ratios[1], rel=1e-9)
    assert ratios[0] == pytest.approx(ratios[2], rel=1e-9)


# --- Result 4: accumulated readout ---------------------------------------


@pytest.mark.parametrize("gates,rank", [(None, 4), (1, 1), (2, 2), (3, 3), (4, 4), (8, 4)])
def test_gating_rank_table(gates: int | None, rank: int) -> None:
    """README: rank = min(gates, parameters) over four rate constants."""
    config = build_mechanism("M4")
    names = ("k_CD", "k_DC", "k_C", "k_rec")
    baseline = np.array([getattr(config.rates, n) for n in names], dtype=float)

    def observable(values: np.ndarray) -> np.ndarray:
        updated = replace(
            config,
            rates=replace(config.rates, **{n: float(v) for n, v in zip(names, values)}),
        )
        if gates is None:
            return weighted_observable(updated, _TIMES)
        return gated_observable(updated, _TIMES, gates)

    report = analyze_jacobian(finite_difference_jacobian(observable, baseline), names)
    assert report.rank == rank


# --- Result 5: window matching -------------------------------------------


@pytest.mark.parametrize(
    "k_dprime,window_s,ratio",
    [(5.0e5, 2.0e-6, 0.177), (1.0e2, 2.0e-6, 6.5e-5), (1.0e2, 2.0, 0.195)],
)
def test_window_matching_table(k_dprime: float, window_s: float, ratio: float) -> None:
    """README table of log-sensitivity ratios versus rate and window."""
    config = build_mechanism("M4")
    config = replace(config, rates=replace(config.rates, k_Dprime=k_dprime))
    times = np.linspace(0.0, window_s, 400)
    names = ("k_rec", "k_Dprime")

    def observable(values: np.ndarray) -> np.ndarray:
        return weighted_observable(
            replace(
                config,
                rates=replace(
                    config.rates, **{n: float(v) for n, v in zip(names, values)}
                ),
            ),
            times,
        )

    report = analyze_model(
        observable,
        np.array([config.rates.k_rec, k_dprime]),
        names,
        log_space=True,
    )
    assert report.singular_value_ratios[1] == pytest.approx(ratio, rel=0.05)


# --- Measurement design --------------------------------------------------


def test_resonance_and_linewidth_figures() -> None:
    """README: 605.3 MHz, 0.574 MHz shift, 20.5 uT offset, 9.55 MHz, 2.51e8."""
    assert resonance_frequency(G_FREE, _MAGLOV_FIELD_T) / 1e6 == pytest.approx(
        605.3, rel=0.001
    )
    assert g_shift_frequency(0.0019, _MAGLOV_FIELD_T) / 1e6 == pytest.approx(
        0.574, rel=0.01
    )
    assert equivalent_field_offset(
        0.0019, 2.0028, _MAGLOV_FIELD_T
    ) * 1e6 == pytest.approx(20.5, rel=0.01)
    assert homogeneous_fwhm(3.0e7) / 1e6 == pytest.approx(9.55, rel=0.01)
    assert dephasing_for_fwhm(80.0e6) == pytest.approx(2.51e8, rel=0.01)
