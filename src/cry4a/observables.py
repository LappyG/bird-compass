"""Observables: time-resolved population kinetics and singlet yield vs field.

v0.1 keeps the kinetic layer (populations over the mechanism graph) and the spin
layer (Haberkorn dynamics per radical pair) separate. Spin-coherent transfer
between graph states is out of scope; see README.md.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np
from scipy.linalg import expm

from cry4a.hybrid import HybridAmplification, local_field, local_field_vector
from cry4a.mechanisms import MechanismConfig, State, rate_matrix, sync_pair_rates
from cry4a.spin import (
    build_hamiltonian,
    pair_operators,
    singlet_probability,
    singlet_yield,
    uniform_step,
)

_AXIAL, _EQUATORIAL = 0.0, np.pi / 2


def population_kinetics(
    config: MechanismConfig, times: np.ndarray
) -> dict[State, np.ndarray]:
    """Population of each modelled state over a uniform time grid starting at t=0."""
    step = uniform_step(times)
    times = np.asarray(times, dtype=float)

    propagator = expm(rate_matrix(config) * step)
    state_vector = np.zeros(len(config.states), dtype=float)
    state_vector[config.states.index(config.initial_state)] = 1.0

    trajectory = np.empty((times.size, len(config.states)), dtype=float)
    for index in range(times.size):
        trajectory[index] = state_vector
        if index + 1 < times.size:
            state_vector = propagator @ state_vector

    return {state: trajectory[:, i] for i, state in enumerate(config.states)}


def weighted_observable(config: MechanismConfig, times: np.ndarray) -> np.ndarray:
    """Observable signal: the weighted sum of state populations.

    States with zero weight are present in the dynamics but invisible to the
    measurement -- the distinction that makes hypothesis H2 falsifiable.
    """
    populations = population_kinetics(config, times)
    signal = np.zeros(np.asarray(times).size, dtype=float)
    for state, values in populations.items():
        weight = config.observable_weights.of(state)
        if weight != 0.0:
            signal = signal + weight * values
    return signal


def _field_for_direction(
    config: MechanismConfig,
    direction: Sequence[float],
    applied_T: float,
) -> tuple[float, Sequence[float]]:
    if config.amplification is None:
        return applied_T, direction
    return local_field_vector(config.amplification, direction, applied_T)


def singlet_yield_vs_field(
    config: MechanismConfig,
    fields_T: Sequence[float],
    state: State | None = None,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Singlet yield of one radical-pair state across an applied-field sweep."""
    target = state if state is not None else config.initial_state
    pair = config.pair_of(target)
    ops = pair_operators(pair.nuclear_spins)

    yields = []
    for field in fields_T:
        magnitude, local_dir = _field_for_direction(config, direction, float(field))
        yields.append(
            singlet_yield(
                build_hamiltonian(pair, ops, magnitude, local_dir),
                ops,
                pair.k_singlet,
                pair.k_triplet,
                pair.r_std,
            )
        )
    return np.array(yields, dtype=float)


def magnetic_field_effect(
    config: MechanismConfig,
    state: State | None = None,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
) -> float:
    """Phi_S(applied field) - Phi_S(zero field), the primary published observable."""
    yields = singlet_yield_vs_field(
        config, (0.0, config.field_T), state=state, direction=direction
    )
    return float(yields[1] - yields[0])


_trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


def integrated_observable(config: MechanismConfig, times: np.ndarray) -> float:
    """Time-integral of the weighted observable: a single accumulated scalar.

    Models a photostationary readout. Under continuous excitation with a cycle
    time long against the radical-pair lifetime, an accumulating long-lived
    product reports the integrated flux through the visible states rather than
    their instantaneous populations. Meng et al. (2026) observe exactly this: the
    ODMR contrast builds over ~0.5-1 s from states decaying on ms-to-s
    timescales, so the measurement is an accumulation, not a transient.

    Collapsing a time series to one number destroys information, and how much is
    an identifiability question -- see gated_observable.
    """
    times = np.asarray(times, dtype=float)
    return float(_trapezoid(weighted_observable(config, times), times))


def _integrate_window(
    times: np.ndarray, signal: np.ndarray, start_s: float, stop_s: float
) -> float:
    """Integrate a sampled signal over an arbitrary [start_s, stop_s] window."""
    interior = (times > start_s) & (times < stop_s)
    window_t = np.concatenate(([start_s], times[interior], [stop_s]))
    window_y = np.interp(window_t, times, signal)
    return float(_trapezoid(window_y, window_t))


def gated_observable(
    config: MechanismConfig, times: np.ndarray, gates: int | Sequence[float]
) -> np.ndarray:
    """Partial integrals of the weighted observable over equal or custom gates.

    When `gates` is an integer, partitions `times` into `gates` equal-index
    windows (`gates=1` is the accumulated photostationary scalar). When `gates`
    is a sequence of boundary times `[t_0, t_1, ..., t_k]`, integrates over each
    non-uniform interval `[t_i, t_{i+1}]` within `[times[0], times[-1]]`.
    """
    times = np.asarray(times, dtype=float)
    signal = weighted_observable(config, times)

    if isinstance(gates, (int, np.integer)):
        gate_count = int(gates)
        if gate_count < 1:
            raise ValueError(f"gates must be at least 1, got {gate_count}")
        edges = np.linspace(0, times.size - 1, gate_count + 1).astype(int)
        if len(set(edges)) != len(edges):
            raise ValueError(f"{gate_count} gates is too many for {times.size} samples")
        return np.array(
            [
                _trapezoid(signal[start : stop + 1], times[start : stop + 1])
                for start, stop in zip(edges[:-1], edges[1:])
            ],
            dtype=float,
        )

    gate_edges = np.asarray(gates, dtype=float)
    if gate_edges.ndim != 1 or gate_edges.size < 2:
        raise ValueError("custom gate edges must be a 1-D sequence with at least 2 points")
    if np.any(np.diff(gate_edges) <= 0.0):
        raise ValueError("custom gate edges must be strictly increasing")
    if gate_edges[0] < times[0] or gate_edges[-1] > times[-1]:
        raise ValueError(
            f"gate edges [{gate_edges[0]}, {gate_edges[-1]}] lie outside "
            f"times [{times[0]}, {times[-1]}]"
        )

    return np.array(
        [
            _integrate_window(times, signal, float(t0), float(t1))
            for t0, t1 in zip(gate_edges[:-1], gate_edges[1:])
        ],
        dtype=float,
    )


def field_at_pair(
    config: MechanismConfig, theta_rad: float, applied_T: float
) -> tuple[float, tuple[float, float, float]]:
    """Field actually experienced by the radical pair: (magnitude, unit direction).

    For the pure radical-pair classes this is the applied field rotated to polar
    angle theta in the molecular frame. For the hybrid class the magnetite
    particle amplifies it, so theta changes the field MAGNITUDE as well.
    """
    if config.amplification is None:
        return applied_T, (float(np.sin(theta_rad)), 0.0, float(np.cos(theta_rad)))
    return local_field(config.amplification, theta_rad, applied_T)


def singlet_yield_vs_orientation(
    config: MechanismConfig,
    thetas_rad: Sequence[float],
    state: State | None = None,
    applied_T: float | None = None,
) -> np.ndarray:
    """Singlet yield across an orientation sweep, at the field the pair really sees."""
    target = state if state is not None else config.initial_state
    pair = config.pair_of(target)
    ops = pair_operators(pair.nuclear_spins)
    applied = config.field_T if applied_T is None else applied_T

    yields = []
    for theta in thetas_rad:
        magnitude, direction = field_at_pair(config, float(theta), applied)
        yields.append(
            singlet_yield(
                build_hamiltonian(pair, ops, magnitude, direction),
                ops,
                pair.k_singlet,
                pair.k_triplet,
                pair.r_std,
            )
        )
    return np.array(yields, dtype=float)


def compass_contrast(
    config: MechanismConfig, applied_T: float, state: State | None = None
) -> float:
    """Directional signal: Phi_S(axial) - Phi_S(equatorial) at one applied field.

    This is what a compass actually reads out, and it is well defined for both
    the amplified and non-amplified mechanisms at every applied field.
    """
    axial, equatorial = singlet_yield_vs_orientation(
        config, (_AXIAL, _EQUATORIAL), state=state, applied_T=applied_T
    )
    return float(axial - equatorial)


def compass_contrast_vs_applied_field(
    config: MechanismConfig,
    applied_fields_T: Sequence[float],
    state: State | None = None,
) -> np.ndarray:
    """Compass contrast across an applied-field sweep.

    This is the discriminating measurement proposed by Hore (PNAS 2026): the
    hybrid and standard mechanisms are predicted to differ in the shape of this
    curve over roughly 1-10 mT.
    """
    return np.array(
        [compass_contrast(config, float(field), state=state) for field in applied_fields_T],
        dtype=float,
    )


def _normalize_b0_weights(
    b0_values_T: Sequence[float],
    weights: Sequence[float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    b0 = np.asarray(b0_values_T, dtype=float)
    if b0.ndim != 1 or b0.size == 0:
        raise ValueError("b0_values_T must be a non-empty 1-D sequence")
    if np.any(b0 < 0.0):
        raise ValueError("all b0_values_T must be non-negative")

    if weights is None:
        return b0, np.full(b0.size, 1.0 / b0.size, dtype=float)

    w = np.asarray(weights, dtype=float)
    if w.shape != b0.shape:
        raise ValueError(
            f"weights shape {w.shape} must match b0_values_T shape {b0.shape}"
        )
    if np.any(w < 0.0):
        raise ValueError("ensemble weights must be non-negative")
    total = float(np.sum(w))
    if total <= 0.0:
        raise ValueError("ensemble weights must sum to a positive value")
    return b0, w / total


def ensemble_singlet_yield_vs_orientation(
    config: MechanismConfig,
    thetas_rad: Sequence[float],
    b0_values_T: Sequence[float],
    weights: Sequence[float] | None = None,
    state: State | None = None,
    applied_T: float | None = None,
) -> np.ndarray:
    """Ensemble-averaged singlet yield vs orientation over a B0 distribution."""
    b0_grid, norm_weights = _normalize_b0_weights(b0_values_T, weights)
    average = np.zeros(len(thetas_rad), dtype=float)
    for b0, weight in zip(b0_grid, norm_weights):
        variant = replace(config, amplification=HybridAmplification(b0_T=float(b0)))
        average += float(weight) * singlet_yield_vs_orientation(
            variant, thetas_rad, state=state, applied_T=applied_T
        )
    return average


def ensemble_compass_contrast_vs_applied_field(
    config: MechanismConfig,
    applied_fields_T: Sequence[float],
    b0_values_T: Sequence[float],
    weights: Sequence[float] | None = None,
    state: State | None = None,
    theta_offsets_rad: Sequence[float] | None = None,
    theta_weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Ensemble-averaged compass contrast over B0 and optional angular disorder.

    Used to quantify how geometric disorder (spreading B0 across particle-pair
    distances and/or particle-axis tilt angles) blunts the sharp ~3 mT
    hybrid-compass discriminator.
    """
    b0_grid, norm_b0_weights = _normalize_b0_weights(b0_values_T, weights)
    if theta_offsets_rad is None:
        ang_grid = np.array([0.0], dtype=float)
        ang_weights = np.array([1.0], dtype=float)
    else:
        ang_grid = np.asarray(theta_offsets_rad, dtype=float)
        if ang_grid.ndim != 1 or ang_grid.size == 0:
            raise ValueError("theta_offsets_rad must be a non-empty 1-D sequence")
        if theta_weights is None:
            ang_weights = np.full(ang_grid.size, 1.0 / ang_grid.size, dtype=float)
        else:
            ang_w = np.asarray(theta_weights, dtype=float)
            if ang_w.shape != ang_grid.shape or np.any(ang_w < 0.0) or np.sum(ang_w) <= 0.0:
                raise ValueError("theta_weights must be non-negative and match theta_offsets_rad")
            ang_weights = ang_w / float(np.sum(ang_w))

    average = np.zeros(len(applied_fields_T), dtype=float)
    for b0, b_w in zip(b0_grid, norm_b0_weights):
        variant = replace(config, amplification=HybridAmplification(b0_T=float(b0)))
        if ang_grid.size == 1 and ang_grid[0] == 0.0:
            average += float(b_w) * compass_contrast_vs_applied_field(
                variant, applied_fields_T, state=state
            )
            continue

        for d_theta, t_w in zip(ang_grid, ang_weights):
            joint_w = float(b_w) * float(t_w)
            for f_idx, field in enumerate(applied_fields_T):
                axial, equatorial = singlet_yield_vs_orientation(
                    variant,
                    (_AXIAL + float(d_theta), _EQUATORIAL + float(d_theta)),
                    state=state,
                    applied_T=float(field),
                )
                average[f_idx] += joint_w * float(axial - equatorial)
    return average


def rms_sharpness(values: Sequence[float]) -> float:
    """L_inf / L_2 sharpness ratio: max(|v|) / sqrt(mean(v^2)).

    Unlike max(|v|) / median(|v|), this remains well-behaved when a curve
    crosses zero and pulls the sample median toward zero.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    rms = float(np.sqrt(np.mean(arr**2)))
    if rms == 0.0:
        return 0.0
    return float(np.max(np.abs(arr)) / rms)


def coupled_observable(
    config: MechanismConfig,
    times: np.ndarray,
    fields_T: Sequence[float],
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    sync_rates: bool = True,
) -> np.ndarray:
    """Population-weighted singlet probability across fields and time.

    Couples the kinetic state populations x_i(t) (from `config.rates`) with each
    state's spin-layer singlet probability P_{S,i}(t; B) as
    sum_i w_i * x_i(t) * P_{S,i}(t; B), returning shape (len(fields_T), len(times)).

    When `sync_rates=True` (default), symmetric pair recombination rates
    (k_singlet == k_triplet) are synchronized to the corresponding loss rate in
    `config.rates` via `sync_pair_rates()` so kinetic and spin layers stay aligned.
    """
    effective = sync_pair_rates(config) if sync_rates else config
    times = np.asarray(times, dtype=float)
    fields = np.asarray(fields_T, dtype=float)
    populations = population_kinetics(effective, times)
    result = np.zeros((fields.size, times.size), dtype=float)

    for state in effective.states:
        weight = effective.observable_weights.of(state)
        if weight == 0.0:
            continue
        pair = effective.pair_of(state)
        ops = pair_operators(pair.nuclear_spins)
        pop = populations[state]

        for f_idx, field in enumerate(fields):
            magnitude, local_dir = _field_for_direction(effective, direction, float(field))
            hamiltonian = build_hamiltonian(pair, ops, magnitude, local_dir)
            p_s = singlet_probability(
                hamiltonian,
                ops,
                pair.k_singlet,
                pair.k_triplet,
                times,
                r_std=pair.r_std,
            )
            result[f_idx] += weight * pop * p_s

    return result


def time_resolved_b_half(
    fields_T: Sequence[float], response: np.ndarray
) -> np.ndarray:
    """Half-maximal field B_1/2(t) from a (n_fields, n_times) field-sweep trace.

    Measures the field at which |response(B, t) - response(B_0, t)| first
    reaches half of its final-field excursion, returning NaN where flat.
    """
    fields = np.asarray(fields_T, dtype=float)
    traces = np.atleast_2d(np.asarray(response, dtype=float))
    if fields.ndim != 1 or fields.size < 2:
        raise ValueError("fields_T must have at least 2 points")
    if traces.shape[0] != fields.size:
        raise ValueError(
            f"response first axis ({traces.shape[0]}) must match fields_T ({fields.size})"
        )

    deltas = np.abs(traces - traces[0:1, :])
    b_half = np.full(traces.shape[1], np.nan, dtype=float)
    for t_idx in range(traces.shape[1]):
        column = deltas[:, t_idx]
        target = 0.5 * float(column[-1])
        if target <= 0.0:
            continue
        crossing = np.flatnonzero(column >= target)
        if crossing.size == 0:
            continue
        hi = int(crossing[0])
        if hi == 0:
            b_half[t_idx] = float(fields[0])
        else:
            lo = hi - 1
            denom = float(column[hi] - column[lo])
            frac = 0.0 if denom == 0.0 else (target - float(column[lo])) / denom
            b_half[t_idx] = float(fields[lo] + frac * (fields[hi] - fields[lo]))
    return b_half
