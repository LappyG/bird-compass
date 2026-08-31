"""Observables: time-resolved population kinetics and singlet yield vs field.

v0.1 keeps the kinetic layer (populations over the mechanism graph) and the spin
layer (Haberkorn dynamics per radical pair) separate. Spin-coherent transfer
between graph states is out of scope; see README.md.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import expm

from cry4a.hybrid import local_field
from cry4a.mechanisms import MechanismConfig, State, rate_matrix
from cry4a.spin import build_hamiltonian, pair_operators, singlet_yield, uniform_step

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


def singlet_yield_vs_field(
    config: MechanismConfig,
    fields_T: Sequence[float],
    state: State | None = None,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Singlet yield of one radical-pair state across a magnetic-field sweep."""
    target = state if state is not None else config.initial_state
    pair = config.pair_of(target)
    ops = pair_operators(pair.nuclear_spins)

    return np.array(
        [
            singlet_yield(
                build_hamiltonian(pair, ops, float(field), direction),
                ops,
                pair.k_singlet,
                pair.k_triplet,
                pair.r_std,
            )
            for field in fields_T
        ],
        dtype=float,
    )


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


def gated_observable(
    config: MechanismConfig, times: np.ndarray, gates: int
) -> np.ndarray:
    """Partial integrals of the weighted observable over `gates` equal windows.

    A gated readout sits between the two extremes: `gates=1` is the fully
    accumulated photostationary scalar, while large `gates` approaches the
    time-resolved trace. Physically this is pulsed detection with a variable
    readout delay, which Meng et al. already perform.
    """
    if gates < 1:
        raise ValueError(f"gates must be at least 1, got {gates}")

    times = np.asarray(times, dtype=float)
    signal = weighted_observable(config, times)
    edges = np.linspace(0, times.size - 1, gates + 1).astype(int)
    if len(set(edges)) != len(edges):
        raise ValueError(f"{gates} gates is too many for {times.size} samples")

    return np.array(
        [
            _trapezoid(signal[start : stop + 1], times[start : stop + 1])
            for start, stop in zip(edges[:-1], edges[1:])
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
