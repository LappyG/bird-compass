"""Mechanism classes M1-M4 over the extended Cry4a radical-pair graph.

States follow the Luo et al. (2025) nomenclature, extended per red-team G2:

    RP_C       [FAD.-/TrpC-H.+]
    RP_D       [FAD.-/TrpD-H.+]
    RP_Dprime  [FAD.-/TrpD.]     deprotonated TrpD
    RP_E       [FAD.-/TyrO.]     PCET product (a new radical pair, not a sink)

Graph:  C <-> D (hole transfer), first-order loss from C and D,
        D -> Dprime (deprotonation), D -> E (PCET), Dprime and E recombine.

Mechanism classes (red-team G1):
    M1  single C-like pair
    M2  single D-like pair
    M3  composite C <-> D
    M4  composite + proton-coupled branches (Dprime and E)
    M5  composite kinetics + magnetite-amplified field (hybrid compass)

M5 follows P. J. Hore, PNAS 123(8) e2524093123 (2026): a single-domain magnetite
particle amplifies the geomagnetic field at the radical pair, so directional
information is carried by field MAGNITUDE rather than by hyperfine anisotropy.
It shares M3's kinetics exactly, isolating the amplification stage as the only
difference -- and it is nested inside M3 (b0_T -> 0 recovers it).

All rate constants are PLACEHOLDER priors at literature order-of-magnitude only.
No value here is an empirical measurement; see README.md for the data contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Mapping

import numpy as np

from cry4a.hybrid import HybridAmplification
from cry4a.spin import B_EARTH, HyperfineCoupling, RadicalPair

MECHANISM_NAMES: tuple[str, ...] = ("M1", "M2", "M3", "M4", "M5")

_PLACEHOLDER_HYPERFINE = 8.8e7
"""Order-of-magnitude FAD nitrogen hyperfine scale in rad/s. PLACEHOLDER, not measured."""


class State(str, Enum):
    """Radical-pair states in the mechanism graph."""

    C = "RP_C"
    D = "RP_D"
    DPRIME = "RP_Dprime"
    E = "RP_E"


@dataclass(frozen=True)
class KineticRates:
    """First-order rate constants in s^-1 for the mechanism graph."""

    k_CD: float = 0.0
    k_DC: float = 0.0
    k_C: float = 0.0
    k_rec: float = 0.0
    k_deprot: float = 0.0
    k_PCET: float = 0.0
    k_Dprime: float = 0.0
    k_E: float = 0.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value < 0.0:
                raise ValueError(f"rate {name} must be non-negative, got {value}")


@dataclass(frozen=True)
class ObservableWeights:
    """Weight of each state in the observable vector.

    E defaults to zero: the PCET product is observationally invisible unless a
    measurement resolves it. That is exactly the precondition of hypothesis H2.
    """

    C: float = 1.0
    D: float = 1.0
    Dprime: float = 1.0
    E: float = 0.0

    def of(self, state: State) -> float:
        return {
            State.C: self.C,
            State.D: self.D,
            State.DPRIME: self.Dprime,
            State.E: self.E,
        }[state]


@dataclass(frozen=True, eq=False)
class MechanismConfig:
    """A frozen, fully specified simulation input."""

    name: str
    states: tuple[State, ...]
    rates: KineticRates
    pairs: tuple[RadicalPair, ...]
    observable_weights: ObservableWeights = field(default_factory=ObservableWeights)
    initial_state: State = State.C
    field_T: float = B_EARTH
    seed: int = 0
    amplification: HybridAmplification | None = None
    """Magnetite field-amplification stage; None for the pure radical-pair classes."""

    def __post_init__(self) -> None:
        if self.initial_state not in self.states:
            raise ValueError(
                f"initial state {self.initial_state} is not part of {self.name}"
            )
        if len(self.pairs) != len(self.states):
            raise ValueError("one radical-pair spin specification per state is required")

    def pair_of(self, state: State) -> RadicalPair:
        return self.pairs[self.states.index(state)]


def sync_pair_rates(config: MechanismConfig) -> MechanismConfig:
    """Return a copy of `config` whose symmetric pair recombination rates match `config.rates`.

    For each state with a positive loss rate in `KineticRates` (k_C, k_rec,
    k_Dprime, k_E), updates `pair.k_singlet` and `pair.k_triplet` when they are
    equal, preventing silent drift between kinetic and spin layers.
    """
    from dataclasses import replace

    loss_map = dict(_LOSSES)
    updated_pairs = []
    for state, pair in zip(config.states, config.pairs):
        rate_attr = loss_map[state]
        k_loss = getattr(config.rates, rate_attr)
        if k_loss > 0.0 and pair.k_singlet == pair.k_triplet:
            updated_pairs.append(
                replace(pair, k_singlet=k_loss, k_triplet=k_loss)
            )
        else:
            updated_pairs.append(pair)
    return replace(config, pairs=tuple(updated_pairs))


_TRANSITIONS: tuple[tuple[State, State, str], ...] = (
    (State.C, State.D, "k_CD"),
    (State.D, State.C, "k_DC"),
    (State.D, State.DPRIME, "k_deprot"),
    (State.D, State.E, "k_PCET"),
)

_LOSSES: tuple[tuple[State, str], ...] = (
    (State.C, "k_C"),
    (State.D, "k_rec"),
    (State.DPRIME, "k_Dprime"),
    (State.E, "k_E"),
)


def rate_matrix(config: MechanismConfig) -> np.ndarray:
    """Generator K of the population dynamics dx/dt = K x, ordered as config.states.

    A transition whose target state is not modelled acts as pure loss from its
    source -- the "PCET as invisible sink" limit of the mechanism graph.
    """
    index = {state: i for i, state in enumerate(config.states)}
    size = len(config.states)
    matrix = np.zeros((size, size), dtype=float)

    for source, target, attribute in _TRANSITIONS:
        if source not in index:
            continue
        rate = getattr(config.rates, attribute)
        matrix[index[source], index[source]] -= rate
        if target in index:
            matrix[index[target], index[source]] += rate

    for state, attribute in _LOSSES:
        if state in index:
            matrix[index[state], index[state]] -= getattr(config.rates, attribute)

    return matrix


def _placeholder_pair(
    name: str, anisotropy: float, k_recombination: float, r_std: float = 0.0
) -> RadicalPair:
    """One axial nitrogen-like nucleus on the FAD radical. PLACEHOLDER tensors."""
    tensor = np.diag([0.2, 0.2, anisotropy]) * _PLACEHOLDER_HYPERFINE
    return RadicalPair(
        name=name,
        k_singlet=k_recombination,
        k_triplet=k_recombination,
        hyperfine=(HyperfineCoupling(radical=0, tensor=tensor),),
        r_std=r_std,
    )


_PAIR_SHAPE: Mapping[State, tuple[str, float, float]] = MappingProxyType(
    {
        State.C: ("FAD/TrpC-H+", 1.0, 1.0e6),
        State.D: ("FAD/TrpD-H+", 1.2, 1.0e6),
        State.DPRIME: ("FAD/TrpD", 0.6, 5.0e5),
        State.E: ("FAD/TyrO", 1.6, 5.0e5),
    }
)

K_DPRIME_INFERRED_RANGE: tuple[float, float] = (1.0e0, 1.0e3)
"""Plausible decay range for the deprotonated pair RP_Dprime, s^-1.

Meng et al., Nat. Biotechnol. (2026), attribute their slowly building ODMR
contrast to long-lived states formed by "redox or (de)protonation reactions"
which "decay on the timescale of milliseconds to seconds" -- i.e. 1e0-1e3 s^-1.

NOT the shipped default, deliberately. The default k_Dprime = 5e5 s^-1 is matched
to the 2 microsecond observation window (k*T ~ 1). Adopting this slower range
REQUIRES lengthening the window: at 1e2 s^-1 over 2 microseconds the
log-sensitivity ratio is ~6e-5, so the rate is not in the data at all. See
tests/test_log_sensitivity.py. This is an inference about CraCry/iLOV, not a
measurement on avian Cry4a.
"""

R_STD_LITERATURE_RANGE: tuple[float, float] = (3.0e7, 6.0e7)
"""Measured singlet-triplet dephasing window, s^-1 (Golesworthy 2023).

Not applied by default: v0.1 results are quoted at r_std = 0 so they stay
reproducible. Pass r_std explicitly to see what the measured value does.
"""


def _pairs_for(r_std: float) -> Mapping[State, RadicalPair]:
    return {
        state: _placeholder_pair(name, anisotropy, k_rec, r_std)
        for state, (name, anisotropy, k_rec) in _PAIR_SHAPE.items()
    }

_DEFAULT_RATES: Mapping[str, KineticRates] = MappingProxyType({
    "M1": KineticRates(k_C=1.0e6),
    "M2": KineticRates(k_rec=1.0e6),
    "M3": KineticRates(k_CD=5.0e6, k_DC=1.0e6, k_C=1.0e5, k_rec=1.0e6),
    "M4": KineticRates(
        k_CD=5.0e6,
        k_DC=1.0e6,
        k_C=1.0e5,
        k_rec=1.0e6,
        k_deprot=5.0e5,
        k_PCET=1.0e6,
        k_Dprime=5.0e5,
        k_E=5.0e5,
    ),
    "M5": KineticRates(k_CD=5.0e6, k_DC=1.0e6, k_C=1.0e5, k_rec=1.0e6),
})

_DEFAULT_AMPLIFICATION: Mapping[str, HybridAmplification] = MappingProxyType(
    {"M5": HybridAmplification(b0_T=3.0e-3)}
)

_STATES: Mapping[str, tuple[State, ...]] = MappingProxyType(
    {
        "M1": (State.C,),
        "M2": (State.D,),
        "M3": (State.C, State.D),
        "M4": (State.C, State.D, State.DPRIME, State.E),
        "M5": (State.C, State.D),
    }
)


def build_mechanism(
    name: str,
    rates: KineticRates | None = None,
    observable_weights: ObservableWeights | None = None,
    field_T: float = B_EARTH,
    seed: int = 0,
    amplification: HybridAmplification | None = None,
    r_std: float = 0.0,
) -> MechanismConfig:
    """Construct one of the five frozen mechanism classes.

    `r_std` sets singlet-triplet dephasing on every radical pair. It defaults to
    zero so v0.1 results stay reproducible; see R_STD_LITERATURE_RANGE for the
    measured window.
    """
    if name not in MECHANISM_NAMES:
        raise ValueError(f"Unknown mechanism {name!r}; expected one of {MECHANISM_NAMES}")

    states = _STATES[name]
    pairs = _pairs_for(r_std)
    return MechanismConfig(
        name=name,
        states=states,
        rates=rates if rates is not None else _DEFAULT_RATES[name],
        pairs=tuple(pairs[state] for state in states),
        observable_weights=observable_weights or ObservableWeights(),
        initial_state=states[0],
        field_T=field_T,
        seed=seed,
        amplification=(
            amplification
            if amplification is not None
            else _DEFAULT_AMPLIFICATION.get(name)
        ),
    )
