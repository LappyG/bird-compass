"""Mitochondrial FMN(.-)/O2(.-) reference probe, run against cry4a v1.0.1.

This is a standalone experiment: it imports the package, changes nothing in it,
and writes a machine-readable summary next to itself.

Model
-----
One spin-1/2 nucleus on radical 0 with the axial FMN-like tensor already used in
``cry4a/design.py``::

    A = diag(0.2, 0.2, 1.0) * 8.8e7 rad/s

Radical 1 (O2(.-)) carries no hyperfine coupling.  Both radicals recombine with
``k_S = k_T = k_rec``; field is applied along +z at a single orientation,
matching the earlier reference run this script re-derives (that run is not
committed to this repository).

Two blocks
----------
A. Geomagnetic / hypomagnetic / weak-EMF response of the spin pair, extended
   with the v1.0.1 physics that the original reference run omitted:
   ``r_t1``, ``r_t2``, ``exchange_J`` and ``dipolar_D``.

B. Whether a temperature sweep, with or without a D2O/H2O kinetic isotope
   effect (KIE), breaks the ``k_rec + k_PCET`` degeneracy of hypothesis H2
   when the PCET product RP_E stays invisible.

Run::

    PYTHONPATH=src python3 experiments/mitochondrial_reference_probe.py
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from cry4a.mechanisms import ObservableWeights, build_mechanism
from cry4a.observables import weighted_observable
from cry4a.spin import (
    HyperfineCoupling,
    RadicalPair,
    build_hamiltonian,
    haberkorn_generator,
    pair_operators,
    singlet_yield,
)
from cry4a.structural import analyze_model

HERE = Path(__file__).resolve().parent
B_EARTH = 50e-6
FMN_TENSOR = np.diag([0.2, 0.2, 1.0]) * 8.8e7
PROBE_OPS = pair_operators((0.5,))
PROBE_HYPERFINE = (HyperfineCoupling(radical=0, tensor=FMN_TENSOR),)

KB_EV = 8.617333262e-5
T37 = 310.15  # 37 degC


# ---------------------------------------------------------------------------
# Spin layer
# ---------------------------------------------------------------------------
def _probe_pair(
    k_rec: float,
    r_std: float,
    r_t1: float,
    r_t2: float,
    exchange_J: float,
    dipolar_D: float,
    delta_g: float,
) -> RadicalPair:
    return RadicalPair(
        name="FMN(.-)/O2(.-)",
        k_singlet=k_rec,
        k_triplet=k_rec,
        hyperfine=PROBE_HYPERFINE,
        r_std=r_std,
        r_t1=r_t1,
        r_t2=r_t2,
        exchange_J=exchange_J,
        dipolar_D=dipolar_D,
        delta_g=delta_g,
    )


def phi(
    field_T: float,
    k_rec: float = 1.0e6,
    r_std: float = 0.0,
    r_t1: float = 0.0,
    r_t2: float = 0.0,
    exchange_J: float = 0.0,
    dipolar_D: float = 0.0,
    delta_g: float = 0.0,
) -> float:
    """Singlet yield with the package's built-in (both-electron) T1/T2 model."""
    pair = _probe_pair(k_rec, r_std, r_t1, r_t2, exchange_J, dipolar_D, delta_g)
    ham = build_hamiltonian(pair, PROBE_OPS, field_T)
    return singlet_yield(
        ham, PROBE_OPS, k_rec, k_rec, r_std, r_t1=r_t1, r_t2=r_t2
    )


def _lindblad(jump: np.ndarray, identity: np.ndarray) -> np.ndarray:
    jdag_j = jump.conj().T @ jump
    return np.kron(jump.conj(), jump) - 0.5 * (
        np.kron(identity, jdag_j) + np.kron(jdag_j.T, identity)
    )


def _relaxation_on(
    radical: int, r_t1: float, r_t2: float
) -> np.ndarray:
    """CPTP T1/T2 dissipator acting on one electron only (0 = FMN, 1 = O2)."""
    ops = PROBE_OPS
    electron = (ops.S1, ops.S2)[radical]
    identity = np.eye(ops.dimension, dtype=complex)
    generator = np.zeros((ops.dimension**2, ops.dimension**2), dtype=complex)
    if r_t1 > 0.0:
        raising = electron[0] + 1j * electron[1]
        lowering = electron[0] - 1j * electron[1]
        prefactor = np.sqrt(0.5 * r_t1)
        generator = generator + _lindblad(prefactor * raising, identity)
        generator = generator + _lindblad(prefactor * lowering, identity)
    if r_t2 > 0.0:
        generator = generator + _lindblad(np.sqrt(2.0 * r_t2) * electron[2], identity)
    return generator


def phi_one_radical_relaxation(
    field_T: float,
    k_rec: float = 5.0e6,
    r_std: float = 3.0e7,
    r_t1: float = 0.0,
    r_t2: float = 0.0,
    radical: int = 1,
) -> float:
    """Singlet yield where T1/T2 acts on one radical only.

    The packaged ``RadicalPair`` applies ``r_t1``/``r_t2`` to *both* electrons
    (``t1_t2_generator`` loops over S1 and S2).  For a reference probe whose two
    radicals relax at very different rates that is too pessimistic, so this
    helper builds the one-electron dissipator directly from the same jump
    operators the package uses.
    """
    pair = _probe_pair(k_rec, r_std, 0.0, 0.0, 0.0, 0.0, 0.0)
    ham = build_hamiltonian(pair, PROBE_OPS, field_T)
    generator = haberkorn_generator(ham, PROBE_OPS, k_rec, k_rec, r_std)
    generator = generator + _relaxation_on(radical, r_t1, r_t2)
    rho0 = (PROBE_OPS.singlet / np.trace(PROBE_OPS.singlet).real).ravel(order="F")
    integrated = np.linalg.solve(generator, -rho0)
    density = integrated.reshape(
        (PROBE_OPS.dimension, PROBE_OPS.dimension), order="F"
    )
    return float(k_rec * np.trace(PROBE_OPS.singlet @ density).real)


def relative_shift(phi0: float, phi_b: float) -> float:
    return 100.0 * (phi_b - phi0) / phi0


def _o2_only_shift(r_t1: float, r_t2: float) -> float:
    """50 uT shift at k_rec = 5e6, r_std = 3e7 with T1/T2 on O2(.-) only."""
    return relative_shift(
        phi_one_radical_relaxation(0.0, r_t1=r_t1, r_t2=r_t2, radical=1),
        phi_one_radical_relaxation(B_EARTH, r_t1=r_t1, r_t2=r_t2, radical=1),
    )


def _rate_at_one_percent(shift_of_rate, low: float = 1e4, high: float = 1e8) -> float:
    """Relaxation rate (s^-1) at which a monotone-falling shift crosses 1%."""
    return float(
        10.0 ** brentq(lambda x: shift_of_rate(10.0**x) - 1.0, np.log10(low), np.log10(high))
    )


# ---------------------------------------------------------------------------
# A. Field response
# ---------------------------------------------------------------------------
def field_response() -> dict:
    rstd_rows = []
    for r_std in (0.0, 1e6, 1e7, 3e7, 1e8, 1e9):
        p0 = phi(0.0, 1e6, r_std)
        p50 = phi(B_EARTH, 1e6, r_std)
        rstd_rows.append(
            {
                "r_std": r_std,
                "phi_0uT": p0,
                "phi_50uT": p50,
                "shift_pct": relative_shift(p0, p50),
            }
        )

    emf_rows = []
    for r_std in (0.0, 3e7, 1e9):
        for r_t1t2, label in ((0.0, "bare"), (1e7, "rt=1e7"), (1e8, "rt=1e8")):
            base = phi(B_EARTH, 1e6, r_std, r_t1=r_t1t2, r_t2=r_t1t2)
            perturbations = {}
            for delta_uT in (1.0, 10.0, 50.0, 500.0):
                value = phi(
                    B_EARTH + delta_uT * 1e-6,
                    1e6,
                    r_std,
                    r_t1=r_t1t2,
                    r_t2=r_t1t2,
                )
                perturbations[f"+{delta_uT:g}uT"] = relative_shift(base, value)
            emf_rows.append(
                {"r_std": r_std, "relaxation": label, "shift_pct": perturbations}
            )

    # k_rec = 5e6, r_std = 3e7: the point the earlier feasibility map (not in
    # this repo) reported as still above 1%.
    surviving = []
    for r_t1t2 in (0.0, 1e6, 3e6, 1e7, 3e7, 1e8, 1e9):
        both0 = phi(0.0, 5e6, 3e7, r_t1=r_t1t2, r_t2=r_t1t2)
        both50 = phi(B_EARTH, 5e6, 3e7, r_t1=r_t1t2, r_t2=r_t1t2)
        surviving.append(
            {
                "r_t1_r_t2": r_t1t2,
                "both_electrons_shift_pct": relative_shift(both0, both50),
                "O2_only_shift_pct": _o2_only_shift(r_t1t2, r_t1t2),
                "O2_T1_only_shift_pct": _o2_only_shift(r_t1t2, 0.0),
                "O2_T2_only_shift_pct": _o2_only_shift(0.0, r_t1t2),
            }
        )

    # Relaxation rate at which each model drops below a 1% shift.
    one_percent = {
        "both_electrons_T1_T2": _rate_at_one_percent(
            lambda r: relative_shift(
                phi(0.0, 5e6, 3e7, r_t1=r, r_t2=r),
                phi(B_EARTH, 5e6, 3e7, r_t1=r, r_t2=r),
            )
        ),
        "O2_only_T1_T2": _rate_at_one_percent(lambda r: _o2_only_shift(r, r)),
        "O2_only_T1": _rate_at_one_percent(lambda r: _o2_only_shift(r, 0.0)),
    }

    couplings = []
    for label, kwargs in (
        ("baseline", {}),
        ("delta_g=0.002", {"delta_g": 0.002}),
        ("J=1e8", {"exchange_J": 1e8}),
        ("J=1e9", {"exchange_J": 1e9}),
        ("D=1e8", {"dipolar_D": 1e8}),
        ("D=1e9", {"dipolar_D": 1e9}),
        ("J=D=1e8,delta_g=.002", {"exchange_J": 1e8, "dipolar_D": 1e8, "delta_g": 0.002}),
    ):
        p0 = phi(0.0, 5e6, 3e7, **kwargs)
        p50 = phi(B_EARTH, 5e6, 3e7, **kwargs)
        couplings.append({"case": label, "shift_pct": relative_shift(p0, p50)})

    return {
        "reference_probe": {
            "hyperfine_rad_s": FMN_TENSOR.tolist(),
            "k_singlet_equals_k_triplet": True,
            "field_direction": [0.0, 0.0, 1.0],
        },
        "geomagnetic_shift_by_r_std": rstd_rows,
        "weak_emf_shift": emf_rows,
        "surviving_point_k_rec_5e6_r_std_3e7": surviving,
        "rate_s-1_where_shift_falls_below_1pct": one_percent,
        "unpaired_electron_couplings_at_surviving_point": couplings,
    }


# ---------------------------------------------------------------------------
# B. Temperature sweep + KIE identifiability
# ---------------------------------------------------------------------------
def _arrhenius(activation_ev: float, temperature_k: float) -> float:
    return float(np.exp(-activation_ev / KB_EV * (1.0 / temperature_k - 1.0 / T37)))


def temperature_identifiability(
    temperatures: tuple[float, ...] = (310.15, 283.15, 293.15, 274.15, 303.15),
) -> dict:
    """Rank of the kinetic model when RP_E is invisible (weight 0).

    Observable: the weighted flavin-radical trace (C + D + Dprime) over a 20 us
    window.  E carries zero weight throughout, so this is the H2 precondition.
    """
    config = replace(
        build_mechanism("M4"),
        observable_weights=ObservableWeights(C=1.0, D=1.0, Dprime=1.0, E=0.0),
    )
    times = np.linspace(0.0, 20e-6, 50)

    def trace(
        condition_list,
        n_parameters: int = 4,
        fixed_barriers: tuple[float, float] = (0.15, 0.35),
    ):
        def model(values):
            k_rec, k_pcet = values[0], values[1]
            # Barriers are held fixed when only the two rates vary.
            ea_rec = values[2] if n_parameters >= 4 else fixed_barriers[0]
            ea_pcet = values[3] if n_parameters >= 4 else fixed_barriers[1]
            pieces = []
            for temperature, pcet_scale in condition_list:
                rates = replace(
                    config.rates,
                    k_rec=k_rec * _arrhenius(ea_rec, temperature),
                    k_PCET=k_pcet
                    * pcet_scale
                    * _arrhenius(ea_pcet, temperature),
                )
                pieces.append(
                    weighted_observable(replace(config, rates=rates), times)
                )
            return np.concatenate(pieces)

        return model

    def trace_with_unknown_kie(condition_list):
        def model(values):
            k_rec, k_pcet, ea_rec, ea_pcet, kie = values
            pieces = []
            for temperature, solvent in condition_list:
                pcet_scale = 1.0 if solvent == "H" else 1.0 / kie
                rates = replace(
                    config.rates,
                    k_rec=k_rec * _arrhenius(ea_rec, temperature),
                    k_PCET=k_pcet
                    * pcet_scale
                    * _arrhenius(ea_pcet, temperature),
                )
                pieces.append(
                    weighted_observable(replace(config, rates=rates), times)
                )
            return np.concatenate(pieces)

        return model

    rates = np.array([1e6, 1e6])
    four = np.array([1e6, 1e6, 0.15, 0.35])
    five = np.r_[four, 3.0]
    names2 = ("k_rec", "k_PCET")
    names4 = ("k_rec", "k_PCET", "Ea_rec", "Ea_PCET")
    names5 = names4 + ("KIE",)

    def report(model, params, names):
        result = analyze_model(model, params, names, log_space=True)
        # A parameter is pinned down when no null direction moves it, even if
        # the model as a whole is rank-deficient.
        null = np.array(result.degenerate_directions).reshape(-1, len(names))
        reach = np.linalg.norm(null, axis=0)
        return {
            "rank": result.rank,
            "n_parameters": len(names),
            "singular_value_ratios": [float(x) for x in result.singular_value_ratios],
            "identifiable_parameters": [
                name for name, value in zip(names, reach) if value < 1e-6
            ],
        }

    def with_kie(temps, kie=3.0):
        return [(t, 1.0) for t in temps] + [(t, 1.0 / kie) for t in temps]

    # Two rates, barriers held at their true values (the original H2 test).
    known = {}
    for n_temp in (1, 2, 3):
        conds = [(t, 1.0) for t in temperatures[:n_temp]]
        known[f"{n_temp}T"] = report(trace(conds, n_parameters=2), rates, names2)
    known["2T_equal_barriers"] = report(
        trace(
            [(t, 1.0) for t in temperatures[:2]],
            n_parameters=2,
            fixed_barriers=(0.25, 0.25),
        ),
        rates,
        names2,
    )
    # One temperature, H2O and D2O, barriers and KIE known.
    for label, temperature in (("1T_37C_x_H2O_D2O", T37), ("1T_10C_x_H2O_D2O", 283.15)):
        known[label] = report(
            trace(with_kie([temperature]), n_parameters=2), rates, names2
        )

    # Rates *and* both barriers unknown.
    unknown_barriers = {}
    for n_temp in (2, 3, 4, 5):
        conds = [(t, 1.0) for t in temperatures[:n_temp]]
        unknown_barriers[f"{n_temp}T"] = report(trace(conds), four, names4)

    # D2O/H2O KIE with a known KIE factor of 3.  At the Arrhenius reference
    # temperature (37 degC) the barriers have exactly zero sensitivity, so the
    # 1T row can only ever identify the two rates.
    known_kie = {}
    for n_temp in (1, 2, 3):
        known_kie[f"{n_temp}T_x_H2O_D2O"] = report(
            trace(with_kie(temperatures[:n_temp])), four, names4
        )

    # Same known-KIE design at other barrier contrasts.
    barrier_contrast = {}
    for barriers in ((0.10, 0.40), (0.20, 0.30)):
        for n_temp in (2, 3):
            barrier_contrast[f"Ea={barriers[0]:.2f},{barriers[1]:.2f}_{n_temp}T"] = report(
                trace(with_kie(temperatures[:n_temp])),
                np.array([1e6, 1e6, *barriers]),
                names4,
            )

    # KIE factor itself unknown (five parameters).
    unknown_kie = {}
    for n_temp in (1, 2, 3):
        conds = [(t, "H") for t in temperatures[:n_temp]]
        conds += [(t, "D") for t in temperatures[:n_temp]]
        unknown_kie[f"{n_temp}T_x_H2O_D2O"] = report(
            trace_with_unknown_kie(conds), five, names5
        )

    return {
        "activation_ev": {"Ea_rec": 0.15, "Ea_PCET": 0.35, "Ea_equal": 0.25},
        "arrhenius_reference_K": T37,
        "temperatures_K_in_order": list(temperatures),
        "observable": "weighted (C + D + Dprime) trace, 0-20 us, 50 samples",
        "RP_E_observable_weight": 0.0,
        "two_rates_known_barriers": known,
        "four_params_unknown_barriers": unknown_barriers,
        "four_params_known_KIE": known_kie,
        "four_params_known_KIE_other_barriers": barrier_contrast,
        "five_params_unknown_barriers_and_unknown_KIE": unknown_kie,
    }


# ---------------------------------------------------------------------------
def main() -> int:
    results = {
        "field_response": field_response(),
        "temperature_identifiability": temperature_identifiability(),
    }
    out = HERE / "mitochondrial_reference_probe_results.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("=== A. Geomagnetic shift of the reference probe (k_rec = 1e6 s^-1) ===")
    print(f"{'r_std':>9} {'phi(0)':>9} {'phi(50uT)':>10} {'shift':>9}")
    for row in results["field_response"]["geomagnetic_shift_by_r_std"]:
        print(
            f"{row['r_std']:9.0e} {row['phi_0uT']:9.4f} {row['phi_50uT']:10.4f}"
            f" {row['shift_pct']:+8.2f}%"
        )

    print("\n=== B. Does the +1.65% point survive T1/T2 relaxation? ===")
    print(
        f"{'rate':>8} {'both e-':>9} {'O2 T1+T2':>9} {'O2 T1':>9} {'O2 T2':>9}"
    )
    for row in results["field_response"]["surviving_point_k_rec_5e6_r_std_3e7"]:
        print(
            f"{row['r_t1_r_t2']:8.0e} {row['both_electrons_shift_pct']:+8.3f}%"
            f" {row['O2_only_shift_pct']:+8.3f}% {row['O2_T1_only_shift_pct']:+8.3f}%"
            f" {row['O2_T2_only_shift_pct']:+8.3f}%"
        )
    for label, rate in results["field_response"][
        "rate_s-1_where_shift_falls_below_1pct"
    ].items():
        print(f"  below 1% from {rate:.2e} s^-1 ({label})")

    print("\n=== C. Temperature / KIE identifiability (RP_E invisible) ===")
    temp = results["temperature_identifiability"]
    for section in (
        "two_rates_known_barriers",
        "four_params_unknown_barriers",
        "four_params_known_KIE",
        "four_params_known_KIE_other_barriers",
        "five_params_unknown_barriers_and_unknown_KIE",
    ):
        print(f"{section}:")
        for condition, value in temp[section].items():
            ratios = " ".join(f"{x:.2e}" for x in value["singular_value_ratios"])
            print(
                f"  {condition:20s} rank={value['rank']}/{value['n_parameters']}"
                f"  ratios={ratios}"
                f"  identifiable={','.join(value['identifiable_parameters']) or '-'}"
            )

    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
