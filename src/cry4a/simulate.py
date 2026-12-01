"""Entry point: run one mechanism configuration and collect its observables.

v0.1 has no stochastic component, so every run is bit-for-bit reproducible. The
seed is carried through the config and echoed in the result so that the noise
and inference milestones can adopt it without changing the output contract.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Any

import numpy as np

from cry4a.identifiability import analyze_mechanism
from cry4a.mechanisms import MECHANISM_NAMES, MechanismConfig, State, build_mechanism
from cry4a.observables import (
    compass_contrast_vs_applied_field,
    magnetic_field_effect,
    population_kinetics,
    singlet_yield_vs_field,
    weighted_observable,
)

DEFAULT_WINDOW_S: float = 2.0e-6
DEFAULT_SAMPLES: int = 400
DEFAULT_FIELDS_T: tuple[float, ...] = (0.0, 10e-6, 50e-6, 100e-6, 500e-6, 1e-3)
_D_LOSS_PARAMETERS: tuple[str, str] = ("k_rec", "k_PCET")

HYBRID_SWEEP_T: tuple[float, ...] = (
    1e-3, 2e-3, 2.5e-3, 2.8e-3, 3e-3, 3.2e-3, 3.5e-3, 4e-3, 6e-3, 8e-3, 10e-3,
)
"""Applied-field window over which Hore (PNAS 2026) contrasts the two mechanisms."""


def default_times(
    window_s: float = DEFAULT_WINDOW_S, samples: int = DEFAULT_SAMPLES
) -> np.ndarray:
    return np.linspace(0.0, window_s, samples)


def run_simulation(
    config: MechanismConfig,
    times: np.ndarray | None = None,
    fields_T: tuple[float, ...] = DEFAULT_FIELDS_T,
) -> dict[str, Any]:
    """Run one mechanism and return its observables as a plain dictionary."""
    grid = default_times() if times is None else np.asarray(times, dtype=float)

    return {
        "mechanism": config.name,
        "seed": config.seed,
        "times_s": grid,
        "populations": population_kinetics(config, grid),
        "observable": weighted_observable(config, grid),
        "fields_T": np.asarray(fields_T, dtype=float),
        "singlet_yield_vs_field": singlet_yield_vs_field(config, fields_T),
        "magnetic_field_effect": magnetic_field_effect(config),
    }


def _format_table(result: dict[str, Any], config: MechanismConfig) -> str:
    r_std = config.pair_of(config.initial_state).r_std
    lines = [
        f"Mechanism {result['mechanism']}  (seed={result['seed']}, "
        f"B={config.field_T * 1e6:.1f} uT, r_std={r_std:.3g} s^-1)",
        "",
        "Population kinetics",
        f"  {'t / ns':>10}" + "".join(f"{s.value:>14}" for s in config.states) + f"{'observable':>14}",
    ]

    times = result["times_s"]
    sample_indices = np.linspace(0, times.size - 1, 6).astype(int)
    for index in sample_indices:
        row = f"  {times[index] * 1e9:>10.1f}"
        for state in config.states:
            row += f"{result['populations'][state][index]:>14.6f}"
        row += f"{result['observable'][index]:>14.6f}"
        lines.append(row)

    lines += [
        "",
        "Singlet yield vs field",
        f"  {'B / uT':>10}{'Phi_S':>14}",
    ]
    for field_value, yield_value in zip(
        result["fields_T"], result["singlet_yield_vs_field"]
    ):
        lines.append(f"  {field_value * 1e6:>10.1f}{yield_value:>14.6f}")

    lines += [
        "",
        f"Magnetic field effect at {config.field_T * 1e6:.1f} uT: "
        f"{result['magnetic_field_effect']:+.3e}",
    ]
    return "\n".join(lines)


def _format_identifiability(config: MechanismConfig) -> str:
    if State.E not in config.states:
        return ""

    grid = default_times()
    invisible = analyze_mechanism(config, _D_LOSS_PARAMETERS, grid)
    visible = analyze_mechanism(
        replace(config, observable_weights=replace(config.observable_weights, E=0.05)),
        _D_LOSS_PARAMETERS,
        grid,
    )

    lines = [
        "",
        f"Identifiability of {_D_LOSS_PARAMETERS} (H2)",
        f"  RP_E invisible : ratios={np.array2string(invisible.singular_value_ratios, precision=3)}"
        f"  rank={invisible.rank}/2",
    ]
    for direction in invisible.degenerate_directions:
        lines.append(f"    null direction: {invisible.describe_direction(direction)}")
    lines.append(
        f"  RP_E at 5%     : ratios={np.array2string(visible.singular_value_ratios, precision=3)}"
        f"  rank={visible.rank}/2"
    )
    return "\n".join(lines)


def _format_hybrid_discriminator(config: MechanismConfig) -> str:
    """Compass contrast vs applied field for the hybrid class against its M3 control.

    This is the measurement Hore (PNAS 2026) proposes to separate the two
    mechanisms; the sharpness ratio quantifies how far apart the shapes sit.
    """
    if config.amplification is None:
        return ""

    r_std = config.pair_of(config.initial_state).r_std
    control = build_mechanism(
        "M3",
        rates=config.rates,
        observable_weights=config.observable_weights,
        field_T=config.field_T,
        seed=config.seed,
        r_std=r_std,
    )
    hybrid = compass_contrast_vs_applied_field(config, HYBRID_SWEEP_T)
    standard = compass_contrast_vs_applied_field(control, HYBRID_SWEEP_T)

    def sharpness(values: np.ndarray) -> float:
        return float(np.abs(values).max() / np.median(np.abs(values)))

    lines = [
        "",
        f"Compass contrast vs applied field  (B0 = {config.amplification.b0_T * 1e3:.1f} mT)",
        f"  {'B_app / mT':>12}{'M5 hybrid':>16}{'M3 standard':>16}",
    ]
    for field_value, hybrid_value, standard_value in zip(
        HYBRID_SWEEP_T, hybrid, standard
    ):
        lines.append(
            f"  {field_value * 1e3:>12.2f}{hybrid_value:>+16.6e}{standard_value:>+16.6e}"
        )
    lines += [
        "",
        f"  peak/median sharpness: M5 {sharpness(hybrid):.1f}  vs  "
        f"M3 {sharpness(standard):.1f}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cry4a.simulate",
        description="Run the reduced Cry4a radical-pair simulator.",
    )
    parser.add_argument("--mechanism", choices=MECHANISM_NAMES, default="M4")
    parser.add_argument("--field-uT", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--r-std",
        type=float,
        default=0.0,
        help="singlet-triplet dephasing rate in s^-1 (measured range 3-6e7)",
    )
    args = parser.parse_args(argv)

    config = build_mechanism(
        args.mechanism,
        field_T=args.field_uT * 1e-6,
        seed=args.seed,
        r_std=args.r_std,
    )
    result = run_simulation(config)

    print(_format_table(result, config))
    for section in (
        _format_identifiability(config),
        _format_hybrid_discriminator(config),
    ):
        if section:
            print(section)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
