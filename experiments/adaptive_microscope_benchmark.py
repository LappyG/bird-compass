"""Compare sequential ODMR acquisition policies with a simulated microscope."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from itertools import cycle
from pathlib import Path
from typing import Callable

import numpy as np

from cry4a.adaptive import GaussianGridPosterior

CANDIDATES_MHZ = np.arange(-120.0, 121.0, 10.0)
CENTER_GRID_MHZ = np.arange(-55.0, 55.5, 0.5)
CENTER_PRIOR_STD_MHZ = 16.0
CENTER_PRIOR = np.exp(-0.5 * (CENTER_GRID_MHZ / CENTER_PRIOR_STD_MHZ) ** 2)
BRIGHTNESS_PRIOR = np.array([1.0, 0.025])
BRIGHTNESS_STD = np.array([0.06, 0.004])
FWHM_MHZ = 80.0
BLEACH_HALF_LIFE = 45.0
NOISE_STD = 0.004
PRECISION_MHZ = 3.0
FRAME_BUDGET = 90
SCOUT_MHZ = (0.0, -20.0, 20.0, -50.0, 50.0, -120.0, 120.0)
FIXED_FLANKS_MHZ = (-20.0, 20.0, -30.0, 30.0, -40.0, 40.0, -120.0, 120.0)


def signal_design(
    detuning_mhz: np.ndarray | float, center_mhz: np.ndarray | float
) -> np.ndarray:
    """Unbleached response as design coefficients for brightness and dip depth."""
    offset = (np.asarray(detuning_mhz) - center_mhz) / (FWHM_MHZ / 2.0)
    lorentzian = 1.0 / (1.0 + offset**2)
    return np.stack((np.ones_like(lorentzian), -lorentzian), axis=-1)


def surviving_brightness(frames_exposed: int, half_life: float) -> float:
    return float(2.0 ** (-frames_exposed / half_life))


class SimulatedMicroscope:
    """Stream one synthetic fluorescence measurement per equal exposure."""

    def __init__(
        self, center_mhz: float, brightness: np.ndarray, noise: np.ndarray, half_life: float
    ) -> None:
        self._center_mhz = center_mhz
        self._brightness = brightness
        self._noise = iter(noise)
        self._half_life = half_life
        self._frames_exposed = 0

    def acquire(self, detuning_mhz: float) -> float:
        signal = np.dot(signal_design(detuning_mhz, self._center_mhz), self._brightness)
        survival = surviving_brightness(self._frames_exposed, self._half_life)
        measurement = survival * signal + next(self._noise)
        self._frames_exposed += 1
        return float(measurement)


@dataclass(frozen=True)
class Acquisition:
    detuning_mhz: float
    fluorescence: float
    center_estimate_mhz: float
    posterior_std_mhz: float


@dataclass(frozen=True)
class Sweep:
    acquisitions: tuple[Acquisition, ...]
    center_interval_95_mhz: tuple[float, float]
    reached_target: bool


def run_sweep(
    acquire: Callable[[float], float],
    *,
    fixed_order_mhz: tuple[float, ...] | None = None,
) -> Sweep:
    """Run the common scout and then adapt, or cycle a precommitted schedule."""
    if fixed_order_mhz is not None and not fixed_order_mhz:
        raise ValueError("a fixed schedule must contain at least one detuning")

    posterior = GaussianGridPosterior(
        CENTER_GRID_MHZ, CENTER_PRIOR, BRIGHTNESS_PRIOR, BRIGHTNESS_STD
    )
    candidate_designs = signal_design(CANDIDATES_MHZ[:, None], CENTER_GRID_MHZ)
    scout = iter(SCOUT_MHZ)
    fixed_order = cycle(fixed_order_mhz) if fixed_order_mhz is not None else None
    acquisitions = []

    for frame in range(FRAME_BUDGET):
        survival = surviving_brightness(frame, BLEACH_HALF_LIFE)
        detuning = next(scout, None)
        if detuning is None:
            if fixed_order is None:
                selected = posterior.select(survival * candidate_designs, NOISE_STD)
                detuning = float(CANDIDATES_MHZ[selected])
            else:
                detuning = next(fixed_order)
        fluorescence = acquire(detuning)
        posterior.update(survival * signal_design(detuning, CENTER_GRID_MHZ), fluorescence, NOISE_STD)
        center, std, interval = posterior.summary()
        acquisitions.append(Acquisition(detuning, fluorescence, center, std))
        if len(acquisitions) >= len(SCOUT_MHZ) and std <= PRECISION_MHZ:
            return Sweep(tuple(acquisitions), interval, True)
    return Sweep(tuple(acquisitions), interval, False)


def summarize(center_mhz: np.ndarray, sweeps: list[Sweep]) -> dict:
    frames = np.array([len(sweep.acquisitions) for sweep in sweeps])
    estimates = np.array([sweep.acquisitions[-1].center_estimate_mhz for sweep in sweeps])
    std = [sweep.acquisitions[-1].posterior_std_mhz for sweep in sweeps]
    intervals = np.array([sweep.center_interval_95_mhz for sweep in sweeps])
    errors = estimates - center_mhz
    return {
        "mean_exposure_units": float(np.mean(frames)),
        "median_exposure_units": float(np.median(frames)),
        "reached_target": sum(sweep.reached_target for sweep in sweeps),
        "median_final_posterior_std_mhz": float(np.median(std)),
        "center_bias_mhz": float(np.mean(errors)),
        "center_rmse_mhz": float(np.sqrt(np.mean(errors**2))),
        "interval_95_coverage": float(
            np.mean((center_mhz >= intervals[:, 0]) & (center_mhz <= intervals[:, 1]))
        ),
    }


def paired_exposure(adaptive: list[Sweep], fixed: list[Sweep]) -> dict:
    matched = [
        (len(a.acquisitions), len(f.acquisitions))
        for a, f in zip(adaptive, fixed)
        if a.reached_target and f.reached_target
    ]
    savings_pct = None
    if matched:
        adaptive_mean, fixed_mean = np.mean(matched, axis=0)
        savings_pct = float(100.0 * (1.0 - adaptive_mean / fixed_mean))
    return {"both_reached_target": len(matched), "adaptive_mean_exposure_savings_pct": savings_pct}


def run_benchmark(
    trials: int,
    seed: int,
    trace_trial: int = 0,
    simulated_half_life: float = BLEACH_HALF_LIFE,
) -> dict:
    if seed < 0 or trials < 1 or not 0 <= trace_trial < trials:
        raise ValueError("use a nonnegative seed, positive trial count, and a valid trial index")
    if not np.isfinite(simulated_half_life) or simulated_half_life <= 0:
        raise ValueError("simulated half-life must be finite and positive")
    true_centers = []
    by_policy = {"adaptive": [], "fixed_uniform": [], "fixed_flanks": []}
    for trial in range(trials):
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(trial,)))
        center = float(rng.choice(CENTER_GRID_MHZ, p=CENTER_PRIOR / CENTER_PRIOR.sum()))
        brightness = rng.normal(BRIGHTNESS_PRIOR, BRIGHTNESS_STD)
        noise = rng.normal(0.0, NOISE_STD, FRAME_BUDGET)
        schedules = {
            "adaptive": None,
            "fixed_uniform": tuple(map(float, rng.permutation(CANDIDATES_MHZ))),
            "fixed_flanks": tuple(map(float, rng.permutation(FIXED_FLANKS_MHZ))),
        }
        true_centers.append(center)
        for name, schedule in schedules.items():
            microscope = SimulatedMicroscope(center, brightness, noise, simulated_half_life)
            by_policy[name].append(run_sweep(microscope.acquire, fixed_order_mhz=schedule))

    summary = {
        name: summarize(np.asarray(true_centers), sweeps) for name, sweeps in by_policy.items()
    }
    adaptive_exposure = summary["adaptive"]["mean_exposure_units"]
    return {
        "data_kind": "synthetic fluorescence",
        "seed": seed,
        "trials": trials,
        "model": {
            "lineshape": "Lorentzian dip",
            "fwhm_mhz": FWHM_MHZ,
            "simulated_brightness_half_life_exposure_units": simulated_half_life,
            "assumed_brightness_half_life_exposure_units": BLEACH_HALF_LIFE,
            "independent_gaussian_fluorescence_noise_std": NOISE_STD,
            "center_prior_grid_mhz": {
                "min": float(CENTER_GRID_MHZ[0]),
                "max": float(CENTER_GRID_MHZ[-1]),
                "step": float(CENTER_GRID_MHZ[1] - CENTER_GRID_MHZ[0]),
                "normal_prior_scale": CENTER_PRIOR_STD_MHZ,
            },
            "unbleached_brightness_and_dip_depth_prior_mean": BRIGHTNESS_PRIOR.tolist(),
            "unbleached_brightness_and_dip_depth_prior_std": BRIGHTNESS_STD.tolist(),
        },
        "protocol": {
            "target_posterior_std_mhz": PRECISION_MHZ,
            "exposure_units_per_acquisition": 1,
            "budget_exposure_units": FRAME_BUDGET,
            "shared_scout_detunings_mhz": SCOUT_MHZ,
            "adaptive_and_fixed_uniform_candidates_mhz": CANDIDATES_MHZ.tolist(),
            "fixed_flanks_candidates_mhz": FIXED_FLANKS_MHZ,
            "fixed_order": "randomized before measuring, then repeated",
            "pairing": "same true parameters and frame-indexed noise across policies",
        },
        "summary": summary,
        "adaptive_mean_exposure_savings_pct": {
            name: 100.0 * (1.0 - adaptive_exposure / metrics["mean_exposure_units"])
            for name, metrics in summary.items()
            if name != "adaptive"
        },
        "paired_exposure_when_both_reach_target": {
            name: paired_exposure(by_policy["adaptive"], sweeps)
            for name, sweeps in by_policy.items()
            if name != "adaptive"
        },
        "example": {
            "trial": trace_trial,
            "true_center_mhz": true_centers[trace_trial],
            "sweeps": {name: asdict(sweeps[trace_trial]) for name, sweeps in by_policy.items()},
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--trace-trial", type=int, default=0)
    parser.add_argument(
        "--simulated-half-life", type=float, default=BLEACH_HALF_LIFE,
        help=f"True bleaching half-life in exposure units. Inference uses {BLEACH_HALF_LIFE:g}.",
    )
    parser.add_argument("--output", type=Path, help="Path for the JSON report")
    args = parser.parse_args()
    try:
        results = run_benchmark(args.trials, args.seed, args.trace_trial, args.simulated_half_life)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output is not None:
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Synthetic ODMR benchmark over {args.trials} paired trials")
    for name, row in results["summary"].items():
        print(
            f"{name:>14}  mean exposure {row['mean_exposure_units']:5.1f}  "
            f"target {row['reached_target']}/{args.trials}  "
            f"RMSE {row['center_rmse_mhz']:.2f} MHz  "
            f"coverage {row['interval_95_coverage']:.0%}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
