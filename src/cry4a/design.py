"""Optimal experimental-design protocol builders for Cry4a and flavoproteins.

Applies `select_optimal_design()`, `analyze_mechanism_fisher()`, and
`nested_effect_size_audit()` to three concrete measurement-design problems:
  1. Luo et al. (2026) TyrO. PCET + Meng et al. (2026) long-lived k_Dprime:
     multi-decade pulsed-gate scheduling spanning microseconds to seconds.
  2. Hore (2026) M5 hybrid compass: minimal applied-field protocol and joint
     (r_STD, sigma_B0, angular_disorder) detection limits against M3.
  3. Engineered flavoproteins (MagLOV / AsLOV2): two-field ODMR and high-field
     MFE design separating recombination kinetics from dephasing and dipolar D.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.linalg import expm

from cry4a.hybrid import angular_grid_gaussian, b0_grid_lognormal
from cry4a.likelihood import NestedEffectAudit, nested_effect_size_audit
from cry4a.mechanisms import MechanismConfig, ObservableWeights, build_mechanism, rate_matrix
from cry4a.observables import (
    compass_contrast_vs_applied_field,
    ensemble_compass_contrast_vs_applied_field,
    weighted_observable,
)
from cry4a.resonance import resonance_jacobian
from cry4a.spin import RadicalPair, build_hamiltonian, pair_operators, singlet_yield
from cry4a.structural import (
    DesignCriterion,
    OptimalDesignReport,
    analyze_model,
    finite_difference_jacobian,
    log_sensitivity_jacobian,
    select_optimal_design,
)


def gate_average_over_window(
    config: MechanismConfig, t_start_s: float, t_stop_s: float, n_points: int = 25
) -> float:
    """Exact time-averaged weighted observable over an arbitrary gate [t_start, t_stop].

    Computes expm(K t) directly at quadrature nodes inside [t_start, t_stop] so
    microsecond and second-scale gates can be evaluated together without building
    a giant uniform grid.
    """
    if t_start_s < 0.0 or t_stop_s <= t_start_s:
        raise ValueError(f"invalid gate window [{t_start_s}, {t_stop_s}]")

    generator = rate_matrix(config)
    x0 = np.zeros(len(config.states), dtype=float)
    x0[config.states.index(config.initial_state)] = 1.0
    weights = np.array(
        [config.observable_weights.of(s) for s in config.states], dtype=float
    )

    grid = np.linspace(t_start_s, t_stop_s, n_points)
    samples = np.array([float(weights @ (expm(generator * t) @ x0)) for t in grid])
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapezoid(samples, grid) / (t_stop_s - t_start_s))


def design_pcet_multidecade_protocol(
    *,
    e_visibility: float = 0.20,
    k_dprime_s: float = 100.0,
    noise_std: float = 0.005,
    budget: int = 4,
    criterion: DesignCriterion = "D",
    candidate_windows: Sequence[tuple[float, float]] | None = None,
) -> OptimalDesignReport:
    """Synthesize a minimal multi-decade pulsed-gate schedule for M4.

    Jointly resolves fast microsecond rates (k_rec, k_PCET) and slow ms-to-s
    deprotonated decay (k_Dprime) when RP_E carries `e_visibility`.
    """
    base = build_mechanism("M4")
    config = replace(
        base,
        rates=replace(base.rates, k_Dprime=float(k_dprime_s)),
        observable_weights=replace(base.observable_weights, E=float(e_visibility)),
    )
    param_names = ("k_rec", "k_PCET", "k_Dprime")
    baseline = np.array(
        [getattr(config.rates, name) for name in param_names], dtype=float
    )

    windows = (
        candidate_windows
        if candidate_windows is not None
        else (
            (0.0, 2.0e-7),
            (2.0e-7, 1.0e-6),
            (1.0e-6, 4.0e-6),
            (4.0e-6, 2.0e-5),
            (1.0e-4, 1.0e-3),
            (1.0e-3, 1.0e-2),
            (1.0e-2, 5.0e-2),
            (5.0e-2, 2.0e-1),
        )
    )

    def jac_for_window(window: tuple[float, float]) -> np.ndarray:
        t0, t1 = window

        def model(values: np.ndarray) -> np.ndarray:
            updated = replace(
                config,
                rates=replace(
                    config.rates,
                    **{n: float(v) for n, v in zip(param_names, values)},
                ),
            )
            return np.array([gate_average_over_window(updated, t0, t1)], dtype=float)

        return log_sensitivity_jacobian(model, baseline)

    return select_optimal_design(
        windows,
        jac_for_window,
        param_names,
        budget=budget,
        criterion=criterion,
        noise_std=noise_std,
    )


def design_hybrid_discrimination_protocol(
    *,
    r_std: float = 4.5e7,
    sigma_b0: float = 0.25,
    sigma_theta_rad: float = 0.20,
    noise_std: float = 0.005,
    budget: int = 3,
    candidate_fields_T: Sequence[float] | None = None,
) -> tuple[OptimalDesignReport, NestedEffectAudit]:
    """Select minimal applied fields and compute SNR/repeats separating M5 from M3."""
    fields = (
        tuple(candidate_fields_T)
        if candidate_fields_T is not None
        else (1.0e-3, 2.0e-3, 2.8e-3, 3.0e-3, 3.2e-3, 4.0e-3, 6.0e-3, 10.0e-3)
    )
    m5 = build_mechanism("M5", r_std=r_std)
    m3 = build_mechanism("M3", r_std=r_std)
    b0_grid, b0_w = b0_grid_lognormal(3.0e-3, sigma_b0, n_points=15)
    th_grid, th_w = angular_grid_gaussian(sigma_theta_rad, n_points=7)

    # Optimal field selection for estimating (b0_T, r_std) on M5 under ensemble disorder.
    param_names = ("b0_T", "r_std")
    baseline = np.array([3.0e-3, max(r_std, 1.0e6)], dtype=float)

    def jac_for_field(field_T: float) -> np.ndarray:
        def model(values: np.ndarray) -> np.ndarray:
            b0_val, r_val = float(values[0]), float(values[1])
            cfg = build_mechanism("M5", r_std=r_val)
            b_g, w_g = b0_grid_lognormal(b0_val, sigma_b0, n_points=15)
            return ensemble_compass_contrast_vs_applied_field(
                cfg,
                (field_T,),
                b_g,
                w_g,
                theta_offsets_rad=th_grid,
                theta_weights=th_w,
            )

        return log_sensitivity_jacobian(model, baseline)

    oed = select_optimal_design(
        fields, jac_for_field, param_names, budget=budget, criterion="D", noise_std=noise_std
    )

    selected = oed.selected_candidates
    m5_curve = ensemble_compass_contrast_vs_applied_field(
        m5, selected, b0_grid, b0_w, theta_offsets_rad=th_grid, theta_weights=th_w
    )
    m3_curve = compass_contrast_vs_applied_field(m3, selected)
    audit = nested_effect_size_audit(m3_curve, m5_curve, noise_std=noise_std)
    return oed, audit


def design_flavoprotein_protocol(
    *,
    noise_hz: float = 1.0e5,
    noise_mfe: float = 0.002,
    budget_odmr: int = 2,
    budget_mfe: int = 3,
) -> tuple[OptimalDesignReport, OptimalDesignReport]:
    """Minimal ODMR two-field + high-field MFE schedule for MagLOV/AsLOV2 mutants.

    Returns:
      - `odmr_design`: optimal static fields separating (g, field_offset)
      - `mfe_design`: optimal fields separating (k_rec, r_std, dipolar_D) in an
        engineered flavoprotein pair with delta_g = 0.0019 and dipolar_D = 2e7 rad/s.
    """
    odmr_fields = (5.0e-3, 10.0e-3, 21.6e-3, 50.0e-3, 75.0e-3, 100.0e-3)
    odmr_base = np.array([2.0028, 0.0], dtype=float)

    def odmr_jac(field_T: float) -> np.ndarray:
        return finite_difference_jacobian(
            lambda p: resonance_jacobian(p, (field_T,)), odmr_base
        )

    odmr_design = select_optimal_design(
        odmr_fields,
        odmr_jac,
        ("g", "field_offset"),
        budget=budget_odmr,
        criterion="D",
        noise_std=noise_hz,
    )

    mfe_fields = (0.5e-3, 2.0e-3, 10.0e-3, 21.6e-3, 50.0e-3, 80.0e-3, 120.0e-3)
    mfe_names = ("k_rec", "r_std", "dipolar_D")
    mfe_base = np.array([1.0e6, 3.0e7, 2.0e7], dtype=float)
    ops = pair_operators((0.5,))
    from cry4a.spin import HyperfineCoupling

    hf = (HyperfineCoupling(0, np.diag([0.2, 0.2, 1.0]) * 8.8e7),)

    def mfe_jac(field_T: float) -> np.ndarray:
        def model(values: np.ndarray) -> np.ndarray:
            k_rec, r_std, dip_d = float(values[0]), float(values[1]), float(values[2])
            pair = RadicalPair(
                name="flavoprotein-mutant",
                k_singlet=k_rec,
                k_triplet=k_rec,
                hyperfine=hf,
                r_std=r_std,
                dipolar_D=dip_d,
                delta_g=0.0019,
            )
            y0 = singlet_yield(
                build_hamiltonian(pair, ops, 0.0), ops, k_rec, k_rec, r_std
            )
            yf = singlet_yield(
                build_hamiltonian(pair, ops, field_T, (0.3, 0.4, 0.86)),
                ops,
                k_rec,
                k_rec,
                r_std,
            )
            return np.array([yf - y0], dtype=float)

        return log_sensitivity_jacobian(model, mfe_base)

    mfe_design = select_optimal_design(
        mfe_fields,
        mfe_jac,
        mfe_names,
        budget=budget_mfe,
        criterion="D",
        noise_std=noise_mfe,
    )
    return odmr_design, mfe_design


def build_protocol_sheet(target: str, snr: float = 200.0) -> dict[str, Any]:
    """Generate a structured Lab Protocol Sheet for `pcet`, `hybrid`, or `flavoprotein`."""
    if snr <= 0.0:
        raise ValueError(f"snr must be positive, got {snr}")
    noise_std = 1.0 / float(snr)

    if target == "pcet":
        report = design_pcet_multidecade_protocol(noise_std=noise_std)
        crlbs = report.fisher_report.cramer_rao_std
        min_snr_20 = float(np.max(report.fisher_report.required_repeats(0.20)) ** 0.5 * snr)
        return {
            "target": "pcet",
            "title": "Luo et al. (2026) TyrO. PCET + k_Dprime Multi-Decade Protocol (M4)",
            "snr": float(snr),
            "noise_std": noise_std,
            "parameters": list(report.fisher_report.parameter_names),
            "gate_windows_s": [[float(a), float(b)] for a, b in report.selected_candidates],
            "expected_1sigma_rel_crlb": [float(x) for x in crlbs],
            "min_snr_for_20pct_all": min_snr_20,
            "rank": report.fisher_report.rank,
        }

    if target == "hybrid":
        oed, audit = design_hybrid_discrimination_protocol(noise_std=noise_std)
        crlbs = oed.fisher_report.cramer_rao_std
        # Repeat scaling gives required SNR multiplier for 3-sigma (chi^2 = 9).
        min_snr_3sigma = float(snr * np.sqrt(audit.required_repeats))
        return {
            "target": "hybrid",
            "title": "Hore (2026) M5 Hybrid Compass vs M3 Control Protocol",
            "snr": float(snr),
            "noise_std": noise_std,
            "parameters": list(oed.fisher_report.parameter_names),
            "applied_fields_mT": [float(f * 1e3) for f in oed.selected_candidates],
            "expected_1sigma_rel_crlb": [float(x) for x in crlbs],
            "delta_chi2_per_shot": audit.delta_chi2_per_shot,
            "repeats_for_3sigma": audit.required_repeats,
            "min_snr_for_3sigma": min_snr_3sigma,
            "rank": oed.fisher_report.rank,
        }

    if target == "flavoprotein":
        odmr_oed, mfe_oed = design_flavoprotein_protocol(noise_mfe=noise_std)
        return {
            "target": "flavoprotein",
            "title": "Engineered Flavoprotein (MagLOV / AsLOV2) ODMR + High-Field MFE Protocol",
            "snr": float(snr),
            "noise_std": noise_std,
            "odmr_fields_mT": [float(f * 1e3) for f in odmr_oed.selected_candidates],
            "odmr_rank": odmr_oed.fisher_report.rank,
            "mfe_parameters": list(mfe_oed.fisher_report.parameter_names),
            "mfe_fields_mT": [float(f * 1e3) for f in mfe_oed.selected_candidates],
            "expected_1sigma_rel_crlb": [float(x) for x in mfe_oed.fisher_report.cramer_rao_std],
            "mfe_rank": mfe_oed.fisher_report.rank,
        }

    raise ValueError(f"Unknown target {target!r}; expected 'pcet', 'hybrid', or 'flavoprotein'")


def design_kie_temperature_protocol(
    *,
    temperatures_K: Sequence[float] = (310.15, 293.15, 283.15),
    activation_ev: tuple[float, float] = (0.15, 0.35),
    isotope_factor: float = 3.0,
    window_s: float = 20.0e-6,
    n_time_points: int = 50,
) -> dict[str, Any]:
    """Rank analysis for breaking the ``k_rec`` / ``k_PCET`` degeneracy (H2).

    The PCET product RP_E is assumed invisible (observable weight zero), so the
    only signal is the flavin-radical trace.  A temperature sweep helps only in
    proportion to the Arrhenius contrast between the two rates; a D2O/H2O
    kinetic-isotope series multiplies ``k_PCET`` by ``1/KIE`` and breaks the
    remaining degeneracy.  Three temperatures x two solvents identifies both
    barriers and the KIE (5/5) when the KIE is unknown.

    Returns a JSON-serialisable report with the rank of each candidate design.
    """
    if len(temperatures_K) < 1:
        raise ValueError("temperatures_K must contain at least one temperature")
    temperatures = tuple(float(t) for t in temperatures_K)
    reference = temperatures[0]
    ea_rec, ea_pcet = (float(activation_ev[0]), float(activation_ev[1]))
    kb_ev = 8.617333262e-5

    def arrhenius(activation_ev_value: float, temperature_k: float) -> float:
        return float(
            np.exp(-activation_ev_value / kb_ev * (1.0 / temperature_k - 1.0 / reference))
        )

    config = replace(
        build_mechanism("M4"),
        observable_weights=ObservableWeights(C=1.0, D=1.0, Dprime=1.0, E=0.0),
    )
    times = np.linspace(0.0, float(window_s), int(n_time_points))

    def model_known_kie(conditions, *, four_params: bool, fixed_barriers=None):
        default_rec, default_pcet = fixed_barriers or (ea_rec, ea_pcet)

        def model(values: np.ndarray) -> np.ndarray:
            k_rec, k_pcet = float(values[0]), float(values[1])
            barrier_rec = float(values[2]) if four_params else default_rec
            barrier_pcet = float(values[3]) if four_params else default_pcet
            pieces = []
            for temperature, solvent_scale in conditions:
                rates = replace(
                    config.rates,
                    k_rec=k_rec * arrhenius(barrier_rec, temperature),
                    k_PCET=k_pcet
                    * solvent_scale
                    * arrhenius(barrier_pcet, temperature),
                )
                pieces.append(weighted_observable(replace(config, rates=rates), times))
            return np.concatenate(pieces)

        return model

    def model_unknown_kie(conditions):
        def model(values: np.ndarray) -> np.ndarray:
            k_rec, k_pcet, barrier_rec, barrier_pcet, kie = (float(v) for v in values)
            pieces = []
            for temperature, solvent in conditions:
                scale = 1.0 if solvent == "H" else 1.0 / kie
                rates = replace(
                    config.rates,
                    k_rec=k_rec * arrhenius(barrier_rec, temperature),
                    k_PCET=k_pcet * scale * arrhenius(barrier_pcet, temperature),
                )
                pieces.append(weighted_observable(replace(config, rates=rates), times))
            return np.concatenate(pieces)

        return model

    def report(model, parameters, names) -> dict[str, Any]:
        result = analyze_model(
            model, np.asarray(parameters, dtype=float), names, log_space=True
        )
        null = np.asarray(result.degenerate_directions).reshape(-1, len(names))
        reach = np.linalg.norm(null, axis=0)
        return {
            "rank": int(result.rank),
            "n_parameters": len(names),
            "identifiable_parameters": [
                name for name, value in zip(names, reach) if value < 1e-6
            ],
            "singular_value_ratios": [float(x) for x in result.singular_value_ratios],
        }

    rates = (1.0e6, 1.0e6)
    names_two = ("k_rec", "k_PCET")
    names_four = names_two + ("Ea_rec", "Ea_PCET")
    names_five = names_four + ("KIE",)
    base_four = (1.0e6, 1.0e6, ea_rec, ea_pcet)
    base_five = base_four + (float(isotope_factor),)

    designs: dict[str, dict[str, Any]] = {}
    for n_temp in (1, 2, 3):
        designs[f"{n_temp}T_known_barriers"] = report(
            model_known_kie([(t, 1.0) for t in temperatures[:n_temp]], four_params=False),
            rates,
            names_two,
        )
    designs["2T_equal_barriers"] = report(
        model_known_kie(
            [(t, 1.0) for t in temperatures[:2]],
            four_params=False,
            fixed_barriers=(0.25, 0.25),
        ),
        rates,
        names_two,
    )
    for n_temp in (2, 3):
        designs[f"{n_temp}T_unknown_barriers"] = report(
            model_known_kie([(t, 1.0) for t in temperatures[:n_temp]], four_params=True),
            base_four,
            names_four,
        )
    for n_temp in (1, 2, 3):
        conditions = [(t, 1.0) for t in temperatures[:n_temp]]
        conditions += [(t, 1.0 / float(isotope_factor)) for t in temperatures[:n_temp]]
        designs[f"{n_temp}T_x_H2O_D2O_known_KIE"] = report(
            model_known_kie(conditions, four_params=True), base_four, names_four
        )
    conditions = [(t, "H") for t in temperatures[:3]] + [(t, "D") for t in temperatures[:3]]
    designs["3T_x_H2O_D2O_unknown_KIE"] = report(
        model_unknown_kie(conditions), base_five, names_five
    )

    recommendation = "3T_x_H2O_D2O_unknown_KIE"
    if designs[recommendation]["rank"] < designs[recommendation]["n_parameters"]:
        recommendation = "3T_x_H2O_D2O_known_KIE"
    return {
        "target": "kie_3t",
        "title": "Temperature x D2O/H2O KIE Protocol for the H2 Kinetic Degeneracy",
        "reference_temperature_K": reference,
        "temperatures_K": list(temperatures),
        "activation_ev": {"Ea_rec": ea_rec, "Ea_PCET": ea_pcet},
        "isotope_factor": float(isotope_factor),
        "RP_E_observable_weight": 0.0,
        "observable": f"weighted (C + D + Dprime) trace, 0-{window_s:.1e} s, {n_time_points} samples",
        "designs": designs,
        "recommended_design": recommendation,
    }


def _format_protocol_sheet(sheet: dict[str, Any]) -> str:
    lines = [
        f"=== Lab Protocol Sheet: {sheet['title']} ===",
        f"Assumed detector SNR: {sheet['snr']:.1f}  (noise_std = {sheet['noise_std']:.4g})",
    ]
    if sheet["target"] == "pcet":
        lines.append(f"Rank: {sheet['rank']}/{len(sheet['parameters'])}")
        lines.append("Recommended multi-decade gate windows [t_start, t_end] (s):")
        for idx, (t0, t1) in enumerate(sheet["gate_windows_s"], start=1):
            lines.append(f"  Gate {idx}: [{t0:.3e}, {t1:.3e}]")
        lines.append("Expected 1-sigma relative CRLBs:")
        for name, val in zip(sheet["parameters"], sheet["expected_1sigma_rel_crlb"]):
            lines.append(f"  {name:>10}: +/-{100.0 * val:.1f}%")
        lines.append(f"Minimum SNR for <=20% uncertainty on all rates: {sheet['min_snr_for_20pct_all']:.1f}")
    elif sheet["target"] == "hybrid":
        lines.append(f"Rank: {sheet['rank']}/{len(sheet['parameters'])}")
        lines.append(f"Recommended applied fields (mT): {[round(x, 2) for x in sheet['applied_fields_mT']]}")
        lines.append(f"3-sigma M5-vs-M3 separation repeats: {sheet['repeats_for_3sigma']:.3f}  (min SNR = {sheet['min_snr_for_3sigma']:.1f})")
        for name, val in zip(sheet["parameters"], sheet["expected_1sigma_rel_crlb"]):
            lines.append(f"  {name:>10}: +/-{100.0 * val:.1f}%")
    else:
        lines.append(f"Two-field ODMR settings (mT): {[round(x, 1) for x in sheet['odmr_fields_mT']]}  (rank {sheet['odmr_rank']}/2)")
        lines.append(f"MFE field settings (mT)     : {[round(x, 1) for x in sheet['mfe_fields_mT']]}  (rank {sheet['mfe_rank']}/3)")
        lines.append("Expected 1-sigma relative CRLBs (MFE):")
        for name, val in zip(sheet["mfe_parameters"], sheet["expected_1sigma_rel_crlb"]):
            lines.append(f"  {name:>10}: +/-{100.0 * val:.1f}%")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cry4a-design",
        description="Print or export an optimal Lab Protocol Sheet for Cry4a or flavoprotein sensors.",
    )
    parser.add_argument(
        "--target",
        choices=("pcet", "hybrid", "flavoprotein"),
        required=True,
    )
    parser.add_argument("--snr", type=float, default=200.0)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args(argv)

    sheet = build_protocol_sheet(args.target, snr=args.snr)
    rendered = json.dumps(sheet, indent=2) if args.format == "json" else _format_protocol_sheet(sheet)
    print(rendered)
    if args.output is not None:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
