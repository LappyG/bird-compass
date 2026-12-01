"""Single-command reproducible pipeline (`python -m cry4a.reproduce`).

Regenerates optimal experimental-design protocols, multi-nucleus SW/SSE
benchmarks, profile-likelihood non-local audits, provenance verification, and
optional RadicalPy cross-validation without manual steps.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from cry4a import __version__
from cry4a.boed import (
    adjoint_singlet_yield_gradient,
    boed_optimize_flavoprotein_fields,
    boed_optimize_pcet_gates,
)
from cry4a.coherent import coherent_hopping_kinetics
from cry4a.datasets import analyze_xu2021_real_data
from cry4a.design import (
    design_flavoprotein_protocol,
    design_hybrid_discrimination_protocol,
    design_pcet_multidecade_protocol,
    gate_average_over_window,
)
from cry4a.inference import bayes_factor_nested, run_mcmc_posterior
from cry4a.likelihood import profile_likelihood
from cry4a.mechanisms import build_mechanism
from cry4a.provenance import load_provenance_manifest
from cry4a.resonance import resonance_jacobian
from cry4a.spin import (
    B_EARTH,
    GAMMA_E,
    HyperfineCoupling,
    RadicalPair,
    build_hamiltonian,
    pair_operators,
    schulten_wolynes_yield,
    singlet_yield,
    sse_singlet_yield,
)
from cry4a.structural import analyze_fisher


def _run_multi_nucleus_benchmark() -> dict[str, Any]:
    pair2 = RadicalPair(
        name="2-nuc-bench",
        k_singlet=1.0e6,
        k_triplet=2.0e6,
        r_std=3.0e7,
        hyperfine=(
            HyperfineCoupling(0, np.diag([0.2, 0.2, 1.0]) * 8.8e7, spin=0.5),
            HyperfineCoupling(1, np.diag([0.3, 0.3, 0.9]) * 6.0e7, spin=0.5),
        ),
    )
    ops2 = pair_operators(pair2.nuclear_spins)
    exact2 = singlet_yield(
        build_hamiltonian(pair2, ops2, B_EARTH),
        ops2,
        pair2.k_singlet,
        pair2.k_triplet,
        pair2.r_std,
    )
    t0 = time.perf_counter()
    sse2 = sse_singlet_yield(pair2, B_EARTH, n_trajectories=2048, seed=0, n_time_steps=201)
    t_sse2 = time.perf_counter() - t0

    couplings12 = tuple(
        HyperfineCoupling(
            0 if k < 6 else 1,
            np.diag([0.2, 0.2, 1.0]) * (8.8e7 / (1.0 + 0.3 * k)),
            spin=0.5,
        )
        for k in range(12)
    )
    pair12 = RadicalPair(
        name="FAD-TrpH-12nuc", k_singlet=1.0e6, k_triplet=1.0e6, hyperfine=couplings12
    )
    t1 = time.perf_counter()
    sw12 = schulten_wolynes_yield(pair12, B_EARTH, n_samples=2000, seed=0)
    t_sw12 = time.perf_counter() - t1

    return {
        "two_nucleus_exact_yield": exact2,
        "two_nucleus_sse_2048_yield": sse2,
        "two_nucleus_abs_error": abs(sse2 - exact2),
        "two_nucleus_sse_seconds": t_sse2,
        "twelve_nucleus_sw_2000_yield": sw12,
        "twelve_nucleus_sw_seconds": t_sw12,
    }


def _run_profile_audit() -> dict[str, Any]:
    windows = ((0.0, 4.0e-7), (4.0e-7, 1.0e-6), (1.0e-6, 2.0e-6))
    names = ("k_rec", "k_PCET")
    baseline = np.array([1.0e6, 1.0e6], dtype=float)
    # Stay strictly within [1e5, 1.9e6] so k_rec = 2e6 - k_PCET remains feasible.
    grid = np.geomspace(1.0e5, 1.9e6, 11)

    results = {}
    for label, vis in (("invisible_E", 0.0), ("visible_E_20pct", 0.20)):
        cfg = build_mechanism("M4")
        cfg = replace(cfg, observable_weights=replace(cfg.observable_weights, E=vis))

        def forward(values: np.ndarray, base_cfg=cfg) -> np.ndarray:
            updated = replace(
                base_cfg,
                rates=replace(
                    base_cfg.rates,
                    k_rec=float(values[0]),
                    k_PCET=float(values[1]),
                ),
            )
            return np.array(
                [gate_average_over_window(updated, t0, t1) for t0, t1 in windows],
                dtype=float,
            )

        data = forward(baseline)
        rep = profile_likelihood(
            forward,
            data,
            noise_std=0.001,
            baseline=baseline,
            parameter_index=1,
            grid=grid,
            bounds=((1.0e4, 1.0e8), (1.0e4, 1.0e8)),
            parameter_name=names[1],
            log_space=True,
        )
        results[label] = {
            "practically_identifiable": rep.is_practically_identifiable,
            "max_delta_chi2": float(np.max(rep.delta_chi2)),
            "confidence_interval": [float(x) for x in rep.confidence_interval],
        }
    return results


def _optional_radicalpy_check() -> dict[str, Any]:
    try:
        import radicalpy as rp  # type: ignore[import-not-found]
        from radicalpy.simulation import State as RpState  # type: ignore[import-not-found]
    except ImportError:
        return {"status": "skipped", "reason": "radicalpy not installed"}

    flavin = rp.simulation.Molecule.fromdb("flavin_anion", ["N5"])
    trp = rp.simulation.Molecule.fromdb("tryptophan_cation", [])
    sim = rp.simulation.LiouvilleSimulation([flavin, trp])
    k = 1.0e6
    times = np.linspace(0.0, 12.0e-6, 1201)
    res = rp.experiments.mary(
        sim,
        init_state=RpState.SINGLET,
        obs_state=RpState.SINGLET,
        time=times,
        B=np.array([0.0, 0.05]),
        D=0.0,
        J=0.0,
        kinetics=[
            rp.kinetics.Haberkorn(k, RpState.SINGLET),
            rp.kinetics.Haberkorn(k, RpState.TRIPLET),
        ],
    )
    phi_rp = [float(res["product_yields"][0, -1]), float(res["product_yields"][1, -1])]

    hfc_rad_s = float(flavin.nuclei[0].hfc.isotropic) * 1e-3 * GAMMA_E
    pair = RadicalPair(
        name="rp-crossval",
        k_singlet=k,
        k_triplet=k,
        hyperfine=(HyperfineCoupling(0, np.eye(3) * hfc_rad_s, spin=1.0),),
    )
    ops = pair_operators(pair.nuclear_spins)
    phi_cry4a = [
        float(singlet_yield(build_hamiltonian(pair, ops, b), ops, k, k))
        for b in (0.0, 50e-6)
    ]
    max_diff = float(np.max(np.abs(np.asarray(phi_rp) - np.asarray(phi_cry4a))))
    return {
        "status": "verified",
        "radicalpy_version": getattr(rp, "__version__", "unknown"),
        "phi_s_0_50uT_radicalpy": phi_rp,
        "phi_s_0_50uT_cry4a": phi_cry4a,
        "max_abs_diff": max_diff,
    }


def _run_solver_scaling_bench() -> dict[str, float]:
    """Wall-clock timing across Exact Dense, Sparse, Coherent Hopping, SSE, and SW."""
    pair1 = RadicalPair(
        name="1-nuc",
        k_singlet=1.0e6,
        k_triplet=1.0e6,
        hyperfine=(HyperfineCoupling(0, np.diag([0.2, 0.2, 1.0]) * 8.8e7),),
    )
    ops1 = pair_operators(pair1.nuclear_spins)
    h1 = build_hamiltonian(pair1, ops1, B_EARTH)

    t0 = time.perf_counter()
    singlet_yield(h1, ops1, 1.0e6, 1.0e6, sparse=False)
    t_dense = time.perf_counter() - t0

    t0 = time.perf_counter()
    singlet_yield(h1, ops1, 1.0e6, 1.0e6, sparse=True)
    t_sparse = time.perf_counter() - t0

    m3 = build_mechanism("M3")
    t_grid = np.linspace(0.0, 2.0e-6, 41)
    t0 = time.perf_counter()
    coherent_hopping_kinetics(m3, t_grid)
    t_coherent = time.perf_counter() - t0

    t0 = time.perf_counter()
    sse_singlet_yield(pair1, B_EARTH, n_trajectories=256, seed=0, n_time_steps=101)
    t_sse = time.perf_counter() - t0

    t0 = time.perf_counter()
    schulten_wolynes_yield(pair1, B_EARTH, n_samples=2000, seed=0)
    t_sw = time.perf_counter() - t0

    return {
        "dense_1nuc_s": t_dense,
        "sparse_1nuc_s": t_sparse,
        "coherent_m3_1nuc_s": t_coherent,
        "sse_1nuc_256_s": t_sse,
        "sw_1nuc_2000_s": t_sw,
    }


def _run_relaxation_identifiability() -> dict[str, Any]:
    """Check whether (r_std, r_t1, r_t2) are identifiable from a field sweep."""
    pair = RadicalPair(
        name="relax-check",
        k_singlet=1.0e6,
        k_triplet=1.0e6,
        r_std=3.0e7,
        r_t1=2.0e6,
        r_t2=5.0e6,
        hyperfine=(HyperfineCoupling(0, np.diag([0.2, 0.2, 1.0]) * 8.8e7),),
    )
    ops = pair_operators(pair.nuclear_spins)
    names = ("r_std", "r_t1", "r_t2")
    fields = (0.0, 50e-6, 500e-6, 2.0e-3, 10.0e-3, 50.0e-3)
    jac = np.vstack(
        [
            adjoint_singlet_yield_gradient(
                pair, ops, float(f), names, (0.3, 0.4, 0.86), log_space=True
            )[1]
            for f in fields
        ]
    )
    rep = analyze_fisher(jac, names, noise_std=0.002)
    return {
        "rank": rep.rank,
        "condition_number": float(rep.condition_number),
        "crlb_log_std": [float(x) for x in rep.cramer_rao_std],
    }


def _run_mcmc_and_bayes_audit() -> dict[str, Any]:
    """Synthetic-twin MCMC posteriors and nested Bayes-factor checks."""
    # 1. MagLOV synthetic twin (21.6 mT single-field vs two-field 10+50 mT)
    rng = np.random.default_rng(0)
    true_odmr = np.array([2.0028, 0.0])
    sigma_hz = 1.0e5

    obs_1f = resonance_jacobian(true_odmr, (21.6e-3,)) + rng.normal(0.0, sigma_hz, size=1)
    post_1f = run_mcmc_posterior(
        lambda p: resonance_jacobian(p, (21.6e-3,)),
        obs_1f,
        sigma_hz,
        prior_mean=[2.0028, 0.0],
        prior_std=[0.005, 5e-4],
        parameter_names=("g", "field_offset"),
        n_steps=800,
        burn_in=200,
        seed=0,
    )

    obs_2f = resonance_jacobian(true_odmr, (10e-3, 50e-3)) + rng.normal(
        0.0, sigma_hz, size=2
    )
    post_2f = run_mcmc_posterior(
        lambda p: resonance_jacobian(p, (10e-3, 50e-3)),
        obs_2f,
        sigma_hz,
        prior_mean=[2.0028, 0.0],
        prior_std=[0.005, 5e-4],
        parameter_names=("g", "field_offset"),
        n_steps=800,
        burn_in=200,
        seed=1,
    )

    # 2. Nested Bayes factors: M1 vs M3-like small effect & M4 PCET at 20% visibility
    windows = ((2e-7, 1e-6), (4e-6, 2e-5), (1e-4, 1e-3), (1e-3, 1e-2))
    m4_null = replace(
        build_mechanism("M4"),
        rates=replace(build_mechanism("M4").rates, k_PCET=0.0, k_rec=2.0e6),
        observable_weights=replace(build_mechanism("M4").observable_weights, E=0.20),
    )
    m4_alt = replace(
        build_mechanism("M4"),
        observable_weights=replace(build_mechanism("M4").observable_weights, E=0.20),
    )
    y_null = np.array([gate_average_over_window(m4_null, t0, t1) for t0, t1 in windows])
    y_alt = np.array([gate_average_over_window(m4_alt, t0, t1) for t0, t1 in windows])
    data_alt = y_alt + rng.normal(0.0, 0.005, size=len(windows))
    bf_pcet = bayes_factor_nested(y_null, y_alt, data_alt, noise_std=0.005, extra_params=1)

    return {
        "maglov_single_field_posterior_std": post_1f.posterior_std.tolist(),
        "maglov_two_field_posterior_std": post_2f.posterior_std.tolist(),
        "pcet_20pct_log_bf10": bf_pcet.log_bayes_factor_10,
        "pcet_20pct_verdict": bf_pcet.verdict,
    }


def _render_html_report(summary: dict[str, Any]) -> str:
    pcet = summary["pcet_multidecade_oed"]
    boed = summary["continuous_boed"]
    hyb = summary["hybrid_compass_oed"]
    flavo = summary["flavoprotein_oed"]
    bench = summary["multi_nucleus_benchmark"]
    scale = summary["solver_scaling"]
    relax = summary["relaxation_identifiability"]
    mcmc = summary["bayesian_mcmc_audit"]
    prof = summary["profile_likelihood_audit"]

    windows_html = "".join(
        f"<tr><td class='mono'>[{w[0]:.2e}, {w[1]:.2e}]</td></tr>"
        for w in pcet["selected_windows_s"]
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>cry4a v1.0 Identifiability &amp; Experimental Design Atlas</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 1080px; padding: 0 1rem; color: #111827; background: #ffffff; line-height: 1.5; }}
  h1, h2 {{ text-wrap: balance; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem; margin: 1.25rem 0; }}
  .card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 1rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.875rem; font-variant-numeric: tabular-nums; }}
  th, td {{ text-align: left; padding: 0.4rem 0.5rem; border-bottom: 1px solid #e5e7eb; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, monospace; font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
  <h1>bird-compass (cry4a) v1.0 Identifiability &amp; Experimental Design Atlas</h1>
  <p class="mono">Total runtime: {summary["total_runtime_seconds"]:.2f} s · Provenance records: {summary["provenance_counts"]} · RadicalPy: {summary["radicalpy"]["status"]}</p>
  <div class="grid">
    <section class="card">
      <h2>1. Luo (2026) Multi-Decade PCET: Discrete vs. Continuous BOED</h2>
      <p>Discrete OED Rank: <span class="mono">{pcet["rank"]}/3</span> · Log CRLBs: <span class="mono">{[round(x, 3) for x in pcet["crlb_log_std"]]}</span></p>
      <p>Continuous BOED EIG: <span class="mono">{boed["pcet_initial_eig"]:.2f} &rarr; {boed["pcet_optimal_eig"]:.2f} nats</span> · Posterior CRLBs: <span class="mono">{[round(x, 3) for x in boed["pcet_mean_crlb_log_std"]]}</span></p>
      <table><thead><tr><th>Discrete Selected Windows (s)</th></tr></thead><tbody>{windows_html}</tbody></table>
    </section>
    <section class="card">
      <h2>2. Hore (2026) M5 &amp; MagLOV/AsLOV2 Protocols</h2>
      <p>M5 Selected B<sub>app</sub> (mT): <span class="mono">{[round(x * 1e3, 2) for x in hyb["selected_fields_T"]]}</span> (&Delta;&chi;&sup2;/shot={hyb["delta_chi2_per_shot"]:.1f})</p>
      <p>ODMR Fields (mT): <span class="mono">{[round(x * 1e3, 1) for x in flavo["odmr_fields_T"]]}</span> (rank {flavo["odmr_rank"]}/2)</p>
      <p>Continuous Flavo BOED EIG: <span class="mono">{boed["flavoprotein_initial_eig"]:.2f} &rarr; {boed["flavoprotein_optimal_eig"]:.2f} nats</span></p>
    </section>
    <section class="card">
      <h2>3. Bayesian MCMC Posteriors, Bayes Factors &amp; Relaxation</h2>
      <p>MagLOV 1-field std (g, &Delta;B): <span class="mono">{[f"{x:.2e}" for x in mcmc["maglov_single_field_posterior_std"]]}</span></p>
      <p>MagLOV 2-field std (g, &Delta;B): <span class="mono">{[f"{x:.2e}" for x in mcmc["maglov_two_field_posterior_std"]]}</span></p>
      <p>PCET 20% Bayes Factor ln(BF<sub>10</sub>): <span class="mono">{mcmc["pcet_20pct_log_bf10"]:.1f}</span> ({mcmc["pcet_20pct_verdict"]})</p>
      <p>Relaxation (r<sub>STD</sub>, r<sub>T1</sub>, r<sub>T2</sub>): rank <span class="mono">{relax["rank"]}/3</span>, &kappa;=<span class="mono">{relax["condition_number"]:.1f}</span></p>
    </section>
    <section class="card">
      <h2>4. Solver Scaling &amp; Profile-Likelihood Audit</h2>
      <p>1-nuc timings (s): Dense=<span class="mono">{scale["dense_1nuc_s"]:.4f}</span>, Sparse=<span class="mono">{scale["sparse_1nuc_s"]:.4f}</span>, Coherent-M3=<span class="mono">{scale["coherent_m3_1nuc_s"]:.4f}</span>, SSE-256=<span class="mono">{scale["sse_1nuc_256_s"]:.3f}</span>, SW-2000=<span class="mono">{scale["sw_1nuc_2000_s"]:.4f}</span></p>
      <p>2-nuc SSE vs Exact err: <span class="mono">{bench["two_nucleus_abs_error"]:.2e}</span> · 12-nuc SW: <span class="mono">{bench["twelve_nucleus_sw_2000_yield"]:.4f}</span> ({bench["twelve_nucleus_sw_seconds"]:.3f} s)</p>
      <p>Profile k<sub>PCET</sub> (RP<sub>E</sub>=0%): identifiable=<span class="mono">{prof["invisible_E"]["practically_identifiable"]}</span>, max &Delta;&chi;&sup2;=<span class="mono">{prof["invisible_E"]["max_delta_chi2"]:.2e}</span></p>
      <p>Profile k<sub>PCET</sub> (RP<sub>E</sub>=20%): identifiable=<span class="mono">{prof["visible_E_20pct"]["practically_identifiable"]}</span>, max &Delta;&chi;&sup2;=<span class="mono">{prof["visible_E_20pct"]["max_delta_chi2"]:.1f}</span></p>
    </section>
  </div>
</body>
</html>
"""


def run_reproduction(output_dir: str | Path | None = None) -> dict[str, Any]:
    """Execute the full v1.0 reproducible Atlas & experimental-design suite."""
    t_start = time.perf_counter()

    manifests = load_provenance_manifest()
    pcet_oed = design_pcet_multidecade_protocol()
    hybrid_oed, hybrid_audit = design_hybrid_discrimination_protocol()
    odmr_oed, mfe_oed = design_flavoprotein_protocol()
    pcet_boed = boed_optimize_pcet_gates(n_gates=4, n_prior=3, maxiter=12)
    flavo_boed = boed_optimize_flavoprotein_fields(n_fields=3, n_prior=3, maxiter=12)
    spin_bench = _run_multi_nucleus_benchmark()
    solver_scaling = _run_solver_scaling_bench()
    relax_id = _run_relaxation_identifiability()
    mcmc_audit = _run_mcmc_and_bayes_audit()
    xu_real = {
        key: {
            "fisher_rank": audit.fisher_report.rank,
            "profile_b_half_identifiable": audit.profile_b_half.is_practically_identifiable,
            "profile_b_half_ci_mT": [float(x) for x in audit.profile_b_half.confidence_interval],
            "mcmc_b_half_mean_std_mT": [
                float(audit.mcmc_posterior.posterior_mean[1]),
                float(audit.mcmc_posterior.posterior_std[1]),
            ],
        }
        for key, audit in (
            (k, analyze_xu2021_real_data(k))
            for k in ("Fig2ab:ErCry4_WT_pH7", "Fig2ab:ErCry4_WT_pH8", "Fig2ab:ErCry4_WDF_pH7")
        )
    }
    profile_audit = _run_profile_audit()
    radicalpy_status = _optional_radicalpy_check()

    summary: dict[str, Any] = {
        "version": __version__,
        "provenance_counts": {k.value: len(m.records) for k, m in manifests.items()},
        "pcet_multidecade_oed": {
            "selected_windows_s": [list(w) for w in pcet_oed.selected_candidates],
            "rank": pcet_oed.fisher_report.rank,
            "crlb_log_std": pcet_oed.fisher_report.cramer_rao_std.tolist(),
        },
        "continuous_boed": {
            "pcet_initial_eig": pcet_boed.initial_eig,
            "pcet_optimal_eig": pcet_boed.expected_information_gain,
            "pcet_mean_crlb_log_std": pcet_boed.mean_cramer_rao_std.tolist(),
            "flavoprotein_initial_eig": flavo_boed.initial_eig,
            "flavoprotein_optimal_eig": flavo_boed.expected_information_gain,
            "flavoprotein_optimal_fields_T": flavo_boed.optimal_controls.tolist(),
        },
        "hybrid_compass_oed": {
            "selected_fields_T": [float(f) for f in hybrid_oed.selected_candidates],
            "rank": hybrid_oed.fisher_report.rank,
            "delta_chi2_per_shot": hybrid_audit.delta_chi2_per_shot,
            "repeats_for_3sigma": hybrid_audit.required_repeats,
        },
        "flavoprotein_oed": {
            "odmr_fields_T": [float(f) for f in odmr_oed.selected_candidates],
            "odmr_rank": odmr_oed.fisher_report.rank,
            "mfe_fields_T": [float(f) for f in mfe_oed.selected_candidates],
            "mfe_rank": mfe_oed.fisher_report.rank,
            "mfe_crlb_log_std": mfe_oed.fisher_report.cramer_rao_std.tolist(),
        },
        "relaxation_identifiability": relax_id,
        "bayesian_mcmc_audit": mcmc_audit,
        "xu2021_real_data_audit": xu_real,
        "multi_nucleus_benchmark": spin_bench,
        "solver_scaling": solver_scaling,
        "profile_likelihood_audit": profile_audit,
        "radicalpy": radicalpy_status,
        "total_runtime_seconds": time.perf_counter() - t_start,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        html = _render_html_report(summary)
        for prefix in ("v03", "v10"):
            (out_path / f"{prefix}_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            (out_path / f"{prefix}_report.html").write_text(html, encoding="utf-8")

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cry4a.reproduce",
        description="Reproduce v0.3 benchmarks, OED protocols, and likelihood audits.",
    )
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args(argv)
    summary = run_reproduction(output_dir=args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
