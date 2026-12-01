"""Comprehensive tests for v0.3 multi-nucleus spin, OED, likelihood, provenance, and reproduction."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import pytest

from cry4a.design import (
    design_flavoprotein_protocol,
    design_hybrid_discrimination_protocol,
    design_pcet_multidecade_protocol,
    gate_average_over_window,
)
from cry4a.hybrid import HybridAmplification, angular_grid_gaussian, b0_grid_lognormal
from cry4a.likelihood import nested_effect_size_audit, profile_likelihood
from cry4a.mechanisms import build_mechanism, sync_pair_rates
from cry4a.observables import (
    compass_contrast_vs_applied_field,
    coupled_observable,
    ensemble_compass_contrast_vs_applied_field,
)
from cry4a.provenance import MeasurementKind, load_provenance_manifest
from cry4a.reproduce import run_reproduction
from cry4a.spin import (
    B_EARTH,
    HyperfineCoupling,
    RadicalPair,
    build_hamiltonian,
    build_sparse_hamiltonian,
    pair_operators,
    schulten_wolynes_probability,
    schulten_wolynes_yield,
    singlet_yield,
    sparse_pair_operators,
    sse_singlet_yield,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_hygiene_readme_and_archive_cleanup() -> None:
    assert (REPO_ROOT / "docs" / "archive").is_dir()
    assert not (REPO_ROOT / "Kimi_Agent_Blueprint Verification Review").exists()

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    idx3 = readme.index("### 3.")
    idx4 = readme.index("### 4.")
    idx5 = readme.index("### 5.")
    assert idx3 < idx4 < idx5
    assert "To be determined before publication" not in readme
    assert "12. Ritz" in readme


def test_sync_pair_rates_propagates_kinetic_rates_into_coupled_observable() -> None:
    base = build_mechanism("M3")
    fast_d = replace(base, rates=replace(base.rates, k_rec=5.0e6))
    synced = sync_pair_rates(fast_d)
    assert synced.pair_of(synced.states[1]).k_singlet == 5.0e6

    times = np.linspace(0.0, 1.0e-6, 21)
    fields = (0.0, 1.0e-3)
    c_base = coupled_observable(base, times, fields, sync_rates=True)
    c_fast = coupled_observable(fast_d, times, fields, sync_rates=True)
    assert np.max(np.abs(c_fast - c_base)) > 1e-2


def test_sse_matches_exact_liouville_on_three_nuclei() -> None:
    pair3 = RadicalPair(
        name="3-nuc",
        k_singlet=1.0e6,
        k_triplet=1.0e6,
        hyperfine=(
            HyperfineCoupling(0, np.diag([0.2, 0.2, 1.0]) * 8.8e7, spin=0.5),
            HyperfineCoupling(0, np.diag([0.5, 0.5, 0.5]) * 4.0e7, spin=0.5),
            HyperfineCoupling(1, np.diag([0.3, 0.3, 0.9]) * 6.0e7, spin=0.5),
        ),
    )
    ops3 = pair_operators(pair3.nuclear_spins)
    exact = singlet_yield(
        build_hamiltonian(pair3, ops3, 1.0e-3),
        ops3,
        pair3.k_singlet,
        pair3.k_triplet,
    )
    sse = sse_singlet_yield(pair3, 1.0e-3, n_trajectories=1024, seed=0)
    assert abs(sse - exact) < 1.0e-3


def test_twelve_nucleus_schulten_wolynes_and_sparse_hilbert_construction() -> None:
    couplings12 = tuple(
        HyperfineCoupling(
            0 if k < 6 else 1,
            np.diag([0.2, 0.2, 1.0]) * (8.8e7 / (1.0 + 0.3 * k)),
            spin=0.5,
        )
        for k in range(12)
    )
    pair12 = RadicalPair(
        name="FAD-TrpH-12nuc",
        k_singlet=1.0e6,
        k_triplet=1.0e6,
        hyperfine=couplings12,
    )

    ops12 = sparse_pair_operators(pair12.nuclear_spins)
    assert ops12.dimension == 4 * (2**12)
    h12 = build_sparse_hamiltonian(pair12, ops12, B_EARTH)
    assert h12.shape == (ops12.dimension, ops12.dimension)

    t0 = time.perf_counter()
    y_a = schulten_wolynes_yield(pair12, B_EARTH, n_samples=2000, seed=7)
    elapsed = time.perf_counter() - t0
    y_b = schulten_wolynes_yield(pair12, B_EARTH, n_samples=2000, seed=7)
    assert y_a == y_b
    assert 0.0 <= y_a <= 1.0
    assert elapsed < 1.0

    traj = schulten_wolynes_probability(
        pair12, B_EARTH, np.linspace(0.0, 1.0e-6, 11), n_samples=200, seed=7
    )
    assert traj.shape == (11,)
    assert traj[0] == pytest.approx(1.0, abs=1e-12)


def test_angular_disorder_and_joint_oed_protocols() -> None:
    ang0, w0 = angular_grid_gaussian(0.0)
    assert ang0 == pytest.approx([0.0])
    assert w0 == pytest.approx([1.0])

    m5 = build_mechanism("M5", r_std=3.0e7)
    b0_g, b0_w = b0_grid_lognormal(3.0e-3, 0.20, n_points=11)
    th_g, th_w = angular_grid_gaussian(0.25, n_points=5)
    fields = np.linspace(1.0e-3, 10.0e-3, 10)
    c_no_tilt = ensemble_compass_contrast_vs_applied_field(m5, fields, b0_g, b0_w)
    c_tilt = ensemble_compass_contrast_vs_applied_field(
        m5, fields, b0_g, b0_w, theta_offsets_rad=th_g, theta_weights=th_w
    )
    assert np.max(np.abs(c_tilt)) <= np.max(np.abs(c_no_tilt)) + 1e-12

    pcet_oed = design_pcet_multidecade_protocol()
    assert pcet_oed.fisher_report.rank == 3
    assert np.all(np.isfinite(pcet_oed.fisher_report.cramer_rao_std))

    hybrid_oed, hybrid_audit = design_hybrid_discrimination_protocol()
    assert hybrid_oed.fisher_report.rank == 2
    assert hybrid_audit.is_distinguishable

    odmr_oed, mfe_oed = design_flavoprotein_protocol()
    assert odmr_oed.fisher_report.rank == 2
    assert mfe_oed.fisher_report.rank == 3


def test_provenance_manifest_loads_and_separates_raw_and_fitted() -> None:
    manifests = load_provenance_manifest()
    assert set(manifests) == {MeasurementKind.RAW, MeasurementKind.FITTED}
    assert len(manifests[MeasurementKind.RAW].records) == 8
    assert len(manifests[MeasurementKind.FITTED].records) == 3


def test_profile_likelihood_and_nested_audit_distinguish_structural_vs_identifiable() -> None:
    windows = ((0.0, 4.0e-7), (4.0e-7, 1.0e-6), (1.0e-6, 2.0e-6))
    baseline = np.array([1.0e6, 1.0e6], dtype=float)
    grid = np.geomspace(1.0e5, 1.9e6, 9)

    for vis, expected_identifiable in ((0.0, False), (0.20, True)):
        cfg = build_mechanism("M4")
        cfg = replace(cfg, observable_weights=replace(cfg.observable_weights, E=vis))

        def forward(vals: np.ndarray, base=cfg) -> np.ndarray:
            upd = replace(
                base,
                rates=replace(base.rates, k_rec=float(vals[0]), k_PCET=float(vals[1])),
            )
            return np.array(
                [gate_average_over_window(upd, t0, t1) for t0, t1 in windows],
                dtype=float,
            )

        prof = profile_likelihood(
            forward,
            forward(baseline),
            noise_std=0.001,
            baseline=baseline,
            parameter_index=1,
            grid=grid,
            bounds=((1.0e4, 1.0e8), (1.0e4, 1.0e8)),
            parameter_name="k_PCET",
            log_space=True,
        )
        assert prof.is_practically_identifiable is expected_identifiable

    m3 = compass_contrast_vs_applied_field(build_mechanism("M3"), (2.0e-3, 3.0e-3))
    m5_zero = compass_contrast_vs_applied_field(
        build_mechanism("M5", amplification=HybridAmplification(b0_T=0.0)),
        (2.0e-3, 3.0e-3),
    )
    audit = nested_effect_size_audit(m3, m5_zero, noise_std=0.005)
    assert not audit.is_distinguishable
    assert np.isinf(audit.required_repeats)


def test_reproduce_pipeline_writes_summary_and_html(tmp_path: Path) -> None:
    summary = run_reproduction(output_dir=tmp_path)
    assert (tmp_path / "v03_summary.json").is_file()
    assert (tmp_path / "v03_report.html").is_file()
    assert summary["pcet_multidecade_oed"]["rank"] == 3
    assert summary["flavoprotein_oed"]["mfe_rank"] == 3
    assert summary["profile_likelihood_audit"]["invisible_E"]["practically_identifiable"] is False
    assert summary["profile_likelihood_audit"]["visible_E_20pct"]["practically_identifiable"] is True
