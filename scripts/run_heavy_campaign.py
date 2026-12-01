#!/usr/bin/env python3
"""Checkpointed, resumable multi-hour compute campaign for cry4a v1.0.1+.

Executes four compute-intensive benchmark studies with incremental `.npz`/`.json`
checkpoints after every sub-task so interrupted runs resume cleanly:
  1. Quantum-exact SSE vs. semiclassical Schulten-Wolynes breakdown (1-10 nuclei).
  2. High-resolution 25x25x10 M5 hybrid-compass phase diagram (N >= 3 nuclei).
  3. Global 1,000+ Halton identifiability sweep & continuous BOED Pareto frontier.
  4. Four-chain MCMC & profile-likelihood audit on Xu (2021) field sweeps.

Usage:
  PYTHONPATH=src python3 scripts/run_heavy_campaign.py --smoke
  PYTHONPATH=src python3 scripts/run_heavy_campaign.py --output-dir results/heavy_campaign
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np

from cry4a.boed import (
    adjoint_singlet_yield_gradient,
    boed_optimize,
    kinetic_gate_jacobian,
)
from cry4a.datasets import (
    _fit_lorentzian_mary_mle,
    _lorentzian_mary_model,
    load_xu2021_datasets,
)
from cry4a.design import gate_average_over_window
from cry4a.gpu import (
    GPUPrecision,
    build_gpu_sse_propagator,
    cuda_available,
    empty_cuda_cache,
    gpu_batched_singlet_yields_for_vectors,
    gpu_sse_singlet_probability_from_propagator,
)

_MP_SPAWN = multiprocessing.get_context("spawn")
from cry4a.hybrid import angular_grid_gaussian, b0_grid_lognormal, local_field_vector
from cry4a.inference import run_mcmc_posterior
from cry4a.likelihood import profile_likelihood
from cry4a.mechanisms import build_mechanism
from cry4a.observables import rms_sharpness
from cry4a.spin import (
    B_EARTH,
    HyperfineCoupling,
    RadicalPair,
    build_hamiltonian,
    pair_operators,
    schulten_wolynes_yield,
    singlet_yield,
    sse_singlet_yield,
    uniform_step,
)
from cry4a.structural import global_identifiability_sweep


def _save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def _build_realistic_pair(n_nuclei: int, r_std: float) -> RadicalPair:
    couplings = tuple(
        HyperfineCoupling(
            radical=k % 2,
            tensor=np.diag([0.2, 0.2, 1.0]) * (8.8e7 / (1.0 + 0.25 * k)),
            spin=0.5,
        )
        for k in range(n_nuclei)
    )
    return RadicalPair(
        name=f"FAD-TrpH-{n_nuclei}nuc",
        k_singlet=1.0e6,
        k_triplet=1.0e6,
        hyperfine=couplings,
        r_std=r_std,
    )


# ---------------------------------------------------------------------------
# Stage 1: Quantum SSE vs Semiclassical Schulten-Wolynes Breakdown
# ---------------------------------------------------------------------------


def _sse_chunk_worker(args: tuple[int, float, float, int, int]) -> tuple[int, float]:
    n_nuclei, field_T, r_std, n_traj, seed = args
    pair = _build_realistic_pair(n_nuclei, r_std)
    val = sse_singlet_yield(
        pair, field_T, n_trajectories=n_traj, seed=seed, n_time_steps=801
    )
    return seed, float(val)


def run_stage1_sw_vs_sse(
    ckpt_dir: Path,
    *,
    smoke: bool,
    workers: int,
    device: str = "cpu",
    gpu_precision: GPUPrecision = "fp64",
) -> dict[str, Any]:
    out_json = ckpt_dir / "stage1_summary.json"
    if out_json.is_file():
        print("[Stage 1] Loaded completed checkpoint.", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    n_list = (1, 2, 4) if smoke else (1, 2, 4, 6, 8, 10)
    fields = (50e-6, 3.0e-3) if smoke else (50e-6, 3.0e-3, 21.6e-3)
    r_stds = (0.0, 4.5e7)
    sw_samples = 256 if smoke else 16384

    if smoke:
        traj_plan = {1: (64, 64), 2: (64, 64), 4: (64, 64)}
    elif device == "cuda":
        traj_plan = {
            1: (16384, 4096),
            2: (16384, 4096),
            4: (16384, 2048),
            6: (8192, 1024),
            8: (4096, 1024),
            10: (2048, 512),
        }
    else:
        traj_plan = {
            1: (16384, 1024),
            2: (16384, 1024),
            4: (16384, 1024),
            6: (8192, 512),
            8: (4096, 256),
            10: (2048, 128),
        }

    records: list[dict[str, Any]] = []
    total_cases = len(n_list) * len(fields) * len(r_stds)
    case_idx = 0
    t_stage = time.perf_counter()

    for n_nuc in n_list:
        total_traj, chunk_sz = traj_plan[n_nuc]
        n_chunks = total_traj // chunk_sz
        for field_T in fields:
            for r_std in r_stds:
                case_idx += 1
                tag = f"n{n_nuc}_b{int(round(field_T * 1e6))}uT_r{int(r_std):.0e}"
                case_npz = ckpt_dir / f"stage1_{tag}.npz"
                if case_npz.is_file():
                    loaded = np.load(case_npz)
                    chunk_means = loaded["chunk_means"]
                    sw_yield = float(loaded["sw_yield"])
                    exact_yield = float(loaded["exact_yield"])
                else:
                    pair = _build_realistic_pair(n_nuc, r_std)
                    sw_yield = schulten_wolynes_yield(
                        pair, field_T, n_samples=sw_samples, seed=42
                    )
                    if n_nuc <= 4 and not (smoke and n_nuc > 2):
                        ops = pair_operators(pair.nuclear_spins)
                        exact_yield = singlet_yield(
                            build_hamiltonian(pair, ops, field_T),
                            ops,
                            pair.k_singlet,
                            pair.k_triplet,
                            r_std=r_std,
                            sparse=(n_nuc >= 4),
                        )
                    else:
                        exact_yield = float("nan")

                    # Check partial chunk file if interrupted mid-case (only reuse if chunk_sz matches)
                    part_npz = ckpt_dir / f"stage1_{tag}_partial.npz"
                    done_chunks: dict[int, float] = {}
                    if part_npz.is_file():
                        p_loaded = np.load(part_npz)
                        saved_csz = int(p_loaded["chunk_sz"]) if "chunk_sz" in p_loaded else -1
                        if saved_csz == chunk_sz:
                            for s_val, m_val in zip(p_loaded["seeds"], p_loaded["means"]):
                                done_chunks[int(s_val)] = float(m_val)

                    pending = [
                        (n_nuc, float(field_T), float(r_std), chunk_sz, 1000 + k)
                        for k in range(n_chunks)
                        if (1000 + k) not in done_chunks
                    ]
                    if pending:
                        if device == "cuda":
                            times = np.linspace(
                                0.0, 12.0 / min(pair.k_singlet, pair.k_triplet), 801
                            )
                            step = uniform_step(times)
                            trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
                            ops_gpu, u_gpu, substeps, jump_prob = build_gpu_sse_propagator(
                                pair,
                                float(field_T),
                                step,
                                device="cuda",
                                precision=gpu_precision,
                            )
                            for _, _, _, n_tr, s_val in pending:
                                probs = gpu_sse_singlet_probability_from_propagator(
                                    ops_gpu,
                                    u_gpu,
                                    substeps,
                                    jump_prob,
                                    times,
                                    n_trajectories=n_tr,
                                    seed=s_val,
                                    device="cuda",
                                    precision=gpu_precision,
                                )
                                done_chunks[s_val] = float(
                                    pair.k_singlet * trapezoid(probs, times)
                                )
                                _save_npz_atomic(
                                    part_npz,
                                    chunk_sz=np.array(chunk_sz),
                                    seeds=np.array(sorted(done_chunks)),
                                    means=np.array(
                                        [done_chunks[k] for k in sorted(done_chunks)]
                                    ),
                                )
                            del ops_gpu, u_gpu
                            empty_cuda_cache()
                        elif workers > 1 and len(pending) > 1:
                            with ProcessPoolExecutor(
                                max_workers=workers, mp_context=_MP_SPAWN
                            ) as pool:
                                futs = [pool.submit(_sse_chunk_worker, job) for job in pending]
                                for fut in as_completed(futs):
                                    s_val, m_val = fut.result()
                                    done_chunks[s_val] = m_val
                                    _save_npz_atomic(
                                        part_npz,
                                        chunk_sz=np.array(chunk_sz),
                                        seeds=np.array(sorted(done_chunks)),
                                        means=np.array(
                                            [done_chunks[k] for k in sorted(done_chunks)]
                                        ),
                                    )
                        else:
                            for job in pending:
                                s_val, m_val = _sse_chunk_worker(job)
                                done_chunks[s_val] = m_val
                                _save_npz_atomic(
                                    part_npz,
                                    chunk_sz=np.array(chunk_sz),
                                    seeds=np.array(sorted(done_chunks)),
                                    means=np.array(
                                        [done_chunks[k] for k in sorted(done_chunks)]
                                    ),
                                )

                    chunk_means = np.array(
                        [done_chunks[1000 + k] for k in range(n_chunks)], dtype=float
                    )
                    _save_npz_atomic(
                        case_npz,
                        chunk_means=chunk_means,
                        sw_yield=np.array(sw_yield),
                        exact_yield=np.array(exact_yield),
                    )
                    if part_npz.is_file():
                        part_npz.unlink()

                sse_mean = float(np.mean(chunk_means))
                mc_se = (
                    float(np.std(chunk_means, ddof=1) / np.sqrt(chunk_means.size))
                    if chunk_means.size > 1
                    else 0.0
                )
                ref = exact_yield if np.isfinite(exact_yield) else sse_mean
                sw_bias = float(sw_yield - ref)
                # Trajectories needed for MC SE < 1e-3: N_req = total_traj * (mc_se / 1e-3)^2
                n_req_1e3 = (
                    float(total_traj * (mc_se / 1.0e-3) ** 2) if mc_se > 0.0 else float(total_traj)
                )

                elapsed = time.perf_counter() - t_stage
                eta = elapsed * (total_cases - case_idx) / max(case_idx, 1)
                print(
                    f"[Stage 1 {case_idx}/{total_cases}] {tag}: exact={exact_yield:.5f} "
                    f"sse={sse_mean:.5f}±{mc_se:.2e} sw={sw_yield:.5f} (bias={sw_bias:+.4f}) "
                    f"[elapsed={elapsed:.1f}s, ETA={eta:.1f}s]",
                    flush=True,
                )
                records.append(
                    {
                        "n_nuclei": n_nuc,
                        "field_T": float(field_T),
                        "r_std": float(r_std),
                        "total_sse_trajectories": total_traj,
                        "exact_yield": None if not np.isfinite(exact_yield) else exact_yield,
                        "sse_yield": sse_mean,
                        "sse_mc_se": mc_se,
                        "sw_yield": sw_yield,
                        "sw_bias_vs_quantum": sw_bias,
                        "trajectories_for_1e3_se": n_req_1e3,
                    }
                )

    summary = {"stage": 1, "records": records, "runtime_s": time.perf_counter() - t_stage}
    _save_json_atomic(out_json, summary)
    return summary


# ---------------------------------------------------------------------------
# Stage 2: High-Resolution 25x25x10 M5 Survival Phase Diagram (N >= 3 nuclei)
# ---------------------------------------------------------------------------


def _m5_row_worker(
    args: tuple[int, float, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[int, np.ndarray, np.ndarray]:
    """Compute exact 3-nucleus M5 basis and M3 control for one r_STD index."""
    r_idx, r_std, b0_nodes, th_nodes, fields_T = args
    pair3 = _build_realistic_pair(3, r_std)
    ops3 = pair_operators(pair3.nuclear_spins)

    # Unamplified M3 control contrast (axial theta=0 vs equatorial theta=pi/2)
    m3_curve = np.empty(fields_T.size, dtype=float)
    for f_idx, b_app in enumerate(fields_T):
        y_ax = singlet_yield(
            build_hamiltonian(pair3, ops3, float(b_app), (0.0, 0.0, 1.0)),
            ops3,
            pair3.k_singlet,
            pair3.k_triplet,
            r_std=r_std,
        )
        y_eq = singlet_yield(
            build_hamiltonian(pair3, ops3, float(b_app), (1.0, 0.0, 0.0)),
            ops3,
            pair3.k_singlet,
            pair3.k_triplet,
            r_std=r_std,
        )
        m3_curve[f_idx] = y_ax - y_eq

    from cry4a.hybrid import HybridAmplification

    basis = np.empty((b0_nodes.size, th_nodes.size, fields_T.size), dtype=float)
    for b_idx, b0 in enumerate(b0_nodes):
        amp = HybridAmplification(b0_T=float(b0))
        for t_idx, d_th in enumerate(th_nodes):
            dir_ax = (float(np.sin(d_th)), 0.0, float(np.cos(d_th)))
            th_eq = 0.5 * np.pi + float(d_th)
            dir_eq = (float(np.sin(th_eq)), 0.0, float(np.cos(th_eq)))
            for f_idx, b_app in enumerate(fields_T):
                mag_a, unit_a = local_field_vector(amp, dir_ax, float(b_app))
                mag_e, unit_e = local_field_vector(amp, dir_eq, float(b_app))
                ya = singlet_yield(
                    build_hamiltonian(pair3, ops3, mag_a, unit_a),
                    ops3,
                    pair3.k_singlet,
                    pair3.k_triplet,
                    r_std=r_std,
                )
                ye = singlet_yield(
                    build_hamiltonian(pair3, ops3, mag_e, unit_e),
                    ops3,
                    pair3.k_singlet,
                    pair3.k_triplet,
                    r_std=r_std,
                )
                basis[b_idx, t_idx, f_idx] = ya - ye
    return r_idx, basis, m3_curve


def _m5_row_gpu(
    args: tuple[int, float, np.ndarray, np.ndarray, np.ndarray],
    *,
    gpu_precision: GPUPrecision = "fp64",
) -> tuple[int, np.ndarray, np.ndarray]:
    """GPU-batched exact 3-nucleus M5 basis and M3 control for one r_STD index."""
    from cry4a.hybrid import HybridAmplification

    r_idx, r_std, b0_nodes, th_nodes, fields_T = args
    pair3 = _build_realistic_pair(3, r_std)
    n_f = fields_T.size

    m3_vecs = np.empty((2 * n_f, 3), dtype=float)
    for f_idx, b_app in enumerate(fields_T):
        m3_vecs[f_idx] = (0.0, 0.0, float(b_app))
        m3_vecs[n_f + f_idx] = (float(b_app), 0.0, 0.0)

    n_b0 = b0_nodes.size
    n_th = th_nodes.size
    m5_vecs = np.empty((n_b0, n_th, n_f, 2, 3), dtype=float)
    for b_idx, b0 in enumerate(b0_nodes):
        amp = HybridAmplification(b0_T=float(b0))
        for t_idx, d_th in enumerate(th_nodes):
            dir_ax = (float(np.sin(d_th)), 0.0, float(np.cos(d_th)))
            th_eq = 0.5 * np.pi + float(d_th)
            dir_eq = (float(np.sin(th_eq)), 0.0, float(np.cos(th_eq)))
            for f_idx, b_app in enumerate(fields_T):
                mag_a, unit_a = local_field_vector(amp, dir_ax, float(b_app))
                mag_e, unit_e = local_field_vector(amp, dir_eq, float(b_app))
                m5_vecs[b_idx, t_idx, f_idx, 0] = mag_a * np.asarray(unit_a, dtype=float)
                m5_vecs[b_idx, t_idx, f_idx, 1] = mag_e * np.asarray(unit_e, dtype=float)

    all_vecs = np.vstack([m3_vecs, m5_vecs.reshape((-1, 3))])
    all_yields = gpu_batched_singlet_yields_for_vectors(
        pair3,
        all_vecs,
        batch_size=64,
        device="cuda",
        precision=gpu_precision,
    )
    m3_curve = all_yields[:n_f] - all_yields[n_f : 2 * n_f]
    m5_pair = all_yields[2 * n_f :].reshape((n_b0, n_th, n_f, 2))
    basis = m5_pair[..., 0] - m5_pair[..., 1]
    return r_idx, basis, m3_curve


def run_stage2_m5_phase_diagram(
    ckpt_dir: Path,
    *,
    smoke: bool,
    workers: int,
    device: str = "cpu",
    gpu_precision: GPUPrecision = "fp64",
) -> dict[str, Any]:
    out_json = ckpt_dir / "stage2_summary.json"
    out_npz = ckpt_dir / "stage2_m5_phase_diagram.npz"
    if out_json.is_file() and out_npz.is_file():
        print("[Stage 2] Loaded completed checkpoint.", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    t_stage = time.perf_counter()
    if smoke:
        r_stds = np.array([0.0, 4.5e7])
        sigmas_b0 = np.array([0.0, 0.25, 0.50])
        sigmas_th = np.array([0.0, 0.25])
        b0_nodes = np.geomspace(5.0e-4, 1.2e-2, 7)
        th_nodes = np.linspace(-0.75, 0.75, 5)
        fields_T = np.array([1.0e-3, 3.0e-3, 6.0e-3, 10.0e-3])
    else:
        r_stds = np.linspace(0.0, 1.0e8, 25)
        sigmas_b0 = np.linspace(0.0, 0.80, 25)
        sigmas_th = np.linspace(0.0, 0.50, 10)
        b0_nodes = np.geomspace(2.0e-4, 2.0e-2, 25)
        th_nodes = np.linspace(-1.5, 1.5, 9)
        fields_T = np.array([1.0e-3, 2.0e-3, 2.8e-3, 3.0e-3, 3.2e-3, 6.0e-3, 10.0e-3])

    basis_all = np.empty(
        (r_stds.size, b0_nodes.size, th_nodes.size, fields_T.size), dtype=float
    )
    m3_all = np.empty((r_stds.size, fields_T.size), dtype=float)
    pending = []
    for r_idx, r_val in enumerate(r_stds):
        row_file = ckpt_dir / f"stage2_row_{r_idx:02d}.npz"
        if row_file.is_file():
            loaded = np.load(row_file)
            basis_all[r_idx] = loaded["basis"]
            m3_all[r_idx] = loaded["m3_curve"]
        else:
            pending.append((r_idx, float(r_val), b0_nodes, th_nodes, fields_T))

    if pending:
        done = r_stds.size - len(pending)
        if device == "cuda":
            for job in pending:
                r_idx, basis, m3_curve = _m5_row_gpu(job, gpu_precision=gpu_precision)
                basis_all[r_idx] = basis
                m3_all[r_idx] = m3_curve
                _save_npz_atomic(
                    ckpt_dir / f"stage2_row_{r_idx:02d}.npz",
                    basis=basis,
                    m3_curve=m3_curve,
                )
                done += 1
                elapsed = time.perf_counter() - t_stage
                eta = elapsed * (r_stds.size - done) / max(done, 1)
                print(
                    f"[Stage 2 {done}/{r_stds.size}] r_STD={r_stds[r_idx]:.2e} saved (gpu) "
                    f"[elapsed={elapsed:.1f}s, ETA={eta:.1f}s]",
                    flush=True,
                )
            empty_cuda_cache()
        elif workers > 1 and len(pending) > 1:
            with ProcessPoolExecutor(max_workers=workers, mp_context=_MP_SPAWN) as pool:
                futs = [pool.submit(_m5_row_worker, job) for job in pending]
                for fut in as_completed(futs):
                    r_idx, basis, m3_curve = fut.result()
                    basis_all[r_idx] = basis
                    m3_all[r_idx] = m3_curve
                    _save_npz_atomic(
                        ckpt_dir / f"stage2_row_{r_idx:02d}.npz",
                        basis=basis,
                        m3_curve=m3_curve,
                    )
                    done += 1
                    elapsed = time.perf_counter() - t_stage
                    eta = elapsed * (r_stds.size - done) / max(done, 1)
                    print(
                        f"[Stage 2 {done}/{r_stds.size}] r_STD={r_stds[r_idx]:.2e} saved "
                        f"[elapsed={elapsed:.1f}s, ETA={eta:.1f}s]",
                        flush=True,
                    )
        else:
            for job in pending:
                r_idx, basis, m3_curve = _m5_row_worker(job)
                basis_all[r_idx] = basis
                m3_all[r_idx] = m3_curve
                _save_npz_atomic(
                    ckpt_dir / f"stage2_row_{r_idx:02d}.npz",
                    basis=basis,
                    m3_curve=m3_curve,
                )
                done += 1

    # Exact quadrature re-weighting over the full 3D grid (r_STD x sigma_B0 x sigma_theta)
    peak_ratio = np.empty((r_stds.size, sigmas_b0.size, sigmas_th.size), dtype=float)
    rms_ratio = np.empty_like(peak_ratio)
    min_snr_3sigma = np.empty_like(peak_ratio)

    # Precompute log-normal and angular weights onto fixed nodes (b0=3 mT median, theta=0)
    log_b0 = np.log(b0_nodes)
    mu_ln = float(np.log(3.0e-3))
    b0_weight_bank = []
    for s_b in sigmas_b0:
        if s_b == 0.0:
            # Nearest node to 3.0 mT (exact interpolation across the two neighbors)
            w = np.zeros(b0_nodes.size, dtype=float)
            idx_hi = int(np.searchsorted(b0_nodes, 3.0e-3))
            idx_lo = max(0, idx_hi - 1)
            if idx_hi >= b0_nodes.size or idx_hi == idx_lo:
                w[min(idx_lo, b0_nodes.size - 1)] = 1.0
            else:
                frac = (3.0e-3 - b0_nodes[idx_lo]) / (b0_nodes[idx_hi] - b0_nodes[idx_lo])
                w[idx_lo] = 1.0 - frac
                w[idx_hi] = frac
        else:
            sig_ln = float(np.sqrt(np.log1p(s_b**2)))
            w = np.exp(-0.5 * ((log_b0 - mu_ln) / sig_ln) ** 2)
            w /= float(np.sum(w))
        b0_weight_bank.append(w)

    th_weight_bank = []
    for s_t in sigmas_th:
        if s_t == 0.0:
            w = np.zeros(th_nodes.size, dtype=float)
            w[th_nodes.size // 2] = 1.0
        else:
            w = np.exp(-0.5 * (th_nodes / s_t) ** 2)
            w /= float(np.sum(w))
        th_weight_bank.append(w)

    for r_idx in range(r_stds.size):
        m3_curve = m3_all[r_idx]
        m3_peak = float(np.max(np.abs(m3_curve)))
        m3_rms = rms_sharpness(m3_curve)
        for b_i, w_b in enumerate(b0_weight_bank):
            for t_i, w_t in enumerate(th_weight_bank):
                m5_curve = np.einsum("b,t,btf->f", w_b, w_t, basis_all[r_idx])
                m5_peak = float(np.max(np.abs(m5_curve)))
                m5_rms = rms_sharpness(m5_curve)
                peak_ratio[r_idx, b_i, t_i] = m5_peak / m3_peak if m3_peak > 0 else np.inf
                rms_ratio[r_idx, b_i, t_i] = m5_rms / m3_rms if m3_rms > 0 else np.inf
                l2_diff = float(np.linalg.norm(m5_curve - m3_curve))
                # chi2 = (l2_diff / sigma)^2 >= 9 => 1/sigma >= 3 / l2_diff
                min_snr_3sigma[r_idx, b_i, t_i] = (
                    3.0 / l2_diff if l2_diff > 0.0 else np.inf
                )

    _save_npz_atomic(
        out_npz,
        r_stds=r_stds,
        sigmas_b0=sigmas_b0,
        sigmas_th=sigmas_th,
        fields_T=fields_T,
        peak_ratio=peak_ratio,
        rms_ratio=rms_ratio,
        min_snr_3sigma=min_snr_3sigma,
    )

    summary = {
        "stage": 2,
        "grid_shape": list(peak_ratio.shape),
        "n_nuclei": 3,
        "fraction_peak_ratio_below_1": float(np.mean(peak_ratio < 1.0)),
        "fraction_min_snr_above_1000": float(np.mean(min_snr_3sigma > 1000.0)),
        "peak_ratio_coherent_zero_disorder": float(peak_ratio[0, 0, 0]),
        "peak_ratio_max_disorder": float(peak_ratio[-1, -1, -1]),
        "runtime_s": time.perf_counter() - t_stage,
    }
    _save_json_atomic(out_json, summary)
    return summary


# ---------------------------------------------------------------------------
# Stage 2b: Focused real-tensor M5 slice (RadicalPy FAD(.-)/Trp(.+) tensors)
# ---------------------------------------------------------------------------


def run_stage2b_real_tensor_slice(
    ckpt_dir: Path, *, smoke: bool
) -> dict[str, Any]:
    """Exact M5-vs-M3 contrast for a selected real-tensor radical pair.

    The full Stage 2 grid uses a synthetic three-nucleus pair. Here the
    Hamiltonian carries real DFT hyperfine tensors (flavin anion N5/H25 plus
    tryptophan cation Hbeta1; 48-dimensional pair Hilbert space) and asks
    whether the M5 hybrid gain survives under the same disorder averaging.
    """
    out_json = ckpt_dir / "stage2b_real_tensor_summary.json"
    if out_json.is_file():
        print("[Stage 2b] Loaded completed checkpoint.", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    from cry4a.hybrid import HybridAmplification
    from cry4a.real_tensors import build_real_fad_trp_pair

    t_stage = time.perf_counter()
    if smoke:
        r_stds = np.array([0.0, 6.0e7])
        sigmas_b0 = np.array([0.0, 0.35])
        sigmas_th = np.array([0.0, 0.2])
        b0_nodes = np.geomspace(5.0e-4, 1.0e-2, 3)
        th_nodes = np.linspace(-0.4, 0.4, 3)
        fields_T = np.array([5.0e-5, 3.0e-3])
    else:
        r_stds = np.array([0.0, 3.0e7, 6.0e7, 1.0e8])
        sigmas_b0 = np.array([0.0, 0.25, 0.50])
        sigmas_th = np.array([0.0, 0.20])
        b0_nodes = np.geomspace(5.0e-4, 1.0e-2, 5)
        th_nodes = np.linspace(-0.5, 0.5, 3)
        fields_T = np.array([5.0e-5, 5.0e-4, 3.0e-3, 2.16e-2])

    basis_all = np.empty(
        (r_stds.size, b0_nodes.size, th_nodes.size, fields_T.size), dtype=float
    )
    m3_all = np.empty((r_stds.size, fields_T.size), dtype=float)

    for r_idx, r_val in enumerate(r_stds):
        pair = build_real_fad_trp_pair(r_std=float(r_val))
        ops = pair_operators(pair.nuclear_spins)
        for f_idx, b_app in enumerate(fields_T):
            y_ax = singlet_yield(
                build_hamiltonian(pair, ops, float(b_app), (0.0, 0.0, 1.0)),
                ops,
                pair.k_singlet,
                pair.k_triplet,
                r_std=float(r_val),
            )
            y_eq = singlet_yield(
                build_hamiltonian(pair, ops, float(b_app), (1.0, 0.0, 0.0)),
                ops,
                pair.k_singlet,
                pair.k_triplet,
                r_std=float(r_val),
            )
            m3_all[r_idx, f_idx] = y_ax - y_eq
        for b_idx, b0 in enumerate(b0_nodes):
            amp = HybridAmplification(b0_T=float(b0))
            for t_idx, d_th in enumerate(th_nodes):
                dir_ax = (float(np.sin(d_th)), 0.0, float(np.cos(d_th)))
                th_eq = 0.5 * np.pi + float(d_th)
                dir_eq = (float(np.sin(th_eq)), 0.0, float(np.cos(th_eq)))
                for f_idx, b_app in enumerate(fields_T):
                    mag_a, unit_a = local_field_vector(amp, dir_ax, float(b_app))
                    mag_e, unit_e = local_field_vector(amp, dir_eq, float(b_app))
                    ya = singlet_yield(
                        build_hamiltonian(pair, ops, mag_a, unit_a),
                        ops,
                        pair.k_singlet,
                        pair.k_triplet,
                        r_std=float(r_val),
                    )
                    ye = singlet_yield(
                        build_hamiltonian(pair, ops, mag_e, unit_e),
                        ops,
                        pair.k_singlet,
                        pair.k_triplet,
                        r_std=float(r_val),
                    )
                    basis_all[r_idx, b_idx, t_idx, f_idx] = ya - ye

    log_b0 = np.log(b0_nodes)
    mu_ln = float(np.log(3.0e-3))
    b0_weights = []
    for sigma_b0 in sigmas_b0:
        if sigma_b0 == 0.0:
            weight = np.zeros(b0_nodes.size)
            hi = int(np.searchsorted(b0_nodes, 3.0e-3))
            lo = max(0, hi - 1)
            if hi >= b0_nodes.size or hi == lo:
                weight[min(lo, b0_nodes.size - 1)] = 1.0
            else:
                frac = (3.0e-3 - b0_nodes[lo]) / (b0_nodes[hi] - b0_nodes[lo])
                weight[lo], weight[hi] = 1.0 - frac, frac
        else:
            sig_ln = float(np.sqrt(np.log1p(sigma_b0**2)))
            weight = np.exp(-0.5 * ((log_b0 - mu_ln) / sig_ln) ** 2)
            weight /= float(np.sum(weight))
        b0_weights.append(weight)
    theta_weights = []
    for sigma_th in sigmas_th:
        if sigma_th == 0.0:
            weight = np.zeros(th_nodes.size)
            weight[th_nodes.size // 2] = 1.0
        else:
            weight = np.exp(-0.5 * (th_nodes / sigma_th) ** 2)
            weight /= float(np.sum(weight))
        theta_weights.append(weight)

    peak_ratio = np.empty((r_stds.size, sigmas_b0.size, sigmas_th.size), dtype=float)
    rms_ratio = np.empty_like(peak_ratio)
    zero_disorder_curves: dict[str, list[float]] = {}
    for r_idx, r_val in enumerate(r_stds):
        m3_curve = m3_all[r_idx]
        m3_peak, m3_rms = float(np.max(np.abs(m3_curve))), rms_sharpness(m3_curve)
        for b_i, w_b in enumerate(b0_weights):
            for t_i, w_t in enumerate(theta_weights):
                m5_curve = np.einsum("b,t,btf->f", w_b, w_t, basis_all[r_idx])
                m5_peak, m5_rms = float(np.max(np.abs(m5_curve))), rms_sharpness(m5_curve)
                peak_ratio[r_idx, b_i, t_i] = m5_peak / m3_peak if m3_peak > 0 else np.inf
                rms_ratio[r_idx, b_i, t_i] = m5_rms / m3_rms if m3_rms > 0 else np.inf
        zero_disorder_curves[f"r_std_{r_val:.1e}"] = [float(x) for x in m3_curve]

    summary = {
        "stage": "2b",
        "pair": "FAD(.-)/Trp(.+) RadicalPy DFT tensors",
        "fad_nuclei": ["N5", "H25"],
        "trp_nuclei": ["Hbeta1"],
        "hilbert_dim": 48,
        "r_stds": [float(x) for x in r_stds],
        "sigmas_b0": [float(x) for x in sigmas_b0],
        "sigmas_theta": [float(x) for x in sigmas_th],
        "fields_T": [float(x) for x in fields_T],
        "fraction_peak_ratio_below_1": float(np.mean(peak_ratio < 1.0)),
        "fraction_rms_ratio_below_1": float(np.mean(rms_ratio < 1.0)),
        "median_peak_ratio": float(np.median(peak_ratio)),
        "max_peak_ratio": float(np.max(peak_ratio)),
        "min_peak_ratio": float(np.min(peak_ratio)),
        "peak_ratio_zero_disorder": [
            float(peak_ratio[i, 0, 0]) for i in range(r_stds.size)
        ],
        "m3_curves": zero_disorder_curves,
        "runtime_s": time.perf_counter() - t_stage,
    }
    _save_json_atomic(out_json, summary)
    return summary


# ---------------------------------------------------------------------------
# Stage 3: Global 1,000+ Identifiability Sweep & BOED Pareto Frontier
# ---------------------------------------------------------------------------


def _boed_pcet_step(
    n_gates: int,
    prior_samples: np.ndarray,
    prior_cov: np.ndarray,
    maxiter: int,
    smoke: bool,
    prev_controls: np.ndarray | None = None,
    random_starts: int = 2,
) -> tuple[int, float, float, np.ndarray]:
    base = build_mechanism("M4")
    names = ("k_rec", "k_PCET", "k_Dprime")
    rng = np.random.default_rng(100 + n_gates)

    def jac_fn(theta: np.ndarray, controls: np.ndarray) -> np.ndarray:
        cfg = replace(
            base,
            rates=replace(
                base.rates,
                k_rec=float(theta[0]),
                k_PCET=float(theta[1]),
                k_Dprime=float(theta[2]),
            ),
            observable_weights=replace(base.observable_weights, E=0.20),
        )
        st = 10.0 ** controls[:n_gates]
        du = 10.0 ** controls[n_gates:]
        wins = [(float(a), float(a + b)) for a, b in zip(st, du)]
        _, jac = kinetic_gate_jacobian(cfg, names, wins, log_space=True, n_quad=8)
        return jac

    starts0 = np.linspace(-6.8, -2.0, n_gates)
    x0 = np.concatenate([starts0, np.clip(starts0 + 0.5, -7.2, -0.4)])
    bounds = [(-7.5, -0.5)] * n_gates + [(-7.5, -0.3)] * n_gates

    extra_starts: list[np.ndarray] = []
    if prev_controls is not None:
        prev_k = prev_controls.size // 2
        prev_s = prev_controls[:prev_k]
        prev_d = prev_controls[prev_k:]
        add_k = n_gates - prev_k
        if add_k > 0:
            # Warm-start from (k-1) optimal gates plus candidate new gates (midpoints / replicates).
            cand_new = np.linspace(-6.5, -1.8, add_k)
            extra_starts.append(
                np.concatenate([prev_s, cand_new, prev_d, np.clip(cand_new + 0.5, -7.2, -0.4)])
            )
            extra_starts.append(
                np.concatenate(
                    [
                        prev_s,
                        np.full(add_k, prev_s[-1]),
                        prev_d,
                        np.full(add_k, prev_d[-1]),
                    ]
                )
            )
    if not smoke:
        for _ in range(int(random_starts)):
            rs = np.sort(rng.uniform(-7.0, -1.5, size=n_gates))
            extra_starts.append(np.concatenate([rs, np.clip(rs + 0.5, -7.2, -0.4)]))

    rep = boed_optimize(
        x0,
        bounds,
        jac_fn,
        prior_samples,
        prior_cov,
        noise_std=0.005,
        maxiter=maxiter,
        extra_initial_controls=extra_starts,
    )
    return (
        n_gates,
        float(rep.expected_information_gain),
        float(np.max(rep.mean_cramer_rao_std)),
        rep.optimal_controls,
    )


def _boed_flavo_step(
    n_fields: int,
    prior_samples: np.ndarray,
    prior_cov: np.ndarray,
    maxiter: int,
    smoke: bool,
    prev_log_controls: np.ndarray | None = None,
) -> tuple[int, float, float, np.ndarray]:
    names = ("k_rec", "r_std", "dipolar_D", "delta_g")
    ops = pair_operators((0.5,))
    hf = (HyperfineCoupling(0, np.diag([0.2, 0.2, 1.0]) * 8.8e7),)
    rng = np.random.default_rng(200 + n_fields)

    g0_cache: dict[tuple[float, ...], np.ndarray] = {}
    for theta in prior_samples:
        key = tuple(float(v) for v in theta)
        pair = RadicalPair(
            name="flavo-pareto",
            k_singlet=float(theta[0]),
            k_triplet=float(theta[0]),
            hyperfine=hf,
            r_std=float(theta[1]),
            dipolar_D=float(theta[2]),
            delta_g=float(theta[3]),
        )
        _, g0_cache[key] = adjoint_singlet_yield_gradient(
            pair, ops, 0.0, names, (0.3, 0.4, 0.86), log_space=True
        )

    def jac_fn(theta: np.ndarray, log_controls: np.ndarray) -> np.ndarray:
        pair = RadicalPair(
            name="flavo-pareto",
            k_singlet=float(theta[0]),
            k_triplet=float(theta[0]),
            hyperfine=hf,
            r_std=float(theta[1]),
            dipolar_D=float(theta[2]),
            delta_g=float(theta[3]),
        )
        g0 = g0_cache[tuple(float(v) for v in theta)]
        rows = []
        for log_b in log_controls:
            _, gf = adjoint_singlet_yield_gradient(
                pair, ops, float(10.0 ** float(log_b)), names, (0.3, 0.4, 0.86), log_space=True
            )
            rows.append(gf - g0)
        return np.vstack(rows)

    x0_log = np.linspace(-3.3, float(np.log10(0.12)), n_fields)
    bounds_log = [(-4.0, float(np.log10(0.2)))] * n_fields

    extra_starts: list[np.ndarray] = []
    if prev_log_controls is not None:
        add_k = n_fields - prev_log_controls.size
        if add_k > 0:
            extra_starts.append(
                np.concatenate([prev_log_controls, np.full(add_k, prev_log_controls[-1])])
            )
            extra_starts.append(
                np.concatenate([prev_log_controls, np.linspace(-3.0, -1.0, add_k)])
            )
    if not smoke:
        for _ in range(2):
            extra_starts.append(np.sort(rng.uniform(-3.7, float(np.log10(0.18)), size=n_fields)))

    rep = boed_optimize(
        x0_log,
        bounds_log,
        jac_fn,
        prior_samples,
        prior_cov,
        noise_std=0.002,
        maxiter=maxiter,
        extra_initial_controls=extra_starts,
    )
    return (
        n_fields,
        float(rep.expected_information_gain),
        float(np.max(rep.mean_cramer_rao_std)),
        rep.optimal_controls,
    )


def run_stage3_global_boed(
    ckpt_dir: Path, *, smoke: bool, workers: int
) -> dict[str, Any]:
    out_json = ckpt_dir / "stage3_summary.json"
    if out_json.is_file():
        print("[Stage 3] Loaded completed checkpoint.", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    t_stage = time.perf_counter()
    # 3A: Global Halton sweep over 6 kinetic parameters across 6 orders of magnitude
    global_npz = ckpt_dir / "stage3_global_sweep.npz"
    names = ("k_CD", "k_DC", "k_rec", "k_PCET", "k_deprot", "k_Dprime")
    bounds = [
        (1.0e3, 1.0e9),
        (1.0e2, 1.0e8),
        (1.0e2, 1.0e8),
        (1.0e2, 1.0e8),
        (1.0e2, 1.0e8),
        (1.0e-1, 1.0e5),
    ]
    n_global = 24 if smoke else 1024
    if global_npz.is_file():
        gl = np.load(global_npz)
        ranks = gl["ranks"]
        min_ratios = gl["min_ratios"]
    else:
        base = build_mechanism("M4")
        cfg_vis = replace(base, observable_weights=replace(base.observable_weights, E=0.20))
        wins = ((2e-7, 1e-6), (4e-6, 2e-5), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1.0))

        def model(values: np.ndarray) -> np.ndarray:
            upd = replace(
                cfg_vis,
                rates=replace(
                    cfg_vis.rates, **{n: float(v) for n, v in zip(names, values)}
                ),
            )
            return np.array(
                [gate_average_over_window(upd, t0, t1, n_points=12) for t0, t1 in wins],
                dtype=float,
            )

        gl_rep = global_identifiability_sweep(
            model, bounds, names, n_samples=n_global, sampler="halton", log_space=True
        )
        ranks = gl_rep.ranks
        min_ratios = gl_rep.min_singular_value_ratios
        _save_npz_atomic(
            global_npz, samples=gl_rep.samples, ranks=ranks, min_ratios=min_ratios
        )
    print(
        f"[Stage 3A] Global Halton sweep ({n_global} pts): min_rank={int(ranks.min())}, "
        f"max_rank={int(ranks.max())}, full_rank_frac={float(np.mean(ranks == 6)):.3f}",
        flush=True,
    )

    # 3B: BOED Pareto Frontiers (shared prior draws + sequential warm-starting for monotonicity)
    # A cold multi-start optimisation at 12 gates needs several hours (it was
    # still converging after ~7 h), so that point alone is warm-started with no
    # random restarts; see the `random_starts` argument at the call site below.
    gate_counts = (2, 4) if smoke else (2, 3, 4, 5, 6, 8, 10, 12)
    field_counts = (2, 3) if smoke else (2, 3, 4, 5, 6, 8)
    n_prior = 3 if smoke else 24
    maxiter = 8 if smoke else 80

    pcet_pareto: list[dict[str, Any]] = []
    flavo_pareto: list[dict[str, Any]] = []
    pareto_npz = ckpt_dir / "stage3_pareto.npz"
    if pareto_npz.is_file():
        pl = np.load(pareto_npz)
        for g, eig, cr in zip(pl["pcet_g"], pl["pcet_eig"], pl["pcet_crlb"]):
            pcet_pareto.append({"gates": int(g), "eig_nats": float(eig), "worst_crlb": float(cr)})
        for f, eig, cr in zip(pl["flavo_f"], pl["flavo_eig"], pl["flavo_crlb"]):
            flavo_pareto.append({"fields": int(f), "eig_nats": float(eig), "worst_crlb": float(cr)})
    else:
        rng_pcet = np.random.default_rng(100)
        pcet_mean_log = np.log(np.array([1.0e6, 1.0e6, 100.0], dtype=float))
        pcet_cov = np.diag([0.5**2, 0.5**2, 0.7**2])
        pcet_prior = np.exp(
            pcet_mean_log + rng_pcet.normal(scale=np.sqrt(np.diag(pcet_cov)), size=(n_prior, 3))
        )

        rng_flavo = np.random.default_rng(200)
        flavo_mean_log = np.log(np.array([1.0e6, 3.0e7, 2.0e7, 0.0019], dtype=float))
        flavo_cov = np.diag([0.3**2, 0.3**2, 0.4**2, 0.3**2])
        flavo_prior = np.exp(
            flavo_mean_log
            + rng_flavo.normal(scale=np.sqrt(np.diag(flavo_cov)), size=(n_prior, 4))
        )

        prev_pcet: np.ndarray | None = None
        prev_pcet_eig: float | None = None
        prev_pcet_crlb: float | None = None
        for g in gate_counts:
            # Warm-start only for the 12-gate point: the 10-gate optimum is
            # embedded in the start, so EIG cannot decrease, and skipping the
            # random restarts keeps the point inside the runtime budget.
            n_random_starts = 0 if g >= 12 else 2
            g_out, eig, cr, opt_c = _boed_pcet_step(
                g,
                pcet_prior,
                pcet_cov,
                maxiter,
                smoke,
                prev_controls=prev_pcet,
                random_starts=n_random_starts,
            )
            record: dict[str, Any] = {"gates": g_out, "eig_nats": eig, "worst_crlb": cr}
            if prev_pcet_eig is not None and eig < prev_pcet_eig - 1e-9:
                # The warm start duplicates the last gate, so information cannot
                # fall; if the optimizer still returns a lower value, keep the
                # previous design's EIG rather than reporting a non-monotone point.
                record.update(
                    monotone_fallback=True,
                    optimizer_eig_nats=eig,
                    eig_nats=prev_pcet_eig,
                    worst_crlb=prev_pcet_crlb,
                )
                eig, cr = prev_pcet_eig, float(prev_pcet_crlb)
            prev_pcet, prev_pcet_eig, prev_pcet_crlb = opt_c, eig, cr
            pcet_pareto.append(record)
            _save_json_atomic(ckpt_dir / "stage3_pcet_steps.json", pcet_pareto)

        prev_flavo: np.ndarray | None = None
        prev_flavo_eig: float | None = None
        prev_flavo_crlb: float | None = None
        for f in field_counts:
            f_out, eig, cr, opt_log_b = _boed_flavo_step(
                f, flavo_prior, flavo_cov, maxiter, smoke, prev_log_controls=prev_flavo
            )
            record = {"fields": f_out, "eig_nats": eig, "worst_crlb": cr}
            if prev_flavo_eig is not None and eig < prev_flavo_eig - 1e-9:
                record.update(
                    monotone_fallback=True,
                    optimizer_eig_nats=eig,
                    eig_nats=prev_flavo_eig,
                    worst_crlb=prev_flavo_crlb,
                )
                eig, cr = prev_flavo_eig, float(prev_flavo_crlb)
            prev_flavo, prev_flavo_eig, prev_flavo_crlb = opt_log_b, eig, cr
            flavo_pareto.append(record)
            _save_json_atomic(ckpt_dir / "stage3_flavo_steps.json", flavo_pareto)

        _save_npz_atomic(
            pareto_npz,
            pcet_g=np.array([r["gates"] for r in pcet_pareto]),
            pcet_eig=np.array([r["eig_nats"] for r in pcet_pareto]),
            pcet_crlb=np.array([r["worst_crlb"] for r in pcet_pareto]),
            flavo_f=np.array([r["fields"] for r in flavo_pareto]),
            flavo_eig=np.array([r["eig_nats"] for r in flavo_pareto]),
            flavo_crlb=np.array([r["worst_crlb"] for r in flavo_pareto]),
        )

    summary = {
        "stage": 3,
        "global_n_samples": n_global,
        "global_min_rank": int(ranks.min()),
        "global_max_rank": int(ranks.max()),
        "global_full_rank_fraction": float(np.mean(ranks == 6)),
        "global_median_min_sv_ratio": float(np.median(min_ratios)),
        "pcet_pareto": pcet_pareto,
        "flavoprotein_pareto": flavo_pareto,
        "runtime_s": time.perf_counter() - t_stage,
    }
    _save_json_atomic(out_json, summary)
    return summary


# ---------------------------------------------------------------------------
# Stage 4: Multi-Chain MCMC & Profile-Likelihood on Xu (2021) Field Sweeps
# ---------------------------------------------------------------------------

_XU_FIELD_SWEEP_FIT_VERSION = 2


def _gelman_rubin_rhat(chains: np.ndarray) -> np.ndarray:
    """Split-chain Gelman-Rubin R-hat (chains shape: M x N x P)."""
    m, n, p = chains.shape
    half = n // 2
    if half >= 2:
        split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)
    else:
        split = chains
    _, n_split, _ = split.shape
    chain_means = np.mean(split, axis=1)
    chain_vars = np.var(split, axis=1, ddof=1)
    w = np.mean(chain_vars, axis=0)
    b = n_split * np.var(chain_means, axis=0, ddof=1)
    var_hat = ((n_split - 1.0) / n_split) * w + b / n_split
    with np.errstate(divide="ignore", invalid="ignore"):
        rhat = np.where(w > 0.0, np.sqrt(var_hat / w), 1.0)
    return rhat


def _mcmc_task_worker(args: tuple[str, float | None, int, int]) -> dict[str, Any]:
    dataset_key, rel_noise, n_steps, burn_in = args
    ds = load_xu2021_datasets()[dataset_key]
    ds.require_field_sweep(dataset_key)
    scale = 100.0 if ds.y_unit == "mfe_percent" else 1.0
    if rel_noise is None:
        if ds.sem is None:
            raise ValueError(f"Dataset {dataset_key!r} has no published s.e.m. column")
        noise_std: float | np.ndarray = np.maximum(ds.sem, 1e-3)
    else:
        noise_std = float(rel_noise) * scale
    fields, observed = ds.x, ds.y

    amp_bounds = (-0.5 * scale, 0.5 * scale)
    bounds = (amp_bounds, (0.05, 100.0))
    grid = np.linspace(0.5, 25.0, 25)
    amp_mle, b_half_mle = _fit_lorentzian_mary_mle(fields, observed, grid, amp_bounds)
    baseline = np.array([amp_mle, b_half_mle], dtype=float)
    amp_prior = float(observed[-1]) if abs(observed[-1]) > 1e-6 else -0.05 * scale

    def forward(params: np.ndarray) -> np.ndarray:
        return _lorentzian_mary_model(fields, params)

    residuals = forward(baseline) - observed
    dof = max(1, observed.size - 2)
    reduced_chi2 = float(np.sum((residuals / noise_std) ** 2) / dof)
    residual_rms = float(np.sqrt(np.mean(residuals**2)))

    chains = []
    ess_list = []
    acc_list = []
    b_half_starts = np.clip(b_half_mle * np.array([0.7, 1.0, 1.4, 2.0]), 0.08, 80.0)
    for c_idx in range(4):
        post = run_mcmc_posterior(
            forward,
            observed,
            noise_std=noise_std,
            prior_mean=[amp_prior, 5.0],
            prior_std=[0.2 * scale, 10.0],
            parameter_names=("saturation_amplitude", "B_half_mT"),
            n_steps=n_steps,
            burn_in=burn_in,
            seed=500 + 17 * c_idx,
            bounds=bounds,
            initial_params=[amp_mle, float(b_half_starts[c_idx])],
        )
        # Thin by 2 to reduce autocorrelation in retained samples
        chains.append(post.samples[::2])
        ess_list.append(post.effective_sample_size)
        acc_list.append(post.acceptance_rate)

    chain_arr = np.stack(chains, axis=0)
    rhat = _gelman_rubin_rhat(chain_arr)
    pooled = chain_arr.reshape(-1, 2)
    prof = profile_likelihood(
        forward,
        observed,
        noise_std=noise_std,
        baseline=baseline,
        parameter_index=1,
        grid=grid,
        bounds=bounds,
        parameter_name="B_half_mT",
    )
    return {
        "dataset_key": dataset_key,
        "y_unit": ds.y_unit,
        "noise_mode": "published_sem" if rel_noise is None else "flat_relative",
        "rel_noise_floor": rel_noise,
        "noise_std": (
            float(np.mean(ds.sem)) if rel_noise is None and ds.sem is not None else float(noise_std)
        ),
        "b_half_mle_mT": float(b_half_mle),
        "reduced_chi2": reduced_chi2,
        "residual_rms": residual_rms,
        "model_adequate": bool(reduced_chi2 <= 4.0 and abs(amp_mle) > 2.0 * residual_rms),
        "rhat": rhat.tolist(),
        "total_ess": np.sum(ess_list, axis=0).tolist(),
        "mean_acceptance": float(np.mean(acc_list)),
        "b_half_mean_mT": float(np.mean(pooled[:, 1])),
        "b_half_std_mT": float(np.std(pooled[:, 1], ddof=1)),
        "b_half_ci95_mT": [float(x) for x in np.percentile(pooled[:, 1], [2.5, 97.5])],
        "profile_b_half_identifiable": prof.is_practically_identifiable,
        "profile_b_half_ci_mT": [float(x) for x in prof.confidence_interval],
    }


def run_stage4_xu2021_mcmc(
    ckpt_dir: Path,
    *,
    smoke: bool,
    workers: int,
    noise_modes: tuple[float | None, ...] | None = None,
) -> dict[str, Any]:
    out_json = ckpt_dir / "stage4_summary.json"
    t_stage = time.perf_counter()
    if smoke:
        keys = ("Fig2ab:ErCry4_WT_pH7", "Fig2ab:ErCry4_WDF_pH7")
        noises: tuple[float | None, ...] = (None,)
        n_steps, burn_in = 400, 100
    else:
        keys = (
            "Fig2ab:ErCry4_WT_pH7",
            "Fig2ab:ErCry4_WT_pH8",
            "Fig2ab:ErCry4_WDF_pH7",
            "Fig2ab:AtCry1_WT_pH7",
        )
        # Headline fit uses the published per-point s.e.m.; the flat floors are
        # retained as a sensitivity analysis.
        noises = (None, 0.001, 0.002, 0.005, 0.01)
        n_steps, burn_in = 16000, 4000
    if noise_modes is not None:
        noises = tuple(noise_modes)

    if out_json.is_file():
        summary = json.loads(out_json.read_text(encoding="utf-8"))
        if (
            summary.get("fit_version") == _XU_FIELD_SWEEP_FIT_VERSION
            and summary["steps_per_chain"] == n_steps
            and summary["burn_in"] == burn_in
        ):
            print("[Stage 4] Loaded completed field-sweep checkpoint.", flush=True)
            return summary

    jobs = [(k, sig, n_steps, burn_in) for k in keys for sig in noises]
    records: list[dict[str, Any]] = []
    pending = []
    for job in jobs:
        k, sig, ns, bi = job
        tag = f"{k.replace(':', '_')}_" + ("sem" if sig is None else f"s{sig:.3f}")
        f_ckpt = ckpt_dir / f"stage4_v{_XU_FIELD_SWEEP_FIT_VERSION}_{tag}_n{ns}_b{bi}.json"
        if f_ckpt.is_file():
            records.append(json.loads(f_ckpt.read_text(encoding="utf-8")))
        else:
            pending.append((job, f_ckpt))

    if pending:
        if workers > 1 and len(pending) > 1:
            with ProcessPoolExecutor(max_workers=workers, mp_context=_MP_SPAWN) as pool:
                futs = {pool.submit(_mcmc_task_worker, job): f_ckpt for job, f_ckpt in pending}
                for fut in as_completed(futs):
                    res = fut.result()
                    f_ckpt = futs[fut]
                    _save_json_atomic(f_ckpt, res)
                    records.append(res)
                    print(
                        f"[Stage 4] {f_ckpt.stem}: Rhat={max(res['rhat']):.4f} "
                        f"B_half={res['b_half_mean_mT']:.2f}±{res['b_half_std_mT']:.2f} mT "
                        f"prof_id={res['profile_b_half_identifiable']}",
                        flush=True,
                    )
        else:
            for job, f_ckpt in pending:
                res = _mcmc_task_worker(job)
                _save_json_atomic(f_ckpt, res)
                records.append(res)

    records.sort(key=lambda r: (r["dataset_key"], -1.0 if r["rel_noise_floor"] is None else r["rel_noise_floor"]))
    summary = {
        "stage": 4,
        "fit_version": _XU_FIELD_SWEEP_FIT_VERSION,
        "chains_per_dataset": 4,
        "steps_per_chain": n_steps,
        "burn_in": burn_in,
        "noise_mode": (
            "published per-point s.e.m. (digitised)"
            if all(sig is None for sig in noises)
            else "published per-point s.e.m. (digitised) + flat-floor sensitivity"
        ),
        "records": records,
        "max_rhat": float(max(max(r["rhat"]) for r in records)),
        "runtime_s": time.perf_counter() - t_stage,
    }
    _save_json_atomic(out_json, summary)
    return summary


# ---------------------------------------------------------------------------
# Report Generation & CLI Entry Point
# ---------------------------------------------------------------------------


def _render_campaign_html(summary: dict[str, Any]) -> str:
    s1 = summary["stage1"]
    s2 = summary["stage2"]
    s3 = summary["stage3"]
    s4 = summary["stage4"]
    s2b = summary.get("stage2b")

    s1_rows = "".join(
        f"<tr><td>{r['n_nuclei']}</td><td>{r['field_T']*1e3:.3f} mT</td>"
        f"<td>{r['r_std']:.1e}</td><td>{r['sse_yield']:.5f} ± {r['sse_mc_se']:.1e}</td>"
        f"<td>{r['sw_yield']:.5f}</td><td>{r['sw_bias_vs_quantum']:+.4f}</td></tr>"
        for r in s1["records"]
    )
    def _noise_label(record: dict[str, Any]) -> str:
        if record.get("rel_noise_floor") is None:
            return "published SEM"
        return f"{record['rel_noise_floor']:.3f}"

    s4_rows = "".join(
        f"<tr><td>{r['dataset_key']}</td><td>{_noise_label(r)}</td>"
        f"<td>{max(r['rhat']):.4f}</td><td>{r['b_half_mean_mT']:.2f} ± {r['b_half_std_mT']:.2f}</td>"
        f"<td>{r['profile_b_half_identifiable']}</td></tr>"
        for r in s4["records"]
    )
    s2b_card = ""
    if s2b is not None:
        s2b_card = (
            '<section class="card"><h2>2b. Real-Tensor M5 Slice '
            f'({s2b["hilbert_dim"]}-dim FAD/Trp pair)</h2>'
            "<p>M5/M3 peak &lt; 1.0×: "
            f'<strong>{100.0 * s2b["fraction_peak_ratio_below_1"]:.1f}%</strong> · '
            "median ratio: "
            f'<strong>{s2b["median_peak_ratio"]:.3f}</strong> · '
            f'range {s2b["min_peak_ratio"]:.3f}–{s2b["max_peak_ratio"]:.3f}</p></section>'
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>cry4a Heavy Campaign Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 1100px; padding: 0 1rem; color: #111827; background: #ffffff; line-height: 1.5; }}
  h1, h2 {{ text-wrap: balance; }}
  .card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 1rem; margin: 1.25rem 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; font-variant-numeric: tabular-nums; }}
  th, td {{ text-align: left; padding: 0.35rem 0.5rem; border-bottom: 1px solid #e5e7eb; }}
</style>
</head>
<body>
  <h1>bird-compass (cry4a) Heavy Compute Campaign Report</h1>
  <p>Mode: <strong>{"smoke" if summary["smoke"] else "full"}</strong> · Total runtime: <strong>{summary["total_runtime_s"]:.1f} s</strong></p>
  <section class="card">
    <h2>1. Quantum SSE vs Semiclassical SW (1–10 Nuclei)</h2>
    <table><thead><tr><th>N</th><th>Field</th><th>r_STD</th><th>SSE Yield ± SE</th><th>SW Yield</th><th>SW Bias</th></tr></thead><tbody>{s1_rows}</tbody></table>
  </section>
  <section class="card">
    <h2>2. M5 Hybrid Compass 3D Phase Diagram (N = {s2["n_nuclei"]} Nuclei, shape {s2["grid_shape"]})</h2>
    <p>Fraction with M5/M3 peak &lt; 1.0×: <strong>{100.0*s2["fraction_peak_ratio_below_1"]:.1f}%</strong> · Fraction needing SNR &gt; 1,000 for 3σ: <strong>{100.0*s2["fraction_min_snr_above_1000"]:.1f}%</strong></p>
  </section>
  {s2b_card}
  <section class="card">
    <h2>3. Global Identifiability ({s3["global_n_samples"]} Halton pts) &amp; BOED Pareto</h2>
    <p>Rank range across 6 decades: <strong>{s3["global_min_rank"]}–{s3["global_max_rank"]}/6</strong> · Full-rank fraction: <strong>{100.0*s3["global_full_rank_fraction"]:.1f}%</strong></p>
    <p>PCET Pareto EIG (nats): {[round(x["eig_nats"], 3) for x in s3["pcet_pareto"]]} · Flavoprotein Pareto EIG: {[round(x["eig_nats"], 3) for x in s3["flavoprotein_pareto"]]}</p>
  </section>
  <section class="card">
    <h2>4. Xu et al. (2021) Multi-Chain MCMC ({s4["chains_per_dataset"]} × {s4["steps_per_chain"]} steps, max R̂ = {s4["max_rhat"]:.4f})</h2>
    <table><thead><tr><th>Dataset</th><th>Rel Noise</th><th>Max R̂</th><th>B₁/₂ (mT)</th><th>Profile Identifiable</th></tr></thead><tbody>{s4_rows}</tbody></table>
  </section>
</body>
</html>
"""


def run_campaign(
    output_dir: str | Path,
    *,
    smoke: bool = False,
    workers: int | None = None,
    device: str = "auto",
    gpu_precision: GPUPrecision = "fp64",
) -> dict[str, Any]:
    out_path = Path(output_dir)
    ckpt_dir = out_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resolved_device = (
        ("cuda" if cuda_available() else "cpu") if device == "auto" else device
    )
    if resolved_device not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device {resolved_device!r}; expected 'cpu' or 'cuda'")

    n_workers = (
        max(1, min(8, os.cpu_count() or 4)) if workers is None else max(1, workers)
    )
    t0 = time.perf_counter()
    print(
        f"Starting heavy campaign (smoke={smoke}, workers={n_workers}, "
        f"device={resolved_device}, precision={gpu_precision}) -> {out_path}",
        flush=True,
    )

    s1 = run_stage1_sw_vs_sse(
        ckpt_dir,
        smoke=smoke,
        workers=n_workers,
        device=resolved_device,
        gpu_precision=gpu_precision,
    )
    s2 = run_stage2_m5_phase_diagram(
        ckpt_dir,
        smoke=smoke,
        workers=n_workers,
        device=resolved_device,
        gpu_precision=gpu_precision,
    )
    s2b = run_stage2b_real_tensor_slice(ckpt_dir, smoke=smoke)
    s3 = run_stage3_global_boed(ckpt_dir, smoke=smoke, workers=n_workers)
    s4 = run_stage4_xu2021_mcmc(ckpt_dir, smoke=smoke, workers=n_workers)

    summary: dict[str, Any] = {
        "smoke": smoke,
        "workers": n_workers,
        "device": resolved_device,
        "gpu_precision": gpu_precision,
        "stage1": s1,
        "stage2": s2,
        "stage2b": s2b,
        "stage3": s3,
        "stage4": s4,
        "total_runtime_s": time.perf_counter() - t0,
    }
    _save_json_atomic(out_path / "heavy_campaign_summary.json", summary)
    (out_path / "heavy_campaign_report.html").write_text(
        _render_campaign_html(summary), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_heavy_campaign.py",
        description="Run the checkpointed multi-hour cry4a benchmark campaign.",
    )
    parser.add_argument("--output-dir", type=str, default="results/heavy_campaign")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution backend ('auto' selects CUDA if PyTorch GPU is present).",
    )
    parser.add_argument(
        "--gpu-precision",
        choices=("fp64", "fp32"),
        default="fp64",
        help="Complex precision for CUDA backend (fp64 recommended on A100/H100).",
    )
    args = parser.parse_args(argv)

    summary = run_campaign(
        args.output_dir,
        smoke=args.smoke,
        workers=args.workers,
        device=args.device,
        gpu_precision=args.gpu_precision,
    )
    print(
        f"Campaign complete in {summary['total_runtime_s']:.2f}s "
        f"(summary: {Path(args.output_dir) / 'heavy_campaign_summary.json'})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
