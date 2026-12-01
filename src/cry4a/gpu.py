"""Optional CUDA GPU acceleration (PyTorch) for multi-nucleus SSE and M5 sweeps.

Designed specifically for A100 / H100 GPUs (native FP64 Tensor Cores) while
keeping `cry4a` zero-dependency on CPU-only machines. Importing this module
does not require PyTorch until a GPU routine is invoked.
"""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np

from cry4a.spin import (
    GAMMA_E,
    G_FREE,
    RadicalPair,
    _singlet_born_state,
    _singlet_random_phase_states,
    build_hamiltonian,
    build_sparse_hamiltonian,
    fibonacci_sphere_directions,
    haberkorn_generator,
    pair_operators,
    sparse_pair_operators,
    uniform_step,
)

GPUPrecision = Literal["fp64", "fp32"]


def cuda_available() -> bool:
    """Return True if PyTorch is installed and a CUDA GPU is available."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _require_torch():
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for cry4a.gpu; install with `pip install cry4a[gpu]`."
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device requested, but torch.cuda.is_available() is False."
        )
    return torch


def _resolve_complex_dtype(torch_mod, precision: GPUPrecision):
    if precision == "fp64":
        return torch_mod.complex128
    if precision == "fp32":
        return torch_mod.complex64
    raise ValueError(f"Unsupported GPU precision {precision!r}; expected 'fp64' or 'fp32'")


def build_gpu_sse_propagator(
    pair: RadicalPair,
    field_T: float,
    step_s: float,
    *,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    jump_dt_s: float = 1.0e-9,
    device: str = "cuda",
    precision: GPUPrecision = "fp64",
):
    """Build exact matrix-exponential GPU propagator `exp(A_eff * dt)` once per case.

    Because Larmor precession at 21.6 mT (~3.8 GHz) is exponentiated analytically
    into `U = matrix_exp(A_eff * dt)`, the jump timestep `dt` depends only on
    `r_std` rather than the magnetic field strength — eliminating the ~50x high-field
    substep penalty of explicit RK4.
    """
    torch = _require_torch()
    dev = torch.device(device)
    cdtype = _resolve_complex_dtype(torch, precision)

    ops = sparse_pair_operators(pair.nuclear_spins)
    hamiltonian = build_sparse_hamiltonian(pair, ops, field_T, direction)
    eff_gen_np = (
        -1j * hamiltonian
        - 0.5 * (pair.k_singlet * ops.singlet + pair.k_triplet * ops.triplet)
    ).toarray()

    with torch.inference_mode():
        a_gpu = torch.from_numpy(eff_gen_np).to(device=dev, dtype=cdtype)
        del eff_gen_np
        if pair.r_std == 0.0:
            substeps = 1
            jump_prob = 0.0
            u_gpu = torch.linalg.matrix_exp(a_gpu * float(step_s))
        else:
            substeps = max(
                1,
                int(np.ceil(float(step_s) / float(jump_dt_s))),
                int(np.ceil(float(step_s) * pair.r_std / 0.05)),
            )
            dt = float(step_s) / substeps
            jump_prob = 1.0 - float(np.exp(-pair.r_std * dt))
            u_gpu = torch.linalg.matrix_exp(a_gpu * dt)
        del a_gpu

    return ops, u_gpu, substeps, jump_prob


def empty_cuda_cache() -> None:
    """Release cached PyTorch CUDA allocations between large dimension steps."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_sse_singlet_probability_from_propagator(
    ops,
    u_gpu,
    substeps: int,
    jump_prob: float,
    times: np.ndarray,
    *,
    n_trajectories: int,
    seed: int = 0,
    device: str = "cuda",
    precision: GPUPrecision = "fp64",
) -> np.ndarray:
    """Propagate `n_trajectories` SSE wavefunctions on GPU using a cached `U` matrix.

    Uses branchless masked tensor projections and GPU-buffered observables so the
    inner loop incurs zero CPU-GPU stream synchronizations.
    """
    torch = _require_torch()
    dev = torch.device(device)
    cdtype = _resolve_complex_dtype(torch, precision)
    rdtype = torch.float64 if cdtype == torch.complex128 else torch.float32
    times = np.asarray(times, dtype=float)
    nuc_dim = ops.nuclear_dimension
    dim = ops.dimension

    rng = np.random.default_rng(seed)
    psi_np = _singlet_random_phase_states(ops, n_trajectories, rng)

    with torch.inference_mode():
        psi = torch.from_numpy(psi_np).to(device=dev, dtype=cdtype)
        psi_dev = psi.device
        tgen = torch.Generator(device=psi_dev)
        tgen.manual_seed(int(seed) + 10_000)
        probs_gpu = torch.empty(times.size, device=psi_dev, dtype=rdtype)
        psi4 = psi.view(4, nuc_dim, n_trajectories)
        probs_gpu[0] = 0.5 * (psi4[1] - psi4[2]).abs().square().sum(dim=0).mean()

        if jump_prob > 0.0:
            ones_n = torch.ones(n_trajectories, device=psi_dev, dtype=rdtype)
            zeros_n = torch.zeros(n_trajectories, device=psi_dev, dtype=rdtype)
            half_n = torch.full((n_trajectories,), 0.5, device=psi_dev, dtype=rdtype)
            zeros_slice = torch.zeros(
                (nuc_dim, n_trajectories), device=psi_dev, dtype=cdtype
            )

        for idx in range(1, times.size):
            for _ in range(substeps):
                psi = u_gpu @ psi
                if jump_prob > 0.0:
                    psi4 = psi.view(4, nuc_dim, n_trajectories)
                    do_jump = (
                        torch.rand(
                            (1, n_trajectories),
                            device=psi_dev,
                            dtype=rdtype,
                            generator=tgen,
                        )
                        < jump_prob
                    )
                    norm_sq = (psi4.real.square() + psi4.imag.square()).sum(dim=(0, 1))
                    diff = 0.5 * (psi4[1] - psi4[2])
                    s_sq = 2.0 * (diff.real.square() + diff.imag.square()).sum(dim=0)
                    safe_norm = torch.where(norm_sq > 0.0, norm_sq, ones_n)
                    p_singlet = torch.where(norm_sq > 0.0, s_sq / safe_norm, half_n)
                    choose_s = (
                        torch.rand(
                            (1, n_trajectories),
                            device=psi_dev,
                            dtype=rdtype,
                            generator=tgen,
                        )
                        < p_singlet.unsqueeze(0)
                    )
                    avg = 0.5 * (psi4[1] + psi4[2])
                    proj0 = torch.where(choose_s, zeros_slice, psi4[0])
                    proj3 = torch.where(choose_s, zeros_slice, psi4[3])
                    proj1 = torch.where(choose_s, diff, avg)
                    proj2 = torch.where(choose_s, -diff, avg)
                    proj_sq = (
                        proj0.real.square()
                        + proj0.imag.square()
                        + proj1.real.square()
                        + proj1.imag.square()
                        + proj2.real.square()
                        + proj2.imag.square()
                        + proj3.real.square()
                        + proj3.imag.square()
                    ).sum(dim=0)
                    safe_proj = torch.where(proj_sq > 0.0, proj_sq, ones_n)
                    scale = torch.where(
                        proj_sq > 0.0, torch.sqrt(norm_sq / safe_proj), zeros_n
                    ).unsqueeze(0)
                    new0 = torch.where(do_jump, proj0 * scale, psi4[0])
                    new1 = torch.where(do_jump, proj1 * scale, psi4[1])
                    new2 = torch.where(do_jump, proj2 * scale, psi4[2])
                    new3 = torch.where(do_jump, proj3 * scale, psi4[3])
                    psi = torch.stack((new0, new1, new2, new3), dim=0).reshape(
                        dim, n_trajectories
                    )

            psi4 = psi.view(4, nuc_dim, n_trajectories)
            probs_gpu[idx] = 0.5 * (psi4[1] - psi4[2]).abs().square().sum(dim=0).mean()

        return probs_gpu.detach().cpu().numpy().astype(float)


def gpu_sse_singlet_yield(
    pair: RadicalPair,
    field_T: float,
    *,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    n_trajectories: int = 256,
    seed: int = 0,
    n_time_steps: int = 801,
    jump_dt_s: float = 1.0e-9,
    device: str = "cuda",
    precision: GPUPrecision = "fp64",
) -> float:
    """Single-call GPU Hilbert-space SSE singlet yield matching `sse_singlet_yield`."""
    if pair.k_singlet <= 0.0 or pair.k_triplet <= 0.0:
        raise ValueError("gpu_sse_singlet_yield requires positive k_singlet and k_triplet")

    k_min = min(pair.k_singlet, pair.k_triplet)
    times = np.linspace(0.0, 12.0 / k_min, n_time_steps)
    step = uniform_step(times)
    ops, u_gpu, substeps, jump_prob = build_gpu_sse_propagator(
        pair,
        field_T,
        step,
        direction=direction,
        jump_dt_s=jump_dt_s,
        device=device,
        precision=precision,
    )
    probs = gpu_sse_singlet_probability_from_propagator(
        ops,
        u_gpu,
        substeps,
        jump_prob,
        times,
        n_trajectories=n_trajectories,
        seed=seed,
        device=device,
        precision=precision,
    )
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(pair.k_singlet * trapezoid(probs, times))


def gpu_batched_singlet_yields_for_vectors(
    pair: RadicalPair,
    field_vectors_T: np.ndarray,
    *,
    batch_size: int = 64,
    device: str = "cuda",
    precision: GPUPrecision = "fp64",
) -> np.ndarray:
    """Exact Liouvillian singlet yields over a batch of 3D field vectors (M, 3) on GPU.

    Precomputes the field-independent Liouvillian `L0` and three Cartesian Zeeman
    generators `(Lx, Ly, Lz)` once, then solves `L(B) vec(rho) = -vec(rho0)` in
    batches via `torch.linalg.solve`.
    """
    if pair.k_singlet <= 0.0 or pair.k_triplet <= 0.0:
        raise ValueError("gpu_batched_singlet_yields requires positive k_singlet and k_triplet")
    field_vectors_T = np.asarray(field_vectors_T, dtype=float)
    if field_vectors_T.ndim != 2 or field_vectors_T.shape[1] != 3:
        raise ValueError(f"Expected field_vectors_T shape (M, 3), got {field_vectors_T.shape}")

    torch = _require_torch()
    dev = torch.device(device)
    cdtype = _resolve_complex_dtype(torch, precision)

    ops = pair_operators(pair.nuclear_spins)
    dim = ops.dimension
    dim2 = dim * dim
    eye_d = np.eye(dim, dtype=complex)

    h0 = build_hamiltonian(pair, ops, 0.0)
    l0_np = haberkorn_generator(
        h0,
        ops,
        pair.k_singlet,
        pair.k_triplet,
        r_std=pair.r_std,
        r_t1=pair.r_t1,
        r_t2=pair.r_t2,
    )
    l_axes_np = []
    for i in range(3):
        z_i = GAMMA_E * (ops.S1[i] + ops.S2[i])
        if pair.delta_g != 0.0:
            z_i = z_i + 0.5 * (pair.delta_g / G_FREE) * GAMMA_E * (ops.S1[i] - ops.S2[i])
        l_axes_np.append(-1j * (np.kron(eye_d, z_i) - np.kron(z_i.T, eye_d)))

    rhs_np = -_singlet_born_state(ops).ravel(order="F")[:, np.newaxis]
    singlet_vec_np = ops.singlet.conj().ravel(order="F")

    out = np.empty(field_vectors_T.shape[0], dtype=float)
    with torch.inference_mode():
        l0_g = torch.from_numpy(l0_np).to(device=dev, dtype=cdtype)
        lx_g = torch.from_numpy(l_axes_np[0]).to(device=dev, dtype=cdtype)
        ly_g = torch.from_numpy(l_axes_np[1]).to(device=dev, dtype=cdtype)
        lz_g = torch.from_numpy(l_axes_np[2]).to(device=dev, dtype=cdtype)
        rhs_g = torch.from_numpy(rhs_np).to(device=dev, dtype=cdtype)
        singlet_g = torch.from_numpy(singlet_vec_np).to(device=dev, dtype=cdtype)

        b_gpu = torch.from_numpy(field_vectors_T).to(device=dev, dtype=cdtype)
        for start in range(0, field_vectors_T.shape[0], batch_size):
            stop = min(field_vectors_T.shape[0], start + batch_size)
            bsz = stop - start
            b_chunk = b_gpu[start:stop]
            l_batch = (
                l0_g.unsqueeze(0)
                + b_chunk[:, 0].view(bsz, 1, 1) * lx_g
                + b_chunk[:, 1].view(bsz, 1, 1) * ly_g
                + b_chunk[:, 2].view(bsz, 1, 1) * lz_g
            )
            rhs_batch = rhs_g.unsqueeze(0).expand(bsz, dim2, 1)
            sol = torch.linalg.solve(l_batch, rhs_batch).squeeze(-1)
            yields = pair.k_singlet * torch.real(sol @ singlet_g)
            out[start:stop] = yields.detach().cpu().numpy()

    return out


def gpu_powder_singlet_yield(
    pair: RadicalPair,
    field_T: float,
    *,
    n_orientations: int = 32,
    use_sse: bool = True,
    n_trajectories: int = 512,
    seed: int = 0,
    n_time_steps: int = 801,
    jump_dt_s: float = 1.0e-9,
    batch_size: int = 64,
    device: str = "cuda",
    precision: GPUPrecision = "fp64",
) -> float:
    """Isotropic orientational (powder) average of singlet yield on CUDA GPU."""
    dirs = fibonacci_sphere_directions(n_orientations)
    if not use_sse:
        vecs = float(field_T) * dirs
        yields = gpu_batched_singlet_yields_for_vectors(
            pair,
            vecs,
            batch_size=batch_size,
            device=device,
            precision=precision,
        )
        return float(np.mean(yields))

    vals = []
    for idx, d in enumerate(dirs):
        vals.append(
            gpu_sse_singlet_yield(
                pair,
                field_T,
                direction=tuple(float(x) for x in d),
                n_trajectories=n_trajectories,
                seed=seed + idx,
                n_time_steps=n_time_steps,
                jump_dt_s=jump_dt_s,
                device=device,
                precision=precision,
            )
        )
        empty_cuda_cache()
    return float(np.mean(vals))
