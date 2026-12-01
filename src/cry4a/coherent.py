"""Spin-coherent electron hopping across the Cry4a radical-pair graph.

Propagates the full block density matrix rho = (+)_s rho_s over all states in
`MechanismConfig` (`RP_C <-> RP_D -> RP_Dprime / RP_E`), preserving electronic
and nuclear spin coherences across inter-pair electron-transfer hops.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import sparse as sp
from scipy.sparse import linalg as spla

from cry4a.hybrid import local_field_vector
from cry4a.mechanisms import _LOSSES, MechanismConfig, State, rate_matrix, sync_pair_rates
from cry4a.observables import time_resolved_b_half
from cry4a.spin import (
    build_hamiltonian,
    haberkorn_sparse_generator,
    pair_operators,
    uniform_step,
)


def _common_nuclear_spins(config: MechanismConfig) -> tuple[float, ...]:
    reference = config.pairs[0].nuclear_spins
    for pair in config.pairs[1:]:
        if pair.nuclear_spins != reference:
            raise ValueError(
                "spin-coherent hopping requires identical nuclear_spins across "
                f"mechanism states, got {reference} vs {pair.nuclear_spins}"
            )
    return reference


def coherent_liouvillian(
    config: MechanismConfig,
    field_T: float,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    *,
    sync_rates: bool = True,
) -> sp.csc_matrix:
    """Block-sparse Liouvillian coupling spin dynamics and coherent inter-site hops."""
    effective = sync_pair_rates(config) if sync_rates else config
    nuclear_spins = _common_nuclear_spins(effective)
    ops = pair_operators(nuclear_spins)
    liouville_dim = ops.dimension**2
    n_states = len(effective.states)
    k_mat = rate_matrix(effective)
    loss_map = dict(_LOSSES)

    if effective.amplification is None:
        magnitude, local_dir = float(field_T), direction
    else:
        magnitude, local_dir = local_field_vector(
            effective.amplification, direction, float(field_T)
        )

    liouville_eye = sp.eye(liouville_dim, dtype=complex, format="csc")
    blocks: list[list[sp.csc_matrix | None]] = [
        [None for _ in range(n_states)] for _ in range(n_states)
    ]

    for i, state in enumerate(effective.states):
        pair = effective.pair_of(state)
        hamiltonian = build_hamiltonian(pair, ops, magnitude, local_dir)
        diag_total_out = -float(k_mat[i, i])
        k_loss_graph = float(getattr(effective.rates, loss_map[state]))
        # Outgoing transfer (including sink transitions to unmodelled states):
        outgoing_transfer = max(0.0, diag_total_out - k_loss_graph)

        if pair.k_singlet == pair.k_triplet:
            site_k_s = pair.k_singlet if not sync_rates else k_loss_graph
            site_k_t = pair.k_triplet if not sync_rates else k_loss_graph
        else:
            site_k_s = pair.k_singlet
            site_k_t = pair.k_triplet

        site_gen = haberkorn_sparse_generator(
            hamiltonian,
            ops,
            site_k_s,
            site_k_t,
            r_std=pair.r_std,
            r_t1=pair.r_t1,
            r_t2=pair.r_t2,
        )
        if outgoing_transfer != 0.0:
            site_gen = site_gen - outgoing_transfer * liouville_eye
        blocks[i][i] = site_gen.tocsc()

        for j in range(n_states):
            if i != j and k_mat[i, j] != 0.0:
                blocks[i][j] = float(k_mat[i, j]) * liouville_eye

    return sp.bmat(blocks, format="csc")


def coherent_hopping_kinetics(
    config: MechanismConfig,
    times: np.ndarray,
    field_T: float | None = None,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    *,
    sync_rates: bool = True,
) -> dict[str, dict[State, np.ndarray]]:
    """Propagate coherent multi-site spin density matrices over `times`.

    Returns a dictionary with:
      - `"populations"`: Tr[rho_s(t)] per state
      - `"singlet_probabilities"`: Tr[P_S rho_s(t)] per state
      - `"observable"`: sum_s w_s Tr[P_S rho_s(t)]
    """
    times = np.asarray(times, dtype=float)
    uniform_step(times)
    applied = config.field_T if field_T is None else float(field_T)
    nuclear_spins = _common_nuclear_spins(config)
    ops = pair_operators(nuclear_spins)
    liouville_dim = ops.dimension**2
    n_states = len(config.states)

    generator = coherent_liouvillian(
        config, applied, direction=direction, sync_rates=sync_rates
    )

    rho0_site = (ops.singlet / np.trace(ops.singlet).real).astype(complex).ravel(order="F")
    initial = np.zeros(n_states * liouville_dim, dtype=complex)
    init_idx = config.states.index(config.initial_state)
    initial[init_idx * liouville_dim : (init_idx + 1) * liouville_dim] = rho0_site

    trajectory = spla.expm_multiply(
        generator,
        initial,
        start=0.0,
        stop=float(times[-1]),
        num=times.size,
        endpoint=True,
    )

    eye_vec = np.eye(ops.dimension, dtype=complex).ravel(order="F")
    singlet_vec = ops.singlet.conj().ravel(order="F")
    populations: dict[State, np.ndarray] = {}
    singlets: dict[State, np.ndarray] = {}
    observable = np.zeros(times.size, dtype=float)

    for s_idx, state in enumerate(config.states):
        sl = slice(s_idx * liouville_dim, (s_idx + 1) * liouville_dim)
        site_traj = trajectory[:, sl]
        populations[state] = np.real(site_traj @ eye_vec)
        singlets[state] = np.real(site_traj @ singlet_vec)
        weight = config.observable_weights.of(state)
        if weight != 0.0:
            observable = observable + weight * singlets[state]

    return {
        "populations": populations,
        "singlet_probabilities": singlets,
        "observable": observable,
    }


def coherent_singlet_yield(
    config: MechanismConfig,
    field_T: float | None = None,
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    *,
    sync_rates: bool = True,
) -> float:
    """Exact total singlet yield across the coherent hopping network via -L^-1 rho0."""
    effective = sync_pair_rates(config) if sync_rates else config
    applied = effective.field_T if field_T is None else float(field_T)
    nuclear_spins = _common_nuclear_spins(effective)
    ops = pair_operators(nuclear_spins)
    liouville_dim = ops.dimension**2
    n_states = len(effective.states)

    generator = coherent_liouvillian(
        effective, applied, direction=direction, sync_rates=sync_rates
    )
    rho0_site = (ops.singlet / np.trace(ops.singlet).real).astype(complex).ravel(order="F")
    initial = np.zeros(n_states * liouville_dim, dtype=complex)
    init_idx = effective.states.index(effective.initial_state)
    initial[init_idx * liouville_dim : (init_idx + 1) * liouville_dim] = rho0_site

    integrated = spla.spsolve(generator, -initial)
    singlet_vec = ops.singlet.conj().ravel(order="F")
    total_yield = 0.0
    for s_idx, state in enumerate(effective.states):
        weight = effective.observable_weights.of(state)
        if weight == 0.0:
            continue
        pair = effective.pair_of(state)
        sl = slice(s_idx * liouville_dim, (s_idx + 1) * liouville_dim)
        phi_s = pair.k_singlet * float(np.real(integrated[sl] @ singlet_vec))
        total_yield += weight * phi_s
    return float(total_yield)


def coherent_observable_vs_field(
    config: MechanismConfig,
    times: np.ndarray,
    fields_T: Sequence[float],
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    *,
    sync_rates: bool = True,
) -> np.ndarray:
    """Field-resolved spin-coherent observable of shape (len(fields_T), len(times))."""
    return np.vstack(
        [
            coherent_hopping_kinetics(
                config,
                times,
                field_T=float(field),
                direction=direction,
                sync_rates=sync_rates,
            )["observable"]
            for field in fields_T
        ]
    )


def coherent_time_resolved_b_half(
    config: MechanismConfig,
    times: np.ndarray,
    fields_T: Sequence[float],
    direction: Sequence[float] = (0.0, 0.0, 1.0),
    *,
    sync_rates: bool = True,
) -> np.ndarray:
    """Time-resolved B_1/2(t) from full spin-coherent hopping across `fields_T`."""
    traces = coherent_observable_vs_field(
        config, times, fields_T, direction=direction, sync_rates=sync_rates
    )
    return time_resolved_b_half(fields_T, traces)
