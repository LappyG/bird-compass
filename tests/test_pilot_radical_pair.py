"""
Seed test suite for the Cry4a radical-pair identifiability thesis.

Covers (mapping to blueprint sections):
  - Kinetic core of the mechanism graph (C <-> D, losses, PCET sink)  [Mechanism graph / H2]
  - H2: structural non-identifiability of D-state recombination vs PCET [Falsifiable hypotheses]
  - G2 falsification route: degeneracy breaks if the PCET product is visible [Red-team review]
  - Minimal Haberkorn spin dynamics against analytic results           [Weeks 3-5 simulator]
  - Orientation dependence of singlet yield (compass physics)          [RQ1]

Run:  python3 -m pytest cry4a_radical_pair_tests.py -v
"""

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.integrate import solve_ivp

trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

# ---------------------------------------------------------------------------
# Kinetic core (reduced model: populations only)
# ---------------------------------------------------------------------------

def kinetic_traj(kCD, kDC, kC, krec, kpcet, t):
    """C <-> D with first-order losses: C -> kC, D -> krec + kpcet (invisible sink)."""
    K = np.array([[-(kCD + kC), kDC],
                  [kCD, -(kDC + krec + kpcet)]])
    x0 = np.array([1.0, 0.0])
    return np.array([expm(K * ti) @ x0 for ti in t])


def kinetic_traj_with_E(kCD, kDC, kC, krec, kpcet, kE, t, wE):
    """PCET populates a downstream state E (e.g. FAD.-/TyrO. pair) that the
    observable may partially see with weight wE."""
    K = np.array([[-(kCD + kC), kDC, 0.0],
                  [kCD, -(kDC + krec + kpcet), 0.0],
                  [0.0, kpcet, -kE]])
    x0 = np.array([1.0, 0.0, 0.0])
    X = np.array([expm(K * ti) @ x0 for ti in t])
    return X[:, 0] + X[:, 1] + wE * X[:, 2]


T = np.linspace(0, 2e-6, 400)
KCD, KDC, KC = 5e6, 1e6, 1e5


def test_population_decay_monotone():
    """Total population must decay monotonically and stay non-negative."""
    pop = kinetic_traj(KCD, KDC, KC, 1.0e6, 1.0e6, T).sum(axis=1)
    assert np.all(np.diff(pop) <= 1e-12)
    assert pop.min() >= 0.0


def test_h2_sink_degeneracy_exact():
    """H2: (k_rec, k_pcet) splits with equal sum give identical observables."""
    splits = [(2.0e6, 0.0), (1.5e6, 0.5e6), (1.0e6, 1.0e6), (0.0, 2.0e6)]
    Y = [kinetic_traj(KCD, KDC, KC, kr, kp, T).sum(axis=1) for kr, kp in splits]
    for y in Y[1:]:
        assert np.abs(Y[0] - y).max() < 1e-12


def test_h2_jacobian_rank_one():
    """Sensitivity matrix wrt (k_rec, k_pcet) is rank 1 -> FIM singular."""
    eps = 1.0
    base = kinetic_traj(KCD, KDC, KC, 1.0e6, 1.0e6, T).sum(axis=1)
    d1 = (kinetic_traj(KCD, KDC, KC, 1.0e6 + eps, 1.0e6, T).sum(axis=1) - base) / eps
    d2 = (kinetic_traj(KCD, KDC, KC, 1.0e6, 1.0e6 + eps, T).sum(axis=1) - base) / eps
    sv = np.linalg.svd(np.column_stack([d1, d2]), compute_uv=False)
    assert sv[1] / sv[0] < 1e-10


def test_h2_breaks_when_product_visible():
    """G2: a 5% observable weight on E restores measurability (falsification route)."""
    y1 = kinetic_traj_with_E(KCD, KDC, KC, 1.5e6, 0.5e6, 5e5, T, wE=0.05)
    y2 = kinetic_traj_with_E(KCD, KDC, KC, 0.5e6, 1.5e6, 5e5, T, wE=0.05)
    assert np.abs(y1 - y2).max() > 1e-3


# ---------------------------------------------------------------------------
# Minimal Haberkorn spin dynamics
# ---------------------------------------------------------------------------

_sx = 0.5 * np.array([[0, 1], [1, 0]], dtype=complex)
_sy = 0.5 * np.array([[0, -1j], [1j, 0]], dtype=complex)
_sz = 0.5 * np.array([[1, 0], [0, -1]], dtype=complex)
_I2 = np.eye(2)


def two_electron_ops(nucleus=False):
    if nucleus:
        S1 = [np.kron(np.kron(a, _I2), _I2) for a in (_sx, _sy, _sz)]
        S2 = [np.kron(np.kron(_I2, a), _I2) for a in (_sx, _sy, _sz)]
        I1 = [np.kron(np.kron(_I2, _I2), a) for a in (_sx, _sy, _sz)]
        d = 8
    else:
        S1 = [np.kron(a, _I2) for a in (_sx, _sy, _sz)]
        S2 = [np.kron(_I2, a) for a in (_sx, _sy, _sz)]
        I1, d = None, 4
    S1S2 = sum(S1[i] @ S2[i] for i in range(3))
    PS = 0.25 * np.eye(d) - S1S2          # singlet projector for two spin-1/2
    return S1, S2, I1, PS, np.eye(d) - PS


def propagate_ps(H, kS, kT, t):
    """Haberkorn evolution from a singlet-born pair; returns Tr[P_S rho(t)]."""
    d = H.shape[0]
    _, _, _, PS, PT = two_electron_ops(nucleus=(d == 8))
    K = 0.5 * (kS * PS + kT * PT)
    rho0 = (PS / np.trace(PS)).astype(complex)

    def rhs(ti, y):
        rho = y.reshape((d, d))
        return (-1j * (H @ rho - rho @ H) - (K @ rho + rho @ K)).ravel()

    sol = solve_ivp(rhs, (t[0], t[-1]), rho0.ravel(), t_eval=t,
                    method="RK45", rtol=1e-9, atol=1e-13)
    assert sol.success, sol.message
    return np.array([np.trace(PS @ sol.y[:, i].reshape((d, d))).real
                     for i in range(sol.y.shape[1])])


def singlet_yield(H, kS, kT, t):
    return trapz(kS * propagate_ps(H, kS, kT, t), t)


def test_spin_propagator_matches_analytic_st0_oscillation():
    """No decay, H = w1*S1z + w2*S2z: P_S(t) = cos^2((w1-w2) t / 2) exactly."""
    S1, S2, _, _, _ = two_electron_ops()
    w1, w2 = 5.0e6, -3.0e6
    H = w1 * S1[2] + w2 * S2[2]
    t = np.linspace(0, 3e-6, 500)
    ps_num = propagate_ps(H, 0.0, 0.0, t)
    ps_ana = np.cos(0.5 * (w1 - w2) * t) ** 2
    assert np.abs(ps_num - ps_ana).max() < 1e-6


@pytest.mark.parametrize("Om,k", [(5.0e6, 1.0e7), (5.0e7, 1.0e7)])
def test_singlet_yield_matches_analytic_equal_rates(Om, k):
    """kS = kT = k with S-T0 mixing at Om: Phi_S = (1/2)(1 + k^2/(k^2+Om^2))."""
    S1, S2, _, _, _ = two_electron_ops()
    H = Om * S1[2]
    t = np.linspace(0, 30.0 / k, 4000)
    phi = singlet_yield(H, k, k, t)
    expected = 0.5 * (1.0 + k**2 / (k**2 + Om**2))
    assert abs(phi - expected) < 1e-4


def test_singlet_yield_unity_without_mixing():
    """Identical Larmor frequencies -> no S-T0 mixing -> Phi_S = 1.

    Grid must be dense enough that trapezoid error O((kh)^2) sits below the
    1e-6 bound; kh = 30/20000 gives ~2e-7."""
    S1, S2, _, _, _ = two_electron_ops()
    H = 3.0e6 * (S1[2] + S2[2])
    k = 1.0e7
    t = np.linspace(0, 30.0 / k, 20001)
    assert abs(singlet_yield(H, k, k, t) - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# Orientation dependence (Earth-field scale, one nitrogen-like nucleus)
# ---------------------------------------------------------------------------

GAMMA_E = 1.760859630e11          # rad s^-1 T^-1
B_EARTH = 50e-6                   # T
W0 = GAMMA_E * B_EARTH            # ~8.8e6 rad/s


def H_zeeman_hyperfine(theta, avec):
    """Field at polar angle theta in the radical frame; hyperfine A on spin 1."""
    S1, S2, I1, _, _ = two_electron_ops(nucleus=True)
    n = (np.sin(theta), 0.0, np.cos(theta))
    H = sum(W0 * n[i] * (S1[i] + S2[i]) for i in range(3))
    H += sum(avec[i] * (S1[i] @ I1[i]) for i in range(3))
    return H


def test_isotropic_hyperfine_orientation_invariance():
    """Isotropic A: singlet yield must not depend on field direction."""
    k = 5e6
    t = np.linspace(0, 30.0 / k, 3000)
    phis = [singlet_yield(H_zeeman_hyperfine(th, (1e8, 1e8, 1e8)), k, k, t)
            for th in (0.0, np.pi / 4, np.pi / 2)]
    assert max(phis) - min(phis) < 1e-6


def test_axial_hyperfine_orientation_dependence():
    """Axial A: yield must depend on field direction (compass mechanism)."""
    k = 5e6
    t = np.linspace(0, 30.0 / k, 3000)
    phi_par = singlet_yield(H_zeeman_hyperfine(0.0, (0.0, 0.0, 2e8)), k, k, t)
    phi_perp = singlet_yield(H_zeeman_hyperfine(np.pi / 2, (0.0, 0.0, 2e8)), k, k, t)
    assert abs(phi_par - phi_perp) > 1e-3


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
