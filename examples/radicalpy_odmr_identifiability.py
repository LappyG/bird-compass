#! /usr/bin/env python
"""Structural identifiability of a RadicalPy ODMR sweep.

RadicalPy supplies the forward model; cry4a.structural supplies the analysis.
Nothing here touches cry4a.spin, so the Haberkorn test suite is unaffected --
this only asks which physical parameters an ODMR frequency sweep can determine.

The simulated system follows RadicalPy's own examples/tr_odmr.py: a flavin
anion / tryptophan cation pair with the N5 nitrogen, at B0 = 21.6 mT, which is
also the MagLOV operating point (Abrahams et al., Nature 649, 1172-1179, 2026).

Parameters analysed, all rate constants and therefore analysed in log-space:
    krec  -- singlet-selective recombination (Haberkorn)
    kesc  -- spin-independent escape (HaberkornFree)
    kSTD  -- singlet-triplet dephasing

Two observables are compared, and the comparison is the point:
    product_yield_sums -- raw integrated yield per RF frequency
    MARY               -- the same response, normalised

RESULT: both give rank 3/3 -- all three rates are identifiable from a single
ODMR frequency sweep. The normalised observable is also the better conditioned
of the two, by roughly 6-11x:

    product_yield_sums   ratios [1.  0.061  0.010]
    MARY                 ratios [1.  0.399  0.115]

That was not the expected outcome. Normalising an observable divides out overall
scale, so the prior expectation was that a parameter acting mainly on amplitude
would become invisible in MARY while surviving in the raw yield. It does not
happen here: MARY is normalised in a way that emphasises the frequency-dependent
structure, and that structure is what carries the parameter information, so
removing the common-mode scale improves conditioning instead of destroying it.

Worth stating plainly because the intuition "normalising throws information
away" is common and, for this observable, wrong.

Requires radicalpy (`pip install radicalpy`). Deliberately kept out of the cry4a
package and its test suite, which depend on numpy/scipy only.

Run:  python examples/radicalpy_odmr_identifiability.py
"""

from __future__ import annotations

import numpy as np

try:
    import radicalpy as rp
    from radicalpy import relaxation
    from radicalpy.experiments import odmr
    from radicalpy.simulation import State
except ImportError as exc:  # pragma: no cover - optional dependency
    raise SystemExit(
        "This example needs radicalpy: pip install radicalpy\n"
        f"(import failed: {exc})"
    )

from cry4a.structural import analyze_model

PARAMETER_NAMES = ("krec", "kesc", "kSTD")
TRUTH = np.array([1.1e7, 7.0e6, 1.0e8])
"""Values from RadicalPy's examples/tr_odmr.py, not measurements."""

B0_MT = 21.6
B1_MT = 0.3
RF_SWEEP_MT = np.arange(14.0, 28.0, 0.5)
TIME_S = np.arange(0.0, 1.0e-6, 20.0e-9)


def _build_simulation() -> "rp.simulation.LiouvilleSimulation":
    """Flavin anion / tryptophan cation pair with the N5 nitrogen."""
    flavin = rp.simulation.Molecule.fromdb("flavin_anion", ["N5"])
    trp = rp.simulation.Molecule.fromdb("tryptophan_cation", [])
    return rp.simulation.LiouvilleSimulation([flavin, trp])


def make_forward_model(simulation, observable: str):
    """Return f(params) -> observable vector over the RF sweep.

    Args:
        simulation: A RadicalPy Liouville simulation object.
        observable: Key of the odmr result dict to extract, either
            "product_yield_sums" (raw) or "MARY" (normalised).
    """

    def forward(params: np.ndarray) -> np.ndarray:
        krec, kesc, k_std = (float(v) for v in params)
        result = odmr(
            simulation,
            init_state=State.TRIPLET,
            obs_state=State.SINGLET,
            time=TIME_S,
            D=0.0,
            J=0.0,
            B0=B0_MT,
            B1=B1_MT,
            B1_freq=RF_SWEEP_MT,
            kinetics=[
                rp.kinetics.Haberkorn(krec, State.SINGLET),
                rp.kinetics.HaberkornFree(kesc),
            ],
            relaxations=[relaxation.SingletTripletDephasing(k_std)],
        )
        return np.asarray(result[observable], dtype=float)

    return forward


def main() -> int:
    simulation = _build_simulation()

    print(__doc__.split("Run:")[0].rstrip())
    print(f"RF sweep: {len(RF_SWEEP_MT)} points, {RF_SWEEP_MT[0]}-{RF_SWEEP_MT[-1]} mT")
    print(f"B0 = {B0_MT} mT, B1 = {B1_MT} mT, window = {TIME_S[-1]:.1e} s")
    print()

    for observable in ("product_yield_sums", "MARY"):
        report = analyze_model(
            make_forward_model(simulation, observable),
            TRUTH,
            PARAMETER_NAMES,
            log_space=True,
        )
        label = "raw" if observable == "product_yield_sums" else "normalised"
        print(f"--- {observable}  ({label}) ---")
        print(f"  rank   : {report.rank}/{len(PARAMETER_NAMES)}")
        print(
            "  ratios : "
            + np.array2string(report.singular_value_ratios, precision=3)
        )
        for direction in report.degenerate_directions:
            print(f"  null   : {report.describe_direction(direction)}")
        if not report.degenerate_directions:
            print("  null   : none - all parameters identifiable")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
