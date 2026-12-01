# bird-compass

[![tests](https://github.com/LappyG/bird-compass/actions/workflows/tests.yml/badge.svg)](https://github.com/LappyG/bird-compass/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.10%20–%203.14-blue)](https://www.python.org/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![deps](https://img.shields.io/badge/deps-numpy%20%2B%20scipy-lightgrey)](pyproject.toml)

**A radical-pair spin simulator that asks which magnetoreception mechanisms are actually distinguishable from data — and proves when they are not.**

Birds appear to sense the Earth's magnetic field through radical-pair chemistry in the retinal protein cryptochrome 4a. Several molecular mechanisms are under active debate: a single FAD–tryptophan pair, composite pairs at the third and fourth tryptophan, proton-coupled electron transfer branches, and a hybrid radical-pair/magnetite scheme. Most modelling work asks *which mechanism is right*.

This package asks the prior question: **can the published measurement types tell them apart at all?** Sometimes the answer is provably no — and knowing exactly which parameter combinations are invisible is more useful than another fit.

It implements Haberkorn spin dynamics with singlet–triplet dephasing over an extended mechanism graph, plus a sensitivity-rank engine that certifies when parameters are *structurally* non-identifiable and names the offending combination.

> **What this is:** a working simulator with 245 tests and five concrete results (below). Every rate constant is a documented placeholder, not a measurement — see [Data contract](#data-contract). No machine learning; the identifiability results are linear algebra.
>
> The `docs/archive/` folder contains exploratory planning documents written while scoping the project. They are working notes, not submitted or peer-reviewed work.

---

## Quick start

Requires Python ≥ 3.10, numpy and scipy only. CI runs the suite on Python 3.10–3.14; verified locally on 3.10 (numpy 2.2 / scipy 1.15) and 3.14 (numpy 2.5 / scipy 1.18).

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -e '.[test]'
```

Run the test suite (245 tests, ~2 min):

```bash
.venv/bin/python -m pytest
```

Run a mechanism and print its observables:

```bash
.venv/bin/python -m cry4a.simulate --mechanism M4
```

```bash
.venv/bin/python -m cry4a.simulate --mechanism M5 --r-std 4.5e7
```

Or use it as a library:

```python
from cry4a.mechanisms import build_mechanism
from cry4a.simulate import run_simulation

config = build_mechanism("M4", r_std=4.5e7)   # dephasing in s^-1
result = run_simulation(config)               # dict of observables, deterministic
```

All runs are bit-for-bit reproducible — there is no stochastic component in v0.1, and `seed` is carried through the config and echoed in the result so later milestones can adopt it without changing the output contract.

---

## Key results

### 1. Two rate constants are exactly non-identifiable — unless the PCET product is visible

D-state recombination (`k_rec`) and D-state PCET (`k_PCET`) both drain `RP_D` into products the measurement cannot see, so they enter the Liouvillian **only through their sum**. No magnetic measurement can separate them.

```
$ python -m cry4a.simulate --mechanism M4

RP_E invisible : ratios=[1.000e+00 3.986e-17]  rank=1/2
  null direction: +0.707*k_rec -0.707*k_PCET
RP_E at 5%     : ratios=[1.    0.009]  rank=2/2
```

The second singular value sits at machine precision (σ₂/σ₁ ≈ 4×10⁻¹⁷) — a **structural**, not practical, non-identifiability. It rises by ~15 orders of magnitude once the PCET product `RP_E` carries just 5% observable weight.

This matters because the PCET endpoint is *not* a dead end: Luo et al. (2026) show it produces a tyrosyl radical, i.e. a **new radical pair** with its own magnetic response. So the degeneracy is a falsifiable experimental question, not a modelling assumption — the mechanism graph here includes `RP_E` and `RP_Dprime` as first-class states for exactly that reason.

### 2. The hybrid-compass discriminator is reproduced from first principles

Hore (2026) proposes that a magnetite particle amplifies the geomagnetic field at the radical pair, and predicts the two mechanisms separate in an applied-field sweep. Implementing only the dipolar physics reproduces that signature:

```
  B_app / mT       M5 hybrid     M3 standard
        2.80   +1.478014e-01   -5.278940e-03
        3.00   +1.245492e-01   -5.374948e-03
        3.20   +1.478028e-01   -5.456250e-03
       10.00   -5.947867e-03   -6.043176e-03

  peak/median sharpness: M5 24.8  vs  M3 1.6
```

A sharp feature centred on `B₀` (3.025 mT, FWHM ≈ 1.35 mT) against a smooth standard-model response. The mechanism is a **cancellation**: at θ = 90° the dipolar field opposes the applied field, so the total collapses to `|B_app − B₀|` while the axial pair sits at `B_app + 2B₀`.

### 3. Measured dephasing erodes spin-based discrimination — but not the kinetic degeneracy

Singlet–triplet dephasing has been measured at `r_STD ≈ 3–6 × 10⁷ s⁻¹`, which is **30–60× faster than recombination** and 4–7× faster than geomagnetic precession. Turning it on is decisive:

| `r_STD` / s⁻¹ | MFE retained | M5-vs-M3 separation |
|---:|---:|---:|
| 0 | 100% | **20.7×** |
| 3×10⁷ | 12.1% | 1.9× |
| 6×10⁷ | 5.6% | **1.4×** |
| 10⁹ | −4.4% *(sign flip)* | 1.3× |

Meanwhile **H2 is completely untouched** — identical singular values to every digit at `r_STD` = 0, 4.5×10⁷ and 10⁹, because it is a kinetic-layer result and dephasing acts only on the spin layer.

That contrast is the substantive finding: **kinetic degeneracies are robust; spin-based discrimination is fragile.** Any identifiability claim computed without dephasing is optimistic.

### 4. An accumulated readout costs one identifiable rate per missing time gate

The flavoprotein ODMR experiments do not measure a microsecond transient. Meng et al. (ref 11) report contrast building over ~0.5–1 s from long-lived states formed by "redox or (de)protonation reactions", so the measurement integrates over many excitation cycles. Modelling that as a partitioned integral of the observable gives a sharp rule:

| Observable | Rank over 4 rate constants |
|---|---|
| Time-resolved trace (400 samples) | **4/4** |
| Accumulated, 1 gate | **1/4** |
| Accumulated, 2 gates | 2/4 |
| Accumulated, 3 gates | 3/4 |
| Accumulated, 4+ gates | 4/4 |

**Rank = min(gates, parameters), exactly.** Each additional readout window buys precisely one more identifiable direction, so identifying *n* rate constants from a gated readout requires at least *n* gates. Physically these are pulsed measurements with a variable readout delay — something Meng et al. already perform.

**This tightens result 1.** Making `RP_E` observable is *necessary but not sufficient* to break the H2 degeneracy:

| | RP_E invisible | RP_E at 5% weight |
|---|---|---|
| Accumulated, 1 gate | 1/2 | **1/2 — still degenerate** |
| Accumulated, 2 gates | 1/2 | 2/2 |
| Time-resolved | 1/2 | 2/2 |

With `RP_E` unobserved the degeneracy is structural and no readout scheme touches it — rank stays 1/2 even at 20 gates. But once `RP_E` is visible, a *fully accumulated* measurement still cannot separate `k_rec` from `k_PCET`. The falsification route needs **both** an observable PCET product **and** at least two-gate time resolution. A single steady-state number is not enough, however visible the product.

### 5. A rate is only measurable when `k·T ≈ 1` — in both directions

Rate constants span orders of magnitude, so the meaningful sensitivity is `∂y/∂ln k = k·∂y/∂k`, not `∂y/∂k`. This is not cosmetic. Because `d/dk e^{−kt} → −t` as `k → 0`, the *absolute* Jacobian saturates at a non-zero constant and will call an unmeasurably slow rate identifiable. The log-sensitivity vanishes instead.

Singular-value ratio for `(k_rec, k_Dprime)`, log-parameterised:

| Window | k = 5×10⁵ | 10⁴ | 10² | 1 s⁻¹ |
|---|---|---|---|---|
| **2 µs** *(shipped)* | **0.177** | 6.4×10⁻³ | 6.5×10⁻⁵ | 6.5×10⁻⁷ |
| 2 ms | 2.4×10⁻² | **0.325** | 0.137 | 1.5×10⁻³ |
| 2 s | 0.00 → rank **0/2** | 1.4×10⁻²⁴ → rank **1/2** | **0.195** | **0.336** |

In the `k·T ≪ 1` regime conditioning falls **linearly in k** — each decade of slowing costs exactly one decade of sensitivity, a predictable penalty rather than a cliff. And it degrades in the other direction too: a 2 µs lifetime observed over 2 s has finished before the first sample, so the rank collapses outright.

**Why this matters for `k_Dprime`.** Meng et al. infer that the long-lived (de)protonated states decay on ms-to-s timescales. At 10² s⁻¹ in the shipped 2 µs window the log-sensitivity ratio is 6.5×10⁻⁵ — that rate is simply not in the data. So the literature range is *documented*, not adopted: using it means lengthening the window to match, and a matched window recovers it (0.195, a >10³× improvement).

Note this is practical, not structural, non-identifiability — the ratio never crosses the 10⁻¹⁰ degeneracy threshold. Distinguishing the two is the whole point of the tolerance.

---

## Preprint and heavy campaign (v1.1.0)

The v1.1.0 preprint is [`docs/preprint/preprint.pdf`](docs/preprint/preprint.pdf) (LaTeX source alongside it). It is built around four bounded, reproducible results:

1. a real-tensor Schulten--Wolynes versus exact-quantum crossover between 0.5 and 3 mT;
2. an M5 hybrid-compass disorder map, plus a 48-dimensional real-tensor slice;
3. the kinetic degeneracy and a `3T x H2O/D2O` protocol that breaks it, with a monotone BOED frontier;
4. a re-audit of Xu et al. (2021) using per-point s.e.m. digitised from their Fig. 2.

The full numerical record, including every caveat and the withdrawn Fig. 2d fits, is in [`docs/RESULTS_2026-11-30.md`](docs/RESULTS_2026-11-30.md). Reproduce with:

```bash
python scripts/run_heavy_campaign.py --output-dir results/heavy_campaign
python scripts/extract_xu2021_sem.py path/to/fig2.png --write
python docs/preprint/make_figures.py
```

## Mechanism graph

States follow the Luo et al. (2025) nomenclature, extended to include the deprotonated and PCET-product pairs:

```
RP_C  [FAD•⁻/TrpC-H•⁺]  ⇌  RP_D  [FAD•⁻/TrpD-H•⁺]  ──k_deprot──>  RP_Dprime [FAD•⁻/TrpD•]
  │                          │
 k_C                       k_rec                    ──k_PCET────>  RP_E      [FAD•⁻/TyrO•]
```

| Class | States | Meaning |
|---|---|---|
| **M1** | `RP_C` | single C-like pair |
| **M2** | `RP_D` | single D-like pair |
| **M3** | `RP_C`, `RP_D` | composite C ⇌ D, both recombining |
| **M4** | all four | composite + proton-coupled branches |
| **M5** | `RP_C`, `RP_D` | M3 kinetics + magnetite-amplified field (hybrid compass) |

Observable weight is a property of the **measurement**, not the mechanism: `RP_E` is present in the dynamics but carries weight 0 by default, which is precisely the condition under which the H2 degeneracy holds.

> ⚠️ **The classes are strictly nested**: M1 ⊂ M3 ⊂ M4 and M5 → M3 as `B₀ → 0`, all verified to machine precision. Mechanism *classification* is therefore ill-posed near the boundaries — a confusion matrix over these classes measures your prior over rate parameters, not mechanism identity. Recovery should be framed by **effect size** ("is the PCET branch above the detection limit?") rather than by class label. This is asserted in the test suite so it cannot be quietly forgotten.

---

## Physics

**Haberkorn master equation** with singlet–triplet dephasing:

```
dρ/dt = −i[H, ρ] − {K, ρ} + L_STD(ρ)

K       = ½ (k_S P_S + k_T P_T)
L_STD(ρ) = r_STD (P_S ρ P_S + P_T ρ P_T − ρ)  =  −r_STD (P_S ρ P_T + P_T ρ P_S)
```

Singlet-born initial state `ρ₀ = P_S / Tr(P_S)`; singlet yield `Φ_S = k_S ∫ Tr(P_S ρ) dt`, evaluated exactly as `−k_S Tr[P_S L⁻¹ ρ₀]` rather than by quadrature.

`L_STD` is a Lindblad dissipator with projective jump operators `√r·P_S` and `√r·P_T`, hence completely positive and trace preserving. It destroys S–T coherence while leaving populations within each manifold untouched.

**Hybrid amplification** (M5), in the molecular frame with the particle–pair axis `r̂` fixed at `+z` and the ambient direction `n̂` at polar angle θ:

```
B_local = B_applied·n̂ + B₀·[3(n̂·r̂)r̂ − n̂]
```

The dipolar term has magnitude `B₀√(1 + 3cos²θ)`, spanning exactly a factor of two between equatorial and axial geometry — which is why `B₀ = 3 mT` reproduces the 3–6 mT window quoted by Hore (60–120× geomagnetic).

Two electron spins plus arbitrary nuclei, with full 3×3 hyperfine tensors per radical. Field default 50 µT, `γ_e = 1.760859630 × 10¹¹ rad s⁻¹ T⁻¹`.

> **Convention.** `r_std` is defined so S–T coherences decay as `exp(−r_std·t)`. Published dephasing rates differ by factors of two between conventions — **check any imported value against this definition before use.** This is currently unresolved against the source and is the cheapest open item in the package.

---

## Validation

Every physics claim is pinned to a closed form or an independent limit, not to a previous run of this code:

| Check | Tolerance |
|---|---|
| `Φ_S = ½(1 + k²/(k²+Ω²))` for `k_S = k_T` | < 1×10⁻⁴ |
| `P_S(t) = cos²(Ωt/2)` with no decay | < 1×10⁻⁶ |
| `Φ_S = 1` without S–T₀ mixing | < 1×10⁻⁶ |
| Quantum Zeno limit `P_S(t) = ½(1 + e^{−Ω²t/r})` for `r ≫ Ω` | < 2×10⁻³ |
| Dipole magnitude vs `B₀√(1+3cos²θ)` | < 1×10⁻¹⁵ |
| Trace preservation under dephasing | < 1×10⁻¹⁰ |
| M5 → M3 as `B₀ → 0` | < 1×10⁻¹² |
| Isotropic hyperfine ⇒ orientation-invariant yield | < 1×10⁻⁶ |

The Zeno check is the strongest of these: it validates the dissipator against physics derived independently of the implementation.

**177 tests.** The original 10-test pilot suite is preserved verbatim in `tests/test_pilot_radical_pair.py`, with one compatibility fix: its `getattr(np, "trapezoid", np.trapz)` shim raised `AttributeError` on numpy ≥ 2 because Python evaluates the fallback argument eagerly. It is now `np.trapezoid if hasattr(np, "trapezoid") else np.trapz`. No test logic changed.

---

## Layout

| Module | Contents |
|---|---|
| `cry4a/spin.py` | Haberkorn dynamics + singlet–triplet dephasing, hyperfine tensors, singlet yield |
| `cry4a/mechanisms.py` | Mechanism classes M1–M5 as frozen dataclass configs over the state graph |
| `cry4a/hybrid.py` | Magnetite dipolar field amplification for the hybrid compass class |
| `cry4a/observables.py` | Singlet yield vs field and vs orientation, population kinetics, compass contrast |
| `cry4a/structural.py` | **Domain-general** identifiability engine (numpy only, no spin physics) |
| `cry4a/identifiability.py` | Thin adapter binding the engine to the mechanism graph |
| `cry4a/resonance.py` | Analytic resonance conditions and linewidth budget for measurement design |
| `cry4a/simulate.py` | `run_simulation(config) -> dict`, plus the CLI |

---

## Measurement design for engineered flavoprotein sensors

Engineered flavoprotein quantum sensors use the same flavin–tryptophan radical
pair modelled here: MagLOV ([Nature 649, 1172–1179, 2026](https://www.nature.com/articles/s41586-025-09971-3)),
iLOV and cryptochrome under RF control ([Nat. Biotechnol. 2026](https://arxiv.org/abs/2504.16566)),
and a fluorescent-protein spin qubit ([Nature 2025](https://www.nature.com/articles/s41586-025-09417-w)).

`cry4a/resonance.py` addresses one question about those systems — *what can their
published measurements identify?* — **without simulating ODMR**, which this
package deliberately does not do (see below).

**Result 1 — a single-field ODMR measurement cannot identify the g-factor.**
Resonance obeys `ν = g·(μ_B/h)·B`, so `g` and any static-field offset enter only
through their product. Running the identifiability engine on it:

```
single field  (as published) rank 1/2  ratios [1. 0.]
                             null: -1.000*g +0.011*field_offset
two fields    (proposed)     rank 2/2  ratios [1.   0.01]
```

Concretely, the Trp/tyrosyl difference `Δg = 0.0019` produces a **0.574 MHz**
shift — 0.72% of MagLOV's 80 MHz linewidth — and is **exactly degenerate with a
20.5 µT field offset**, below MagLOV's own 26 µT/√Hz per-cell noise floor. The
rank-restoring fix costs one extra field setting, not a new instrument.

**Result 2 — the observed linewidth is not dephasing-limited.** Applying this
package's own STD result, `FWHM = r_STD/π`:

| `r_STD` / s⁻¹ | homogeneous FWHM |
|---|---|
| 3.0e7 (measured, lower) | 9.5 MHz |
| 6.0e7 (measured, upper) | 19.1 MHz |
| **2.51e8 (required for 80 MHz)** | **80 MHz** |

Explaining an 80 MHz line homogeneously needs dephasing **4.2× faster** than the
measured cryptochrome maximum, so the observed line is **not** dephasing-limited.
Three independent measurements sit in the same range — MagLOV ~80 MHz, iLOV
70–75 MHz, CraCry 95–105 MHz (refs 10, 11).

What broadens it is *not* settled, and one obvious candidate is excluded. Meng et
al. produced a uniformly ¹⁵N-labelled iLOV and measured the same ~70 MHz width,
concluding the linewidth "is not predominantly limited by interactions with ¹⁵N
nuclear spins". That rules out **nitrogen** hyperfine specifically — note it does
not rule out hyperfine in general, since ¹⁵N substitution leaves the flavin
proton couplings untouched. Remaining candidates are proton hyperfine, exchange
and dipolar coupling, or the distribution of distinct SCRP configurations the
authors themselves propose. Their words: "At present, we do not have a definitive
explanation for this behavior."

The identifiability point is unaffected either way: whatever the mechanism, a
linewidth this broad relative to a 0.574 MHz g-shift means the single-field
observable cannot resolve donor identity.

### Why there is no ODMR simulator here

An ODMR-active drive must couple singlet to triplet. With one gyromagnetic ratio
the only expressible RF operator is `γB₁(S1x + S2x)`, and

```
||[P_S, S1x + S2x]|| = 0.0      exactly  (test_resonance.py)
```

so it cannot change the singlet yield at any frequency or power. A *difference*
drive does couple S–T but needs per-radical g-tensors, i.e. rewriting the
Hamiltonian layer. Reproducing the 80 MHz envelope would further require the
full FMN + donor manifold (12–20 nuclei, Liouville dimension 10⁸–10¹²), far
beyond dense propagation. [MolSpin](https://doi.org/10.1063/1.5125043) and
[RadicalPy](https://doi.org/10.1021/acs.jctc.4c00887) already cover that ground.

## Worked example: driving RadicalPy's forward model

[`examples/radicalpy_odmr_identifiability.py`](examples/radicalpy_odmr_identifiability.py)
points the engine at a forward model built entirely by
[RadicalPy](https://doi.org/10.1021/acs.jctc.4c00887), which ships an `odmr`
experiment this package deliberately does not implement. RadicalPy supplies the
physics; `cry4a.structural` supplies the analysis. It imports nothing from
`cry4a.spin`, and lives outside the package so the numpy/scipy-only dependency
set and the CI matrix are untouched.

The system follows RadicalPy's own `examples/tr_odmr.py` — flavin anion /
tryptophan cation with the N5 nitrogen at **B0 = 21.6 mT**, which is also the
MagLOV operating point. Analysing `krec`, `kesc` and `kSTD` in log-space:

| Observable | rank | σ ratios |
|---|---|---|
| `product_yield_sums` (raw) | 3/3 | [1, 0.061, 0.010] |
| `MARY` (normalised) | 3/3 | [1, **0.399**, **0.115**] |

All three rates are identifiable from one RF sweep — including `kSTD`, the
dephasing rate that [result 3](#3-measured-dephasing-erodes-spin-based-discrimination--but-not-the-kinetic-degeneracy)
shows dominates the physics.

The conditioning result was a surprise and is worth recording: **normalising the
observable improved conditioning by 6–11× rather than destroying it.** The
intuition that normalisation throws information away is common and, for this
observable, wrong — MARY emphasises frequency-dependent structure, and that
structure is what carries the parameter information.

Run it with `pip install radicalpy` first.

## The standalone identifiability engine

`cry4a/structural.py` imports **only numpy** — no spin physics, no scipy, no
other cry4a module. It takes any forward model `params -> observables`:

```python
from cry4a.structural import analyze_model
report = analyze_model(my_forward_model, params, ("k1", "k2"))
```

Verified on three independent problems: radical-pair kinetics (rank 1/2,
σ₂/σ₁ ≈ 3e-17), magnetic resonance (rank 1/2 → 2/2), and textbook
pharmacokinetics — where it recovers the bioavailability/volume degeneracy
(rank 3/4, null direction mixing `F` and `V`) that is why bioavailability
studies require an intravenous reference arm.

`cry4a/identifiability.py` is now a thin adapter binding this engine to the
mechanism graph; all previous imports still work.

## Data contract

**No empirical value is hard-coded in this package.** Every rate constant and hyperfine tensor in `mechanisms.py` is a `PLACEHOLDER` at literature order-of-magnitude only, chosen for consistency with the pilot test suite. Absolute feature sizes reported above are therefore **not** quantitative predictions.

When a real value is imported it must carry, in the provenance manifest:

1. **DOI** of the source.
2. **Figure / panel / table** it came from (e.g. `Fig. 3b, upper trace`).
3. **Raw vs. digitized flag** — `raw` (author-supplied arrays or source data), `digitized` (extracted from a rendered figure), or `fitted` (a value the authors report from their own model fit).
4. **Digitization uncertainty**, propagated, whenever the flag is `digitized`.
5. **Conditions** — species, mutant, temperature, pH, field, delay.

Rules that follow:

- Raw, fitted, and digitized values are stored separately and never merged.
- Schematic and review figures are never treated as measurements.
- A `fitted` value is a statement about the authors' model, not an observation, and may not be used as a prior without recording that model.

---

## Limitations and scope

**The observable class is a µs transient, not a photostationary accumulation.**
Every observable here is either a time-resolved population over a ~2 µs window or
an instantaneous singlet yield. The flavoprotein ODMR experiments measure
something structurally different: Meng et al. (ref 11) find the contrast builds
over ~0.5–1 s, which they attribute to accumulation of long-lived states formed
by "redox or (de)protonation reactions" that "decay on the timescale of
milliseconds to seconds". Two consequences worth stating plainly:

- The placeholder `k_Dprime = 5 × 10⁵ s⁻¹` is a 2 µs lifetime, three to six
  orders of magnitude faster than that inference. It is kept deliberately,
  because it is matched to the 2 µs window (`k·T ≈ 1`); the literature-inferred
  range is documented as `K_DPRIME_INFERRED_RANGE` instead of silently adopted.
  Adopting it requires lengthening the window — see key result 5.
- A photostationary observable integrates over many excitation cycles. This is
  now quantified rather than merely flagged — see key result 4: rank falls to
  min(gates, parameters), and H2's falsification route additionally requires at
  least two readout gates.

**Zero-field splitting is not modelled**, so the discriminator Meng et al. use to
exclude a triplet-state origin — a triplet mechanism "would be expected to
produce a pronounced zero-field splitting in the GHz range, which is not
observed" — cannot be reproduced here. That argument needs the electron–electron
dipolar term `D`, which the Hamiltonian omits.


Deliberately not implemented in v0.1 — each belongs to a later milestone:

- **Any ML or inference** — classifiers, ABC, neural posterior estimation.
- **Active experimental design** and information-gain ranking.
- **Noise models.** Observables are noise-free, so no detectable-effect-size statement can be made yet. This is the main thing standing between the results above and a quantitative claim.
- **Spin-coherent transfer between graph states.** The kinetic layer (populations over the graph) and the spin layer (Haberkorn dynamics per pair) are computed separately; coherence is not carried through C → D transfer.
- **Spin relaxation beyond STD** — `T₁`/`T₂`, random-field and spin-rotational mechanisms.
- **Orientation and ensemble averaging.** Yields are computed for a single geometry. For M5 this matters: a real ensemble spreads `B₀` across particle–pair distances, which would broaden the sharp 3 mT feature. *How much broadening destroys it* is an identifiability question this package can pose but not yet answer.
- **Nuclear Zeeman terms and g-anisotropy.**
- **Convergence testing against MolSpin**, the field-standard package.

---

## References

Every citation below has been verified against the published record — volume, pages and author attribution checked, not recalled. Entries marked *used by* are load-bearing for specific code or results.

**The master equation**

1. Haberkorn, R. Density matrix description of spin-selective radical pair reactions. *Mol. Phys.* **32**, 1491–1493 (1976). [doi:10.1080/00268977600102851](https://doi.org/10.1080/00268977600102851) — *the reaction term implemented in `spin.py`*

**Cryptochrome: empirical anchors**

2. Xu, J. et al. Magnetic sensitivity of cryptochrome 4 from a migratory songbird. *Nature* **594**, 535–540 (2021). [doi:10.1038/s41586-021-03618-9](https://doi.org/10.1038/s41586-021-03618-9)
3. Timmer, D. et al. Tracking the Electron Transfer Cascade in European Robin Cryptochrome 4 Mutants. *JACS* **145**, 11566–11578 (2023). [doi:10.1021/jacs.3c00442](https://doi.org/10.1021/jacs.3c00442)
4. Golesworthy, M. J. et al. Singlet–triplet dephasing in radical pairs in avian cryptochromes leads to time-dependent magnetic field effects. *J. Chem. Phys.* **159**, 105102 (2023). [doi:10.1063/5.0166675](https://doi.org/10.1063/5.0166675) — *used by: `r_STD` = 3–6 × 10⁷ s⁻¹, and the linewidth budget*
5. Luo, J. et al. Protein and Solvent Reorganization Drives Radical Pair Stability in Avian Cryptochrome 4a. *JACS* **147**, 43934–43945 (2025). [doi:10.1021/jacs.5c15726](https://doi.org/10.1021/jacs.5c15726) — *used by: state nomenclature (RP_C / RP_D)*
6. Luo, J. et al. Protein–Solvent Interface Controls Proton-Coupled Reactivity in Cryptochrome 4a. *JACS* **148**, 29641–29648 (2026). [doi:10.1021/jacs.6c09345](https://doi.org/10.1021/jacs.6c09345) — *used by: RP_E and RP_Dprime as first-class states; the PCET product is a new radical pair, not a sink*

**Mechanism proposals and inverse problems**

7. Hore, P. J. A hybrid compass mechanism combining radical pairs and magnetite crystals. *PNAS* **123**, e2524093123 (2026). [doi:10.1073/pnas.2524093123](https://doi.org/10.1073/pnas.2524093123) — *used by: mechanism class M5 and `hybrid.py`*
8. Rodgers, C. T., Norman, S. A., Henbest, K. B., Timmel, C. R. & Hore, P. J. Determination of Radical Re-encounter Probability Distributions from Magnetic Field Effects on Reaction Yields. *JACS* **129**, 6746–6755 (2007). [doi:10.1021/ja068209l](https://doi.org/10.1021/ja068209l) — *the classical ill-posed inverse problem this work generalises*

**Engineered flavoprotein spin sensors**

The same flavin–tryptophan radical pair modelled here now underpins engineered quantum sensors, which is the setting for the measurement-design results above.

9. Feder, J. S. et al. A fluorescent-protein spin qubit. *Nature* **645**, 73–79 (2025). [doi:10.1038/s41586-025-09417-w](https://doi.org/10.1038/s41586-025-09417-w)
10. Abrahams, G. et al. Quantum spin resonance in engineered proteins for multimodal sensing. *Nature* **649**, 1172–1179 (2026). [doi:10.1038/s41586-025-09971-3](https://doi.org/10.1038/s41586-025-09971-3) — *used by: MagLOV operating point (21.6 mT, ~604 MHz, 80 MHz linewidth, 26 µT/√Hz) in `resonance.py`*
11. Meng, K., Nie, L., Berger, J., von Grafenstein, N. R., Einholz, C., Weber, S., Essen, L.-O., Rizzato, R., Schleicher, E. & Bucher, D. B. Optically detected and radio wave-controlled spin chemistry in flavoproteins. *Nat. Biotechnol.* (2026). [doi:10.1038/s41587-026-03158-5](https://doi.org/10.1038/s41587-026-03158-5) — *used by: iLOV 70–75 MHz and CraCry 95–105 MHz linewidths, and the ¹⁵N control*

**Why radio-frequency observables matter beyond the laboratory**

12. Ritz, T., Thalau, P., Phillips, J. B., Wiltschko, R. & Wiltschko, W. Resonance effects indicate a radical-pair mechanism for avian magnetic compass. *Nature* **429**, 177–180 (2004). [doi:10.1038/nature02534](https://doi.org/10.1038/nature02534) — *weak RF fields disrupt orientation, the original in-vivo evidence for the mechanism*
13. Engels, S. et al. Anthropogenic electromagnetic noise disrupts magnetic compass orientation in a migratory bird. *Nature* **509**, 353–356 (2014). [doi:10.1038/nature13290](https://doi.org/10.1038/nature13290) — *the applied stake: urban electromagnetic noise measurably impairs migration*

**Software this package does not attempt to replace**

Both implement RF/microwave driving, ODMR, relaxation and powder averaging, which are deliberately out of scope here (see [Limitations](#limitations-and-scope)).

14. Nielsen, C. & Solov'yov, I. A. MolSpin — Flexible and extensible general spin dynamics software. *J. Chem. Phys.* **151**, 194105 (2019). [doi:10.1063/1.5125043](https://doi.org/10.1063/1.5125043)
15. Pažėra, G. J., Fay, T. P., Solov'yov, I. A., Hore, P. J. & Gerhards, L. Spin Dynamics of Radical Pairs Using the Stochastic Schrödinger Equation in MolSpin. *J. Chem. Theory Comput.* **20**, 8412–8421 (2024). [doi:10.1021/acs.jctc.4c00361](https://doi.org/10.1021/acs.jctc.4c00361) — *convergence target*
16. Antill, L. M. & Vatai, E. RadicalPy: A Tool for Spin Dynamics Simulations. *J. Chem. Theory Comput.* **20**, 9488–9499 (2024). [doi:10.1021/acs.jctc.4c00887](https://doi.org/10.1021/acs.jctc.4c00887)

---

## License

MIT License — see [LICENSE](LICENSE). Note that reuse terms for any imported experimental data are tracked separately per source in the provenance manifest, and are not covered by this repository's license.
