# Mitochondrial FMN•⁻/O₂•⁻ reference probe — reproduction and v1.0.1 extensions

Companion to [`mitochondrial_reference_probe.py`](mitochondrial_reference_probe.py).
Run with:

```bash
PYTHONPATH=src python3 experiments/mitochondrial_reference_probe.py
```

Machine-readable output: [`mitochondrial_reference_probe_results.json`](mitochondrial_reference_probe_results.json).
Every table value below is written to that file by the script. Derived figures
in the text (unit conversions, ratios such as "~120×") are computed from them.

## Model

- One spin-½ nucleus on radical 0 with the axial FMN-like tensor already used in
  `cry4a/design.py`: `A = diag(0.2, 0.2, 1.0) × 8.8e7 rad/s`.
- Radical 1 (O₂•⁻) has no hyperfine coupling.
- `k_S = k_T = k_rec`, single orientation, field along `+z`.
- Earth field `B = 50 µT`.

This is the probe behind the earlier reference run's tables, whose `Φ_S` values
in the `r_STD` sweep were matched to 4 decimal places. That run is not committed
to this repository, so the comparison cannot be re-checked from here; what is
checkable is that the script reproduces the tables below exactly.

## 1. Field response

| `r_STD` (s⁻¹) | Φ(0 µT) | Φ(50 µT) | shift |
|---:|---:|---:|---:|
| 0 | 0.3757 | 0.4006 | **+6.62%** |
| 1e6 | 0.3584 | 0.3811 | +6.32% |
| 1e7 | 0.3445 | 0.3524 | +2.31% |
| 3e7 | 0.3518 | 0.3548 | +0.86% |
| 1e8 | 0.3835 | 0.3841 | +0.16% |
| 1e9 | 0.6066 | 0.6055 | −0.18% |

Weak ambient fields: at `r_STD = 3e7`, `+50 µT` on top of 50 µT gives `+2.62%`,
and `+500 µT` gives `+30.67%`.

## 2. Adding the v1.0.1 relaxation layer tightens the bound

The reported run omitted `r_t1`/`r_t2`. Adding them at `k_rec = 5e6`,
`r_STD = 3e7` (the point the earlier feasibility map reported as still above
1%; at `k_rec = 1e6`, `r_STD ≤ 1e7` is also above 1%, see §1):

| rate (s⁻¹) | both electrons, T₁+T₂ | O₂ only, T₁+T₂ | O₂ only, T₁ | O₂ only, T₂ |
|---:|---:|---:|---:|---:|
| 0 | +1.648% | +1.648% | +1.648% | +1.648% |
| 1e6 | +1.113% | +1.402% | +1.391% | +1.664% |
| 3e6 | +0.543% | +1.024% | +1.013% | +1.691% |
| 1e7 | +0.060% | +0.348% | +0.383% | +1.747% |
| 3e7 | +0.001% | +0.022% | +0.033% | +1.765% |
| 1e8 | +0.000% | +0.000% | −0.003% | +1.699% |

The shift falls below 1% at:

| model | rate | equivalent T₁ |
|---|---:|---:|
| O₂ only, T₁+T₂ | 3.2e6 s⁻¹ | ≈ 0.3 µs |
| O₂ only, T₁ alone | 3.1e6 s⁻¹ | ≈ 0.3 µs |
| both electrons, T₁+T₂ (pessimistic) | 1.3e6 s⁻¹ | ≈ 0.8 µs |

Result: keeping the effect above 1% needs O₂•⁻ `T₁ ≳ 0.3 µs`, roughly **300×
slower than free-solution superoxide (~1 ns)**, not the 30–100× allowed by the
original estimate (from the earlier run, not in this repo). The packaged `RadicalPair` applies `r_t1`/`r_t2` to both
electrons, which is too pessimistic when the two radicals relax at very different
rates; the O₂-only columns use the same jump operators on O₂•⁻ alone.

T₁ is the whole story. T₁ alone tracks the combined curve, while T₂ (pure
dephasing) alone does not reduce the effect at all: it rises slightly to +1.77%
at 3e7 s⁻¹ and is still +1.57% at 1e9 s⁻¹.

The same holds for weak ambient fields (both-electron model): at `r_STD = 3e7`, a
`+50 µT` perturbation falls from `+2.62%` to `+0.065%` at `r_t1 = r_t2 = 1e7`,
and to ~0 at `1e8`.

## 3. Exchange and dipolar couplings are not a benign omission

At `r_STD = 3e7`, `k_rec = 5e6`:

| Coupling | shift |
|---|---:|
| baseline | +1.648% |
| `delta_g = 0.002` | +1.649% |
| `J = 1e8 rad/s` (J/2π ≈ 16 MHz, ≈ 0.6 mT) | −0.008% |
| `J = 1e9 rad/s` | −0.000% |
| `D = 1e8 rad/s` | −0.750% |
| `D = 1e9 rad/s` | −0.018% |
| `J = D = 1e8`, `delta_g = 0.002` | −0.010% |

`J` is defined as `H_ex = −J(2 S₁·S₂ + ½)`, so the singlet–triplet gap is `2J`.

- **Exchange removes the effect.** `J = 1e8 rad/s` (≈ 0.6 mT) already takes the
  50 µT shift from +1.65% to about zero.
- **Dipolar coupling changes it but does not remove it at `D = 1e8`.** The shift
  flips sign to −0.75%. The package's dipolar axis is `z`, the same axis as the
  field and the hyperfine tensor's long axis, so this single-orientation run is a
  coaxial special case. The size and sign of the dipolar result need an
  orientation average before they mean anything.
- **`delta_g` is negligible** at 50 µT.

So the "no `J`/`D`" caveat is load-bearing, not cosmetic, and `J` is the part
that matters most.

## 4. Temperature sweep and D₂O KIE break H2

H2 is the `k_rec`/`k_PCET` degeneracy with RP_E invisible. Using the M4 kinetic
graph, observable weight `E = 0`, and an Arrhenius scaling
`k(T) = k_37 exp[−(Ea/k_B)(1/T − 1/T_37)]` with `Ea_rec = 0.15 eV`,
`Ea_PCET = 0.35 eV`. The D₂O arm divides `k_PCET` by a KIE of 3 and changes
nothing else.

Ranks below come from `analyze_model` in log-parameter space.
"Identifiable" lists the parameters that no null direction moves, so a
rank-deficient design can still pin down the parameters you care about.

**Two rates, barriers known** (the original H2 test):

| Conditions | rank | σ₂/σ₁ |
|---|---:|---:|
| 1 temperature (37 °C) | 1/2 | 2.0e−16 |
| **1 temperature × H₂O/D₂O (37 °C)** | **2/2** | **2.3e−1** |
| 1 temperature × H₂O/D₂O (10 °C) | 2/2 | 1.5e−1 |
| 2 temperatures (37, 10 °C), distinct barriers | 2/2 | 1.6e−1 |
| 2 temperatures, equal barriers (0.25 eV) | 1/2 | 2.3e−16 |

A single-temperature solvent swap separates the two rates about as well as a
two-temperature sweep (better at 37 °C, slightly worse at 10 °C), and at 37 °C it
does not depend on the barriers at all.

**Rates and both barriers unknown** (4 parameters, no solvent swap):

| Conditions | rank | smallest σ ratio | identifiable |
|---|---:|---:|---|
| 2 temperatures | 2/4 | 3.9e−12 | none |
| 3 temperatures | 3/4 | 1.1e−11 | none |
| 4 temperatures | 4/4 | 6.1e−4 | all |
| 5 temperatures | 4/4 | 7.7e−4 | all |

Temperatures are added in the order 37, 10, 20, 1, 30 °C. Four temperatures
break the degeneracy structurally, but the last direction carries about 1600×
less sensitivity than the first. That is a conditioning measure, not a required
signal-to-noise ratio, which needs a noise model.

**H₂O/D₂O with known KIE = 3** (4 parameters):

| Conditions | rank | smallest σ ratio | identifiable |
|---|---:|---:|---|
| 1 temperature × H₂O/D₂O | 2/4 | 0 | `k_rec`, `k_PCET` |
| **2 temperatures × H₂O/D₂O** | **4/4** | **7.5e−2** | all |
| 3 temperatures × H₂O/D₂O | 4/4 | 6.3e−2 | all |

At one temperature the rates are fully separated. The barriers are not, and
cannot be: at the Arrhenius reference temperature they have exactly zero effect.
Two temperatures × two solvents recover all four, and that design is ~120×
better conditioned than the four-temperature sweep (7.5e−2 vs 6.1e−4).

This holds across barrier contrasts:

| `(Ea_rec, Ea_PCET)` (eV) | 2 temperatures | 3 temperatures |
|---|---:|---:|
| (0.10, 0.40) | 6.1e−2 | 5.4e−2 |
| (0.15, 0.35) | 7.5e−2 | 6.3e−2 |
| (0.20, 0.30) | 8.0e−2 | 6.5e−2 |

All rows are rank 4/4.

**KIE factor also unknown** (5 parameters):

| Conditions | rank | smallest σ ratio | identifiable |
|---|---:|---:|---|
| 1 temperature × H₂O/D₂O | 2/5 | 0 | none |
| 2 temperatures × H₂O/D₂O | 4/5 | 1.7e−11 | `Ea_PCET` only |
| **3 temperatures × H₂O/D₂O** | **5/5** | **6.4e−3** | all |

Without a known KIE, the rates only separate at three temperatures.

## Bottom line

- The script is deterministic and regenerates every table here exactly. Its
  agreement with the earlier reference run is as previously reported; that run
  is not in this repo, so it is not re-checked here.
- The geomagnetic effect needs O₂•⁻ `T₁ ≳ 0.3 µs`, about 300× slower than free
  superoxide; T₂ dephasing is harmless here. A modest exchange coupling
  (`J = 1e8 rad/s`) removes the effect. The dipolar result is a single-axis
  special case and needs an orientation average. The original feasibility bound
  is optimistic, in the direction its caveat stated.
- H2 is broken most cheaply by an isotope swap:
  - **Known KIE:** one temperature × H₂O/D₂O separates `k_rec` from `k_PCET`.
    Add a second temperature only if you also want the barriers.
  - **Unknown KIE:** three temperatures × H₂O/D₂O.
  - A pure temperature sweep needs four temperatures and is poorly conditioned.

## Caveats

- Single orientation; no powder/ensemble average.
- Absolute rates are documented placeholders, not measurements.
- The temperature model is the kinetic layer plus Arrhenius scaling; it does not
  make `r_STD` or the spin Hamiltonian temperature-dependent.
- The isotope design assumes D₂O slows only `k_PCET`, by a temperature-independent
  factor, and leaves `k_rec`, `r_STD` and the other rates unchanged. That
  assumption is the whole lever: if D₂O also moves `k_rec`, the 1-temperature
  result no longer holds.
- No noise model: singular-value ratios are a conditioning proxy, not a
  detection forecast.
- On macOS the run prints `divide by zero` / `overflow` / `invalid value`
  RuntimeWarnings from the 8×8 matrix products, inside the package and in this
  script alike. The outputs are finite and identical run to run.
