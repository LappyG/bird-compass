# Red-Team Review — Thesis Blueprint
## AI-assisted identifiability and experiment design for avian cryptochrome radical pairs

**Scope of this review.** Independent verification of the five literature anchors, a formal check of the central identifiability hypothesis (H2), a gap analysis of the parts of the blueprint that are currently under-specified, and surgical suggested edits. Overall verdict below; detail follows.

---

## 1. Overall verdict

The blueprint is well-conceived and the framing is correct: *mechanism-level inverse inference with explicit failure detection and measurement selection* is a real gap, and "a rigorous computational proof of what the published observables can and cannot identify" is a defensible thesis even in the negative. The validation matrix and the stop conditions are better than most published SBI workflows.

Three things need attention before execution:

1. **Two of the five literature anchors are misattributed** (author names wrong; DOIs correct). Both are fixed in §2.
2. **The mechanism graph misrepresents the PCET chemistry described in the very paper it cites.** Luo et al. (2026) find that the PCET endpoint is a *new radical pair* (FAD•⁻/TyrO•), not an inert terminal product — and that TrpD deprotonation creates yet another distinct pair state. This changes both the mechanism graph and the precise scope of H2. See §3, G2/G3. This is the single most important scientific catch in this review.
3. **The "four mechanism classes" are never defined**, and the observable vector for active design is never enumerated. Model-recovery metrics and information-gain rankings are undefined until both are frozen. See §3, G1/G6.

None of these threaten the thesis. All are cheapest to fix now.

---

## 2. Verified literature anchors (corrected)

All five DOIs resolve to the intended papers. Two author attributions in the blueprint are wrong.

| # | Blueprint says | Verified | Data availability / reuse notes |
|---|----------------|----------|--------------------------------|
| 1 | Xu et al., Nature (2021), 10.1038/s41586-021-03618-9 | **Correct.** Xu, J. et al., "Magnetic sensitivity of cryptochrome 4 from a migratory songbird," *Nature* 594, 535–540 (2021).[^1^] | Source data ship with the paper; ~300 GB MD/QM dataset on the University of Oldenburg repository (link in the paper's Data Availability section).[^1^] Confirm the source-data license before redistribution; request raw spectrometer files from the Oxford group if digitization uncertainty dominates. |
| 2 | Deviers et al., JACS (2023), 10.1021/jacs.3c00442 | **Wrong first author.** Timmer, D. et al., "Tracking the Electron Transfer Cascade in European Robin Cryptochrome 4 Mutants," *JACS* 145, 11566–11578 (2023).[^2^] (Deviers co-authored a *different* JCP 2022 paper with Kattnig on anisotropic MFEs in cryptochrome re-oxidation with scavenger radicals — a plausible source of the mix-up.[^11^]) | SI free at ACS; a figshare collection accompanies the paper.[^2^] Key anchors: ET1 ≈ 0.5 ps (quantum yield ~1), ET2 ≈ 30 ps, ET3 ≈ 140 ps; ET4 ≈ 60 ps (computed, not measured); slowest component = ns-scale recombination. |
| 3 | Kattnig et al., JCP (2023), 10.1063/5.0166675 | **Wrong author.** Golesworthy, M. J. et al., "Singlet–triplet dephasing in radical pairs in avian cryptochromes leads to time-dependent magnetic field effects," *J. Chem. Phys.* 159, 105102 (2023).[^3^] Kattnig is not an author. | CC-BY open access. Key anchors: r_STD ≈ 3–6 × 10⁷ s⁻¹; B₁/₂ larger than hyperfine expectations and increasing with pump–probe delay. This paper is your dephasing prior *and* a second observable modality (time-resolved MFE kinetics) — cite it as both. |
| 4 | Luo et al., JACS (2025), 10.1021/jacs.5c15726 | **Correct.** Luo, J., Hungerland, J., Solov'yov, I. A., Subotnik, J. E., Hammes-Schiffer, S., "Protein and Solvent Reorganization Drives Radical Pair Stability in Avian Cryptochrome 4a," *JACS* 147, 43934–43945 (2025).[^4^] | Additional data at DOI 10.57782/DO4QAY; SI zip contains QC input files, TDDFT energies, CDFT-CI couplings, and MD coordinates — directly usable for your Weeks 3–5 structure-derived tensor step.[^4^][^10^] Anchors: RP separation > 18 Å; lifetimes up to µs; DS/RP_C/RP_D trajectory nomenclature (align your state labels to this — see G8). |
| 5 | Luo et al., JACS (2026), 10.1021/jacs.6c09345 | **Correct.** Luo, J., Tremblay, M., Hungerland, J., Solov'yov, I. A., Subotnik, J. E., Hammes-Schiffer, S., "Protein–Solvent Interface Controls Proton-Coupled Reactivity in Cryptochrome 4a," *JACS* (published 2026-07-10).[^5^] | New paper — check the ACS page for SI/data deposit when building the manifest. Anchors: TrpD deprotonates more readily than TrpC despite similar PT thermodynamics; a multisite PCET channel (ET from a surface-exposed tyrosine to TrpD-H•⁺ coupled to PT from Tyr to interfacial water) with a barrier consistent with sub-µs kinetics.[^5^] |

**Recommended addition (sixth anchor):** Gravell, J. et al., "Magnetic Field Effects in GgCry4a," *JACS* (10.1021/jacs.4c14037)[^6^] — chicken Cry4a MFE data; open access via PMC. Directly strengthens the cross-species rows of the validation matrix and the leave-one-condition-out test.

**Secondary anchors worth one line each in the thesis introduction:** Wong, Benjamin & Hore, *PCCP* 25, 975 (2023) — B₁/₂ estimation for FAD–Trp pairs (sanity scale for the simulator);[^7^] Pažėra et al., *JCTC* 20, 8412 (2024)[^8^] and Gerhards et al., *J. Comput. Chem.* 44, 1704 (2023)[^9^] — MolSpin, the natural "trusted radical-pair package" for your Weeks 3–5 convergence test (see G5).

---

## 3. Gap analysis — issues, consequences, fixes

### G1. The "four mechanism classes" are never defined
Research question 2 and the whole model-recovery row of the validation matrix presuppose four enumerated mechanism classes, but the blueprint never lists them. Without frozen definitions, "model recovery" is unfalsifiable — any confusion matrix can be post-rationalized.

**Fix.** Enumerate them before writing simulator code. A defensible default set, aligned to the verified literature:
- **M1 — single C-like pair** [FAD•⁻/TrpC-H•⁺] only;
- **M2 — single D-like pair** [FAD•⁻/TrpD-H•⁺] only;
- **M3 — composite** C ⇌ D (outward ET / back transfer), both recombining;
- **M4 — composite + proton-coupled branch** (see G2 — this class must itself split).

### G2. The PCET endpoint is a new radical pair, not a sink — the mechanism graph must change
The blueprint's graph draws `D --PCET--> P` as a terminal product and notes "if it cannot be mapped to an actual measurement, the PCET rate remains unidentifiable." But per Luo et al. (2026), the PCET channel transfers an electron from a surface-exposed tyrosine to the TrpD radical cation, producing a **tyrosyl radical** — i.e., a *new radical-pair state* **E = [FAD•⁻/TyrO•]** with its own hyperfine tensors, g-tensor, recombination kinetics, and therefore its own magnetic response basis.[^5^] Independently, the same paper finds **TrpD-H•⁺ deprotonation** is facile, yielding **[FAD•⁻/TrpD•]** — a third distinct D-family state whose hyperfine signature differs from the protonated cation.[^5^]

Consequences:
- The mechanism graph needs at least two more nodes: **D′ (deprotonated TrpD pair)** and **E (TyrO• pair)**, each with recombination and (for E) its own field/angle response. The "sink-only" PCET is the special case where E is invisible to the observable.
- This *raises* the thesis stakes rather than lowering them: the interesting question shifts from "is the PCET rate identifiable?" (answer: no, if E is invisible — that is H2, and it is provable) to "is the E-state response basis distinguishable from the C-like and D-like bases at realistic noise?" — a practical-identifiability question that is exactly what your workflow is built to answer.

### G3. H2 is true, provable, and now numerically confirmed — but its scope must be stated precisely
Within the reduced model where D-state recombination and D-state PCET are both first-order loss channels from the same state to invisible sinks, the two rates enter the Haberkorn Liouvillian **only through their sum** (both appear exclusively in the anticommutator decay term of the D-state blocks). Therefore every observable built from C/D populations and coherences — MFE curves, transient absorption, singlet yields — is exactly invariant under (k_rec, k_PCET) → (k_rec + δ, k_PCET − δ). H2 is a structural non-identifiability, not a practical one.

Numerical confirmation (minimal C ⇌ D kinetic core, 0–2 µs window):
- Four (k_rec, k_PCET) splits with identical sum 2 × 10⁶ s⁻¹ reproduce the same observable trajectory with **max deviation 0.0** (machine precision).
- The sensitivity Jacobian ∂y/∂(k_rec, k_PCET) is **rank 1** (second singular value ≈ 3 × 10⁻²² vs. first ≈ 3 × 10⁻⁶): the Fisher information matrix is singular, so no experiment *on that observable class* can separate the rates.
- **But** if PCET populates a downstream state E with even 5% weight in the observable (a weak spectral signature, a distinct recombination phase), the same rate swap changes the observable by up to **1.4 × 10⁻²** — a percent-level, measurable signal. The degeneracy is exact if and only if the PCET product is observationally invisible.

**Fix.** Restate H2 as: *"Magnetic-only measurements cannot separately identify D-state recombination and D-state PCET when both act as first-order loss to observationally invisible products."* Then let G2's expanded graph define the alternative models where the equivalence provably breaks (E-state visible; deprotonated D′ with shifted hyperfine). H2's falsification route is thereby built into the thesis rather than appended as a caveat. For the analytic side, run formal structural identifiability on the kinetic submodel (differential-algebra tools, e.g. DAISY-style input–output equations) *before* any ML — it costs days and settles which degeneracies are exact.

### G4. Priors must be re-anchored to the 2025/2026 literature — with explicit numbers
Your red-team revision already notes the old D-state recombination prior misses the 2025 lifetime range. Make the remapping concrete and cite each prior to a source:
- ET cascade times: 0.5 ps (ET1), 30 ps (ET2), 140 ps (ET3), ~60 ps (ET4, computed only); ns-scale terminal recombination (Timmer 2023).[^2^]
- Singlet–triplet dephasing: r_STD ≈ 3–6 × 10⁷ s⁻¹, and B₁/₂ drifting upward with delay time (Golesworthy 2023).[^3^]
- Composite RP geometry/lifetimes: separation > 18 Å; lifetimes up to µs (Luo 2025).[^4^]
- PCET/deprotonation: sub-µs barrier for the Tyr→TrpD channel; TrpD deprotonation facile (Luo 2026).[^5^]
- B₁/₂ sanity scale for FAD–Trp pairs (Wong 2023).[^7^]

Every prior in the manifest should carry a DOI and a justification; every synthetic-recovery run should report results under at least two prior widths (your "prior shift" row already does this — the anchors make it reproducible).

### G5. Name the convergence target: MolSpin
"Convergence against a trusted radical-pair package or author code" is underspecified. The field-standard choice is **MolSpin** (Hore/Solov'yov groups): general radical-pair spin dynamics with relaxation, including a stochastic-Schrödinger-equation mode.[^8^][^9^] Fixing the target now prevents a Weeks 3–5 stall and gives reviewers a recognizable benchmark.

### G6. The observable vector and cost model for active design are undefined
Research question 4 ranks "extra observable, perturbation, field strength, angle, delay time" per unit cost — but neither the candidate observable set nor the cost units are stated. Expected-information-gain rankings are meaningless until both are frozen, and the "with an experimental collaborator" dependency is a scheduling risk (stop condition 6/7).

**Fix.** In Weeks 1–2 (not Week 9), write down: (i) the observable menu — e.g., MFE(B) amplitude/B₁/₂, time-resolved MFE kinetics at fixed delay, transient-absorption kinetics at TrpD vs. TyrO• bands, RYDMR-style RF perturbation, pH/isotope (D₂O) shifts exploiting the PT leg of PCET;[^5^] (ii) cost units (instrument-hours? mutant constructs? weeks of expression?); (iii) which observables are *currently feasible* vs. proposed. The pH/D₂O intervention is cheap and directly targets the PCET branch — a strong candidate for "smallest additional measurement."

### G7. Frame negative results with detectable effect sizes
The blueprint rightly says a non-identifiability proof is a real result. Reviewers will still ask: "non-identifiable *at what sensitivity*?" Pair every "not identifiable" statement with a detectable-effect-size statement — e.g., "an E-state contribution above X% of the transient signal, or a PCET branch fraction above Y%, would have been detectable at the published noise floor; below that, the mechanisms are observationally equivalent." This turns a negative claim into a quantitative instrument specification, and it feeds the active-design roadmap directly.

### G8. Housekeeping
- Fix the two misattributions (§2, rows 2–3) everywhere, including RED_TEAM_SYNTHESIS.md.
- Align state notation with Luo et al. 2025 (DS / RP_C / RP_D) and extend it (RP_D′ deprotonated; RP_E tyrosyl) — your red-team note "remap RP_B/RP_C/RP_D states" becomes: remap *onto* this convention, then extend.[^4^]
- The candidate title mentions "Composite and Proton-Coupled Radical-Pair Mechanisms" — keep it; G2 makes that phrase more accurate, not less.

---

## 4. Risk register

Your seven stop conditions are endorsed without dilution. Add an eighth:

> **8. PCET modeled as a terminal sink when the cited chemistry implies a new radical-pair state.** If RP_E (or RP_D′) is omitted from the simulator, H2's "proof" covers a model class the field has already moved past. The fix (G2) is cheap at the graph stage and expensive after the inference stack is built.

Note also that stop conditions 1–2 (data access; reproduction) now have a partially de-risked path: Xu 2021 ships source data,[^1^] Golesworthy 2023 is CC-BY,[^3^] Luo 2025 deposits data at 10.57782/DO4QAY,[^10^] and Gravell adds an open-access chicken dataset.[^6^] The scarcest raw arrays are the Timmer 2023 transient kinetics — initiate the author request in Week 1.

---

## 5. Recommended next steps (in order)

1. **Freeze the mechanism-class definitions and the extended mechanism graph** (G1, G2) — one page, no code.
2. **Build the provenance manifest** from §2's verified table — DOI, repository, license, raw-vs-digitized status, author-request log. This is the Week 1–2 artifact and it is mostly done by this review.
3. **Write the structural-identifiability note**: the Liouvillian-sum argument of G3 for the full spin model (not just the kinetic core), formal rank analysis of the FIM across the observable menu (G6), plus the DAISY-style check on the kinetic submodel. This is the one-month cut-line deliverable.
4. Only then open the simulator: reduced Haberkorn model, MolSpin convergence target (G5), priors per G4.

---

### Footnotes

[^1^]: Xu, J. et al. *Nature* 594, 535–540 (2021). https://doi.org/10.1038/s41586-021-03618-9
[^2^]: Timmer, D. et al. *J. Am. Chem. Soc.* 145, 11566–11578 (2023). https://doi.org/10.1021/jacs.3c00442
[^3^]: Golesworthy, M. J. et al. *J. Chem. Phys.* 159, 105102 (2023). https://doi.org/10.1063/5.0166675
[^4^]: Luo, J. et al. *J. Am. Chem. Soc.* 147, 43934–43945 (2025). https://doi.org/10.1021/jacs.5c15726
[^5^]: Luo, J. et al. *J. Am. Chem. Soc.* (2026). https://doi.org/10.1021/jacs.6c09345
[^6^]: Gravell, J. et al. *J. Am. Chem. Soc.* https://doi.org/10.1021/jacs.4c14037
[^7^]: Wong, S. Y., Benjamin, P., Hore, P. J. *Phys. Chem. Chem. Phys.* 25, 975–982 (2023). https://doi.org/10.1039/D2CP03793A
[^8^]: Pažėra, G. J. et al. *J. Chem. Theory Comput.* 20, 8412–8421 (2024). https://doi.org/10.1021/acs.jctc.4c00361
[^9^]: Gerhards, L. et al. *J. Comput. Chem.* 44, 1704–1714 (2023). https://doi.org/10.1002/jcc.27120
[^10^]: Data deposit for Luo et al. 2025. https://doi.org/10.57782/DO4QAY
[^11^]: Deviers, J., Cailliez, F., de la Lande, A., Kattnig, D. R. *J. Chem. Phys.* 156, 025101 (2022). https://doi.org/10.1063/5.0078115
