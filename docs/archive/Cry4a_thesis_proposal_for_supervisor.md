# Thesis Proposal
## Can AI Distinguish Cryptochrome Radical-Pair Mechanisms?
### Simulation-based identifiability and active experimental design for composite and proton-coupled radical-pair mechanisms in avian cryptochrome 4a

---

## 1. Short summary

Birds such as the European robin appear to sense Earth's magnetic field through radical-pair chemistry in the retinal protein cryptochrome 4a (Cry4a). Several molecular mechanisms are now under active debate — a single FAD–tryptophan radical pair, composite pairs at the third and fourth tryptophan, and proton-coupled electron transfer (PCET) branches — but it is not known whether the *published* measurements can in principle tell these mechanisms apart, or whether some are observationally equivalent.

I propose a simulation-based workflow that (i) determines which mechanism classes are identifiable from existing measurement types, (ii) proves where mechanisms are observationally equivalent, and (iii) ranks the smallest additional measurement that would distinguish them, per unit experimental cost. The AI component is a calibrated mechanism classifier / amortized posterior estimator trained on simulations, benchmarked against classical baselines.

The claim is deliberately modest and therefore defensible: this is useful **even if the answer is negative** — a rigorous proof that two fashionable mechanisms cannot be separated by current observables is itself a publishable result, and the ranked data-acquisition roadmap is directly actionable by experimental groups.

---

## 2. Where the field is

**Empirical base.** Robin Cry4a magnetic sensitivity and mutants were established in 2021 with published source data;[1] chicken Cry4a magnetic field effects followed;[6] a February 2026 preprint added quail Cry4a with time-resolved EPR and B₁/₂ values.[7] The ultrafast tryptophan-tetrad electron-transfer cascade was resolved in 2023 (0.5/30/140 ps);[2] singlet–triplet dephasing rates (3–6 × 10⁷ s⁻¹) and time-dependent magnetic field effects were measured in 2023;[3] the composite two-radical-pair picture (separation > 18 Å, µs lifetimes) was established computationally in 2025;[4] and protein–solvent-controlled PCET with facile TrpD deprotonation was demonstrated in July 2026.[5] Theory continues to develop rapidly (electron-hopping analyses,[10] anisotropy optimization[15]).

**Inverse inference — the gap.** Three literatures approach but do not touch the problem:

1. **Classical inversion of magnetic-field-effect data** recovers parameters *within one assumed model* and is explicitly ill-posed (Rodgers et al., 2007);[11] it offers no mechanism selection and no identifiability certification.
2. **Quantum metrology** computes Fisher information for a radical pair *sensing the field* (Smith et al., 2024; Chen et al., 2026)[12][13] — the sensor is assumed known; the question "which mechanism generated these data?" is not asked.
3. **Machine learning on spin systems** so far does forward property prediction (photo-CIDNP, g-values) or spectrum inversion within fixed models (EPR/DEER work) — not mechanism identification.[16][17]

The closest work overall is Liu et al. (arXiv, 11 Aug 2026): uncertainty-aware Hamiltonian inference, identifiability quantification, and adaptive experimental design — demonstrated on **quantum magnets**, with no radical-pair or biological component.[14] It validates the method stack and confirms the application gap.

**Status of the exact thesis question:** systematic searches (18 query families, date-sorted, coverage through 2026-08-15, including preprint servers) found **zero** indexed work applying identifiability analysis, simulation-based inference, or active experimental design to cryptochrome radical-pair mechanisms.

---

## 3. My contributions and how they solve the problem

The proposal rests on four contributions, ordered so that each is valuable even if later ones are curtailed.

**C1 — Provenance-audited dataset and validated reduced simulator.** A clean, small, legally reusable dataset with a full provenance manifest (DOI, figure/panel, conditions, uncertainty, raw-vs-digitized status) covering the five-to-seven empirical anchors in §5. The reduced simulator implements Haberkorn spin dynamics for the composite C ⇌ D scheme, validated against closed-form results and converged against the field-standard MolSpin package.[18] *Status: pilot complete* — a 10-test suite (analytic singlet yields, S–T₀ oscillation, orientation invariance/dependence, population conservation) passes.

**C2 — Structural identifiability theorems.** Formal analysis of which mechanism classes {single C-pair; single D-pair; composite; composite + proton-coupled branch} can be distinguished by each observable class. Key result (already verified analytically and numerically): when D-state recombination and D-state PCET both act as first-order loss to *observationally invisible* products, they enter the dynamics only through their sum — no magnetic measurement can separate them (Fisher matrix singular; trajectories identical to machine precision). The degeneracy breaks if and only if the PCET product state is observable — which the 2026 PCET chemistry[5] suggests it can be, because the product is a new radical pair (tyrosyl), not a dead end. This converts a modeling assumption into a falsifiable experimental question.

**C3 — Calibrated mechanism classifier with failure detection.** A classifier/posterior estimator trained on simulations (random forest → neural posterior estimation, in increasing ambition), always benchmarked against rejection ABC, nearest-neighbor retrieval, and likelihood/BIC baselines. Calibration is the point: simulation-based calibration (≥100 replicates), prior-shift, noise-shift, missing-mechanism, and leave-one-condition-out tests. Failures are reported, not tuned away — the output is a map of *where* mechanism inference can be trusted.

**C4 — Active experimental design.** With posteriors from C3, rank candidate measurements (field strengths, angles, delay times, mutants, pH/isotope interventions targeting the PCET proton leg) by expected information gain per unit cost, defined with an experimental collaborator. Deliverable: a ranked data-acquisition roadmap — useful to experimental groups regardless of C3's outcome.

**Pilot work already completed** (available for inspection): verification of all five literature anchors (two author misattributions corrected); the C2 degeneracy proof with numerical confirmation; the passing simulator test suite; and a literature review with novelty check through 2026-08-15.

---

## 4. Future work

**Months 1–2 (funded risk reduction):** freeze mechanism-class definitions and the extended mechanism graph (including the deprotonated TrpD pair and the tyrosyl pair implied by the 2026 PCET chemistry[5]); complete the provenance manifest and request raw transient arrays from authors; extend structural identifiability from the kinetic core to the full spin model; reproduce one published kinetic fit and one magnetic curve.

**Months 2–3:** inference baselines (ABC, classical ML), then neural SBI only if simulation volume and calibration justify it; full red-team matrix (recovery, calibration, prior/noise shift, missing model); MolSpin convergence.

**Months 3–4:** empirical fits to the frozen dataset; posterior predictive checks across all conditions; active-design rankings with robustness checks; thesis write-up plus public reproducibility package (code, environment, data manifest, seeds, synthetic benchmark).

**Cut lines protect the timeline:** one month → simulator + provenance + structural-identifiability note; two months → calibrated synthetic recovery + one reproduced dataset; three months → multimodal fit + design proposal. Stop conditions are predefined (data unavailability, failed reproduction, conclusion reversal under tensor/noise changes, classifier learning simulation artifacts).

**Beyond the thesis:** extension to RYDMR/RF observables; full spin-relaxation tensors; collaborative validation of the top-ranked proposed measurement; a methods paper generalizing the workflow to other quantum-biology inverse problems.

---

## 5. Data

| Source | What it provides | Access route | Status |
|---|---|---|---|
| Xu et al., *Nature* 2021[1] | Robin Cry4a MFE curves, WT + mutants; MD/QM data (~300 GB) | Source data with paper; Oldenburg repository | Available now; verify source-data license |
| Timmer et al., *JACS* 2023[2] | Trp-tetrad ET cascade kinetics (WT, WBF/WCF/WDF) | SI + figshare; raw transient arrays via author request | SI available; **author request in Week 1** |
| Golesworthy et al., *JCP* 2023[3] | Dephasing rates; time-resolved MFE kinetics | Open access | CC-BY — directly reusable |
| Luo et al., *JACS* 2025[4] | Composite RP structure, tensors, MD coordinates | Princeton DataSpace (10.57782/DO4QAY) + SI zip | Available now |
| Luo et al., *JACS* 2026[5] | PCET/deprotonation conditions and barriers | ACS page + SI | Available now |
| Gravell et al., *JACS*[6] | Chicken GgCry4a MFE | Open access via PMC | Available now |
| Quail Cry4a preprint, bioRxiv 2026[7] | TR-EPR, OOP-ESEEM, B₁/₂ values | Preprint | CC-BY — directly reusable |

All data handling follows a written contract: raw vs. fitted vs. digitized values are kept separate, digitization uncertainty is propagated, and schematic/review figures are never treated as measurements.

---

## 6. References

[1] Xu, J. et al. *Nature* 594, 535–540 (2021). https://doi.org/10.1038/s41586-021-03618-9
[2] Timmer, D. et al. *JACS* 145, 11566–11578 (2023). https://doi.org/10.1021/jacs.3c00442
[3] Golesworthy, M. J. et al. *J. Chem. Phys.* 159, 105102 (2023). https://doi.org/10.1063/5.0166675
[4] Luo, J. et al. *JACS* 147, 43934–43945 (2025). https://doi.org/10.1021/jacs.5c15726
[5] Luo, J. et al. *JACS* (2026). https://doi.org/10.1021/jacs.6c09345
[6] Gravell, J. et al. *JACS*. https://doi.org/10.1021/jacs.4c14037
[7] Magnetic sensitivity of cryptochrome 4a (CjCry4a), bioRxiv (2026). https://www.biorxiv.org/content/10.64898/2026.02.19.706734v1.full.pdf
[8] Xiong, C. et al. *J. Mol. Biol.* (2025). https://www.sciencedirect.com/science/article/pii/S0022283625002992
[9] Xu, J. et al. *J. R. Soc. Interface* (2025). https://royalsocietypublishing.org/doi/abs/10.1098/rsif.2025.0176
[10] Ilott, S. I. et al. *J. Chem. Phys.* 163, 024110 (2025). https://pubs.aip.org/aip/jcp/article/163/2/024110/3351956
[11] Rodgers, C. T. et al. *JACS* 129, 6746–6755 (2007). https://pubmed.ncbi.nlm.nih.gov/17469816/
[12] Smith, L. D. et al. *Quantum Sci. Technol.* (2024). https://iopscience.iop.org/article/10.1088/2058-9565/ad48b4/meta
[13] Chen, X., Liu, H., Cai, J. *Phys. Lett. A* (2026). https://www.sciencedirect.com/science/article/pii/S0375960126006031
[14] Liu, R. et al. arXiv:2608.10350 (2026). https://arxiv.org/abs/2608.10350
[15] Anisotropic spin-coupling arrangements optimize Cry RP sensitivity, arXiv (2026). https://arxiv.org/html/2602.18480v1
[16] Stefańska, M. et al. *JACS* 147, 27172 (2025). https://pubs.acs.org/jacsat/article/147/31/27172/3738563
[17] Daniel, D. T. et al. *JCTC* 20, 2592 (2024). https://pubs.acs.org/jctcce/article-abstract/20/6/2592/163799
[18] Pažėra, G. J. et al. *JCTC* 20, 8412 (2024). https://doi.org/10.1021/acs.jctc.4c00361
[19] Chowdhury, F. T. et al. *PRX Quantum* 5, 020303 (2024). https://link.aps.org/doi/10.1103/PRXQuantum.5.020303
[20] Hore, P. J., Mouritsen, H. *Annu. Rev. Biophys.* 45 (2016). https://www.annualreviews.org/content/journals/10.1146/annurev-biophys-032116-0945
