# Literature Review & Novelty Check
## AI-assisted identifiability and experiment design for avian cryptochrome radical pairs

**Search date:** 2026-08-16. **Coverage:** literature indexed through **2026-08-15**, including 2026 preprints (arXiv, bioRxiv, Research Square).
**Sources:** scholarly literature index (12 keyword query families, relevance- and date-sorted, 2023–2026 window for recent work) plus targeted web searches (6 query families, including exact-phrase checks).
**Limitations:** this is a broad but not exhaustive search — it is not a substitute for a Web of Science / Scopus systematic review, and non-indexed PhD theses or very recent conference abstracts may be missed. Zero-hit statements below mean "no indexed match for these query families," which is strong but not absolute evidence of absence.

---

## 1. Verdict (summary)

**The thesis's central combination remains unclaimed as of 2026-08-15.** No indexed work applies structural/practical identifiability analysis, simulation-based inference (SBI), or active experimental design to *mechanism-level* questions about cryptochrome radical pairs. Explicit zero-hit checks: "cryptochrome + simulation-based inference / neural posterior estimation" (0 results); "radical pair + active learning / expected information gain" (0 results); the blueprint's alternative title as an exact phrase (0 results).

However, the surrounding field is moving fast in 2025–2026, and three works must be engaged head-on: **Liu et al. (arXiv, 11 Aug 2026)** — the same method stack in quantum magnets; **Smith et al. (2024)** — Fisher-information metrology of radical pairs; and **Rodgers et al. (2007)** — the classical ill-posed inverse problem on magnetic-field-effect data. Details below.

---

## 2. Empirical and mechanistic base (what the thesis builds on)

**Canonical mechanism and reviews.** The radical-pair mechanism of magnetoreception is textbook material by now: Hore & Mouritsen's review (2016, >1000 citations) remains the standard reference.[^16^] The classic two-state kinetic scheme (RP1 → RP2 with singlet-selective recombination) was established for plant cryptochrome by Maeda et al. (PNAS 2012).[^11^] Solov'yov & Schulten (2012) modeled cryptochrome MFE kinetics;[^12^] Babcock & Kattnig (2021) argued radical scavenging addresses the electron–electron dipolar challenge;[^13^] Lee et al. (2014) catalogued alternative radical-pair candidates (the Z• debate).[^14^]

**Cry4a evidence base (the thesis's dataset).** Xu et al. (Nature 2021) established robin Cry4a magnetic sensitivity and mutants, with source data.[^1^] Gravell et al. report magnetic field effects in chicken GgCry4a.[^6^] Xiong et al. (J. Mol. Biol. 2025) analyzed structural plasticity of pigeon ClCRY4.[^8^] A February 2026 bioRxiv preprint extends magnetic-sensitivity measurements to quail CjCry4a with TR-EPR, OOP-ESEEM and broadband cavity-enhanced absorption, explicitly distinguishing RP_C vs RP_D assignments and reporting B₁/₂ values (4.8 ± 1.9 mT WT; 3.3 ± 0.3 mT W_D F) — a directly reusable, CC-BY dataset for the thesis's provenance manifest.[^7^] Xu et al. (2025) argued Cry4b is probably irrelevant in robin,[^9^] and Ilott, Pearse, Tigg & Kattnig (JCP 2025) modeled electron hopping and the fourth tryptophan's role.[^10^]

**The 2023–2026 mechanistic anchors (as verified previously).** Timmer et al. (JACS 2023) resolved the Trp-tetrad ET cascade (0.5/30/140 ps; ET4 ≈ 60 ps computed);[^2^] Golesworthy et al. (JCP 2023) measured singlet–triplet dephasing (r_STD ≈ 3–6 × 10⁷ s⁻¹) and time-dependent MFEs;[^3^] Luo et al. (JACS 2025) established the composite RP picture (RP_C/RP_D, >18 Å separation, µs lifetimes) with deposited data;[^4^] Luo et al. (JACS 2026) demonstrated protein–solvent PCET control and facile TrpD deprotonation.[^5^] Recent theory continues: a February 2026 preprint maps how anisotropic spin-coupling arrangements optimize Cry directional sensitivity (including exchange/EED effects).[^38^] MolSpin (Pažėra et al. 2024)[^34^] and the Oldenburg multiscale-modeling review (Gerhards et al. 2026)[^33^] supply the simulation toolchain; Wong et al. (PCCP 2023) supply B₁/₂ sanity scales.[^35^]

---

## 3. Inverse inference: what exists closest to the thesis method

### 3.1 Classical inverse problems on MFE data — the direct ancestor
Rodgers et al. (JACS 2007) extracted radical re-encounter probability distributions f(t) from MARY spectra — explicitly described by the authors as "a highly ill-posed and underdetermined problem," regularized with Tikhonov and maximum-entropy methods.[^15^] This is the strongest classical precedent for inverse inference from magnetic-field-effect data — but it recovers a *function within one fixed kinetic model*, not mechanism identity, and offers no identifiability certification or model selection. Fitting of EPR/OOP-ESEEM observables to assumed models remains the norm (e.g., the quail preprint's Eq. (1) fits).[^7^]

### 3.2 Quantum metrology of radical pairs — same math, different question
Smith, Glatthard, Chowdhury et al. (Quantum Sci. Technol. 2024) computed (quantum) Fisher information for a radical pair *estimating the magnetic-field direction*, analyzing compass optimality for ErC/ErD-type pairs.[^16b^] Procopio & Ritz (JCP 2020) proposed the reference-probe optimal sensor model.[^17^] Chen, Liu & Cai (Phys. Lett. A 2026) compared Ramsey interferometry vs the radical-pair mechanism for field sensing, touching Bayesian sequential estimation.[^18^] Khurana et al. (PRR 2024) used an external quantum sensor to read out RP reactions.[^19^] Chowdhury et al. (PRX Quantum 2024) optimized *control* of RP dynamics.[^20^] **None of these asks the inverse question "which mechanism generated these data?"** — they treat the RP as a known sensor, not an unknown hypothesis class.

### 3.3 ML in spin chemistry and EPR — forward surrogates and spectrum inversion, no mechanism identification
Stefańska et al. (JACS 2025) predict steady-state photo-CIDNP enhancements with ML;[^21^] Daniel et al. (JCTC 2024) predict isotropic g-values of radical polymers;[^22^] Valiev et al. (2025) predict intersystem-crossing rates from structure. Davydov et al. (2023) invert dynamic EPR spectra of nitroxides with ML;[^23^] Belyaeva & Elgeti (eLife 2024) integrate EPR restraints with deep-learning structural ensembles;[^24^] Ashuiev et al. (Angew. 2024) combine ML with XAS/EPR for catalyst active sites;[^25^] a Bayesian nonparametric DEER inversion appeared in Biophys. J. (2022).[^40^] All infer *parameters or properties within a fixed physical model*; none performs *mechanism-class selection* or identifiability certification.

### 3.4 The method stack exists elsewhere — the paper to cite first
**Liu et al., "Observation geometry for uncertainty-aware Hamiltonian inference and experimental design in quantum magnets" (arXiv, 11 Aug 2026)** combines Hamiltonian-conditioned neural surrogates, Bayesian inference, identifiability quantification of microscopic interactions, and adaptive multimodal experimental design — demonstrated on neutron-scattering data for NiPS₃.[^26^] This is functionally the thesis's method stack transplanted to condensed-matter spectroscopy. It does not touch radical pairs, cryptochrome, or quantum biology — but it is recent enough (four days before this review's cutoff) that examiners may know it. **The thesis must cite it and differentiate: biological mechanism classes, composite/PCET chemistry, and MFE/TA observables are all absent there.** Related method-side work: Belliardo et al. (PRX Quantum 2026) on variational-Bayesian quantum model learning;[^27^] Nolan et al. (npj QI 2021) on ML Bayesian parameter estimation for quantum metrology;[^28^] Jensen et al. (arXiv 2026) on Bayesian optimization of pulsed-DNP spin experiments.[^29^]

### 3.5 Quantum-computing framings of cryptochrome — acknowledged in the blueprint, confirmed active
Wakaura & Tanimae have two 2026 Research Square preprints: cryptochrome radical pairs as quantum reservoirs (with classical baselines and a microsecond memory bound)[^31^] and motional narrowing rescuing entanglement.[^32^] Biswas & Talaganis (2025) simulate magnetoreception on Qiskit circuits with a quantum-ML extension.[^30^] Miliotis (2026) screened ~22k bacterial cryptochromes in silico for RP candidates.[^39^] These are *forward/information-theoretic* analyses, not inverse inference — consistent with the blueprint's assessment.

### 3.6 Identifiability methodology to import
Structural identifiability (differential-algebra methods, e.g. the DAISY software of Bellu, Saccomani, Audoly & D'Angiò, Bioinformatics 2007) and practical identifiability via profile likelihood (Raue et al., Bioinformatics 2009) are mature in systems biology and chemical kinetics. No cryptochrome or radical-pair application of either was found. Importing them is legitimate methodology transfer — the novelty is the application domain plus the SBI/design integration, not the tools themselves.

---

## 4. Claim-by-claim novelty assessment

| Thesis element | Closest prior art | Status as of 2026-08-15 |
|---|---|---|
| Structural identifiability of RP mechanism classes (C-like / D-like / composite / PCET) | Rodgers 2007 (ill-posed inversion within one model)[^15^]; identifiability tools in systems biology | **Unclaimed.** No RP mechanism identifiability work found. |
| Observational-equivalence proofs (e.g., first-order loss degeneracy, H2) | Maeda 2012 RP1→RP2 scheme (qualitative);[^11^] Ilott 2025 hopping models[^10^] | **Unclaimed** as a formal result; the degeneracy argument appears nowhere in indexed RP literature. |
| ML/SBI mechanism classifier on simulated MFE/TA curves | EPR-ML inversion (fixed models)[^23^][^24^][^25^]; CIDNP/g-value prediction[^21^][^22^] | **Unclaimed** for mechanism selection; ML-on-RP so far is forward prediction only. |
| Amortized posterior + expected-information-gain experiment design for Cry | Liu 2026 (quantum magnets)[^26^]; Jensen 2026 (DNP optimization)[^29^] | **Unclaimed** for RP/cryptochrome; method stack proven elsewhere. |
| Fisher information on radical pairs | Smith 2024 (field-direction estimation)[^16b^]; Chen 2026[^18^] | **Partially adjacent** — must differentiate sensor-metrology FI from mechanism-identifiability FI. |
| Composite-RP + PCET empirical grounding | Luo 2025/2026,[^4^][^5^] quail preprint 2026[^7^] | **Data exist and are fresh** — thesis is early, not late. |

---

## 5. Risks and watch-list

1. **Velocity risk is real.** 2026 alone brought: the quail Cry4a dataset (Feb),[^7^] the anisotropy-optimization preprint (Feb),[^38^] two quantum-reservoir preprints,[^31^][^32^] the Ramsey-vs-RPM comparison,[^18^] Bayesian DNP optimization,[^29^] and the Liu et al. method paper (Aug 11).[^26^] The gap is open *now*; treat the four-month plan's timeline as a feature, and set up monthly arXiv alerts.
2. **Groups to monitor:** Kattnig (Exeter — RP theory, control, metrology); Hore/Timmel (Oxford — MFE experiments, wasp/CIDNP ML adjacencies); Solov'yov (Oldenburg) & Hammes-Schiffer/Subotnik (Yale/Penn — the composite/PCET line); Cai (quantum sensing crossovers); the Liu/Chen/Turner collaboration (method stack — watch for a biology follow-up).
3. **Positioning duty:** the thesis introduction should explicitly separate from (a) RP quantum metrology (Smith 2024), (b) classical MFE inversion (Rodgers 2007), and (c) the quantum-magnet SBI framework (Liu 2026) — one paragraph each. This converts "has it been done?" from a threat into a demonstrated literature command.
4. **Residual search risk:** run the formal WoS/Scopus + ProQuest thesis-database check in Week 1 (Rodgers' DPhil thesis shows Oxford pipelines relevant work through theses that keyword search can miss).

---

## References

[^1^]: Xu, J. et al. *Nature* 594, 535–540 (2021). https://doi.org/10.1038/s41586-021-03618-9
[^2^]: Timmer, D. et al. *JACS* 145, 11566–11578 (2023). https://doi.org/10.1021/jacs.3c00442
[^3^]: Golesworthy, M. J. et al. *J. Chem. Phys.* 159, 105102 (2023). https://doi.org/10.1063/5.0166675
[^4^]: Luo, J. et al. *JACS* 147, 43934–43945 (2025). https://doi.org/10.1021/jacs.5c15726
[^5^]: Luo, J. et al. *JACS* (2026). https://doi.org/10.1021/jacs.6c09345
[^6^]: Gravell, J. et al. *JACS*. https://doi.org/10.1021/jacs.4c14037
[^7^]: Magnetic sensitivity of cryptochrome 4a in a domesticated bird (CjCry4a), bioRxiv preprint (2026-02-20). https://www.biorxiv.org/content/10.64898/2026.02.19.706734v1.full.pdf
[^8^]: Xiong, C. et al. *J. Mol. Biol.* (2025). https://www.sciencedirect.com/science/article/pii/S0022283625002992
[^9^]: Xu, J. et al. *J. R. Soc. Interface* (2025). https://royalsocietypublishing.org/doi/abs/10.1098/rsif.2025.0176
[^10^]: Ilott, S. I. et al. *J. Chem. Phys.* 163, 024110 (2025). https://pubs.aip.org/aip/jcp/article/163/2/024110/3351956
[^11^]: Maeda, K. et al. *PNAS* (2012). https://www.pnas.org/doi/10.1073/pnas.1118959109
[^12^]: Solov'yov, I. A., Schulten, K. *J. Phys. Chem. B* 116, 1089 (2012). https://pubs.acs.org/jpcbfk/article/116/3/1089/1427628
[^13^]: Babcock, N. S., Kattnig, D. R. *JACS Au* (2021). https://pmc.ncbi.nlm.nih.gov/articles/PMC8611662/
[^14^]: Lee, A. A. et al. *J. R. Soc. Interface* 11, 20131063 (2014). https://pmc.ncbi.nlm.nih.gov/articles/PMC4006233/
[^15^]: Rodgers, C. T. et al. *JACS* 129, 6746–6755 (2007). https://pubmed.ncbi.nlm.nih.gov/17469816/
[^16^]: Hore, P. J., Mouritsen, H. *Annu. Rev. Biophys.* 45 (2016). https://www.annualreviews.org/content/journals/10.1146/annurev-biophys-032116-0945
[^16b^]: Smith, L. D. et al. *Quantum Sci. Technol.* (2024). https://iopscience.iop.org/article/10.1088/2058-9565/ad48b4/meta
[^17^]: Procopio, M., Ritz, T. *J. Chem. Phys.* 152, 065104 (2020). https://pubs.aip.org/aip/jcp/article/152/6/065104/307878
[^18^]: Chen, X., Liu, H., Cai, J. *Phys. Lett. A* (2026). https://www.sciencedirect.com/science/article/pii/S0375960126006031
[^19^]: Khurana, D. et al. *Phys. Rev. Research* 6, 013218 (2024). https://link.aps.org/doi/10.1103/PhysRevResearch.6.013218
[^20^]: Chowdhury, F. T. et al. *PRX Quantum* 5, 020303 (2024). https://link.aps.org/doi/10.1103/PRXQuantum.5.020303
[^21^]: Stefańska, M. et al. *JACS* 147, 27172 (2025). https://pubs.acs.org/jacsat/article/147/31/27172/3738563
[^22^]: Daniel, D. T. et al. *J. Chem. Theory Comput.* 20, 2592 (2024). https://pubs.acs.org/jctcce/article-abstract/20/6/2592/163799
[^23^]: Davydov, D. R. et al. *Appl. Magn. Reson.* (2023). https://link.springer.com/article/10.1007/s00723-023-01531-0
[^24^]: Belyaeva, J., Elgeti, M. *eLife* (2024). https://elifesciences.org/articles/99770
[^25^]: Ashuiev, A. et al. *Angew. Chem. Int. Ed.* (2024). https://onlinelibrary.wiley.com/doi/abs/10.1002/ange.202313348
[^26^]: Liu, R. et al. arXiv:2608.10350 (2026-08-11). https://arxiv.org/abs/2608.10350
[^27^]: Belliardo, F. et al. *PRX Quantum* (2026). https://link.aps.org/doi/10.1103/6yhz-9vr6
[^28^]: Nolan, S. et al. *npj Quantum Inf.* (2021). https://www.nature.com/articles/s41534-021-00497-w
[^29^]: Jensen, F. V. et al. arXiv:2603.19448 (2026). https://arxiv.org/abs/2603.19448
[^30^]: Biswas, H., Talaganis, S. arXiv:2504.12336 (2025). https://arxiv.org/abs/2504.12336
[^31^]: Wakaura, H., Tanimae, T. Research Square preprint (2026). https://assets-eu.researchsquare.com/files/rs-9975866/v1_covered_78748543-1c7a-4e6f-bfba-3072858b3235.pdf
[^32^]: Wakaura, H., Tanimae, T. Research Square preprint (2026). https://assets-eu.researchsquare.com/files/rs-9493052/v1_covered_9c5ee149-2a77-470c-8f45-1568fd800a64.pdf
[^33^]: Gerhards, L. et al. *Contemp. Phys./Physics: X* (2026). https://www.tandfonline.com/doi/abs/10.1080/23746149.2026.2660655
[^34^]: Pažėra, G. J. et al. *J. Chem. Theory Comput.* 20, 8412 (2024). https://doi.org/10.1021/acs.jctc.4c00361
[^35^]: Wong, S. Y. et al. *PCCP* 25, 975 (2023). https://doi.org/10.1039/D2CP03793A
[^38^]: Anisotropic spin-coupling arrangements optimize Cry RP directional sensitivity, arXiv preprint (2026-02). https://arxiv.org/html/2602.18480v1
[^39^]: Miliotis, G. Research Square preprint (2026). https://www.researchsquare.com/article/rs-10293417/latest
[^40^]: Sergeeva, S. V. et al. *Biophys. J.* (2022). https://www.cell.com/biophysj/fulltext/S0006-3495(21)01709-4
