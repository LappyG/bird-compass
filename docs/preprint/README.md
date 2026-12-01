# Preprint (v1.1.0)

`preprint.pdf` is the 8-page arXiv/bioRxiv-style manuscript. `preprint.tex` is
the XeLaTeX source; `figures/` holds the generated PDFs.

Build:

```bash
pip install tectonic          # or use any XeLaTeX toolchain
cd docs/preprint && tectonic preprint.tex
```

Regenerate every figure from the saved campaign results:

```bash
python docs/preprint/make_figures.py
```

Inputs:

- `results/heavy_campaign/heavy_campaign_summary.json` — merged Stage 1, 2, 2b,
  3 and 4 summaries (v1.1.0); the v1.0 summary is kept alongside it.
- `results/heavy_campaign/checkpoints/stage3_summary.json` — warm-started BOED
  frontier.
- `results/heavy_campaign/checkpoints/stage4_summary.json` — Xu field-sweep fits
  with digitised per-point s.e.m.

The four results and their caveats are documented in
[`../RESULTS_2026-11-30.md`](../RESULTS_2026-11-30.md). The Xu error bars are
digitised from the published Fig. 2 image (`scripts/extract_xu2021_sem.py`)
because the Nature source-data workbook contains means only; see the data file's
`sem_source` note for the quantisation and normalisation assumptions.
