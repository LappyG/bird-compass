"""Real open-source dataset ingestion, provenance tracking, and empirical fits.

Loads author-supplied RAW source-data arrays (currently Xu et al., Nature 2021,
`41586_2021_3618_MOESM4_ESM.xlsx` and `MOESM5_ESM.xlsx`) and cleanly documents
missing or access-restricted supplements (`Golesworthy 2023`, `Abrahams 2026`,
`Meng 2026`) so users can drop in downloaded archives without modifying code.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from cry4a.inference import PosteriorSummary, run_mcmc_posterior
from cry4a.likelihood import ProfileLikelihoodReport, profile_likelihood
from cry4a.provenance import (
    MeasurementKind,
    ProvenanceConditions,
    ProvenanceManifest,
    ProvenanceRecord,
)
from cry4a.structural import FisherReport, analyze_model_fisher


@dataclass(frozen=True)
class MissingSupplementSpec:
    """Documentation for external datasets not publicly bundled."""

    key: str
    doi: str
    status: str
    fallback_kind: MeasurementKind
    expected_archive: str
    notes: str


MISSING_RAW_SUPPLEMENTS: tuple[MissingSupplementSpec, ...] = (
    MissingSupplementSpec(
        key="golesworthy_2023",
        doi="10.1063/5.0166675",
        status="author_request_only",
        fallback_kind=MeasurementKind.SYNTHETIC_TWIN,
        expected_archive="golesworthy2023_tr_mfe.csv",
        notes=(
            "J. Chem. Phys. 159, 105102 (2023): Data Availability states raw traces "
            "are available from corresponding authors upon reasonable request."
        ),
    ),
    MissingSupplementSpec(
        key="abrahams_2026_maglov",
        doi="10.1038/s41586-025-09971-3",
        status="external_oxford_dataset",
        fallback_kind=MeasurementKind.SYNTHETIC_TWIN,
        expected_archive="oxford_30344995_maglov.zip",
        notes=(
            "Nature 649, 1172-1179 (2026) links to the experimental data and figure code at "
            "https://doi.org/10.25446/oxford.30344995. Place parsed CSV/XLSX in the user data directory."
        ),
    ),
    MissingSupplementSpec(
        key="meng_2026_ilov_cracry",
        doi="10.1038/s41587-026-03158-5",
        status="external_zenodo_http_403",
        fallback_kind=MeasurementKind.SYNTHETIC_TWIN,
        expected_archive="zenodo_19829558_meng2026.zip",
        notes=(
            "Nat. Biotechnol. (2026): Zenodo record 10.5281/zenodo.19829558 returned "
            "HTTP 403 to automated HTTP clients; download manually for raw ODMR traces."
        ),
    ),
)


@dataclass(frozen=True, eq=False)
class EmpiricalDataset:
    """One verified RAW empirical curve bound to a ProvenanceManifest.

    `sem` holds the published per-point standard error of the mean when the
    source data expose it. Xu (2021) released means only; its SEM arrays are
    digitised from the published Fig. 2a,b error bars by
    `scripts/extract_xu2021_sem.py` (see the `sem_source` note in the data file).
    """

    name: str
    x: np.ndarray
    y: np.ndarray
    x_unit: str
    y_unit: str
    manifest: ProvenanceManifest
    sem: np.ndarray | None = None

    def require_field_sweep(self, dataset_key: str) -> None:
        if self.x_unit != "mT":
            raise ValueError(
                f"Dataset {dataset_key!r} has x_unit={self.x_unit!r}, expected magnetic field in 'mT'"
            )


def _col_index(cell_ref: str) -> int:
    idx = 0
    for ch in cell_ref:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def parse_xlsx_xy_series(path: str | Path, sheet_name: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Zero-dependency parser for Nature Source Data `.xlsx` paired-column sheets."""
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst:
                if si.tag.endswith("si"):
                    shared.append(
                        "".join(t.text or "" for t in si.iter() if t.tag.endswith("t"))
                    )
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels}

        target_xml: str | None = None
        for sh in wb.iter():
            if sh.tag.endswith("sheet") and sh.attrib.get("name") == sheet_name:
                rid = next(v for k, v in sh.attrib.items() if k.endswith("id"))
                target = rid_map[rid].lstrip("/")
                target_xml = target if target.startswith("xl/") else f"xl/{target}"
                break
        if target_xml is None:
            raise KeyError(f"Sheet {sheet_name!r} not found in {path}")

        root = ET.fromstring(zf.read(target_xml))
        grid: list[dict[int, Any]] = []
        for row in root.iter():
            if row.tag.endswith("row"):
                row_dict: dict[int, Any] = {}
                for cell in row:
                    ci = _col_index(cell.attrib["r"])
                    t = cell.attrib.get("t")
                    v_el = next((ch for ch in cell if ch.tag.endswith("v")), None)
                    if v_el is not None and v_el.text is not None:
                        row_dict[ci] = (
                            shared[int(v_el.text)] if t == "s" else float(v_el.text)
                        )
                grid.append(row_dict)

    header = grid[0]
    series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for col_start, name in sorted(header.items()):
        xs = [r[col_start] for r in grid[1:] if col_start in r and (col_start + 1) in r]
        ys = [r[col_start + 1] for r in grid[1:] if col_start in r and (col_start + 1) in r]
        series[str(name)] = (np.asarray(xs, dtype=float), np.asarray(ys, dtype=float))
    return series


def load_xu2021_datasets() -> dict[str, EmpiricalDataset]:
    """Load all verified RAW Xu et al. (2021) Source Data curves bundled in package data."""
    data_path = Path(__file__).resolve().parent / "data" / "xu2021_source_data.json"
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    doi = payload["doi"]

    datasets: dict[str, EmpiricalDataset] = {}
    for filename, sheets in payload["files"].items():
        for sheet_name, block in sheets.items():
            for series_name, arrays in block["series"].items():
                key = f"{sheet_name}:{series_name}".replace(" ", "_")
                xs = np.asarray(arrays["x"], dtype=float)
                ys = np.asarray(arrays["y"], dtype=float)
                sem = (
                    np.asarray(arrays["sem"], dtype=float)
                    if arrays.get("sem") is not None
                    else None
                )
                mutant = "WDF" if "WDF" in series_name else "wild-type"
                ph = block.get("pH")
                if "pH8" in series_name:
                    ph = 8.0
                elif "pH7" in series_name:
                    ph = 7.0
                species = (
                    "Arabidopsis thaliana (AtCry1)"
                    if "AtCry1" in series_name
                    else "Gallus gallus (GgCry4)"
                    if "GgCry4" in series_name
                    else "Columba livia (ClCry4)"
                    if "ClCry4" in series_name
                    else "Erithacus rubecula (ErCry4)"
                )
                record = ProvenanceRecord(
                    name=f"xu2021_{key}",
                    value=float(ys[-1]),
                    unit=block["y_unit"],
                    doi=doi,
                    source_location=f"{filename} / {sheet_name} ({series_name})",
                    kind=MeasurementKind.RAW,
                    conditions=ProvenanceConditions(
                        species=species,
                        mutant=mutant,
                        pH=ph,
                        field_T=block.get("fixed_field_T"),
                        delay_s=float(xs[-1]) * 1e-6 if block["x_unit"] == "us" else None,
                    ),
                )
                datasets[key] = EmpiricalDataset(
                    name=series_name,
                    x=xs,
                    y=ys,
                    x_unit=block["x_unit"],
                    y_unit=block["y_unit"],
                    manifest=ProvenanceManifest(records=(record,), allow_mixed_kinds=False),
                    sem=sem,
                )
    return datasets


def _lorentzian_mary_model(fields_mT: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Two-parameter phenomenological MARY response: MFE(B) = A * B^2 / (B^2 + B_half^2)."""
    amp, b_half_mT = params[0], params[1]
    b_sq = fields_mT**2
    return amp * b_sq / (b_sq + b_half_mT**2)


@dataclass(frozen=True, eq=False)
class RealDataAudit:
    """Fisher, profile-likelihood, and MCMC results on one real Xu (2021) curve."""

    dataset_key: str
    fisher_report: FisherReport
    profile_b_half: ProfileLikelihoodReport
    mcmc_posterior: PosteriorSummary
    reduced_chi2: float = float("nan")
    residual_rms: float = float("nan")


def _fit_lorentzian_mary_mle(
    fields_mT: np.ndarray,
    observed: np.ndarray,
    b_half_grid: np.ndarray,
    amp_bounds: tuple[float, float],
) -> tuple[float, float]:
    """Closed-form profile MLE over B_half grid for A * B^2 / (B^2 + B_half^2)."""
    b_sq = fields_mT**2
    best_sse = np.inf
    best_amp = float(observed[-1]) if abs(observed[-1]) > 1e-6 else 0.0
    best_bh = 5.0
    for bh in b_half_grid:
        basis = b_sq / (b_sq + bh**2)
        denom = float(np.dot(basis, basis))
        amp = float(np.dot(basis, observed) / denom) if denom > 0.0 else 0.0
        amp = float(np.clip(amp, amp_bounds[0], amp_bounds[1]))
        sse = float(np.sum((amp * basis - observed) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_amp = amp
            best_bh = float(bh)
    return best_amp, best_bh


def analyze_xu2021_real_data(
    dataset_key: str = "Fig2ab:ErCry4_WDF_pH7",
    *,
    assumed_noise_std: float = 0.005,
    use_published_sem: bool = False,
    seed: int = 0,
) -> RealDataAudit:
    """Run Fisher, profile-likelihood, and MCMC inference on real Xu (2021) MFE data.

    `assumed_noise_std` is interpreted in fractional units (e.g. `0.005` = 0.5% MFE)
    when `use_published_sem=False`. With `use_published_sem=True` the per-point
    values in `EmpiricalDataset.sem` (digitised from the published Fig. 2 error
    bars) are used instead.
    Only magnetic-field sweeps can determine a half-field.
    """
    datasets = load_xu2021_datasets()
    if dataset_key not in datasets:
        raise KeyError(
            f"Unknown Xu 2021 dataset {dataset_key!r}; expected from {sorted(datasets)}"
        )
    ds = datasets[dataset_key]
    ds.require_field_sweep(dataset_key)
    fields = ds.x
    observed = ds.y
    scale = 100.0 if ds.y_unit == "mfe_percent" else 1.0
    if use_published_sem:
        if ds.sem is None:
            raise ValueError(f"Dataset {dataset_key!r} has no published s.e.m. column")
        # The zero-field curve is normalised to exactly zero, so its tabulated
        # s.e.m. is zero; give it a negligible positive floor for weighting.
        noise_std: float | np.ndarray = np.maximum(ds.sem, 1e-3)
    else:
        noise_std = float(assumed_noise_std) * scale
    amp_bounds = (-0.5 * scale, 0.5 * scale)
    bounds = (amp_bounds, (0.05, 100.0))

    def forward(params: np.ndarray) -> np.ndarray:
        return _lorentzian_mary_model(fields, params)

    grid = np.linspace(0.5, 25.0, 25)
    amp_mle, b_half_mle = _fit_lorentzian_mary_mle(fields, observed, grid, amp_bounds)
    baseline = np.array([amp_mle, b_half_mle], dtype=float)
    names = ("saturation_amplitude", "B_half_mT")

    residuals = forward(baseline) - observed
    dof = max(1, observed.size - 2)
    reduced_chi2 = float(np.sum((residuals / noise_std) ** 2) / dof)
    residual_rms = float(np.sqrt(np.mean(residuals**2)))

    fisher = analyze_model_fisher(
        forward, baseline, names, noise_std=noise_std, log_space=False
    )
    prof = profile_likelihood(
        forward,
        observed,
        noise_std=noise_std,
        baseline=baseline,
        parameter_index=1,
        grid=grid,
        bounds=bounds,
        parameter_name="B_half_mT",
        log_space=False,
    )
    amp_prior = float(observed[-1]) if abs(observed[-1]) > 1e-6 else -0.05 * scale
    mcmc = run_mcmc_posterior(
        forward,
        observed,
        noise_std=noise_std,
        prior_mean=[amp_prior, 5.0],
        prior_std=[0.2 * scale, 10.0],
        parameter_names=names,
        n_steps=2000,
        burn_in=500,
        seed=seed,
        bounds=bounds,
        initial_params=baseline,
    )
    return RealDataAudit(
        dataset_key=dataset_key,
        fisher_report=fisher,
        profile_b_half=prof,
        mcmc_posterior=mcmc,
        reduced_chi2=reduced_chi2,
        residual_rms=residual_rms,
    )


@dataclass(frozen=True)
class TimeResolvedMfeAudit:
    """Summary statistics for a fixed-field time-resolved trace (e.g. Xu 2021 Fig_3c)."""

    dataset_key: str
    x_unit: str
    y_unit: str
    n_points: int
    mean_signal: float
    sem_signal: float
    snr_vs_zero: float
    max_abs_signal: float


def analyze_xu2021_time_resolved_mfe(dataset_key: str) -> TimeResolvedMfeAudit:
    """Summarize a fixed-field time-resolved trace (e.g. Xu 2021 Fig_3c)."""
    datasets = load_xu2021_datasets()
    if dataset_key not in datasets:
        raise KeyError(
            f"Unknown Xu 2021 dataset {dataset_key!r}; expected from {sorted(datasets)}"
        )
    ds = datasets[dataset_key]
    if ds.x_unit == "mT":
        raise ValueError(
            f"Dataset {dataset_key!r} is a field-sweep curve ('mT'); use analyze_xu2021_real_data"
        )
    y = ds.y
    mean_val = float(np.mean(y))
    sem_val = float(np.std(y, ddof=1) / np.sqrt(y.size)) if y.size > 1 else 0.0
    snr = float(abs(mean_val) / sem_val) if sem_val > 0.0 else float("inf")
    return TimeResolvedMfeAudit(
        dataset_key=dataset_key,
        x_unit=ds.x_unit,
        y_unit=ds.y_unit,
        n_points=int(y.size),
        mean_signal=mean_val,
        sem_signal=sem_val,
        snr_vs_zero=snr,
        max_abs_signal=float(np.max(np.abs(y))),
    )
