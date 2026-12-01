"""Tests for real Xu 2021 data ingestion, cry4a-design CLI, and packaging."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from cry4a.datasets import (
    MISSING_RAW_SUPPLEMENTS,
    analyze_xu2021_real_data,
    analyze_xu2021_time_resolved_mfe,
    load_xu2021_datasets,
    parse_xlsx_xy_series,
)
from cry4a.design import build_protocol_sheet, main as design_main
from cry4a.provenance import MeasurementKind, load_provenance_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"


def test_canonical_manifest_location_has_no_root_duplicate() -> None:
    assert not (REPO_ROOT / "data" / "provenance_manifest.json").exists()
    assert (SRC / "cry4a" / "data" / "provenance_manifest.json").is_file()
    manifests = load_provenance_manifest()
    assert len(manifests[MeasurementKind.RAW].records) == 8


def test_xu2021_raw_datasets_load_and_audit_real_curves() -> None:
    datasets = load_xu2021_datasets()
    assert "Fig2ab:ErCry4_WT_pH7" in datasets
    assert "Fig2ab:ErCry4_WT_pH8" in datasets
    assert "Fig2ab:ErCry4_WDF_pH7" in datasets
    assert "Fig2d:ErCry4" not in datasets
    assert "Fig_3c:WT_460-490" in datasets

    wdf = datasets["Fig2ab:ErCry4_WDF_pH7"]
    assert wdf.manifest.kinds() == {MeasurementKind.RAW}
    assert wdf.x.size == 10
    assert wdf.y[-1] == pytest.approx(-0.17565)
    assert wdf.sem is not None and wdf.sem.shape == wdf.y.shape
    assert np.all(wdf.sem >= 0.0)

    # Empirical finding: ErCry4 WT pH7 (-1.4% MFE) is unidentifiable in B_half at 0.5% noise,
    # whereas WT pH8 (-7.6%) and WDF pH7 (-17.6%) are practically identifiable.
    wt_ph7 = analyze_xu2021_real_data("Fig2ab:ErCry4_WT_pH7", assumed_noise_std=0.005)
    wt_ph8 = analyze_xu2021_real_data("Fig2ab:ErCry4_WT_pH8", assumed_noise_std=0.005)
    wdf_ph7 = analyze_xu2021_real_data("Fig2ab:ErCry4_WDF_pH7", assumed_noise_std=0.005)

    assert not wt_ph7.profile_b_half.is_practically_identifiable
    assert wt_ph8.profile_b_half.is_practically_identifiable
    assert wdf_ph7.profile_b_half.is_practically_identifiable
    assert wdf_ph7.mcmc_posterior.posterior_std[1] < wt_ph7.mcmc_posterior.posterior_std[1]

    # Fig. 2d (a 30 mT time trace) is deliberately not bundled: it is not a
    # field sweep, so the original half-field fits on it were withdrawn.
    fig3c = datasets["Fig_3c:WT_460-490"]
    assert fig3c.x_unit == "us"
    tr_wt = analyze_xu2021_time_resolved_mfe("Fig_3c:WT_460-490")
    assert tr_wt.n_points == fig3c.y.size

    with pytest.raises(ValueError, match="expected magnetic field in 'mT'"):
        analyze_xu2021_real_data("Fig_3c:WT_460-490")

    sem_fit = analyze_xu2021_real_data("Fig2ab:ErCry4_WDF_pH7", use_published_sem=True)
    assert sem_fit.mcmc_posterior.posterior_std[1] > 0.0


def test_xu2021_time_trace_units_and_provenance_match_figures() -> None:
    datasets = load_xu2021_datasets()
    fig3c = datasets["Fig_3c:WT_460-490"]
    assert (fig3c.x_unit, fig3c.y_unit) == ("us", "delta_A_1e4")
    assert fig3c.manifest.records[0].conditions.delay_s == pytest.approx(fig3c.x[-1] * 1e-6)

    records = load_provenance_manifest()[MeasurementKind.RAW].records
    assert all("fig2d" not in record.name.lower() for record in records)
    point = fig3c.manifest.records[0]
    assert point.unit == fig3c.y_unit
    assert point.conditions.delay_s == fig3c.manifest.records[0].conditions.delay_s


def test_missing_supplements_are_documented_as_synthetic_twin_fallbacks() -> None:
    keys = {spec.key for spec in MISSING_RAW_SUPPLEMENTS}
    assert {"golesworthy_2023", "abrahams_2026_maglov", "meng_2026_ilov_cracry"} <= keys
    for spec in MISSING_RAW_SUPPLEMENTS:
        assert spec.fallback_kind is MeasurementKind.SYNTHETIC_TWIN


def test_parse_xlsx_xy_series_parses_minimal_xlsx(tmp_path: Path) -> None:
    xlsx = tmp_path / "sample.xlsx"
    with zipfile.ZipFile(xlsx, "w") as zf:
        zf.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        zf.writestr(
            "xl/sharedStrings.xml",
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<si><t>ErCry4</t></si></sst>',
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c></row>'
            '<row r="2"><c r="A2"><v>0.0</v></c><c r="B2"><v>0.0</v></c></row>'
            '<row r="3"><c r="A3"><v>5.0</v></c><c r="B3"><v>-0.05</v></c></row>'
            '</sheetData></worksheet>',
        )
    parsed = parse_xlsx_xy_series(xlsx, "Data")
    assert parsed["ErCry4"][0] == pytest.approx([0.0, 5.0])
    assert parsed["ErCry4"][1] == pytest.approx([0.0, -0.05])


@pytest.mark.parametrize("target", ["pcet", "hybrid", "flavoprotein"])
def test_cry4a_design_cli_and_json_export(target: str, tmp_path: Path) -> None:
    sheet = build_protocol_sheet(target, snr=200.0)
    assert sheet["target"] == target

    out_file = tmp_path / f"{target}.json"
    code = design_main(["--target", target, "--snr", "200", "--format", "json", "--output", str(out_file)])
    assert code == 0
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["target"] == target

    completed = subprocess.run(
        [sys.executable, "-m", "cry4a.design", "--target", target, "--snr", "200"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Lab Protocol Sheet" in completed.stdout
