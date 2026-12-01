"""Tests for the executable provenance data contract."""

from __future__ import annotations

import pytest

from cry4a.provenance import (
    MeasurementKind,
    ProvenanceConditions,
    ProvenanceManifest,
    ProvenanceRecord,
)

_CONDITIONS = ProvenanceConditions(
    species="Erithacus rubecula",
    mutant="wild-type",
    temperature_K=278.0,
    pH=7.4,
    field_T=50e-6,
)


def _raw_record(name: str = "r_std") -> ProvenanceRecord:
    return ProvenanceRecord(
        name=name,
        value=4.5e7,
        unit="s^-1",
        doi="10.1063/5.0166675",
        source_location="Table 1",
        kind=MeasurementKind.RAW,
        conditions=_CONDITIONS,
    )


def _digitized_record(name: str = "mfe") -> ProvenanceRecord:
    return ProvenanceRecord(
        name=name,
        value=0.012,
        unit="dimensionless",
        doi="10.1038/s41586-021-03618-9",
        source_location="Fig. 3b, upper trace",
        kind=MeasurementKind.DIGITIZED,
        conditions=_CONDITIONS,
        uncertainty=0.001,
    )


def _fitted_record(name: str = "k_rec") -> ProvenanceRecord:
    return ProvenanceRecord(
        name=name,
        value=1.0e6,
        unit="s^-1",
        doi="10.1021/jacs.5c15726",
        source_location="Table 2",
        kind=MeasurementKind.FITTED,
        conditions=_CONDITIONS,
        source_model="two-state exponential kinetic model",
    )


def test_valid_records_and_homogeneous_manifest() -> None:
    manifest = ProvenanceManifest(records=(_raw_record("a"), _raw_record("b")))
    assert manifest.kinds() == {MeasurementKind.RAW}


def test_digitized_record_requires_uncertainty() -> None:
    with pytest.raises(ValueError, match="uncertainty"):
        ProvenanceRecord(
            name="mfe",
            value=0.012,
            unit="dimensionless",
            doi="10.1038/s41586-021-03618-9",
            source_location="Fig. 3b",
            kind=MeasurementKind.DIGITIZED,
            conditions=_CONDITIONS,
            uncertainty=None,
        )


def test_fitted_record_requires_source_model() -> None:
    with pytest.raises(ValueError, match="source_model"):
        ProvenanceRecord(
            name="k_rec",
            value=1.0e6,
            unit="s^-1",
            doi="10.1021/jacs.5c15726",
            source_location="Table 2",
            kind=MeasurementKind.FITTED,
            conditions=_CONDITIONS,
        )


def test_schematic_and_missing_metadata_are_rejected() -> None:
    with pytest.raises(ValueError, match="schematic"):
        ProvenanceRecord(
            name="k_pcet",
            value=1.0e6,
            unit="s^-1",
            doi="10.1021/jacs.6c09345",
            source_location="Scheme 1",
            kind=MeasurementKind.RAW,
            conditions=_CONDITIONS,
            is_schematic=True,
        )
    with pytest.raises(ValueError, match="DOI"):
        ProvenanceRecord(
            name="k_pcet",
            value=1.0e6,
            unit="s^-1",
            doi=" ",
            source_location="Fig. 1",
            kind=MeasurementKind.RAW,
            conditions=_CONDITIONS,
        )


def test_manifest_rejects_mixing_raw_digitized_and_fitted_records() -> None:
    with pytest.raises(ValueError, match="must not be merged"):
        ProvenanceManifest(records=(_raw_record(), _digitized_record()))

    mixed = ProvenanceManifest(
        records=(_raw_record(), _digitized_record(), _fitted_record()),
        allow_mixed_kinds=True,
    )
    split = mixed.split_by_kind()
    assert set(split) == {
        MeasurementKind.RAW,
        MeasurementKind.DIGITIZED,
        MeasurementKind.FITTED,
    }
    assert len(split[MeasurementKind.RAW].records) == 1
