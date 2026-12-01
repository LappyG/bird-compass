"""Executable data contract for imported empirical values and priors.

Enforces the provenance rules documented in README.md:
  1. Every value records DOI, source figure/panel/table, kind, and conditions.
  2. Digitized values must carry a propagated digitization uncertainty.
  3. Fitted values must record the authors' model and cannot be used as priors
     anonymously.
  4. Schematic and review figures are rejected.
  5. Raw, digitized, and fitted values are kept separate and never silently merged.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path

import numpy as np


class MeasurementKind(str, Enum):
    """Origin classification required by the provenance manifest."""

    RAW = "raw"
    DIGITIZED = "digitized"
    FITTED = "fitted"
    SYNTHETIC_TWIN = "synthetic_twin"


@dataclass(frozen=True)
class ProvenanceConditions:
    """Experimental conditions under which a value was measured or extracted."""

    species: str
    mutant: str = "wild-type"
    temperature_K: float | None = None
    pH: float | None = None
    field_T: float | None = None
    delay_s: float | None = None

    def __post_init__(self) -> None:
        if not self.species.strip():
            raise ValueError("species must be non-empty")
        if self.temperature_K is not None and self.temperature_K <= 0.0:
            raise ValueError(f"temperature_K must be positive, got {self.temperature_K}")
        if self.delay_s is not None and self.delay_s < 0.0:
            raise ValueError(f"delay_s must be non-negative, got {self.delay_s}")


@dataclass(frozen=True)
class ProvenanceRecord:
    """One empirically grounded scalar with full source and method provenance."""

    name: str
    value: float
    unit: str
    doi: str
    source_location: str
    kind: MeasurementKind
    conditions: ProvenanceConditions
    uncertainty: float | None = None
    source_model: str | None = None
    is_schematic: bool = False

    def __post_init__(self) -> None:
        if self.is_schematic:
            raise ValueError(
                "schematic and review figures cannot be stored as empirical measurements"
            )
        if not self.name.strip():
            raise ValueError("record name must be non-empty")
        if not self.doi.strip():
            raise ValueError("DOI is required for every empirical record")
        if not self.source_location.strip():
            raise ValueError("source_location (figure/panel/table) is required")
        if not np.isfinite(self.value):
            raise ValueError(f"value must be finite, got {self.value}")

        if self.uncertainty is not None:
            if not np.isfinite(self.uncertainty) or self.uncertainty < 0.0:
                raise ValueError(
                    f"uncertainty must be finite and non-negative, got {self.uncertainty}"
                )

        if self.kind in (MeasurementKind.DIGITIZED, MeasurementKind.SYNTHETIC_TWIN) and self.uncertainty is None:
            raise ValueError(
                f"{self.kind.value} values must carry a propagated uncertainty"
            )
        if self.kind in (MeasurementKind.FITTED, MeasurementKind.SYNTHETIC_TWIN) and (
            self.source_model is None or not self.source_model.strip()
        ):
            raise ValueError(
                f"{self.kind.value} values must record the source_model"
            )


@dataclass(frozen=True)
class ProvenanceManifest:
    """Validated collection of provenance records preventing silent kind mixing."""

    records: tuple[ProvenanceRecord, ...]
    allow_mixed_kinds: bool = False

    def __post_init__(self) -> None:
        if not self.allow_mixed_kinds:
            self.assert_homogeneous()

    def kinds(self) -> set[MeasurementKind]:
        return {record.kind for record in self.records}

    def assert_homogeneous(self) -> None:
        """Raise ValueError if raw, digitized, and fitted records are mixed together."""
        present = self.kinds()
        if len(present) > 1:
            names = sorted(kind.value for kind in present)
            raise ValueError(
                f"raw, digitized, and fitted values must not be merged: found {names}"
            )

    def by_kind(self, kind: MeasurementKind) -> ProvenanceManifest:
        """Return a homogeneous manifest containing only records of `kind`."""
        return ProvenanceManifest(
            records=tuple(r for r in self.records if r.kind is kind),
            allow_mixed_kinds=False,
        )

    def split_by_kind(self) -> dict[MeasurementKind, ProvenanceManifest]:
        """Partition records into separate homogeneous manifests per kind."""
        return {kind: self.by_kind(kind) for kind in self.kinds()}


def _record_from_dict(raw: dict) -> ProvenanceRecord:
    cond = raw["conditions"]
    return ProvenanceRecord(
        name=raw["name"],
        value=float(raw["value"]),
        unit=raw["unit"],
        doi=raw["doi"],
        source_location=raw["source_location"],
        kind=MeasurementKind(raw["kind"]),
        conditions=ProvenanceConditions(
            species=cond["species"],
            mutant=cond.get("mutant", "wild-type"),
            temperature_K=cond.get("temperature_K"),
            pH=cond.get("pH"),
            field_T=cond.get("field_T"),
            delay_s=cond.get("delay_s"),
        ),
        uncertainty=raw.get("uncertainty"),
        source_model=raw.get("source_model"),
        is_schematic=bool(raw.get("is_schematic", False)),
    )


def load_provenance_manifest(
    path: str | Path | None = None,
) -> dict[MeasurementKind, ProvenanceManifest]:
    """Load and validate separated raw/digitized/fitted/synthetic manifests from JSON."""
    if path is not None:
        manifest_path = Path(path)
    else:
        pkg_path = Path(__file__).resolve().parent / "data" / "provenance_manifest.json"
        repo_path = Path(__file__).resolve().parents[2] / "data" / "provenance_manifest.json"
        manifest_path = pkg_path if pkg_path.is_file() else repo_path
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    result: dict[MeasurementKind, ProvenanceManifest] = {}
    section_map = (
        ("raw_records", MeasurementKind.RAW),
        ("digitized_records", MeasurementKind.DIGITIZED),
        ("fitted_records", MeasurementKind.FITTED),
        ("synthetic_twin_records", MeasurementKind.SYNTHETIC_TWIN),
    )
    for key, kind in section_map:
        entries = payload.get(key, ())
        if entries:
            records = tuple(_record_from_dict(item) for item in entries)
            manifest = ProvenanceManifest(records=records, allow_mixed_kinds=False)
            if manifest.kinds() != {kind}:
                raise ValueError(
                    f"section {key!r} must contain only {kind.value!r} records"
                )
            result[kind] = manifest
    return result
