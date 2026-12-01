"""Adapter ingesting MolSpin simulation tables into cry4a identifiability tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from cry4a.structural import (
    DEGENERACY_TOLERANCE,
    FisherReport,
    IdentifiabilityReport,
    analyze_model,
    analyze_model_fisher,
)


@dataclass(frozen=True)
class MolSpinOutputAdapter:
    """Parse MolSpin output tables and interpolate across swept parameter grids."""

    parameter_names: tuple[str, ...]
    parameter_grid: np.ndarray
    observables: np.ndarray

    @classmethod
    def from_table_text(
        cls,
        text: str,
        parameter_names: Sequence[str],
        *,
        observable_column: int | str = -1,
        delimiter: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Parse one MolSpin whitespace/CSV output table into `(axis, observable)`."""
        lines = [
            ln.strip()
            for ln in text.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if not lines:
            raise ValueError("MolSpin table contains no data rows")

        first_tokens = lines[0].split(delimiter) if delimiter else lines[0].split()
        has_header = any(
            not _is_float(tok) for tok in first_tokens
        )
        start_idx = 1 if has_header else 0
        if isinstance(observable_column, str):
            if not has_header or observable_column not in first_tokens:
                raise ValueError(
                    f"observable column {observable_column!r} not found in header {first_tokens}"
                )
            obs_col = first_tokens.index(observable_column)
        else:
            obs_col = int(observable_column)

        rows = []
        for ln in lines[start_idx:]:
            toks = ln.split(delimiter) if delimiter else ln.split()
            rows.append([float(tok) for tok in toks])
        arr = np.asarray(rows, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError("MolSpin table must have at least 2 numeric columns")
        return arr[:, 0], arr[:, obs_col]

    @classmethod
    def from_sweep_files(
        cls,
        entries: Sequence[tuple[Sequence[float], str | Path]],
        parameter_names: Sequence[str],
        *,
        observable_column: int | str = -1,
        delimiter: str | None = None,
    ) -> MolSpinOutputAdapter:
        """Build an interpolatable surrogate from a grid of MolSpin output files."""
        if not entries:
            raise ValueError("entries must be non-empty")
        params_list = []
        obs_list = []
        for p_vec, path in entries:
            text = Path(path).read_text(encoding="utf-8")
            _, obs = cls.from_table_text(
                text,
                parameter_names,
                observable_column=observable_column,
                delimiter=delimiter,
            )
            params_list.append(np.asarray(p_vec, dtype=float))
            obs_list.append(obs)
        return cls(
            parameter_names=tuple(parameter_names),
            parameter_grid=np.vstack(params_list),
            observables=np.vstack(obs_list),
        )

    def forward(self, values: np.ndarray) -> np.ndarray:
        """Inverse-distance / linear surrogate evaluation over ingested MolSpin runs."""
        query = np.asarray(values, dtype=float)
        if query.size != len(self.parameter_names):
            raise ValueError(
                f"expected {len(self.parameter_names)} parameters, got {query.size}"
            )
        diffs = self.parameter_grid - query[np.newaxis, :]
        # Normalize distances by grid span per coordinate to handle unequal scales.
        spans = np.ptp(self.parameter_grid, axis=0)
        spans = np.where(spans > 0.0, spans, 1.0)
        dists = np.linalg.norm(diffs / spans[np.newaxis, :], axis=1)
        exact = np.flatnonzero(dists == 0.0)
        if exact.size > 0:
            return self.observables[int(exact[0])].copy()
        weights = 1.0 / (dists**2)
        weights /= np.sum(weights)
        return weights @ self.observables

    def analyze_identifiability(
        self,
        baseline: Sequence[float],
        *,
        log_space: bool = True,
        tolerance: float = DEGENERACY_TOLERANCE,
    ) -> IdentifiabilityReport:
        return analyze_model(
            self.forward,
            np.asarray(baseline, dtype=float),
            self.parameter_names,
            tolerance=tolerance,
            log_space=log_space,
        )

    def analyze_fisher(
        self,
        baseline: Sequence[float],
        noise_std: float | np.ndarray = 1.0,
        *,
        log_space: bool = True,
        tolerance: float = DEGENERACY_TOLERANCE,
    ) -> FisherReport:
        return analyze_model_fisher(
            self.forward,
            np.asarray(baseline, dtype=float),
            self.parameter_names,
            noise_std=noise_std,
            tolerance=tolerance,
            log_space=log_space,
        )


def _is_float(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False
