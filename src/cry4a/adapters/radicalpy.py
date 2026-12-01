"""Adapter wrapping RadicalPy (or duck-typed) spin-dynamics models for cry4a."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from cry4a.structural import (
    DEGENERACY_TOLERANCE,
    FisherReport,
    IdentifiabilityReport,
    analyze_model,
    analyze_model_fisher,
)


@dataclass(frozen=True)
class RadicalPyAdapter:
    """Wrap any parameter-to-observable callable in RadicalPy-style workflows.

    Accepts a callable mapping a `dict[str, float]` of named parameters to a
    1-D observable array, exposing `forward()`, `analyze_identifiability()`,
    and `analyze_fisher()` in a single call.
    """

    parameter_names: tuple[str, ...]
    evaluator: Callable[[Mapping[str, float]], np.ndarray]

    def __post_init__(self) -> None:
        if not self.parameter_names:
            raise ValueError("parameter_names must be non-empty")

    def forward(self, values: np.ndarray) -> np.ndarray:
        """Vectorized wrapper mapping `values` -> 1-D observable vector."""
        arr = np.asarray(values, dtype=float)
        if arr.size != len(self.parameter_names):
            raise ValueError(
                f"expected {len(self.parameter_names)} parameters, got {arr.size}"
            )
        mapping = {
            name: float(val) for name, val in zip(self.parameter_names, arr)
        }
        return np.atleast_1d(np.asarray(self.evaluator(mapping), dtype=float))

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

    @classmethod
    def from_radicalpy_experiment(
        cls,
        parameter_names: Sequence[str],
        experiment_builder: Callable[[Mapping[str, float]], np.ndarray],
    ) -> RadicalPyAdapter:
        """Construct an adapter tied to a live `radicalpy` installation."""
        try:
            import radicalpy  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "radicalpy is required for from_radicalpy_experiment(); "
                "install with `pip install cry4a[radicalpy]` or pass a callable to RadicalPyAdapter."
            ) from exc
        return cls(tuple(parameter_names), experiment_builder)
