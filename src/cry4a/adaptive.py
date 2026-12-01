"""Sequential design for a scalar target with linear Gaussian nuisance terms."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


class GaussianGridPosterior:
    """Track an ordered target grid and marginalize linear nuisance parameters.

    Each acquisition has an independent Gaussian error with known standard
    deviation. Its mean is a dot product of a design row and the nuisance
    parameters. The design row can vary nonlinearly over the target grid. The
    nuisance prior is Gaussian, independent of the target prior, with diagonal
    covariance. Conditioning is exact for this discrete target prior.
    """

    def __init__(
        self,
        grid: np.ndarray,
        prior_weights: np.ndarray,
        nuisance_mean: np.ndarray,
        nuisance_std: np.ndarray,
    ) -> None:
        grid = np.asarray(grid, dtype=float)
        weights = np.asarray(prior_weights, dtype=float)
        mean = np.asarray(nuisance_mean, dtype=float)
        std = np.asarray(nuisance_std, dtype=float)
        if grid.ndim != 1 or grid.size < 2 or not np.all(np.isfinite(grid)):
            raise ValueError("grid must contain at least two finite target values")
        if np.any(np.diff(grid) <= 0):
            raise ValueError("grid values must be strictly increasing")
        if weights.shape != grid.shape or not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("prior_weights must be finite and positive at every grid point")
        if mean.ndim != 1 or mean.size == 0 or not np.all(np.isfinite(mean)):
            raise ValueError("nuisance_mean must be a nonempty, finite vector")
        if std.shape != mean.shape or not np.all(np.isfinite(std) & (std > 0)):
            raise ValueError("nuisance_std must have one finite, positive value per parameter")

        self._grid = grid.copy()
        self._log_weights = np.log(weights)
        self._log_weights -= logsumexp(self._log_weights)
        self._mean = np.broadcast_to(mean, (grid.size, mean.size)).copy()
        self._covariance = np.broadcast_to(
            np.diag(std**2), (grid.size, mean.size, mean.size)
        ).copy()

    def summary(self) -> tuple[float, float, tuple[float, float]]:
        """Return the marginal target mean, standard deviation, and 95% interval."""
        weights = np.exp(self._log_weights)
        mean = float(np.sum(weights * self._grid))
        std = float(np.sqrt(np.sum(weights * (self._grid - mean) ** 2)))
        # Interpolate across grid bins to report intervals for continuous targets.
        cdf_midpoints = np.cumsum(weights) - 0.5 * weights
        low, high = np.interp((0.025, 0.975), cdf_midpoints, self._grid)
        return mean, std, (float(low), float(high))

    def _predict(
        self, design: np.ndarray, noise_std: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if design.shape[-2:] != self._mean.shape or not np.all(np.isfinite(design)):
            raise ValueError("each design must have a finite row per target grid point")
        if not np.isfinite(noise_std) or noise_std <= 0:
            raise ValueError("noise_std must be finite and positive")
        mean = np.einsum("...gi,gi->...g", design, self._mean)
        covariance_with_signal = np.einsum("gij,...gj->...gi", self._covariance, design)
        variance = noise_std**2 + np.einsum(
            "...gi,...gi->...g", design, covariance_with_signal
        )
        return mean, variance, covariance_with_signal

    def update(self, design: np.ndarray, observation: float, noise_std: float) -> None:
        """Condition on a scalar observation using a (grid, nuisance) design."""
        design = np.asarray(design, dtype=float)
        if design.ndim != 2 or not np.isfinite(observation):
            raise ValueError("update requires one design and a finite observation")
        mean, variance, covariance_with_signal = self._predict(design, noise_std)
        residual = observation - mean
        gain = covariance_with_signal / variance[:, None]
        self._mean += gain * residual[:, None]
        self._covariance -= np.einsum("gi,gj->gij", gain, covariance_with_signal)
        self._log_weights -= 0.5 * (np.log(variance) + residual**2 / variance)
        self._log_weights -= logsumexp(self._log_weights)

    def select(self, designs: np.ndarray, noise_std: float) -> int:
        """Choose the candidate with the largest linear reduction in target variance.

        The score is Cov(target, next observation)^2 / Var(next observation).
        It captures uncertainty in both the target and nuisance terms. It gives
        the gain achievable with a linear update to the target mean. The actual
        posterior update still uses the full mixture of Gaussian predictions.
        """
        designs = np.asarray(designs, dtype=float)
        if designs.ndim != 3 or designs.shape[0] == 0:
            raise ValueError("select requires an array of candidate designs")
        means, variances, _ = self._predict(designs, noise_std)
        weights = np.exp(self._log_weights)
        centered_target = self._grid - np.sum(weights * self._grid)
        centered_signals = means - np.sum(weights * means, axis=1, keepdims=True)
        covariance = np.sum(weights * centered_target * centered_signals, axis=1)
        variance = np.sum(weights * (variances + centered_signals**2), axis=1)
        return int(np.argmax(covariance**2 / variance))
