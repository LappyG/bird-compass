import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.special import softmax
from scipy.stats import multivariate_normal

from cry4a.adaptive import GaussianGridPosterior


def test_sequential_posterior_matches_batch_gaussian_marginalization() -> None:
    grid = np.linspace(-2.0, 2.0, 9)
    prior = np.exp(-0.5 * grid**2)
    nuisance_mean = np.array([1.0, 0.4])
    nuisance_std = np.array([0.3, 0.2])
    controls = np.array([-1.0, 0.0, 1.2, 0.7])
    signal_shape = np.exp(-0.5 * (controls[:, None] - grid) ** 2)
    designs = np.stack((np.ones_like(signal_shape), signal_shape), axis=-1)
    observations = np.array([0.98, 1.24, 1.45, 1.32])
    noise_std = np.array([0.12, 0.07, 0.10, 0.10])
    posterior = GaussianGridPosterior(grid, prior, nuisance_mean, nuisance_std)
    for design, value, sigma in zip(designs, observations, noise_std):
        posterior.update(design, value, sigma)

    marginal_log_likelihood = []
    for design in designs.transpose(1, 0, 2):
        covariance = np.diag(noise_std**2) + (design * nuisance_std**2) @ design.T
        marginal_log_likelihood.append(
            multivariate_normal.logpdf(observations, mean=design @ nuisance_mean, cov=covariance)
        )
    weights = softmax(np.log(prior) + marginal_log_likelihood)
    expected_mean = np.dot(weights, grid)
    expected_std = np.sqrt(np.dot(weights, (grid - expected_mean) ** 2))
    mean, std, interval = posterior.summary()
    np.testing.assert_allclose([mean, std], [expected_mean, expected_std], rtol=1e-12)
    assert interval[0] < mean < interval[1]


def test_select_prefers_target_information_over_a_larger_nuisance_signal() -> None:
    grid = np.linspace(-1.0, 1.0, 21)
    posterior = GaussianGridPosterior(grid, np.ones_like(grid), [1.0], [0.2])
    designs = np.stack((np.full_like(grid, 10.0), grid), axis=0)[..., None]
    assert posterior.select(designs, noise_std=0.1) == 1


def test_microscope_cli_records_shared_scout_and_stopping_rule(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "results.json"
    subprocess.run(
        [
            sys.executable,
            str(root / "experiments" / "adaptive_microscope_benchmark.py"),
            "--trials", "3",
            "--output", str(output),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
    )
    results = json.loads(output.read_text(encoding="utf-8"))
    protocol = results["protocol"]
    scout = protocol["shared_scout_detunings_mhz"]
    target = protocol["target_posterior_std_mhz"]
    sweeps = results["example"]["sweeps"]
    for sweep in sweeps.values():
        trace = sweep["acquisitions"]
        assert [row["detuning_mhz"] for row in trace[:len(scout)]] == scout
        assert trace[:len(scout)] == sweeps["adaptive"]["acquisitions"][:len(scout)]
        assert all(row["posterior_std_mhz"] > target for row in trace[len(scout) - 1:-1])
        if sweep["reached_target"]:
            assert trace[-1]["posterior_std_mhz"] <= target
        else:
            assert len(trace) == protocol["budget_exposure_units"]
            assert trace[-1]["posterior_std_mhz"] > target

    uniform = sweeps["fixed_uniform"]["acquisitions"][len(scout):]
    n_candidates = len(protocol["adaptive_and_fixed_uniform_candidates_mhz"])
    assert len({row["detuning_mhz"] for row in uniform[:n_candidates]}) == len(
        uniform[:n_candidates]
    )
