"""run_simulation contract: finite observables, determinism, and the CLI."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cry4a.mechanisms import MECHANISM_NAMES, build_mechanism
from cry4a.observables import compass_contrast_vs_applied_field
from cry4a.simulate import HYBRID_SWEEP_T, run_simulation

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"


@pytest.mark.parametrize("name", MECHANISM_NAMES)
def test_every_mechanism_returns_finite_observables(name: str) -> None:
    # Act
    result = run_simulation(build_mechanism(name))

    # Assert
    assert result["mechanism"] == name
    for values in result["populations"].values():
        assert np.all(np.isfinite(values))
    assert np.all(np.isfinite(result["observable"]))
    assert np.all(np.isfinite(result["singlet_yield_vs_field"]))
    assert np.all(np.isfinite(result["fields_T"]))


@pytest.mark.parametrize("name", MECHANISM_NAMES)
def test_singlet_yield_stays_in_physical_range(name: str) -> None:
    result = run_simulation(build_mechanism(name))
    yields = result["singlet_yield_vs_field"]
    assert yields.min() >= 0.0
    assert yields.max() <= 1.0


def test_simulation_is_deterministic() -> None:
    first = run_simulation(build_mechanism("M4"))
    second = run_simulation(build_mechanism("M4"))
    assert np.array_equal(first["observable"], second["observable"])
    assert np.array_equal(
        first["singlet_yield_vs_field"], second["singlet_yield_vs_field"]
    )


def test_result_records_the_seed() -> None:
    config = build_mechanism("M4")
    assert run_simulation(config)["seed"] == config.seed


def test_magnetic_field_effect_is_reported() -> None:
    """MFE = yield(applied field) - yield(zero field), the primary published observable."""
    result = run_simulation(build_mechanism("M4"))
    assert np.isfinite(result["magnetic_field_effect"])


def test_cli_prints_observable_table_for_m4() -> None:
    # Act
    completed = subprocess.run(
        [sys.executable, "-m", "cry4a.simulate", "--mechanism", "M4"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
        check=False,
    )

    # Assert
    assert completed.returncode == 0, completed.stderr
    assert "M4" in completed.stdout
    assert "RP_E" in completed.stdout


def test_cli_m5_forwards_r_std_to_m3_control() -> None:
    r_std = 4.5e7
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "cry4a.simulate",
            "--mechanism",
            "M5",
            "--r-std",
            str(r_std),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    dephased_m3 = compass_contrast_vs_applied_field(
        build_mechanism("M3", r_std=r_std), HYBRID_SWEEP_T
    )
    coherent_m3 = compass_contrast_vs_applied_field(
        build_mechanism("M3", r_std=0.0), HYBRID_SWEEP_T
    )
    assert f"{dephased_m3[-1]:>+16.6e}" in completed.stdout
    assert f"{coherent_m3[-1]:>+16.6e}" not in completed.stdout
