from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import pytest


_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "run_heavy_campaign.py"


def _load_campaign_module():
    script_dir = str(_SCRIPT_PATH.parent)
    src_dir = str(_REPO_ROOT / "src")
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    spec = importlib.util.spec_from_file_location("run_heavy_campaign", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_heavy_campaign"] = module
    spec.loader.exec_module(module)
    return module


def test_heavy_campaign_smoke_and_resume(tmp_path: Path, monkeypatch) -> None:
    existing_pp = os.environ.get("PYTHONPATH", "")
    parts = [str(_SCRIPT_PATH.parent), str(_REPO_ROOT / "src")]
    if existing_pp:
        parts.append(existing_pp)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(parts))

    mod = _load_campaign_module()
    out_dir = tmp_path / "heavy_smoke"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    legacy_record = {"dataset_key": "Fig2d:ErCry4", "rel_noise_floor": 0.005}
    (ckpt_dir / "stage4_summary.json").write_text(
        json.dumps({"steps_per_chain": 400, "records": [legacy_record]}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="expected magnetic field in 'mT'"):
        mod._mcmc_task_worker(("Fig_3c:WT_460-490", 0.005, 400, 100))

    first = mod.run_campaign(out_dir, smoke=True, workers=2)
    summary_path = out_dir / "heavy_campaign_summary.json"
    report_path = out_dir / "heavy_campaign_report.html"

    assert summary_path.is_file()
    assert report_path.is_file()
    assert (ckpt_dir / "stage1_summary.json").is_file()
    assert (ckpt_dir / "stage2_summary.json").is_file()
    assert (ckpt_dir / "stage2_m5_phase_diagram.npz").is_file()
    assert (ckpt_dir / "stage3_summary.json").is_file()
    assert (ckpt_dir / "stage4_summary.json").is_file()

    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["smoke"] is True
    assert {"stage1", "stage2", "stage3", "stage4"}.issubset(loaded.keys())
    assert len(loaded["stage1"]["records"]) == 12
    assert loaded["stage2"]["grid_shape"] == [2, 3, 2]
    assert loaded["stage3"]["global_n_samples"] == 24
    pcet_eigs = [r["eig_nats"] for r in loaded["stage3"]["pcet_pareto"]]
    flavo_eigs = [r["eig_nats"] for r in loaded["stage3"]["flavoprotein_pareto"]]
    assert pcet_eigs[-1] >= pcet_eigs[0] - 1e-6
    assert flavo_eigs[-1] >= flavo_eigs[0] - 1e-6

    assert loaded["stage4"]["chains_per_dataset"] == 4
    assert len(loaded["stage4"]["records"]) == 2
    assert all(r["dataset_key"].startswith("Fig2ab:") for r in loaded["stage4"]["records"])
    for rec in loaded["stage4"]["records"]:
        assert {"b_half_mle_mT", "reduced_chi2", "residual_rms", "model_adequate"} <= rec.keys()

    html = report_path.read_text(encoding="utf-8")
    assert "Quantum SSE vs Semiclassical SW" in html
    assert "M5 Hybrid Compass 3D Phase Diagram" in html
    assert "Global Identifiability" in html
    assert "Xu et al. (2021) Multi-Chain MCMC" in html

    # Second call should load all completed checkpoints immediately and preserve stage payloads.
    t0 = time.perf_counter()
    second = mod.run_campaign(out_dir, smoke=True, workers=2)
    resume_elapsed = time.perf_counter() - t0
    assert resume_elapsed < 5.0
    for key in ("stage1", "stage2", "stage3", "stage4"):
        assert second[key] == first[key]
