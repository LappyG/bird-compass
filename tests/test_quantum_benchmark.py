from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import pytest

from cry4a.quantum_benchmark import _collect, _load_records, _submit, _summarize, main


def test_exported_circuits_match_exact_classical_probabilities(tmp_path) -> None:
    bundle = tmp_path / "benchmark"
    assert main(["prepare", str(bundle)]) == 0
    records = _load_records(bundle)
    assert len(records) == 14
    assert records["control_singlet"]["reference_p_singlet"] == 1
    assert records["control_triplet"]["reference_p_singlet"] == 0
    assert records["f1_t1_n0"]["reference_p_singlet"] != records["f1_t1_n1"]["reference_p_singlet"]

    for name, record in records.items():
        program = (bundle / f"{name}.qasm").read_bytes()
        probabilities = record["ideal_counts_probabilities"]
        assert sha256(program).hexdigest() == record["qasm_sha256"]
        assert program.startswith(b"OPENQASM 3.0;")
        assert program.endswith(b"c[0] = measure q[0];\nc[1] = measure q[1];\n")
        assert sum(probabilities.values()) == pytest.approx(1)
        assert probabilities["00"] == pytest.approx(record["reference_p_singlet"], abs=1e-10)
        assert record["logical_cx_count"] == (2 if record.get("control") else 6)


def test_compact_circuits_keep_full_readout_distributions_with_fewer_cnots(tmp_path) -> None:
    original, compact = tmp_path / "original", tmp_path / "compact"
    grid = ["--fields-ut", "0", "17.8", "50", "2500", "--times-us", "0.15", "0.35", "0.65", "8"]
    assert main(["prepare", str(original), *grid]) == 0
    assert main(["prepare", str(compact), *grid, "--compact"]) == 0
    originals = _load_records(original)
    for name, record in _load_records(compact).items():
        original_record = originals[name]
        assert record["reference_p_singlet"] == original_record["reference_p_singlet"]
        assert record["ideal_counts_probabilities"] == pytest.approx(
            original_record["ideal_counts_probabilities"], abs=1e-10, rel=0
        )
        assert record["logical_cx_count"] == (2 if record.get("control") else 5)
        program = (compact / f"{name}.qasm").read_bytes()
        assert sha256(program).hexdigest() == record["qasm_sha256"]


def test_counts_weight_nuclear_strata_equally_even_with_unequal_shots(tmp_path) -> None:
    bundle = tmp_path / "benchmark"
    main(["prepare", str(bundle), "--fields-ut", "50", "--times-us", "0.35"])
    records = _load_records(bundle)
    counts = {"f0_t0_n0": {"00": 20, "10": 80}}
    partial = _summarize(records, counts)
    assert partial["comparisons"] == []
    assert len(partial["incomplete"]) == 1

    counts["f0_t0_n1"] = {"00": 80, "01": 20, "11": 100}
    row, = _summarize(records, counts)["comparisons"]
    assert row["p_singlet"] == pytest.approx(0.3)
    assert row["shot_interval_95_approx"][0] < 0.3 < row["shot_interval_95_approx"][1]


def test_qbraid_job_bookkeeping_and_collection(tmp_path, monkeypatch) -> None:
    bundle = tmp_path / "benchmark"
    main(["prepare", str(bundle), "--fields-ut", "50", "--times-us", "0.35"])
    submissions = []
    collected = []

    def run(program, *, shots, name):
        assert program.startswith("OPENQASM 3.0;")
        assert shots == 100
        submissions.append(name)
        return SimpleNamespace(id="job-123")

    def load_job(job_id, *, provider):
        assert provider == "qbraid"
        collected.append(job_id)
        result = SimpleNamespace(success=True, data=SimpleNamespace(get_counts=lambda: {"00": 100}))
        return SimpleNamespace(
            status=lambda: SimpleNamespace(name="COMPLETED"),
            result=lambda: result,
        )

    monkeypatch.setitem(
        sys.modules,
        "qbraid.runtime",
        SimpleNamespace(
            QbraidProvider=lambda: SimpleNamespace(get_device=lambda _: SimpleNamespace(run=run)),
            load_job=load_job,
        ),
    )
    _submit(bundle, ["control_singlet"], "test-device", 100)
    _submit(bundle, ["control_singlet"], "test-device", 100)
    assert submissions == ["bird-compass-control_singlet"]

    with pytest.raises(ValueError, match="separate benchmark bundle"):
        _submit(bundle, ["control_triplet"], "other-device", 100)
    _collect(bundle)
    _collect(bundle)
    assert collected == ["job-123"]
    report = json.loads((bundle / "qbraid_comparison.json").read_text())
    assert report["controls"][0]["p_singlet"] == 1.0
    assert report["job_ids"] == {"control_singlet": "job-123"}
    assert report["device_id"] == "test-device"
