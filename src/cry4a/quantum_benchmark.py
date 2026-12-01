"""Prepare and analyze a three-qubit radical-pair benchmark for qBraid."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from math import atan2, cos, hypot, isfinite, pi, sin, sqrt
from pathlib import Path
from statistics import NormalDist
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.linalg import expm

from cry4a.spin import GAMMA_E, HyperfineCoupling, RadicalPair, build_hamiltonian, pair_operators


_A_TRANSVERSE = 0.2 * 8.8e7
_A_AXIAL = 8.8e7
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Z = np.diag([1, -1]).astype(complex)
_H = np.array([[1, 1], [1, -1]], dtype=complex) / sqrt(2)
_I = np.eye(2, dtype=complex)


@dataclass(frozen=True)
class Gate:
    name: str
    qubits: tuple[int, ...]
    angle: float | None = None

    def qasm(self) -> str:
        params = "" if self.angle is None else f"({self.angle:.17e})"
        targets = ", ".join(f"q[{qubit}]" for qubit in self.qubits)
        return f"{self.name}{params} {targets};"


_PREPARE_SINGLET = (Gate("x", (1,)), Gate("h", (0,)), Gate("cx", (0, 1)), Gate("z", (0,)))


def _controlled_su2(unitary: np.ndarray, control: int, target: int) -> tuple[Gate, ...]:
    """Synthesize controlled Rz(phi) Ry(theta) Rz(lam) using two CNOTs."""
    theta = 2 * atan2(abs(unitary[1, 0]), abs(unitary[0, 0]))
    phase_top = float(np.angle(unitary[0, 0]))
    phase_bottom = float(np.angle(unitary[1, 0]))
    phi = phase_bottom - phase_top
    lam = -phase_bottom - phase_top
    return (
        Gate("rz", (target,), (lam - phi) / 2),
        Gate("cx", (control, target)),
        Gate("rz", (target,), -(phi + lam) / 2),
        Gate("ry", (target,), -theta / 2),
        Gate("cx", (control, target)),
        Gate("ry", (target,), theta / 2),
        Gate("rz", (target,), phi),
    )


def _evolution(field_T: float, time_s: float) -> tuple[Gate, ...]:
    # A CNOT from electron 1 to the nucleus stores their parity in q[2].
    # Axial hyperfine becomes a phase on parity. Transverse hyperfine rotates
    # electron 1 only in odd parity. Electron 2 undergoes free Zeeman evolution.
    omega = GAMMA_E * field_T
    frequency = hypot(omega, _A_TRANSVERSE)
    angle = frequency * time_s / 2
    odd = cos(angle) * _I - 1j * sin(angle) * (omega * _Z + _A_TRANSVERSE * _X) / frequency
    undo_even = np.diag(np.exp(0.5j * omega * time_s * np.array([1, -1])))
    return (
        Gate("rz", (1,), omega * time_s),
        Gate("cx", (0, 2)),
        Gate("rz", (2,), _A_AXIAL * time_s / 2),
        Gate("rz", (0,), omega * time_s),
        *_controlled_su2(odd @ undo_even, control=2, target=0),
        Gate("cx", (0, 2)),
    )


def _compact_evolution(field_T: float, time_s: float) -> tuple[Gate, ...]:
    """Implement the same propagator with three electron–nucleus CNOTs."""
    omega = GAMMA_E * field_T
    frequency = hypot(omega, _A_TRANSVERSE)
    angle = frequency * time_s / 2
    odd_diagonal = complex(cos(angle), -omega / frequency * sin(angle))
    transverse = atan2(_A_TRANSVERSE / frequency * sin(angle), abs(odd_diagonal)) / 2
    axial = _A_AXIAL * time_s / 4

    # Identical local Z rotations on either side of the interaction restore
    # the diagonal phases of the even and odd parity blocks independently.
    even_phase = omega * time_s / 2
    odd_phase = -atan2(odd_diagonal.imag, odd_diagonal.real)
    phases = (
        Gate("rz", (0,), (even_phase + odd_phase) / 2),
        Gate("rz", (2,), (even_phase - odd_phase) / 2),
    )

    # Vidal–Dawson decomposition of exp(-i [transverse (XX+YY) + axial ZZ]),
    # https://doi.org/10.1103/PhysRevA.69.010301, equations 6–9.
    cx = Gate("cx", (0, 2))
    h = Gate("h", (0,))
    gates = (
        Gate("rz", (1,), omega * time_s),
        *phases,
        cx,
        Gate("rx", (0,), 2 * transverse - pi / 2),
        h,
        Gate("rz", (2,), 2 * axial),
        cx,
        h,
        Gate("rz", (2,), -2 * transverse),
        cx,
        Gate("rx", (0,), pi / 2),
        Gate("rx", (2,), -pi / 2),
        *phases,
    )
    return tuple(gate for gate in gates if gate.angle != 0.0)


def _ideal_probabilities(gates: tuple[Gate, ...]) -> np.ndarray:
    """Compute probabilities for the two measured bits from the exported gates."""
    state = np.eye(8, dtype=complex)[0]
    basis = np.arange(8)
    for gate in gates:
        qubit = gate.qubits[0]
        if gate.name == "cx":
            control_bit = (basis >> (2 - qubit)) & 1
            permutation = basis ^ (control_bit << (2 - gate.qubits[1]))
            state = state[permutation]
            continue

        if gate.name == "rz":
            matrix = np.diag(np.exp(-0.5j * gate.angle * np.array([1, -1])))
        elif gate.name == "rx":
            matrix = cos(gate.angle / 2) * _I - 1j * sin(gate.angle / 2) * _X
        elif gate.name == "ry":
            c, s = cos(gate.angle / 2), sin(gate.angle / 2)
            matrix = np.array([[c, -s], [s, c]])
        else:
            matrix = {"x": _X, "z": _Z, "h": _H}[gate.name]
        operators = [_I, _I, _I]
        operators[qubit] = matrix
        state = np.kron(np.kron(*operators[:2]), operators[2]) @ state

    # Classical bit 0 is for electron 1. Count keys print bit 1 first.
    return (np.abs(state.reshape(2, 2, 2)) ** 2).sum(axis=2).T.ravel()


def _openqasm(gates: tuple[Gate, ...]) -> str:
    lines = ['OPENQASM 3.0;', 'include "stdgates.inc";', 'qubit[3] q;', 'bit[2] c;']
    lines.extend(gate.qasm() for gate in gates)
    lines.extend(("c[0] = measure q[0];", "c[1] = measure q[1];"))
    return "\n".join(lines) + "\n"


def _write_json(path: Path, value: object) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(value, file, indent=2, allow_nan=False)
            file.write("\n")
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _prepare(output: Path, fields_uT: list[float], times_us: list[float], *, compact: bool = False) -> None:
    if any(not isfinite(b) or b < 0 for b in fields_uT) or len(set(fields_uT)) != len(fields_uT):
        raise ValueError("Fields must be finite, nonnegative and distinct.")
    if any(not isfinite(t) or t <= 0 for t in times_us) or len(set(times_us)) != len(times_us):
        raise ValueError("Times must be finite, strictly positive and distinct.")

    tensor = np.diag([_A_TRANSVERSE, _A_TRANSVERSE, _A_AXIAL])
    pair = RadicalPair("one-nucleus benchmark", 0.0, 0.0, (HyperfineCoupling(0, tensor),))
    ops = pair_operators(pair.nuclear_spins)
    singlet = np.array([0.0, 1.0, -1.0, 0.0]) / sqrt(2)
    reverse_prep = _PREPARE_SINGLET[::-1]
    evolve = _compact_evolution if compact else _evolution
    programs = {}
    records = {}

    def add(name: str, gates: tuple[Gate, ...], reference: float, **setting) -> None:
        ideal = _ideal_probabilities(gates)
        if not np.isclose(ideal[0], reference, atol=1e-10, rtol=0.0):
            raise RuntimeError(f"{name} disagrees with the exact classical singlet probability.")
        depth = [0, 0, 0]
        for gate in gates:
            layer = 1 + max(depth[q] for q in gate.qubits)
            for q in gate.qubits:
                depth[q] = layer
        program = _openqasm(gates)
        programs[name] = program
        records[name] = {
            **setting,
            "reference_p_singlet": float(reference),
            "ideal_counts_probabilities": dict(zip(("00", "01", "10", "11"), ideal.tolist())),
            "logical_depth_before_measurement": max(depth),
            "logical_cx_count": sum(gate.name == "cx" for gate in gates),
            "qasm_sha256": sha256(program.encode()).hexdigest(),
        }

    add("control_singlet", _PREPARE_SINGLET + reverse_prep, 1.0, control=True)
    add(
        "control_triplet",
        _PREPARE_SINGLET + (Gate("z", (0,)),) + reverse_prep,
        0.0,
        control=True,
    )
    for field_index, field_uT in enumerate(fields_uT):
        field_T = field_uT * 1e-6
        hamiltonian = build_hamiltonian(pair, ops, field_T)
        for time_index, time_us in enumerate(times_us):
            time_s = time_us * 1e-6
            propagator = expm(-1j * time_s * hamiltonian)
            evolution = evolve(field_T, time_s)
            for nucleus in (0, 1):
                state = propagator @ np.kron(singlet, _I[nucleus])
                reference = np.vdot(state, ops.singlet @ state).real
                nuclear_prep = (Gate("x", (2,)),) if nucleus else ()
                add(
                    f"f{field_index}_t{time_index}_n{nucleus}",
                    nuclear_prep + _PREPARE_SINGLET + evolution + reverse_prep,
                    reference,
                    field_uT=field_uT,
                    time_us=time_us,
                    nucleus=nucleus,
                )

    output.mkdir(parents=True, exist_ok=False)
    for name, program in programs.items():
        (output / f"{name}.qasm").write_text(program, encoding="utf-8")
    _write_json(
        output / "manifest.json",
        {
            "schema_version": 1,
            "model": "coherent synthetic radical pair, two electrons and one spin-1/2 nucleus",
            "qubits": {"electron_1": 0, "electron_2": 1, "nucleus": 2},
            "field_direction": [0, 0, 1],
            "electron_gyromagnetic_ratio_rad_s_T": GAMMA_E,
            "hyperfine_rad_s": tensor.tolist(),
            "nuclear_basis_weights": [0.5, 0.5],
            "singlet_outcome": "00",
            **({"decomposition": "compact three-CNOT electron–nucleus propagator"} if compact else {}),
            "circuits": records,
        },
    )
    print(f"Verified and exported {len(programs)} circuits to {output}")


def _wilson(hits: int, shots: int, confidence: float) -> tuple[float, float]:
    p = hits / shots
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    scale = 1 + z * z / shots
    center = (p + z * z / (2 * shots)) / scale
    half_width = z / scale * sqrt(p * (1 - p) / shots + z * z / (4 * shots * shots))
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _summarize(records: dict, counts: dict) -> dict:
    if not isinstance(counts, dict):
        raise ValueError("Counts must map circuit names to two-bit histograms.")
    outcomes = {"00", "01", "10", "11"}
    controls = []
    settings: dict[tuple[float, float], dict[int, dict]] = {}
    for name, bins in counts.items():
        if name not in records:
            raise ValueError(f"Unknown circuit in counts: {name!r}.")
        if not isinstance(bins, dict) or not bins.keys() <= outcomes or any(
            type(count) is not int or count < 0 for count in bins.values()
        ):
            raise ValueError(f"{name} must have integer counts for two-bit outcomes.")
        shots = sum(bins.values())
        if shots == 0:
            raise ValueError(f"{name} has no shots.")
        record = records[name]
        hits = bins.get("00", 0)
        row = {
            "circuit": name,
            "shots": shots,
            "p_singlet": hits / shots,
            "reference_p_singlet": record["reference_p_singlet"],
        }
        if record.get("control"):
            row["shot_interval_95"] = _wilson(hits, shots, 0.95)
            controls.append(row)
        else:
            # Bonferroni-adjusted per-stratum Wilson intervals for the 50/50 average.
            row["shot_interval_97_5"] = _wilson(hits, shots, 0.975)
            setting = (record["field_uT"], record["time_us"])
            settings.setdefault(setting, {})[record["nucleus"]] = row

    comparisons = []
    incomplete = []
    for (field, time), strata in sorted(settings.items()):
        if strata.keys() != {0, 1}:
            incomplete.append({"field_uT": field, "time_us": time, "available": list(strata.values())})
            continue
        rows = [strata[0], strata[1]]
        observed = sum(row["p_singlet"] for row in rows) / 2
        exact = sum(row["reference_p_singlet"] for row in rows) / 2
        interval = np.mean([row["shot_interval_97_5"] for row in rows], axis=0).tolist()
        comparisons.append(
            {
                "field_uT": field,
                "time_us": time,
                "p_singlet": observed,
                "reference_p_singlet": exact,
                "hardware_minus_reference": observed - exact,
                "shot_interval_95_approx": interval,
                "nuclear_strata": rows,
            }
        )
    return {"controls": controls, "comparisons": comparisons, "incomplete": incomplete}


def _load_records(bundle: Path) -> dict:
    manifest = _read_json(bundle / "manifest.json")
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported benchmark manifest version.")
    return manifest["circuits"]


def _submit(bundle: Path, names: list[str], device_id: str, shots: int) -> None:
    from qbraid.runtime import QbraidProvider

    records = _load_records(bundle)
    programs = {}
    for name in names:
        if name not in records:
            raise ValueError(f"Unknown circuit: {name!r}.")
        program = (bundle / f"{name}.qasm").read_text(encoding="utf-8")
        if sha256(program.encode()).hexdigest() != records[name]["qasm_sha256"]:
            raise ValueError(f"Circuit {name} differs from its verified version.")
        programs[name] = program

    jobs_dir = bundle / "jobs"
    jobs_dir.mkdir(exist_ok=True)
    device = QbraidProvider().get_device(device_id)
    target = jobs_dir / "target.json"
    try:
        with target.open("x", encoding="utf-8") as file:
            json.dump({"device_id": device_id}, file)
    except FileExistsError:
        if _read_json(target)["device_id"] != device_id:
            raise ValueError("Use a separate benchmark bundle for each device.") from None

    for name, program in programs.items():
        path = jobs_dir / f"{name}.json"
        record = {"device_id": device_id, "shots": shots, "job_id": None}
        try:
            with path.open("x", encoding="utf-8") as journal:
                json.dump(record, journal)
        except FileExistsError:
            previous = _read_json(path)
            if previous["job_id"] is None:
                raise ValueError(
                    f"{name} has an unresolved submission. Check qBraid Quantum Jobs before retrying."
                ) from None
            if previous["device_id"] != device_id or previous["shots"] != shots:
                raise ValueError(f"{name} already has a job with different device or shots.") from None
            print(f"{name}: existing job {previous['job_id']}")
            continue

        job = device.run(program, shots=shots, name=f"bird-compass-{name}")
        record["job_id"] = job.id
        _write_json(path, record)
        print(f"{name}: {job.id}", flush=True)


def _collect(bundle: Path) -> None:
    from qbraid.runtime import load_job

    records = _load_records(bundle)
    counts_path = bundle / "qbraid_counts.json"
    counts = _read_json(counts_path) if counts_path.is_file() else {}
    job_ids = {}
    for name in records:
        path = bundle / "jobs" / f"{name}.json"
        if not path.is_file():
            continue
        job_id = _read_json(path)["job_id"]
        if job_id is None:
            print(f"{name}: unresolved submission")
            continue
        job_ids[name] = job_id
        if name in counts:
            continue
        job = load_job(job_id, provider="qbraid")
        status = job.status().name
        print(f"{name}: {status}")
        if status == "COMPLETED":
            result = job.result()
            if result.success:
                counts[name] = {key: int(value) for key, value in result.data.get_counts().items()}
                _write_json(counts_path, counts)
    comparison = _summarize(records, counts)
    target = bundle / "jobs" / "target.json"
    if target.is_file():
        comparison.update(_read_json(target))
    comparison["job_ids"] = job_ids
    _write_json(bundle / "qbraid_comparison.json", comparison)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="verify and export OpenQASM without network access")
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--fields-ut", type=float, nargs="+", default=[0.0, 50.0])
    prepare.add_argument("--times-us", type=float, nargs="+", default=[0.15, 0.35, 0.65])
    prepare.add_argument("--compact", action="store_true", help="use five logical CNOTs per dynamics circuit")
    submit = commands.add_parser("submit", help="submit selected circuits to a qBraid device")
    submit.add_argument("bundle", type=Path)
    submit.add_argument("--device", required=True)
    submit.add_argument("--shots", type=int, required=True)
    selection = submit.add_mutually_exclusive_group(required=True)
    selection.add_argument("--circuits", nargs="+")
    selection.add_argument("--all", action="store_true")
    collect = commands.add_parser("collect", help="fetch completed jobs without submitting any")
    collect.add_argument("bundle", type=Path)
    analyze = commands.add_parser("analyze", help="compare saved two-bit counts against the reference")
    analyze.add_argument("bundle", type=Path)
    analyze.add_argument("counts", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            _prepare(args.output, args.fields_ut, args.times_us, compact=args.compact)
        elif args.command == "submit":
            if args.shots <= 0:
                raise ValueError("Shots must be positive.")
            names = list(_load_records(args.bundle)) if args.all else args.circuits
            _submit(args.bundle, names, args.device, args.shots)
        elif args.command == "collect":
            _collect(args.bundle)
        else:
            comparison = _summarize(_load_records(args.bundle), _read_json(args.counts))
            print(json.dumps(comparison, indent=2, allow_nan=False))
    except (ValueError, OSError, ImportError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
