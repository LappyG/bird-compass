# Three-qubit radical-pair benchmark

The benchmark encodes two electron spins and one spin-½ nucleus. The electrons start in a singlet. Each field and time setting has two circuits, one for each nuclear basis state, whose singlet probabilities are averaged equally to model a maximally mixed nucleus. The inverse singlet preparation maps the electron singlet onto the measured outcome `00`. The nucleus is left unmeasured.

The supplied bundle covers 0 and 50 µT along z at 0.15, 0.35, and 0.65 µs, plus a singlet and a triplet control. Each dynamics circuit has six logical CNOTs before backend compilation. It implements coherent evolution exactly for the synthetic axial hyperfine tensor in the manifest. Recombination, spin relaxation, and protein-specific tensors are outside this model.

## Prepare locally

From the repository root, using Python 3.10 or newer:

```sh
python -m pip install -e .
python -m cry4a.quantum_benchmark prepare results/quantum_benchmark_fresh
```

The shipped `results/quantum_benchmark` bundle is ready to use. To change the grid, pass `--fields-ut 0 50` and `--times-us 0.15 0.35 0.65` with your desired values and a new output directory. Preparation independently compares every gate sequence with matrix exponentiation of the Bird Compass Hamiltonian before writing the OpenQASM and manifest.

## Run the six-circuit pilot on Open Quantum

Use the files in `results/openquantum_pilot`. This pilot keeps both controls and compares 0 and 50 µT at 0.35 µs. The exact mixed-nucleus singlet probabilities are **0.9746** and **0.5594**, respectively. The control distributions should peak at `00` for the singlet and `01` for the triplet. The compiler can simplify both circuits, so these controls check readout and bit ordering. Measuring errors at the dynamics circuit depth would require separate depth-matched controls.

To regenerate these six circuits in a fresh directory:

```sh
python -m cry4a.quantum_benchmark prepare results/openquantum_pilot_fresh \
  --fields-ut 0 50 --times-us 0.35
```

In the [Open Quantum dashboard](https://www.openquantum.com/dashboard), choose **Create Job** and upload one `.qasm` file at a time. Use the same hardware backend for all six circuits. Start with **Rigetti Cepheus-1-108Q** if it is accepting jobs, or **IQM Garnet** if it is unavailable. Choose **Public Compute** and the **Standard** queue. Start with **1,000 shots per circuit**, or use **2,000** on Rigetti if the total quote is still 6 credits. Spark credits apply to Public Compute. [Open Quantum uploads](https://docs.openquantum.com/portal/submitting-jobs/) [Credits and execution plans](https://docs.openquantum.com/concepts/credits/)

On November 30, Open Quantum quoted **6 Spark credits total on Rigetti** at both 1,000 and 2,000 shots per circuit. Rigetti and IQM Garnet were both accepting jobs with no queue. For a representative circuit at 1,000 shots, Rigetti quoted **1 credit** and Garnet and Emerald each quoted **2 credits**. Use a fresh quote when submitting. [Rigetti quote for 1,000 shots](../results/openquantum_pilot/quote.json) [Rigetti quote for 2,000 shots](../results/openquantum_pilot/quote_2000.json) [Open Quantum pricing](https://www.openquantum.com/pricing)

An independent local Qiskit simulation parsed all six OpenQASM files and reproduced every ideal output probability to within `1e-12`. The saved preflight includes 1,000 simulated shots per circuit and the resulting estimates. [Local Qiskit preflight](../results/openquantum_pilot/local_qiskit_preflight.json)

Name the jobs after the files. Download the measurement counts when the jobs complete and map each histogram to its circuit name using the JSON example below. Analyze against the pilot manifest with `python -m cry4a.quantum_benchmark analyze results/openquantum_pilot counts.json`. In the pilot bundle, the dynamics circuits are named `f0_t0_n0`, `f0_t0_n1`, `f1_t0_n0`, and `f1_t0_n1`. [Downloading results](https://docs.openquantum.com/portal/monitoring-jobs/)

The November 30 Rigetti run completed 2,000 shots per circuit. It measured **71.25%** singlet probability at 0 µT and **40.65%** at 50 µT. The decrease was **30.60 percentage points** (approximate 95% shot interval 25.37–35.64), compared with the exact 41.53-point decrease. The two 0 µT nuclear preparations measured 83.45% and 59.05% despite sharing the same exact prediction. A replicate with fixed physical qubits and depth-matched controls would help diagnose that discrepancy. [Raw counts](../results/openquantum_pilot/hardware_counts.json) · [Analysis](../results/openquantum_pilot/hardware_comparison.json) · [Execution record](../results/openquantum_pilot/hardware_run.json)

### Follow-up with fewer entangling gates

`results/openquantum_compact_pilot` contains a second implementation of the same six circuits. The dynamics circuits use five logical CNOTs, down from six, with additional single-qubit rotations at some settings. The decomposition preserves the exact propagator and all four ideal measurement probabilities. Regenerate the bundle with:

```sh
python -m cry4a.quantum_benchmark prepare results/openquantum_compact_pilot_fresh \
  --compact --fields-ut 0 50 --times-us 0.35
```

The two original zero-field programs differ only by the `X` gate that prepares the nucleus in `|1⟩`. The observed 24.4-point gap is far larger than shot sampling predicts for equal probabilities. The six jobs share the same device-wide calibration snapshot, and the result records contain no per-circuit physical qubit mapping. For a controlled follow-up, compare both zero-field preparations in both implementations, use the same physical qubits where the execution interface permits it, and retain the compiled circuits. Interleave conditions and include depth-matched controls to measure preparation and gate errors. Hardware accuracy for the compact implementation still needs to be measured. [Rigetti physical qubit addressing on Braket](https://docs.aws.amazon.com/braket/latest/developerguide/braket-openqasm-rewire-qubits.html) · [Inspecting compiled circuits on Braket](https://docs.aws.amazon.com/braket/latest/developerguide/braket-compiled-circuits-inspecting.html)

## Run through qBraid as an alternative

For API submission, install the optional SDK with `python -m pip install -e '.[quantum]'` and configure `QBRAID_API_KEY` in your environment or use qBraid Lab. Copy an available gate-model device ID from the catalog into `QBRAID_DEVICE`. An ID starting with `openquantum:` spends separate Open Quantum credits. The SDK submission creates one job per circuit, so check the device’s per-job and per-shot pricing before launching a sweep. [qBraid setup](https://docs.qbraid.com/v2/sdk/user-guide/providers/getting-started) [Device and cost checks](https://docs.qbraid.com/v2/sdk/user-guide/providers/managing-jobs)

The four-circuit pilot measures both controls and one 50 µT setting. Set the shot count to suit your budget.

```sh
python -m cry4a.quantum_benchmark submit results/quantum_benchmark \
  --device "$QBRAID_DEVICE" --shots 1000 \
  --circuits control_singlet control_triplet f1_t1_n0 f1_t1_n1

python -m cry4a.quantum_benchmark collect results/quantum_benchmark
```

The exact mixed-nucleus probability for the pilot is about **0.5594**, with exact controls of 1 and 0. Repeat `collect` as jobs finish. To run all 14 circuits, use `--all` with the same device and shot count. Already recorded jobs are reused. Use a new bundle for a hardware replicate, a different device, or a different shot budget.

If a submission is interrupted before its job ID is saved, search Quantum Jobs for `bird-compass-<circuit-name>`. If the job exists, enter its ID under `job_id` in that circuit’s `jobs/<circuit-name>.json` so `collect` can retrieve it. If qBraid confirms no job exists, remove that circuit’s unresolved record before retrying.

## Bring counts from the web interface

The `.qasm` files also work as inputs for qBraid Circuit Composer. Save the resulting two-bit histograms in a JSON file keyed by circuit name. For example:

```json
{
  "control_singlet": {"00": 990, "01": 10},
  "f1_t0_n0": {"00": 420, "01": 580},
  "f1_t0_n1": {"00": 700, "01": 300}
}
```

```sh
python -m cry4a.quantum_benchmark analyze results/openquantum_pilot counts.json
```

API collection writes `qbraid_counts.json` and `qbraid_comparison.json` inside the bundle. Each complete comparison reports the raw singlet estimate, its difference from the exact reference, and an approximate 95% shot interval. The interval combines two Bonferroni-adjusted Wilson intervals and reflects shot sampling. Device drift, control errors, and backend compilation affect the observed difference. Keep each device and replicate in its own bundle. [qBraid Circuit Composer](https://docs.qbraid.com/v2/account/composer)
