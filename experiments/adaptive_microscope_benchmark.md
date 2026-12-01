# Adaptive acquisition on a simulated ODMR microscope

The controller uses each fluorescence reading to estimate the resonance center
and select the next microwave detuning. It stops when the posterior standard
deviation of the center reaches 3 MHz, subject to a 90-exposure budget. Each
acquisition costs one exposure unit, corresponding to the same illumination
power and duration in the simulator.

## Benchmark

Two fixed schedules share the adaptive policy's seven scout exposures, stopping
rule, and budget. The uniform sweep cycles through all 25 detunings from
−120 to +120 MHz. The flank sweep cycles through six points near the expected
resonance slopes plus two outer reference points. Both fixed orders are
randomized before acquisition in each trial. The three policies use the same
synthetic sample and the same noise draw at each acquisition index.

| Policy | Mean exposures | Reached target | Center RMSE | 95% interval coverage |
|---|---:|---:|---:|---:|
| Adaptive | 22.7 | 199/200 | 2.81 MHz | 96.0% |
| Fixed uniform | 75.1 | 77/200 | 3.55 MHz | 93.0% |
| Fixed flanks | 54.8 | 138/200 | 3.29 MHz | 96.5% |

The mean exposure includes runs that exhaust the budget. Among paired trials
where both policies reach the target, adaptive uses **66.3% fewer exposures**
than fixed uniform (77 pairs) and **47.8% fewer** than fixed flanks (138 pairs).

## Bleaching calibration

The simulator uses an 80 MHz-wide Lorentzian dip, Gaussian fluorescence noise,
and exponential bleaching. The controller infers center, brightness, and dip
depth from the stream. It uses a fixed linewidth and an assumed bleaching
half-life of 45 exposure units. The Bayesian update marginalizes brightness and
dip depth conditionally at each grid point for the center. It chooses the next
detuning by the predicted reduction in center variance under a linear update.

Changing the simulated half-life from 45 to 47 while holding the controller at
45 reduced the adaptive target hit rate to **161/200**. Mean exposures rose to
34.4 for adaptive acquisition, compared with 38.0 for fixed flanks. Adaptive
gave 2.97 MHz RMSE and 96.5% coverage. Fixed flanks reached the target in
176/200 runs with 4.74 MHz RMSE and 83.5% coverage. This check shows how
bleaching calibration can affect both the stopping rule and its uncertainty
estimates. A physical run requires instrument-specific calibration and timing
validation.

## Run locally

```bash
PYTHONPATH=src python3 experiments/adaptive_microscope_benchmark.py \
  --output /tmp/adaptive_microscope_benchmark_results.json

PYTHONPATH=src python3 experiments/adaptive_microscope_benchmark.py \
  --simulated-half-life 47
```

The default seed reproduces the [saved benchmark](adaptive_microscope_benchmark_results.json).
Use `--trace-trial` to record a different trial's frequency selections,
fluorescence readings, and posterior trajectory. The acquisition loop takes a
callback that returns one fluorescence reading for the requested detuning.
