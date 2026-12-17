# Quantum Polygraph PoC

An early-stage harness for auditing raw, unconditioned QRNG bitstreams. NIST SP 800-90B and BSI AIS 31 health checks are useful, but passive checks can miss subtle temporal drift in raw hardware noise. This proof of concept pairs a Bayesian change detector with a lightweight sequential predictor to look for changes sooner. It targets raw noise from open hardware such as EntropyLoop; a planned extension is to use external microcontroller perturbation rigs to audit conditioned commercial QRNGs.

The synthetic degrading stream increases the probability that each bit repeats its predecessor. The CUSUM compares transition likelihoods under a fair-bit null and a configurable correlated alternative. Markov lift reports held-out prediction accuracy above 50%; the repetition count test is included as a simple passive baseline. These toy simulations do not validate a QRNG or replace standards testing.

## Quickstart

```bash
python -m pip install -e ".[dev]"
python -m quantum_polygraph.benchmark
pytest
```

The benchmark prints the table below and writes `assets/drift_detection.png`.

## Example output

```text
| Stream Name | NIST RCT Triggered? | Bayesian CUSUM Detected @ Bit | Detection Latency (bits after drift) | Post-Drift Markov Lift |
|---|---:|---:|---:|---:|
| os.urandom | No | None | None | -0.0154 |
| degrading_qrng_bits | Yes | 10157 | 157 | 0.2924 |
| biased_qrng_bits | No | None | None | 0.0538 |
```

The `os.urandom` sample is generated afresh on each run, so its predictor lift and rare false-positive behavior can vary.

## Detection plot

![Drift Detection](assets/drift_detection.png)

## Scope

The current detectors focus on temporal repetition. The biased stream is included to show a separate failure mode; this transition CUSUM is not designed to detect DC bias. Results are dependent on the simulator parameters, seeds, and thresholds and are not a certification claim.
