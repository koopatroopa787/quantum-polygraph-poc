# Quantum Polygraph PoC

An early proof-of-concept Python harness for auditing raw, unconditioned binary bitstreams from quantum and physical random number generators (QRNGs/TRNGs).

Standard continuous health tests in NIST SP 800-90B (§4.4) are built to catch catastrophic stuck-at runs (Repetition Count Test, RCT) and gross local frequency shifts (Adaptive Proportion Test, APT). Subtle temporal correlations, such as detector afterpulsing stickiness or dead-time alternation, can leave marginal bit frequencies near 50/50 and run lengths below the RCT cutoff while making successive bits predictable.

This repository compares passive SP 800-90B baselines against sequential change detectors:
- **`nist_rct_baseline`** and **`nist_apt_baseline`**: NIST SP 800-90B §4.4.1 RCT (`C = 21`) and §4.4.2 binary APT (`W = 1024, C = 589` at `H = 1.0, alpha = 2^-20`).
- **`bayesian_cusum_detector`**: Page's one-sided log-likelihood-ratio CUSUM on bit transitions (`X_t == X_{t-1}`) against a point repetition alternative (`p_alt = 0.56`, `threshold = 14.0`, calibrated near `-ln(2^-20)`).
- **`shiryaev_roberts_markov_detector`**: A Bayesian mixture Shiryaev-Roberts e-detector over a `Beta(2, 2) x Beta(2, 2)` grid of first-order Markov transition probabilities `(P(1|0), P(1|1))` (`arl_target = 5,000,000`). Under the fair i.i.d. null, `R_t - t` is an exact martingale (`E_0[tau] >= arl_target`), catching positive stickiness, negative alternation, and marginal DC bias without tuning a point alternative.
- **`markov_predictability_lift`**: Held-out first-order Markov prediction accuracy minus the 50% fair-bit baseline.
- **`StreamingAuditor`**: Constant-memory chunked online auditor for raw byte captures (e.g., UART dumps from open hardware such as [EntropyLoop](https://github.com/QuantumVillage/EntropyLoop)).

## Install

Requires Python 3.11+.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate | Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

## Run

Run the synthetic 20,000-bit benchmark (drift injected at bit `10,000`) and write `assets/drift_detection.png`:

```bash
python -m quantum_polygraph.benchmark
```

Pass `--seed 7` to replace live `os.urandom` with a deterministic fair control stream, or `--json` for machine-readable output:

```bash
quantum-polygraph benchmark --seed 7
quantum-polygraph audit path/to/raw_capture.bin --max-bits 100000 --json
```

### Reproducible output (`--seed 7`)

```text
| Stream | NIST RCT | NIST APT | Transition CUSUM @ Bit | Markov e-Detector @ Bit | e-Detector Latency | Post-Drift Markov Lift |
|---|---:|---:|---:|---:|---:|---:|
| fair_rng(seed=7) | No | No | None | None | None | 0.0080 |
| degrading_qrng_bits | No | No | 11152 | 10943 | 943 | 0.0738 |
| alternating_qrng_bits | No | No | None | 11012 | 1012 | 0.0828 |
| biased_qrng_bits | No | Yes | None | 11669 | 1669 | 0.0538 |
```

When run without `--seed`, the control row draws fresh bits from `os.urandom`, so its lift and rare false-alarm behavior vary slightly across runs.

## Detection plot

![Drift Detection](assets/drift_detection.png)

## Test

```bash
pytest -v
```

## Known limits

- **Early proof of concept, not a certification tool**: Passing or failing these checks does not validate a QRNG or substitute for full NIST SP 800-90B / SP 800-90C or BSI AIS 20/31 evaluation.
- **Unconditioned binary streams only**: Cryptographically conditioned outputs (SHA-2/SHA-3, Toeplitz, or DRBG post-processing) mask raw statistical drift unless the noise source fails catastrophically before extraction.
- **First-order memory**: Both sequential detectors model lag-1 transitions (`X_{t-1} -> X_t`). Higher-order periodicities (`lag > 1`) or multi-bit ADC symbol correlations are not modeled yet.
- **Parameter sensitivity**: Detection latency and false-alarm rates depend on drift magnitude, threshold / `arl_target` settings, and stream length (`P_0(tau <= N) <= N / arl_target` for the Shiryaev-Roberts e-detector).
