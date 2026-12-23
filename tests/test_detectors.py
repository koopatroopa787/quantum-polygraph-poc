import numpy as np
import pytest

from quantum_polygraph.detectors import (
    StreamingAuditor,
    bayesian_cusum_detector,
    markov_predictability_lift,
    nist_apt_baseline,
    nist_rct_baseline,
    shiryaev_roberts_markov_detector,
)
from quantum_polygraph.streams import (
    alternating_qrng_bits,
    biased_qrng_bits,
    degrading_qrng_bits,
    os_urandom_bits,
)


def test_os_urandom_does_not_trigger_default_cusum_threshold():
    detected, scores = bayesian_cusum_detector(os_urandom_bits(20_000))

    assert detected is None
    assert scores.shape == (20_000,)


def test_degrading_stream_is_detected_and_predictable():
    drift_start = 10_000
    bits = degrading_qrng_bits(20_000, drift_start)

    detected, _ = bayesian_cusum_detector(bits)

    assert detected is not None
    assert detected >= drift_start
    assert markov_predictability_lift(bits[drift_start:]) > 0


def test_nist_rct_triggers_on_stuck_at_zero_stream():
    assert nist_rct_baseline(np.zeros(100, dtype=np.uint8))


def test_nist_rct_cutoff_one_and_exact_boundary():
    assert nist_rct_baseline(np.array([0], dtype=np.uint8), cutoff=1)
    assert nist_rct_baseline(np.array([0, 1, 0, 1], dtype=np.uint8), cutoff=1)
    assert not nist_rct_baseline(np.empty(0, dtype=np.uint8), cutoff=1)

    run_19 = np.concatenate([np.zeros(19, dtype=np.uint8), np.ones(19, dtype=np.uint8)])
    run_20 = np.concatenate([np.zeros(20, dtype=np.uint8), np.ones(5, dtype=np.uint8)])
    assert not nist_rct_baseline(run_19, cutoff=20)
    assert nist_rct_baseline(run_20, cutoff=20)
    # SP 800-90B: C = 1 + 20 / H = 21 for one-bit samples at alpha = 2^-20.
    assert not nist_rct_baseline(run_20)
    assert nist_rct_baseline(np.zeros(21, dtype=np.uint8))


def test_nist_apt_baseline_window_and_trailing_partial_window():
    fair = np.random.default_rng(7).integers(0, 2, size=20_000, dtype=np.uint8)
    assert not nist_apt_baseline(fair)
    assert nist_apt_baseline(biased_qrng_bits(20_000, 10_000, p_one=0.56, seed=42))

    # Partial window (< 1024) reaching cutoff=589 still triggers per SP 800-90B §4.4.2.
    partial_hit = np.ones(600, dtype=np.uint8)
    assert nist_apt_baseline(partial_hit, cutoff=589, window=1024)

    # 588 ones in window 1 followed by 588 ones in window 2 must reset at bit 1024.
    w1 = np.concatenate([np.ones(588, dtype=np.uint8), np.zeros(1024 - 588, dtype=np.uint8)])
    two_windows = np.concatenate([w1, w1])
    assert not nist_apt_baseline(two_windows, cutoff=589, window=1024)


def test_shiryaev_roberts_markov_detector_catches_all_fault_modes():
    drift_start = 10_000
    fair = np.random.default_rng(7).integers(0, 2, size=20_000, dtype=np.uint8)
    sticky = degrading_qrng_bits(20_000, drift_start, stickiness=0.58, seed=42)
    alternating = alternating_qrng_bits(20_000, drift_start, alternation=0.58, seed=42)
    biased = biased_qrng_bits(20_000, drift_start, p_one=0.56, seed=42)

    fair_hit, fair_scores = shiryaev_roberts_markov_detector(fair)
    assert fair_hit is None
    assert np.all(np.isfinite(fair_scores))
    assert np.all(fair_scores >= -1e-12)

    # One-sided transition CUSUM misses alternating and DC-biased streams.
    assert bayesian_cusum_detector(alternating)[0] is None
    assert bayesian_cusum_detector(biased)[0] is None

    # Bayesian Markov Shiryaev-Roberts e-detector catches all three post-drift regimes.
    for stream in (sticky, alternating, biased):
        hit, scores = shiryaev_roberts_markov_detector(stream)
        assert hit is not None
        assert hit >= drift_start
        assert np.all(np.isfinite(scores))


@pytest.mark.parametrize(
    "bits",
    [
        degrading_qrng_bits(6_000, 2_000, stickiness=0.60, seed=11),
        alternating_qrng_bits(6_000, 2_000, alternation=0.60, seed=12),
        biased_qrng_bits(6_000, 2_000, p_one=0.60, seed=13),
        np.zeros(2_500, dtype=np.uint8),
    ],
)
def test_streaming_auditor_matches_batch_across_irregular_chunks(bits: np.ndarray):
    auditor = StreamingAuditor()
    chunk_sizes = [1, 7, 63, 513, 1024, 333]
    cursor = 0
    step = 0
    while cursor < bits.size:
        size = chunk_sizes[step % len(chunk_sizes)]
        auditor.update(bits[cursor : cursor + size])
        cursor += size
        step += 1

    report = auditor.report()
    cusum_bit, cusum_scores = bayesian_cusum_detector(bits)
    edet_bit, edet_scores = shiryaev_roberts_markov_detector(bits)

    assert report.n_bits == bits.size
    assert report.nist_rct_triggered == nist_rct_baseline(bits)
    assert report.nist_apt_triggered == nist_apt_baseline(bits)
    assert report.cusum_detected_bit == cusum_bit
    assert report.markov_e_detected_bit == edet_bit
    assert report.max_cusum_score == pytest.approx(float(cusum_scores.max()))
    assert report.max_log_e_score == pytest.approx(float(edet_scores.max()))


def test_detector_input_and_parameter_validation():
    for bad_bits in (
        np.array([[0, 1], [1, 0]]),
        np.array(["0", "1"]),
        np.array([None, 1], dtype=object),
        np.array([0.0, float("nan")]),
        np.array([0, 2]),
        np.array([0.5, 1.0]),
    ):
        with pytest.raises(ValueError):
            bayesian_cusum_detector(bad_bits)

    valid = np.array([0, 1, 0, 1], dtype=np.uint8)
    for bad_threshold in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            bayesian_cusum_detector(valid, threshold=bad_threshold)

    for bad_arl in (1.0, 0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            shiryaev_roberts_markov_detector(valid, arl_target=bad_arl)

    with pytest.raises(TypeError):
        nist_rct_baseline(valid, cutoff=True)
    with pytest.raises(ValueError):
        nist_rct_baseline(valid, cutoff=0)

    # Short streams degrade gracefully without crashing.
    assert bayesian_cusum_detector(np.empty(0, dtype=np.uint8))[0] is None
    assert shiryaev_roberts_markov_detector(np.array([1], dtype=np.uint8))[0] is None
    assert markov_predictability_lift(np.array([0, 1, 0], dtype=np.uint8)) == 0.0
