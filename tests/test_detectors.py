import numpy as np

from quantum_polygraph.detectors import (
    bayesian_cusum_detector,
    markov_predictability_lift,
    nist_rct_baseline,
)
from quantum_polygraph.streams import degrading_qrng_bits, os_urandom_bits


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
