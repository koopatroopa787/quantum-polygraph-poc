"""Synthetic and operating-system entropy streams for detector experiments."""

import os

import numpy as np


def _validate_size(n_bits: int) -> None:
    if n_bits < 0:
        raise ValueError("n_bits must be non-negative")


def os_urandom_bits(n_bits: int) -> np.ndarray:
    """Return ``n_bits`` from the operating system CSPRNG, unpacked as 0/1."""
    _validate_size(n_bits)
    if n_bits == 0:
        return np.empty(0, dtype=np.uint8)
    raw = os.urandom((n_bits + 7) // 8)
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:n_bits]


def degrading_qrng_bits(
    n_bits: int,
    drift_start: int,
    stickiness: float = 0.58,
    seed: int = 42,
) -> np.ndarray:
    """Return fair bits before drift, then bits with correlated transitions."""
    _validate_size(n_bits)
    if not 0 <= drift_start <= n_bits:
        raise ValueError("drift_start must be between 0 and n_bits")
    if not 0.0 <= stickiness <= 1.0:
        raise ValueError("stickiness must be between 0 and 1")
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    if drift_start < n_bits:
        for index in range(max(1, drift_start), n_bits):
            if rng.random() < stickiness:
                bits[index] = bits[index - 1]
    return bits


def biased_qrng_bits(
    n_bits: int,
    drift_start: int,
    p_one: float = 0.56,
    seed: int = 42,
) -> np.ndarray:
    """Return fair bits before drift, then bits with elevated one probability."""
    _validate_size(n_bits)
    if not 0 <= drift_start <= n_bits:
        raise ValueError("drift_start must be between 0 and n_bits")
    if not 0.0 <= p_one <= 1.0:
        raise ValueError("p_one must be between 0 and 1")
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    if drift_start < n_bits:
        bits[drift_start:] = rng.random(n_bits - drift_start) < p_one
    return bits
