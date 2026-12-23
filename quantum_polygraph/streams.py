"""Synthetic and operating-system entropy streams for detector experiments."""

import math
import os

import numpy as np


def _validate_int(value: int, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    ivalue = int(value)
    if ivalue < minimum:
        bound = f"at least {minimum}" if minimum > 0 else "non-negative"
        raise ValueError(f"{name} must be {bound}")
    return ivalue


def _validate_prob(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise TypeError(f"{name} must be a real number")
    fvalue = float(value)
    if not math.isfinite(fvalue) or not 0.0 <= fvalue <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return fvalue


def os_urandom_bits(n_bits: int) -> np.ndarray:
    """Return ``n_bits`` from the operating system CSPRNG, unpacked as 0/1."""
    n_bits = _validate_int(n_bits, "n_bits", minimum=0)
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
    """Return fair bits before drift, then Markov bits repeating with probability ``stickiness``."""
    n_bits = _validate_int(n_bits, "n_bits", minimum=0)
    drift_start = _validate_int(drift_start, "drift_start", minimum=0)
    if drift_start > n_bits:
        raise ValueError("drift_start must be between 0 and n_bits")
    stickiness = _validate_prob(stickiness, "stickiness")
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    if drift_start < n_bits and n_bits >= 2:
        start = max(1, drift_start)
        flips = (rng.random(n_bits - start) >= stickiness).astype(np.uint8)
        bits[start - 1 :] = np.bitwise_xor.accumulate(
            np.concatenate((bits[start - 1 : start], flips))
        )
    return bits


def biased_qrng_bits(
    n_bits: int,
    drift_start: int,
    p_one: float = 0.56,
    seed: int = 42,
) -> np.ndarray:
    """Return fair bits before drift, then bits with elevated one probability."""
    n_bits = _validate_int(n_bits, "n_bits", minimum=0)
    drift_start = _validate_int(drift_start, "drift_start", minimum=0)
    if drift_start > n_bits:
        raise ValueError("drift_start must be between 0 and n_bits")
    p_one = _validate_prob(p_one, "p_one")
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
    if drift_start < n_bits:
        bits[drift_start:] = rng.random(n_bits - drift_start) < p_one
    return bits


def alternating_qrng_bits(
    n_bits: int,
    drift_start: int,
    alternation: float = 0.58,
    seed: int = 42,
) -> np.ndarray:
    """Return fair bits before drift, then anti-correlated bits flipping with probability ``alternation``."""
    alternation = _validate_prob(alternation, "alternation")
    return degrading_qrng_bits(
        n_bits=n_bits,
        drift_start=drift_start,
        stickiness=1.0 - alternation,
        seed=seed,
    )


def bits_from_bytes(
    data: bytes | bytearray | memoryview,
    max_bits: int | None = None,
) -> np.ndarray:
    """Unpack raw bytes (MSB-first per byte) into a 1D ``uint8`` array of 0 and 1."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes, bytearray, or memoryview")
    view = memoryview(data)
    if max_bits is not None:
        max_bits = _validate_int(max_bits, "max_bits", minimum=0)
        if max_bits == 0 or len(view) == 0:
            return np.empty(0, dtype=np.uint8)
        n_bytes = min(len(view), (max_bits + 7) // 8)
        unpacked = np.unpackbits(np.frombuffer(view[:n_bytes], dtype=np.uint8))
        return unpacked[:max_bits]
    if len(view) == 0:
        return np.empty(0, dtype=np.uint8)
    return np.unpackbits(np.frombuffer(view, dtype=np.uint8))


def read_bitstream_file(
    path: str | os.PathLike[str],
    max_bits: int | None = None,
) -> np.ndarray:
    """Read raw binary noise bytes from ``path`` and unpack into 0/1 bits."""
    if max_bits is not None:
        max_bits = _validate_int(max_bits, "max_bits", minimum=0)
        if max_bits == 0:
            return np.empty(0, dtype=np.uint8)
        n_bytes = (max_bits + 7) // 8
        with open(path, "rb") as handle:
            raw = handle.read(n_bytes)
        return bits_from_bytes(raw, max_bits=max_bits)
    with open(path, "rb") as handle:
        raw = handle.read()
    return bits_from_bytes(raw)
