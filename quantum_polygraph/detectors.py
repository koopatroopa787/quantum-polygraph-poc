"""Sequential and lightweight baseline tests for binary entropy streams."""

import numpy as np


def _as_bits(bits: np.ndarray) -> np.ndarray:
    values = np.asarray(bits)
    if values.ndim != 1 or np.any((values != 0) & (values != 1)):
        raise ValueError("bits must be a one-dimensional array containing only 0 and 1")
    return values.astype(np.uint8, copy=False)


def bayesian_cusum_detector(
    bits: np.ndarray,
    p_alt: float = 0.56,
    threshold: float = 10.0,
) -> tuple[int | None, np.ndarray]:
    """Detect excess bit-to-bit repetition with a one-sided log-likelihood CUSUM.

    The null transition probability is 0.5. Under the alternative, a transition
    repeats with probability ``p_alt``. The trajectory has one score per input
    bit; the initial score is zero and each later score includes that transition.
    """
    values = _as_bits(bits)
    if not 0.5 < p_alt < 1.0:
        raise ValueError("p_alt must be between 0.5 and 1")
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    scores = np.zeros(values.size, dtype=float)
    if values.size < 2:
        return None, scores

    same = values[1:] == values[:-1]
    increments = np.where(
        same,
        np.log(2.0 * p_alt),
        np.log(2.0 * (1.0 - p_alt)),
    )
    for index, increment in enumerate(increments, start=1):
        scores[index] = max(0.0, scores[index - 1] + float(increment))
    hits = np.flatnonzero(scores >= threshold)
    return (int(hits[0]) if hits.size else None), scores


def markov_predictability_lift(bits: np.ndarray, train_split: float = 0.5) -> float:
    """Return held-out first-order Markov accuracy minus the 50% chance rate."""
    values = _as_bits(bits)
    if not 0.0 < train_split < 1.0:
        raise ValueError("train_split must be between 0 and 1")
    split = int(values.size * train_split)
    if split < 2 or split >= values.size:
        return 0.0

    train_previous, train_next = values[: split - 1], values[1:split]
    counts = np.zeros((2, 2), dtype=np.int64)
    np.add.at(counts, (train_previous, train_next), 1)
    predictions = np.zeros(2, dtype=np.uint8)
    # In a tie, choose zero deterministically.
    predictions[counts[:, 1] > counts[:, 0]] = 1

    test_previous, test_next = values[split - 1 : -1], values[split:]
    accuracy = np.mean(predictions[test_previous] == test_next)
    return float(accuracy - 0.5)


def nist_rct_baseline(bits: np.ndarray, cutoff: int = 20) -> bool:
    """Return whether a run reaches ``cutoff`` equal consecutive bits."""
    values = _as_bits(bits)
    if cutoff < 1:
        raise ValueError("cutoff must be at least 1")
    if values.size < cutoff:
        return False
    run_lengths = np.ones(values.size, dtype=np.int64)
    for index in range(1, values.size):
        if values[index] == values[index - 1]:
            run_lengths[index] = run_lengths[index - 1] + 1
            if run_lengths[index] >= cutoff:
                return True
    return False
