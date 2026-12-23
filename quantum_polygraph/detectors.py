"""Sequential and lightweight baseline tests for binary entropy streams."""

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np

from .streams import bits_from_bytes


def _as_bits(bits: np.ndarray) -> np.ndarray:
    values = np.asarray(bits)
    if values.ndim != 1 or values.dtype.kind not in ("b", "i", "u", "f"):
        raise ValueError("bits must be a one-dimensional array containing only 0 and 1")
    if values.dtype.kind == "f" and not np.all(np.isfinite(values)):
        raise ValueError("bits must be a one-dimensional array containing only 0 and 1")
    if np.any((values != 0) & (values != 1)):
        raise ValueError("bits must be a one-dimensional array containing only 0 and 1")
    return values.astype(np.uint8, copy=False)


def _validate_positive_int(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    ivalue = int(value)
    if ivalue < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return ivalue


def _markov_prior_grid(grid_size: int) -> tuple[np.ndarray, np.ndarray]:
    grid_size = _validate_positive_int(grid_size, "grid_size", minimum=3)
    axis = np.linspace(0.05, 0.95, grid_size)
    p01, p11 = np.meshgrid(axis, axis, indexing="ij")
    p01_flat, p11_flat = p01.ravel(), p11.ravel()
    # Symmetric Beta(2, 2) x Beta(2, 2) prior over (P(1|0), P(1|1)).
    log_weights = np.log(p01_flat * (1.0 - p01_flat) * p11_flat * (1.0 - p11_flat))
    log_weights -= np.logaddexp.reduce(log_weights)
    log_multipliers = np.log(
        np.array(
            [
                2.0 * (1.0 - p01_flat),
                2.0 * p01_flat,
                2.0 * (1.0 - p11_flat),
                2.0 * p11_flat,
            ]
        )
    )
    return log_weights, log_multipliers


def bayesian_cusum_detector(
    bits: np.ndarray,
    p_alt: float = 0.56,
    threshold: float = 10.0,
) -> tuple[int | None, np.ndarray]:
    """Detect excess bit-to-bit repetition with Page's one-sided log-likelihood CUSUM.

    The null transition probability is 0.5. Under the point alternative, a transition
    repeats with probability ``p_alt``. The trajectory has one score per input
    bit; the initial score is zero and each later score includes that transition.
    """
    values = _as_bits(bits)
    if isinstance(p_alt, bool) or not math.isfinite(p_alt) or not 0.5 < p_alt < 1.0:
        raise ValueError("p_alt must be between 0.5 and 1")
    if isinstance(threshold, bool) or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be a finite positive number")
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


def shiryaev_roberts_markov_detector(
    bits: np.ndarray,
    arl_target: float = 2_000_000.0,
    grid_size: int = 11,
) -> tuple[int | None, np.ndarray]:
    """Detect Markov correlation or DC bias with a Bayesian mixture Shiryaev-Roberts e-detector.

    Mixes one-step likelihood ratios ``2 * q(X_t | X_{t-1})`` over a ``Beta(2, 2)``
    prior grid for ``(P(1|0), P(1|1))`` against the fair i.i.d. null. Under ``H_0``,
    ``R_t - t`` is an exact martingale, guaranteeing ``E_0[tau] >= arl_target`` and
    ``P_0(tau <= N) <= N / arl_target``. Returns ``(detected_bit, log_R_scores)``.
    """
    values = _as_bits(bits)
    if isinstance(arl_target, bool) or not math.isfinite(arl_target) or arl_target <= 1.0:
        raise ValueError("arl_target must be a finite number greater than 1")
    log_weights, log_multipliers = _markov_prior_grid(grid_size)
    log_threshold = math.log(float(arl_target))
    log_scores = np.zeros(values.size, dtype=float)
    if values.size < 2:
        return None, log_scores

    log_r = np.full(log_weights.shape, -np.inf, dtype=float)
    transitions = (values[:-1] << 1) | values[1:]
    for index, tr in enumerate(transitions, start=1):
        log_r = np.logaddexp(0.0, log_r) + log_multipliers[tr]
        shifted = log_r + log_weights
        peak = float(shifted.max())
        log_scores[index] = peak + math.log(float(np.exp(shifted - peak).sum()))
    hits = np.flatnonzero(log_scores >= log_threshold)
    return (int(hits[0]) if hits.size else None), log_scores


def markov_predictability_lift(bits: np.ndarray, train_split: float = 0.5) -> float:
    """Return held-out first-order Markov accuracy minus the 50% chance rate."""
    values = _as_bits(bits)
    if isinstance(train_split, bool) or not math.isfinite(train_split) or not 0.0 < train_split < 1.0:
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
    """Return whether a run reaches ``cutoff`` equal consecutive bits (NIST SP 800-90B §4.4.1)."""
    values = _as_bits(bits)
    cutoff = _validate_positive_int(cutoff, "cutoff", minimum=1)
    if values.size < cutoff:
        return False
    changes = np.flatnonzero(values[1:] != values[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [values.size]))
    return bool(np.any(ends - starts >= cutoff))


def nist_apt_baseline(
    bits: np.ndarray,
    cutoff: int = 589,
    window: int = 1024,
) -> bool:
    """Run the NIST SP 800-90B §4.4.2 Adaptive Proportion Test for binary sources.

    Default ``window=1024`` and ``cutoff=589`` correspond to SP 800-90B Table 2 for
    ideal binary entropy ``H = 1.0`` at false-positive rate ``alpha = 2^-20``.
    """
    values = _as_bits(bits)
    cutoff = _validate_positive_int(cutoff, "cutoff", minimum=1)
    window = _validate_positive_int(window, "window", minimum=1)
    if cutoff > window or values.size < cutoff:
        return False
    n_full = values.size // window
    if n_full > 0:
        blocks = values[: n_full * window].reshape(n_full, window)
        matches = np.sum(blocks == blocks[:, :1], axis=1)
        if np.any(matches >= cutoff):
            return True
    remainder = values[n_full * window :]
    if remainder.size >= cutoff and int(np.sum(remainder == remainder[0])) >= cutoff:
        return True
    return False


@dataclass(frozen=True)
class AuditReport:
    """Structured summary produced by online or batch QRNG bitstream auditing."""

    n_bits: int
    ones_fraction: float | None
    nist_rct_triggered: bool
    nist_rct_bit: int | None
    nist_apt_triggered: bool
    nist_apt_bit: int | None
    cusum_detected_bit: int | None
    max_cusum_score: float
    markov_e_detected_bit: int | None
    max_log_e_score: float
    empirical_markov_lift: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StreamingAuditor:
    """Constant-memory online auditor combining NIST SP 800-90B and sequential detectors."""

    def __init__(
        self,
        *,
        rct_cutoff: int = 20,
        apt_cutoff: int = 589,
        apt_window: int = 1024,
        cusum_p_alt: float = 0.56,
        cusum_threshold: float = 10.0,
        arl_target: float = 2_000_000.0,
        grid_size: int = 11,
    ) -> None:
        self.rct_cutoff = _validate_positive_int(rct_cutoff, "rct_cutoff", minimum=1)
        self.apt_cutoff = _validate_positive_int(apt_cutoff, "apt_cutoff", minimum=1)
        self.apt_window = _validate_positive_int(apt_window, "apt_window", minimum=1)
        if isinstance(cusum_p_alt, bool) or not math.isfinite(cusum_p_alt) or not 0.5 < cusum_p_alt < 1.0:
            raise ValueError("cusum_p_alt must be between 0.5 and 1")
        if isinstance(cusum_threshold, bool) or not math.isfinite(cusum_threshold) or cusum_threshold <= 0:
            raise ValueError("cusum_threshold must be a finite positive number")
        if isinstance(arl_target, bool) or not math.isfinite(arl_target) or arl_target <= 1.0:
            raise ValueError("arl_target must be a finite number greater than 1")

        self.cusum_p_alt = float(cusum_p_alt)
        self.cusum_threshold = float(cusum_threshold)
        self.arl_target = float(arl_target)
        self._log_e_threshold = math.log(self.arl_target)
        self._cusum_inc_same = math.log(2.0 * self.cusum_p_alt)
        self._cusum_inc_diff = math.log(2.0 * (1.0 - self.cusum_p_alt))
        self._log_weights, self._log_multipliers = _markov_prior_grid(grid_size)

        self._n_bits = 0
        self._ones = 0
        self._prev_bit: int | None = None
        self._rct_run = 0
        self._rct_bit: int | None = None
        self._apt_ref = 0
        self._apt_count = 0
        self._apt_pos = 0
        self._apt_bit: int | None = None
        self._cusum_score = 0.0
        self._max_cusum_score = 0.0
        self._cusum_bit: int | None = None
        self._log_r = np.full(self._log_weights.shape, -np.inf, dtype=float)
        self._max_log_e_score = 0.0
        self._markov_e_bit: int | None = None
        self._trans_counts = np.zeros((2, 2), dtype=np.int64)

    def update(self, bits: np.ndarray) -> AuditReport:
        """Process a 1D chunk of 0/1 bits and return the updated :class:`AuditReport`."""
        values = _as_bits(bits)
        if values.size == 0:
            return self.report()

        self._ones += int(values.sum())
        if self._prev_bit is not None:
            self._trans_counts[self._prev_bit, int(values[0])] += 1
        if values.size >= 2:
            np.add.at(self._trans_counts, (values[:-1], values[1:]), 1)

        base_index = self._n_bits
        for offset, raw_bit in enumerate(values.tolist()):
            idx = base_index + offset
            if self._prev_bit is None:
                self._rct_run = 1
            elif raw_bit == self._prev_bit:
                self._rct_run += 1
            else:
                self._rct_run = 1
            if self._rct_bit is None and self._rct_run >= self.rct_cutoff:
                self._rct_bit = idx

            if self._apt_pos == 0:
                self._apt_ref = raw_bit
                self._apt_count = 1
                self._apt_pos = 1
            else:
                if raw_bit == self._apt_ref:
                    self._apt_count += 1
                self._apt_pos += 1
            if self._apt_bit is None and self._apt_count >= self.apt_cutoff:
                self._apt_bit = idx
            if self._apt_pos == self.apt_window:
                self._apt_pos = 0

            if self._prev_bit is not None:
                inc = self._cusum_inc_same if raw_bit == self._prev_bit else self._cusum_inc_diff
                self._cusum_score = max(0.0, self._cusum_score + inc)
                if self._cusum_score > self._max_cusum_score:
                    self._max_cusum_score = self._cusum_score
                if self._cusum_bit is None and self._cusum_score >= self.cusum_threshold:
                    self._cusum_bit = idx

                tr = (self._prev_bit << 1) | raw_bit
                self._log_r = np.logaddexp(0.0, self._log_r) + self._log_multipliers[tr]
                shifted = self._log_r + self._log_weights
                peak = float(shifted.max())
                log_e = peak + math.log(float(np.exp(shifted - peak).sum()))
                if log_e > self._max_log_e_score:
                    self._max_log_e_score = log_e
                if self._markov_e_bit is None and log_e >= self._log_e_threshold:
                    self._markov_e_bit = idx

            self._prev_bit = raw_bit

        self._n_bits += int(values.size)
        return self.report()

    def update_bytes(
        self,
        data: bytes | bytearray | memoryview,
        max_bits: int | None = None,
    ) -> AuditReport:
        """Unpack ``data`` into bits and feed them into :meth:`update`."""
        return self.update(bits_from_bytes(data, max_bits=max_bits))

    def report(self) -> AuditReport:
        """Return the current :class:`AuditReport` without mutating state."""
        ones_fraction = (self._ones / self._n_bits) if self._n_bits > 0 else None
        total_transitions = int(self._trans_counts.sum())
        if total_transitions > 0:
            best_per_row = np.maximum(self._trans_counts[:, 0], self._trans_counts[:, 1])
            empirical_lift = float(best_per_row.sum() / total_transitions - 0.5)
        else:
            empirical_lift = 0.0
        return AuditReport(
            n_bits=self._n_bits,
            ones_fraction=ones_fraction,
            nist_rct_triggered=self._rct_bit is not None,
            nist_rct_bit=self._rct_bit,
            nist_apt_triggered=self._apt_bit is not None,
            nist_apt_bit=self._apt_bit,
            cusum_detected_bit=self._cusum_bit,
            max_cusum_score=self._max_cusum_score,
            markov_e_detected_bit=self._markov_e_bit,
            max_log_e_score=self._max_log_e_score,
            empirical_markov_lift=empirical_lift,
        )
