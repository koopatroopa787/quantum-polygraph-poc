"""Tools for auditing raw quantum random number streams."""

from .detectors import (
    AuditReport,
    StreamingAuditor,
    bayesian_cusum_detector,
    markov_predictability_lift,
    nist_apt_baseline,
    nist_rct_baseline,
    shiryaev_roberts_markov_detector,
)
from .streams import (
    alternating_qrng_bits,
    biased_qrng_bits,
    bits_from_bytes,
    degrading_qrng_bits,
    os_urandom_bits,
    read_bitstream_file,
)

__all__ = [
    "AuditReport",
    "StreamingAuditor",
    "alternating_qrng_bits",
    "bayesian_cusum_detector",
    "biased_qrng_bits",
    "bits_from_bytes",
    "degrading_qrng_bits",
    "markov_predictability_lift",
    "nist_apt_baseline",
    "nist_rct_baseline",
    "os_urandom_bits",
    "read_bitstream_file",
    "shiryaev_roberts_markov_detector",
]
