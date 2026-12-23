import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pytest

from quantum_polygraph.cli import main as cli_main
from quantum_polygraph.detectors import StreamingAuditor, nist_rct_baseline
from quantum_polygraph.streams import (
    alternating_qrng_bits,
    biased_qrng_bits,
    bits_from_bytes,
    degrading_qrng_bits,
    os_urandom_bits,
    read_bitstream_file,
)


def test_degrading_stream_honors_exact_transition_stickiness():
    bits = degrading_qrng_bits(60_000, drift_start=10_000, stickiness=0.58, seed=42)
    pre = bits[:10_000]
    post = bits[10_000:]

    pre_repeat = float(np.mean(pre[1:] == pre[:-1]))
    post_repeat = float(np.mean(post[1:] == post[:-1]))

    assert 0.48 <= pre_repeat <= 0.52
    assert 0.56 <= post_repeat <= 0.60
    # Subtle 58% Markov stickiness should not trip passive 20-bit RCT.
    assert not nist_rct_baseline(bits)

    strictly_alternating = degrading_qrng_bits(200, drift_start=0, stickiness=0.0, seed=1)
    assert float(np.mean(strictly_alternating[1:] == strictly_alternating[:-1])) == 0.0

    stuck = degrading_qrng_bits(200, drift_start=0, stickiness=1.0, seed=1)
    assert float(np.mean(stuck[1:] == stuck[:-1])) == 1.0


def test_alternating_stream_transition_rate():
    bits = alternating_qrng_bits(40_000, drift_start=5_000, alternation=0.62, seed=9)
    post = bits[5_000:]
    flip_rate = float(np.mean(post[1:] != post[:-1]))
    assert 0.60 <= flip_rate <= 0.64


def test_stream_parameter_validation():
    with pytest.raises(TypeError):
        os_urandom_bits(True)
    with pytest.raises(ValueError):
        os_urandom_bits(-1)
    with pytest.raises(ValueError):
        degrading_qrng_bits(100, drift_start=101)
    with pytest.raises(ValueError):
        biased_qrng_bits(100, drift_start=50, p_one=1.2)


def test_bits_from_bytes_and_file_ingestion(tmp_path: Path):
    payload = bytes([0b10110001, 0b01001110])
    unpacked = bits_from_bytes(payload)
    expected = np.array([1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0], dtype=np.uint8)
    assert np.array_equal(unpacked, expected)
    assert np.array_equal(bits_from_bytes(payload, max_bits=5), expected[:5])
    assert bits_from_bytes(b"").size == 0

    capture = tmp_path / "raw_qrng.bin"
    capture.write_bytes(payload)
    assert np.array_equal(read_bitstream_file(capture), expected)
    assert np.array_equal(read_bitstream_file(capture, max_bits=11), expected[:11])

    auditor = StreamingAuditor()
    report = auditor.update_bytes(payload)
    assert report.n_bits == 16
    assert report.ones_fraction == 0.5


def test_cli_audit_and_benchmark_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    capture = tmp_path / "stuck_capture.bin"
    capture.write_bytes(b"\x00" * 256)

    rc = cli_main(["audit", str(capture), "--max-bits", "1500", "--json"])
    assert rc == 0
    audit_payload = json.loads(capsys.readouterr().out)
    assert audit_payload["n_bits"] == 1500
    assert audit_payload["ones_fraction"] == 0.0
    assert audit_payload["nist_rct_triggered"] is True
    assert audit_payload["nist_apt_triggered"] is True
    assert audit_payload["cusum_detected_bit"] is not None
    assert audit_payload["markov_e_detected_bit"] is not None

    before_facecolor = mpl.rcParams["axes.facecolor"]
    plot_file = tmp_path / "bench.png"
    rc_bench = cli_main(
        ["benchmark", "--seed", "7", "--output", str(plot_file), "--json"]
    )
    assert rc_bench == 0
    assert mpl.rcParams["axes.facecolor"] == before_facecolor
    assert plot_file.is_file() and plot_file.stat().st_size > 10_000

    rows = json.loads(capsys.readouterr().out)
    by_name = {row["stream"]: row for row in rows}
    assert by_name["fair_rng(seed=7)"]["drift_start"] is None
    assert by_name["fair_rng(seed=7)"]["markov_e_latency"] is None
    assert by_name["degrading_qrng_bits"]["markov_e_bit"] is not None
    assert by_name["alternating_qrng_bits"]["markov_e_bit"] is not None
    assert by_name["biased_qrng_bits"]["markov_e_bit"] is not None
