"""Run the synthetic stream benchmark and save its CUSUM comparison plot."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .detectors import (
    bayesian_cusum_detector,
    markov_predictability_lift,
    nist_rct_baseline,
)
from .streams import biased_qrng_bits, degrading_qrng_bits, os_urandom_bits


N_BITS = 20_000
DRIFT_START = 10_000
THRESHOLD = 10.0


def _markdown_table(rows: list[tuple[str, bool, int | None, int | None, float]]) -> str:
    lines = [
        "| Stream Name | NIST RCT Triggered? | Bayesian CUSUM Detected @ Bit | Detection Latency (bits after drift) | Post-Drift Markov Lift |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, rct, detection, latency, lift in rows:
        detected = str(detection) if detection is not None else "None"
        latency_text = str(latency) if latency is not None else "None"
        lines.append(
            f"| {name} | {'Yes' if rct else 'No'} | {detected} | {latency_text} | {lift:.4f} |"
        )
    return "\n".join(lines)


def main() -> None:
    streams: dict[str, tuple[int | None, object]] = {
        "os.urandom": (None, os_urandom_bits(N_BITS)),
        "degrading_qrng_bits": (DRIFT_START, degrading_qrng_bits(N_BITS, DRIFT_START)),
        "biased_qrng_bits": (DRIFT_START, biased_qrng_bits(N_BITS, DRIFT_START)),
    }
    results = []
    trajectories = {}
    for name, (drift_point, bits) in streams.items():
        detection, scores = bayesian_cusum_detector(bits, threshold=THRESHOLD)
        trajectories[name] = scores
        latency = (
            detection - drift_point
            if drift_point is not None and detection is not None and detection >= drift_point
            else None
        )
        eval_slice = bits[drift_point:] if drift_point is not None else bits[DRIFT_START:]
        post_drift_lift = markov_predictability_lift(eval_slice)
        results.append(
            (name, nist_rct_baseline(bits), detection, latency, post_drift_lift)
        )

    print(_markdown_table(results))

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(11, 5.5), layout="constrained")
        ax.plot(trajectories["os.urandom"], color="#61a5ff", linewidth=1.0, label="os.urandom")
        ax.plot(
            trajectories["degrading_qrng_bits"],
            color="#ff8c69",
            linewidth=1.1,
            label="degrading QRNG",
        )
        ax.axvline(DRIFT_START, color="#f4d35e", linestyle="--", linewidth=1.2, label="drift start")
        detection = next(row[2] for row in results if row[0] == "degrading_qrng_bits")
        if detection is not None:
            ax.axvline(detection, color="#ff6b6b", linestyle="--", linewidth=1.2, label="detection")
        ax.axhline(THRESHOLD, color="#b7a1ff", linestyle="--", linewidth=1.0, label="threshold")
        ax.set(title="Sequential detection of temporal drift", xlabel="Bit index", ylabel="CUSUM log-likelihood")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, ncol=2)
        fig.patch.set_facecolor("#111318")
        ax.set_facecolor("#111318")
        output_path = Path(__file__).resolve().parent.parent / "assets" / "drift_detection.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
        plt.close(fig)


if __name__ == "__main__":
    main()
