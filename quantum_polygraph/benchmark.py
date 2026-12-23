"""Run the synthetic stream benchmark and save its sequential comparison plot."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .detectors import (
    bayesian_cusum_detector,
    markov_predictability_lift,
    nist_apt_baseline,
    nist_rct_baseline,
    shiryaev_roberts_markov_detector,
)
from .streams import (
    alternating_qrng_bits,
    biased_qrng_bits,
    degrading_qrng_bits,
    os_urandom_bits,
)


N_BITS = 20_000
DRIFT_START = 10_000
THRESHOLD = 14.0
ARL_TARGET = 5_000_000.0
DEFAULT_PLOT_PATH = Path(__file__).resolve().parent.parent / "assets" / "drift_detection.png"


@dataclass(frozen=True)
class BenchmarkRow:
    """Evaluation summary for one synthetic or OS entropy stream."""

    stream: str
    drift_start: int | None
    nist_rct: bool
    nist_apt: bool
    cusum_bit: int | None
    markov_e_bit: int | None
    markov_e_latency: int | None
    post_drift_markov_lift: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_markdown_table(rows: list[BenchmarkRow]) -> str:
    lines = [
        "| Stream | NIST RCT | NIST APT | Transition CUSUM @ Bit | Markov e-Detector @ Bit | e-Detector Latency | Post-Drift Markov Lift |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        cusum_text = str(row.cusum_bit) if row.cusum_bit is not None else "None"
        edet_text = str(row.markov_e_bit) if row.markov_e_bit is not None else "None"
        lat_text = str(row.markov_e_latency) if row.markov_e_latency is not None else "None"
        lines.append(
            f"| {row.stream} | {'Yes' if row.nist_rct else 'No'} "
            f"| {'Yes' if row.nist_apt else 'No'} | {cusum_text} | {edet_text} "
            f"| {lat_text} | {row.post_drift_markov_lift:.4f} |"
        )
    return "\n".join(lines)


def _save_plot(
    cusum_trajectories: dict[str, np.ndarray],
    edet_trajectories: dict[str, np.ndarray],
    drift_start: int,
    cusum_threshold: float,
    arl_target: float,
    output_path: Path,
) -> None:
    palette = {
        "control": ("#61a5ff", "fair control"),
        "degrading_qrng_bits": ("#ff8c69", "sticky Markov (p=0.58)"),
        "alternating_qrng_bits": ("#5dd39e", "alternating Markov (p=0.58)"),
        "biased_qrng_bits": ("#e0aaff", "DC biased (p=0.56)"),
    }
    with plt.style.context("dark_background"):
        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=(11, 7.2), sharex=True, layout="constrained"
        )
        for key, (color, label) in palette.items():
            ax_top.plot(cusum_trajectories[key], color=color, linewidth=1.05, label=label)
            ax_bot.plot(edet_trajectories[key], color=color, linewidth=1.05, label=label)

        ax_top.axvline(drift_start, color="#f4d35e", linestyle="--", linewidth=1.1, label="drift start")
        ax_top.axhline(cusum_threshold, color="#ff6b6b", linestyle=":", linewidth=1.1, label="CUSUM threshold")
        ax_top.set(
            title="One-sided transition CUSUM vs. Bayesian Markov Shiryaev-Roberts e-detector",
            ylabel="Transition CUSUM",
        )
        ax_top.grid(alpha=0.2)
        ax_top.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)

        log_arl = math.log(arl_target)
        ax_bot.axvline(drift_start, color="#f4d35e", linestyle="--", linewidth=1.1, label="drift start")
        ax_bot.axhline(log_arl, color="#ff6b6b", linestyle=":", linewidth=1.1, label=f"ln(ARL0={int(arl_target):,})")
        ax_bot.set(xlabel="Bit index", ylabel="Markov log(R_t)")
        ax_bot.grid(alpha=0.2)
        ax_bot.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)

        fig.patch.set_facecolor("#111318")
        ax_top.set_facecolor("#111318")
        ax_bot.set_facecolor("#111318")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
        plt.close(fig)


def run_benchmark(
    *,
    n_bits: int = N_BITS,
    drift_start: int = DRIFT_START,
    cusum_threshold: float = THRESHOLD,
    arl_target: float = ARL_TARGET,
    control_seed: int | None = None,
    output_path: Path | None = DEFAULT_PLOT_PATH,
) -> list[BenchmarkRow]:
    """Evaluate baseline and sequential detectors across synthetic QRNG fault modes."""
    if control_seed is None:
        control_name = "os.urandom"
        control_bits = os_urandom_bits(n_bits)
    else:
        control_name = f"fair_rng(seed={control_seed})"
        control_bits = np.random.default_rng(control_seed).integers(0, 2, size=n_bits, dtype=np.uint8)

    streams: list[tuple[str, str, int | None, np.ndarray]] = [
        ("control", control_name, None, control_bits),
        ("degrading_qrng_bits", "degrading_qrng_bits", drift_start, degrading_qrng_bits(n_bits, drift_start)),
        ("alternating_qrng_bits", "alternating_qrng_bits", drift_start, alternating_qrng_bits(n_bits, drift_start)),
        ("biased_qrng_bits", "biased_qrng_bits", drift_start, biased_qrng_bits(n_bits, drift_start)),
    ]

    rows: list[BenchmarkRow] = []
    cusum_trajectories: dict[str, np.ndarray] = {}
    edet_trajectories: dict[str, np.ndarray] = {}

    for plot_key, name, stream_drift, bits in streams:
        cusum_hit, cusum_scores = bayesian_cusum_detector(bits, threshold=cusum_threshold)
        edet_hit, edet_scores = shiryaev_roberts_markov_detector(bits, arl_target=arl_target)
        cusum_trajectories[plot_key] = cusum_scores
        edet_trajectories[plot_key] = edet_scores

        latency = (
            edet_hit - stream_drift
            if stream_drift is not None and edet_hit is not None and edet_hit >= stream_drift
            else None
        )
        eval_slice = bits[stream_drift:] if stream_drift is not None else bits[drift_start:]
        lift = markov_predictability_lift(eval_slice)
        rows.append(
            BenchmarkRow(
                stream=name,
                drift_start=stream_drift,
                nist_rct=nist_rct_baseline(bits),
                nist_apt=nist_apt_baseline(bits),
                cusum_bit=cusum_hit,
                markov_e_bit=edet_hit,
                markov_e_latency=latency,
                post_drift_markov_lift=lift,
            )
        )

    if output_path is not None:
        _save_plot(
            cusum_trajectories=cusum_trajectories,
            edet_trajectories=edet_trajectories,
            drift_start=drift_start,
            cusum_threshold=cusum_threshold,
            arl_target=arl_target,
            output_path=Path(output_path),
        )

    return rows


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Run the synthetic QRNG drift benchmark.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed for a reproducible fair control stream instead of os.urandom.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PLOT_PATH,
        help="Path to write the PNG plot (ignored with --no-plot).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip rendering the Matplotlib figure.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON instead of a Markdown table.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plot_path = None if args.no_plot else args.output
    rows = run_benchmark(control_seed=args.seed, output_path=plot_path)
    if args.json:
        print(json.dumps([row.to_dict() for row in rows], indent=2))
    else:
        print(format_markdown_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
