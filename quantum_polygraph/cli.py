"""Command-line interface for auditing raw bitstreams and running benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark import DEFAULT_PLOT_PATH, format_markdown_table, run_benchmark
from .detectors import AuditReport, StreamingAuditor


CHUNK_BYTES = 65_536


def audit_file(
    path: Path,
    *,
    max_bits: int | None = None,
    auditor: StreamingAuditor | None = None,
) -> AuditReport:
    """Stream raw bytes from ``path`` through :class:`StreamingAuditor` in fixed chunks."""
    if max_bits is not None and max_bits < 0:
        raise ValueError("max_bits must be non-negative")
    engine = auditor if auditor is not None else StreamingAuditor()
    remaining_bits = max_bits
    with open(path, "rb") as handle:
        while True:
            if remaining_bits is not None and remaining_bits <= 0:
                break
            to_read = (
                CHUNK_BYTES
                if remaining_bits is None
                else min(CHUNK_BYTES, (remaining_bits + 7) // 8)
            )
            chunk = handle.read(to_read)
            if not chunk:
                break
            take_bits = (
                None if remaining_bits is None else min(remaining_bits, len(chunk) * 8)
            )
            engine.update_bytes(chunk, max_bits=take_bits)
            if remaining_bits is not None and take_bits is not None:
                remaining_bits -= take_bits
    return engine.report()


def _format_audit_text(path: Path, report: AuditReport) -> str:
    ones = f"{report.ones_fraction:.4f}" if report.ones_fraction is not None else "n/a"
    lines = [
        f"Source: {path}",
        f"Bits audited: {report.n_bits}",
        f"Ones fraction: {ones}",
        f"NIST SP 800-90B RCT triggered: {'Yes' if report.nist_rct_triggered else 'No'} (bit={report.nist_rct_bit})",
        f"NIST SP 800-90B APT triggered: {'Yes' if report.nist_apt_triggered else 'No'} (bit={report.nist_apt_bit})",
        f"Transition CUSUM detected bit: {report.cusum_detected_bit} (max={report.max_cusum_score:.3f})",
        f"Markov e-detector detected bit: {report.markov_e_detected_bit} (max_log_e={report.max_log_e_score:.3f})",
        f"Empirical Markov lift: {report.empirical_markov_lift:.4f}",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantum-polygraph",
        description="Audit raw QRNG binary captures or run synthetic drift benchmarks.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    bench = subparsers.add_parser("benchmark", help="Run synthetic drift benchmark.")
    bench.add_argument("--seed", type=int, default=None, help="Seed for deterministic fair control.")
    bench.add_argument("--output", type=Path, default=DEFAULT_PLOT_PATH, help="Plot output PNG path.")
    bench.add_argument("--no-plot", action="store_true", help="Skip saving plot.")
    bench.add_argument("--json", action="store_true", help="Emit JSON output.")

    audit = subparsers.add_parser("audit", help="Audit a raw binary capture file.")
    audit.add_argument("path", type=Path, help="Path to raw binary bitstream file.")
    audit.add_argument("--max-bits", type=int, default=None, help="Optional cap on bits read.")
    audit.add_argument("--arl-target", type=float, default=2_000_000.0, help="Target H0 ARL for Markov e-detector.")
    audit.add_argument("--json", action="store_true", help="Emit JSON output.")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "benchmark":
        plot_path = None if args.no_plot else args.output
        rows = run_benchmark(control_seed=args.seed, output_path=plot_path)
        if args.json:
            print(json.dumps([row.to_dict() for row in rows], indent=2))
        else:
            print(format_markdown_table(rows))
        return 0

    auditor = StreamingAuditor(arl_target=args.arl_target)
    report = audit_file(args.path, max_bits=args.max_bits, auditor=auditor)
    if args.json:
        payload = {"source": str(args.path), **report.to_dict()}
        print(json.dumps(payload, indent=2))
    else:
        print(_format_audit_text(args.path, report))
    return 0
