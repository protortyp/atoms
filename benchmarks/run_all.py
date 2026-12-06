"""Unified RTX 3090 throughput benchmark runner for LJ Argon, Batched Ala2, and SPC/E Water (Ewald)."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Allow running both `python benchmarks/run_all.py` and `python -m benchmarks.run_all`
# without requiring an editable `benchmarks` package.
_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import bench_amber
import bench_ewald
import bench_lj


def _modes_from_flag(mode_flag: str) -> list[bool]:
    if mode_flag == "python":
        return [False]
    if mode_flag == "graph":
        return [True]
    return [False, True]


def _format_summary_table(
    lj_results: list[bench_lj.BenchmarkResult],
    amber_results: list[bench_amber.AmberBenchmarkResult],
    ewald_results: list[bench_ewald.EwaldBenchmarkResult] = (),  # type: ignore[assignment]
) -> str:
    rows: list[tuple[str, str, str, str, str, str, str, str]] = []
    for r in lj_results:
        rows.append(
            (
                "LJ Argon (cell-list)",
                f"{r.n_atoms:,}",
                "cuda_graph" if r.cuda_graph else "python_loop",
                f"{r.steps_per_s:,.2f}",
                f"{r.ns_per_day:,.2f}",
                f"{r.mempool_mib:.2f} MiB",
                f"{r.rel_energy_drift:.2e}",
                str(r.all_finite),
            )
        )
    for r in amber_results:
        rows.append(
            (
                f"Batched Ala2 ({r.n_replicas}x)",
                f"{r.n_atoms:,}",
                "cuda_graph" if r.cuda_graph else "python_loop",
                f"{r.steps_per_s:,.2f}",
                f"{r.ns_per_day:,.2f}",
                f"{r.mempool_mib:.2f} MiB",
                f"{r.rel_energy_drift:.2e}",
                str(r.all_finite),
            )
        )
    for r in ewald_results:
        rows.append(
            (
                f"SPC/E Water (M={r.n_molecules:,})",
                f"{r.n_atoms:,}",
                "cuda_graph" if r.cuda_graph else "python_loop",
                f"{r.steps_per_s:,.2f}",
                f"{r.ns_per_day:,.2f}",
                f"{r.mempool_mib:.2f} MiB",
                f"{r.rel_energy_drift:.2e}",
                str(r.all_finite),
            )
        )

    headers = (
        "System",
        "Atoms",
        "Mode",
        "Steps/s",
        "ns/day",
        "Mempool",
        "|dE/E0|",
        "Finite",
    )
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]

    def _fmt_row(cols: tuple[str, ...]) -> str:
        formatted = []
        for i, val in enumerate(cols):
            if i in (0, 2, 7):
                formatted.append(val.ljust(widths[i]))
            else:
                formatted.append(val.rjust(widths[i]))
        return "| " + " | ".join(formatted) + " |"

    sep = "|-" + "-|-".join("-" * w for w in widths) + "-|"
    lines = [_fmt_row(headers), sep]
    lines.extend(_fmt_row(row) for row in rows)
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run LJ Argon (100k/1M), Batched Ala2 (1024x), and SPC/E Water Ewald "
            "(M=750/4k/8k) RTX 3090 benchmarks."
        )
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Warp CUDA device (default: cuda:0).",
    )
    parser.add_argument(
        "--mode",
        choices=("both", "python", "graph"),
        default="both",
        help="Execution mode(s) to run (default: both).",
    )
    parser.add_argument(
        "--only",
        choices=("all", "lj", "amber", "ewald"),
        default="all",
        help="Benchmark suite subset to run (default: all).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON results.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    modes = _modes_from_flag(args.mode)

    lj_results: list[bench_lj.BenchmarkResult] = []
    amber_results: list[bench_amber.AmberBenchmarkResult] = []
    ewald_results: list[bench_ewald.EwaldBenchmarkResult] = []

    stream = sys.stderr if args.json else sys.stdout
    with redirect_stdout(stream):
        if args.only in ("all", "lj"):
            for n_atoms, steps in ((100_000, 500), (1_000_000, 100)):
                for use_graph in modes:
                    lj_results.append(
                        bench_lj.run_benchmark(
                            n_atoms,
                            warmup_steps=50,
                            measured_steps=steps,
                            use_cuda_graph=use_graph,
                            device=args.device,
                        )
                    )

        if args.only in ("all", "amber"):
            for use_graph in modes:
                amber_results.append(
                    bench_amber.run_benchmark(
                        1024,
                        warmup_steps=200,
                        measured_steps=2000,
                        dt_ps=bench_amber.ALA2_DT_PS,
                        temp_k=bench_amber.ALA2_TEMP_K,
                        use_cuda_graph=use_graph,
                        device=args.device,
                    )
                )

        if args.only in ("all", "ewald"):
            for n_mol, steps in ((750, 500), (4000, 200), (8000, 100)):
                for use_graph in modes:
                    ewald_results.append(
                        bench_ewald.run_benchmark(
                            n_mol,
                            warmup_steps=100,
                            measured_steps=steps,
                            use_cuda_graph=use_graph,
                            device=args.device,
                        )
                    )

    all_results: list[Any] = [*lj_results, *amber_results, *ewald_results]
    device_name = all_results[0].device_name if all_results else args.device

    if args.json:
        payload: dict[str, Any] = {
            "device": args.device,
            "device_name": device_name,
            "lj": [asdict(r) for r in lj_results],
            "amber": [asdict(r) for r in amber_results],
            "ewald": [asdict(r) for r in ewald_results],
        }
        print(json.dumps(payload, indent=2))
        return

    print(f"Device: {device_name} ({args.device})")
    for res in lj_results:
        print(bench_lj._format_human(res))
    for res in amber_results:
        print(bench_amber._format_human(res))
    for res in ewald_results:
        print(bench_ewald._format_human(res))
    print("\nSummary:")
    print(_format_summary_table(lj_results, amber_results, ewald_results))


if __name__ == "__main__":
    main()
