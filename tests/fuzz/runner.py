"""CLI campaign runner for cross-engine adversarial differential fuzzing."""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from tests.fuzz.generators import FAMILIES, generate_case
from tests.fuzz.harnesses import (
    evaluate_case_discrepancies,
    opencl_available,
    probe_external_engines,
)
from tests.fuzz.schema import CampaignStats, Discrepancy, FuzzCase
from tests.fuzz.shrinker import shrink_case


def run_campaign(
    *,
    seeds: int = 100,
    seed_start: int = 0,
    families: tuple[str, ...] = FAMILIES,
    opencl: bool = False,
    check_cpu_warp: bool = False,
    check_autodiff: bool = True,
    shrink: bool = True,
    max_shrink_evals: int = 300,
) -> CampaignStats:
    """Execute deterministic differential fuzzing campaign across requested families & seeds."""
    t0 = time.perf_counter()
    ext_engines = probe_external_engines()
    ocl_ok = bool(opencl and opencl_available())

    per_family: dict[str, dict[str, Any]] = {}
    genuine_bugs: list[Discrepancy] = []
    documented_regimes: list[Discrepancy] = []
    total_cases = 0

    for family in families:
        fam_genuine = 0
        fam_doc = 0
        tag_counts: Counter[str] = Counter()
        for seed in range(seed_start, seed_start + seeds):
            case = generate_case(family, seed)
            total_cases += 1
            discs = evaluate_case_discrepancies(
                case,
                opencl=ocl_ok,
                check_cpu_warp=check_cpu_warp,
                check_autodiff=check_autodiff,
            )
            for disc in discs:
                tag_counts[f"{disc.classification}:{disc.pair}:{disc.tag}"] += 1
                if disc.classification == "genuine_bug":
                    fam_genuine += 1
                    if shrink:
                        target_pair = disc.pair
                        target_tag = disc.tag

                        def _pred(
                            cand: FuzzCase,
                            p: str = target_pair,
                            t: str = target_tag,
                        ) -> str | None:
                            sub = evaluate_case_discrepancies(
                                cand,
                                opencl=ocl_ok,
                                check_cpu_warp=check_cpu_warp,
                                check_autodiff=check_autodiff,
                            )
                            for d in sub:
                                if (
                                    d.classification == "genuine_bug"
                                    and d.pair == p
                                    and d.tag == t
                                ):
                                    return f"{p}:{t}"
                            return None

                        sr = shrink_case(case, _pred, max_evals=max_shrink_evals)
                        disc.shrunk_n_atoms = sr.minimal.n_atoms
                        disc.shrunk_case = sr.minimal.to_dict()
                    genuine_bugs.append(disc)
                else:
                    fam_doc += 1
                    documented_regimes.append(disc)

        per_family[family] = {
            "seeds": seeds,
            "genuine_bugs": fam_genuine,
            "documented_regimes": fam_doc,
            "tags": dict(tag_counts),
        }

    elapsed = time.perf_counter() - t0
    return CampaignStats(
        seeds_per_family=seeds,
        total_cases=total_cases,
        opencl_enabled=ocl_ok,
        external_engines=ext_engines,
        per_family=per_family,
        genuine_bugs=genuine_bugs,
        documented_regimes=documented_regimes,
        duration_s=elapsed,
    )


def _format_summary(stats: CampaignStats) -> str:
    lines = [
        (
            f"Campaign: {stats.total_cases} cases ({stats.seeds_per_family}/family) "
            f"in {stats.duration_s:.2f}s | opencl={stats.opencl_enabled} | "
            f"ext={stats.external_engines}"
        ),
        f"{'Family':<24} {'Seeds':>6} {'Genuine':>8} {'DocRegime':>10}",
        "-" * 52,
    ]
    for fam, info in stats.per_family.items():
        lines.append(
            f"{fam:<24} {info['seeds']:>6} {info['genuine_bugs']:>8} "
            f"{info['documented_regimes']:>10}"
        )
    lines.append(
        f"Total: genuine_bugs={len(stats.genuine_bugs)}, "
        f"documented_regimes={len(stats.documented_regimes)}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run cross-engine adversarial differential fuzzer.")
    parser.add_argument("--seeds", type=int, default=100, help="Seeds per family (default: 100).")
    parser.add_argument("--seed-start", type=int, default=0, help="Initial seed offset (default: 0).")
    parser.add_argument(
        "--families",
        type=str,
        default="all",
        help="Comma-separated family names or 'all'.",
    )
    parser.add_argument("--opencl", action="store_true", help="Include OpenMM OpenCL checks.")
    parser.add_argument("--cpu-warp", action="store_true", help="Include Warp CPU f64 checks.")
    parser.add_argument("--no-autodiff", action="store_true", help="Skip Warp f64 autodiff checks.")
    parser.add_argument("--no-shrink", action="store_true", help="Skip counterexample shrinking.")
    parser.add_argument("--max-shrink-evals", type=int, default=300)
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON report output path.")
    args = parser.parse_args(argv)

    if args.families == "all":
        fams = FAMILIES
    else:
        fams = tuple(x.strip() for x in args.families.split(",") if x.strip())
        for f in fams:
            if f not in FAMILIES:
                raise SystemExit(f"Unknown family {f!r}; expected one of {FAMILIES}.")

    stats = run_campaign(
        seeds=args.seeds,
        seed_start=args.seed_start,
        families=fams,
        opencl=args.opencl,
        check_cpu_warp=args.cpu_warp,
        check_autodiff=not args.no_autodiff,
        shrink=not args.no_shrink,
        max_shrink_evals=args.max_shrink_evals,
    )
    print(_format_summary(stats))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(stats.to_json(indent=2), encoding="utf-8")
        print(f"Wrote campaign report to {args.json}")
    return 1 if stats.genuine_bugs else 0


if __name__ == "__main__":
    sys.exit(main())
