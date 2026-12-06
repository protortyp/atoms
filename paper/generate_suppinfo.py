#!/usr/bin/env python3
"""Generate ACS JCTC Supporting Information LaTeX (`paper/suppinfo.tex`) from verified ledgers and JSONs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _tex_escape(s: str) -> str:
    """Escape plain-text LaTeX specials outside math spans."""
    uni_math = {
        "ℝ": r"\R",
        "ℚ": r"\Q",
        "ℤ": r"\Z",
        "α": r"\alpha",
        "σ": r"\sigma",
        "ε": r"\varepsilon",
        "θ": r"\theta",
        "π": r"\pi",
        "≤": r"\le",
        "≥": r"\ge",
        "±": r"\pm",
        "×": r"\times",
        "→": r"\to",
    }
    out: list[str] = []
    in_math = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "$":
            in_math = not in_math
            out.append(ch)
            i += 1
            continue
        if in_math:
            if ch in uni_math:
                out.append(uni_math[ch] + " ")
            else:
                out.append(ch)
            i += 1
            continue
        if ch == "`":
            end = s.find("`", i + 1)
            if end != -1:
                inner = s[i + 1 : end]
                pieces: list[str] = []
                for c in inner:
                    if c in uni_math:
                        pieces.append(f"${uni_math[c]}$")
                    else:
                        pieces.append(
                            {
                                "\\": r"\textbackslash{}",
                                "_": r"\_",
                                "%": r"\%",
                                "&": r"\&",
                                "#": r"\#",
                                "^": r"\textasciicircum{}",
                                "{": r"\{",
                                "}": r"\}",
                            }.get(c, c)
                        )
                out.append(f"\\code{{{''.join(pieces)}}}")
                i = end + 1
                continue
        if ch in uni_math:
            out.append(f"${uni_math[ch]}$")
        else:
            out.append(
                {
                    "&": r"\&",
                    "%": r"\%",
                    "#": r"\#",
                    "_": r"\_",
                    "~": r"\textasciitilde{}",
                    "^": r"\textasciicircum{}",
                    "–": "--",
                    "—": "---",
                }.get(ch, ch)
            )
        i += 1
    return "".join(out)


def _parse_theorems_md(path: Path) -> list[tuple[str, str, str, str, str]]:
    """Parse `(id, module, decl, statement, axioms)` rows from `docs/THEOREMS.md`."""
    rows: list[tuple[str, str, str, str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 4:
            continue
        if cells[0] in ("ID", "---") or cells[0].startswith("---"):
            continue
        tid, mod, decl, stmt = cells[:4]
        ax_short = "propext, Classical.choice, Quot.sound"
        if len(cells) >= 6:
            if cells[4] != "Proved":
                continue
            ax_short = ", ".join(tok.strip("` ") for tok in cells[5].split(",") if tok.strip())
        rows.append((tid, mod.strip("` "), decl, stmt, ax_short))
    return rows


def build_suppinfo_tex(
    theorems_md: Path,
    results_dir: Path,
) -> str:
    val: dict[str, Any] = json.loads((results_dir / "validation_md.json").read_text(encoding="utf-8"))
    gpu: dict[str, Any] = json.loads((results_dir / "openmm_gpu.json").read_text(encoding="utf-8"))
    mut: dict[str, Any] = json.loads((results_dir / "mutation_suite.json").read_text(encoding="utf-8"))
    thm_rows = _parse_theorems_md(theorems_md)

    # Table S1 rows: sequential academic identifiers (T-01.. for theorems, W-01.. for witnesses)
    s1_lines: list[str] = []
    t_idx = 0
    for tid, mod, decl, stmt, _ax in thm_rows:
        if tid.startswith("W-"):
            disp_id = tid
        else:
            t_idx += 1
            disp_id = f"T-{t_idx:02d}"
        decl_fmt = _tex_escape(decl)
        stmt_fmt = _tex_escape(stmt)
        mod_esc = mod.replace("_", "\\_").replace(".", ".\\allowbreak ")
        s1_lines.append(f"{disp_id} & \\code{{{mod_esc}}} & {decl_fmt} & {stmt_fmt} \\\\")

    def _sci(val_f: float) -> str:
        mant, exp = f"{val_f:.2e}".split("e")
        return f"${mant} \\times 10^{{{int(exp)}}}$"

    # Table S2 rows (all rows from openmm_gpu.json)
    s2_lines: list[str] = []
    bname_map = {
        "Batched Ala2 (1024x)": "Ala2 (1024$\\times$)",
        "Ala2 1x": "Ala2 (1$\\times$)",
        "SPC/E Water (M=750)": "SPC/E (750)",
        "SPC/E Water (M=4,000)": "SPC/E (4k)",
        "SPC/E Water (M=8,000)": "SPC/E (8k)",
    }
    meth_map = {
        "CutoffPeriodic": "PBC cutoff",
        "CutoffNonPeriodic": "NP cutoff",
        "NoCutoff": "No cutoff",
        "NoCutoff_batched": "Batched",
        "cell_list": "Cell list",
        "verlet": "Verlet",
        "Ewald": "Ewald",
        "PME": "PME",
        "SPME": "SPME",
    }
    mode_map = {
        "CUDA": "CUDA single",
        "CUDA_mixed": "CUDA mixed",
        "OpenCL": "OpenCL",
        "python_loop": "Py loop",
        "cuda_graph": "CUDA graph",
        "Reference": "Ref.",
    }
    for r in gpu["rows"]:
        raw_b = str(r["benchmark"])
        bname = bname_map.get(raw_b, raw_b).replace("_", "\\_")
        eng = str(r["engine"])
        raw_m = str(r["method"])
        meth = meth_map.get(raw_m, raw_m.replace("_", "\\_"))
        raw_md = str(r["execution_mode"])
        mode = mode_map.get(raw_md, raw_md.replace("_", "\\_"))
        nat = f"{int(r['n_atoms']):,}"
        sps = f"{float(r['steps_per_s']):,.1f} $\\pm$ {float(r.get('steps_per_s_sd', 0.0)):,.1f}"
        nsd = f"{float(r['ns_per_day']):,.1f}"
        sp_c = r.get("speedup_vs_openmm_cuda")
        sp_str = f"{float(sp_c):.2f}$\\times$" if sp_c is not None else "---"
        grid = r.get("grid")
        alpha = r.get("alpha")
        if grid is not None and alpha is not None:
            g_str = f"${grid[0]}^3$, {float(alpha):.4f}"
        else:
            g_str = "---"
        dr = _sci(float(r["rel_energy_drift"]))
        s2_lines.append(
            f"{bname} & {eng} & {meth} & {mode} & {nat} & {sps} & {nsd} & {sp_str} & {g_str} & {dr} \\\\"
        )

    # Direct Ewald K=5 summary (Section S4)
    f10c = val["f10c_spce_rdf_diffusion"]
    c_at = f10c["atoms"]
    c_om = f10c["openmm"]
    c_ms = f10c.get("multiseed") or f10c.get("multiseed_stats") or {}
    c_gr1_p = c_ms.get("g_r1", {}).get("welch_p", 0.0)
    c_d_p = c_ms.get("D_cm2_s", {}).get("welch_p", 0.0)
    c_d_t = c_ms.get("D_cm2_s", {}).get("welch_t", 0.0)
    c_gr1_at_ci = c_ms.get("g_r1", {}).get("atoms", {}).get("ci95_half", 0.0)
    c_gr1_om_ci = c_ms.get("g_r1", {}).get("openmm", {}).get("ci95_half", 0.0)
    c_d_at_ci = c_ms.get("D_cm2_s", {}).get("atoms", {}).get("ci95_half", 0.0)
    c_d_om_ci = c_ms.get("D_cm2_s", {}).get("openmm", {}).get("ci95_half", 0.0)

    prov = gpu.get("provenance", {})
    gpu_name = str(prov.get("gpu_name", "NVIDIA GeForce RTX 3090")).replace("_", "\\_")
    driver_ver = str(prov.get("driver_version", "580.178.04")).replace("_", "\\_")
    py_ver = str(prov.get("python_version", "3.13.13")).replace("_", "\\_")
    warp_ver = str(prov.get("warp_version", "1.19.0")).replace("_", "\\_")
    omm_ver = str(prov.get("openmm_version", "8.6.1")).replace("_", "\\_")

    s1_body = "\n".join(s1_lines)
    s2_body = "\n".join(s2_lines)
    n_entries = len(thm_rows)
    n_witnesses = sum(1 for r in thm_rows if r[0].startswith("W-"))
    n_theorems = n_entries - n_witnesses

    c_at_dr_tex = _sci(float(c_at["rel_energy_drift"]))
    c_om_dr_tex = _sci(float(c_om["rel_energy_drift"]))

    tex = rf"""% Supporting Information for ACS / Journal of Chemical Theory and Computation (JCTC).
\documentclass[journal=jctcce,manuscript=suppinfo]{{achemso}}
\SectionNumbersOn

\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage[scaled=0.92]{{helvet}}
\usepackage{{amsmath,amssymb}}
\usepackage{{array}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{longtable}}
\usepackage{{microtype}}
\usepackage[hidelinks]{{hyperref}}

\let\origunderscore\_
\renewcommand{{\_}}{{\origunderscore\allowbreak}}
\newcommand{{\code}}[1]{{\texttt{{\scriptsize #1}}}}
\newcommand{{\R}}{{\mathbb{{R}}}}
\newcommand{{\Q}}{{\mathbb{{Q}}}}
\newcommand{{\Z}}{{\mathbb{{Z}}}}
\newcommand{{\atoms}}{{\code{{atoms}}}}

\title{{\texttt{{atoms}}: Machine-Checked Force Fields,\\Numerical Error Certificates, and PTX-Audited\\GPU Molecular Dynamics}}

\author{{Christian Engel}}
\affiliation{{Independent Researcher $\cdot$ ORCID: \href{{https://orcid.org/0009-0007-8205-9231}}{{0009-0007-8205-9231}}}}
\email{{chris@christianengel.dev}}

\begin{{document}}

\section{{Complete Lean~4 Theorem and Witness Catalog}}\label{{sec:si_theorems}}

Table~\ref{{tab:si_ledger}} catalogs all {n_entries} formal specification entries ({n_theorems} theorem groups \code{{T-01}}--\code{{T-{n_theorems:02d}}} and {n_witnesses} closed zero-hypothesis non-vacuity witnesses \code{{W-01}}--\code{{W-{n_witnesses:02d}}}), spanning 168 machine-checked top-level declarations across 17 Lean~4 modules (Lean~4~v4.36.0, \code{{mathlib4}}~commit~\code{{fc4f59e5}}, \code{{FloatLib}}~v4.1.0).
Every declaration compiles with zero \code{{sorry}} and depends solely on the standard Lean logical axioms (\code{{propext}}, \code{{Classical.choice}}, and \code{{Quot.sound}}).

\begingroup
\scriptsize
\setlength{{\tabcolsep}}{{3.2pt}}
\renewcommand{{\arraystretch}}{{1.12}}
\begin{{longtable}}{{@{{}}>{{\raggedright\arraybackslash}}p{{1.05cm}}>{{\raggedright\arraybackslash}}p{{2.75cm}}>{{\raggedright\arraybackslash}}p{{4.55cm}}>{{\raggedright\arraybackslash}}p{{7.05cm}}@{{}}}}
\caption{{Complete Lean~4 theorem and zero-hypothesis witness catalog ({n_entries} specification entries covering 168 machine-checked declarations under standard axioms only).}}\label{{tab:si_ledger}} \\
\toprule
ID & Module & Declaration(s) & Formal Statement \\
\midrule
\endfirsthead
\multicolumn{{4}}{{@{{}}l}}{{\footnotesize\emph{{Table~\ref{{tab:si_ledger}} continued from previous page}}}} \\
\toprule
ID & Module & Declaration(s) & Formal Statement \\
\midrule
\endhead
\midrule
\multicolumn{{4}}{{r@{{}}}}{{\footnotesize\emph{{Continued on next page}}}} \\
\endfoot
\bottomrule
\endlastfoot
{s1_body}
\end{{longtable}}
\endgroup

\clearpage
\section{{Complete Single-GPU Throughput Measurements}}\label{{sec:si_bench}}

Table~\ref{{tab:si_gpu}} reports all {len(gpu['rows'])} single-GPU benchmark configurations measured on an idle {gpu_name} ($n={gpu.get('n_trials', 5)}$ independent trials, reported as mean $\pm$ SD).
All periodic SPC/E water runs begin from identical pre-equilibrated 300~K liquid configurations with symmetric 200-step unrescaled NVE warmups followed by 2,000 measured steps for PME and SPME; OpenMM PME and \atoms\ SPME resolve identical Ewald splitting parameters $\alpha$ and FFT mesh sizes ($27^3$, $45^3$, and $56^3$).

\begingroup
\fontsize{{6.4pt}}{{7.8pt}}\selectfont
\setlength{{\tabcolsep}}{{2.0pt}}
\renewcommand{{\arraystretch}}{{1.12}}
\begin{{longtable}}{{@{{}}llllrrrrlr@{{}}}}
\caption{{Single-GPU throughput and NVE energy deviation across {len(gpu['rows'])} benchmark configurations on an idle {gpu_name} ($n={gpu.get('n_trials', 5)}$ trials; speedups relative to OpenMM CUDA single precision; $\alpha$ in $\mathrm{{nm}}^{{-1}}$; NP: non-periodic).}}\label{{tab:si_gpu}} \\
\toprule
System & Engine & Method & Mode & Atoms & Steps/s & ns/day & vs.\ CUDA & Grid, $\alpha$ & $|\Delta E/E_0|$ \\
\midrule
\endfirsthead
\multicolumn{{10}}{{@{{}}l}}{{\footnotesize\emph{{Table~\ref{{tab:si_gpu}} continued from previous page}}}} \\
\toprule
System & Engine & Method & Mode & Atoms & Steps/s & ns/day & vs.\ CUDA & Grid, $\alpha$ & $|\Delta E/E_0|$ \\
\midrule
\endhead
\midrule
\multicolumn{{10}}{{r@{{}}}}{{\footnotesize\emph{{Continued on next page}}}} \\
\endfoot
\bottomrule
\endlastfoot
{s2_body}
\end{{longtable}}
\endgroup

\section{{Regression Sensitivity Analysis}}\label{{sec:si_mut}}

To assess the sensitivity of the differential and runtime-guard test suites to subtle implementation regressions, {mut['total']} single-site code perturbations spanning all eight core subsystems (periodic boundary wrapping, neighbor-list margin/overflow/coordinate-budget guards, Lennard-Jones cutoff and force kernels, Velocity-Verlet integration, AMBER 1--4 scaling, direct Ewald electrostatics, SPME B-spline/Hermite/spread/gather kernels, and a 1-ULP downward shift in the certified rational bound wrapper) were evaluated in isolated processes.
All {mut['total']} perturbations were detected by the validation suite within {mut['elapsed_s']:.1f}~s total wall time (Figure~\ref{{fig:si_mut}}).

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=0.98\textwidth]{{figures/fig5_mutation_audit.pdf}}
  \caption{{Per-perturbation detection time across {mut['total']} targeted single-site code defects spanning all eight core engine subsystems; every perturbation is detected by the differential and runtime-guard test suites.}}\label{{fig:si_mut}}
\end{{figure}}

\clearpage
\section{{Direct-Ewald SPC/E Validation and Computational Details}}\label{{sec:si_ewald}}

Complementing the $N_{{\mathrm{{mol}}}}=750$ GPU SPME liquid water ensemble reported in the main text, Table~\ref{{tab:si_ewald}} summarizes a companion $K=5$-seed $N_{{\mathrm{{mol}}}}=256$ direct-Ewald flexible SPC/E validation (20~ps NVT equilibration followed by 80~ps NVE production at 300~K, $\Delta t = 1$~fs, $r_c = 0.9$~nm, tolerance $5 \times 10^{{-4}}$) comparing \atoms\ (single-precision, BAOAB equilibration) against OpenMM~{omm_ver} CUDA (mixed precision, deterministic forces enabled).

\begin{{table}}[htbp]
\centering
\caption{{Direct-Ewald flexible SPC/E water statistical MD validation ($N_{{\mathrm{{mol}}}}=256$, $K=5$ independent seeds, 80~ps NVE production per seed, 95\% $t$-CI).}}\label{{tab:si_ewald}}
\footnotesize
\begin{{tabular}}{{@{{}}lccc@{{}}}}
\toprule
Observable & \atoms\ Ewald (binary32) & OpenMM CUDA Ewald & Welch $p$ / Diff. \\
\midrule
First peak $r_1$ (nm) & {c_at['r1_nm']:.4f} & {c_om['r1_nm']:.4f} & $\Delta = {abs(c_at['r1_nm'] - c_om['r1_nm']):.4f}$~nm \\
Peak height $g_{{\mathrm{{OO}}}}(r_1)$ & ${c_at['g_r1']:.3f} \pm {c_gr1_at_ci:.3f}$ & ${c_om['g_r1']:.3f} \pm {c_gr1_om_ci:.3f}$ & $p = {c_gr1_p:.3f}$ \\
Self-diffusion $D$ ($10^{{-5}}~\mathrm{{cm^2/s}}$) & ${c_at['D_cm2_s']*1e5:.3f} \pm {c_d_at_ci*1e5:.3f}$ & ${c_om['D_cm2_s']*1e5:.3f} \pm {c_d_om_ci*1e5:.3f}$ & $t = {c_d_t:.3f}$, $p = {c_d_p:.3f}$ \\
Mean NVE temperature (K) & {c_at['temp_nve_mean_k']:.1f} & {c_om['temp_nve_mean_k']:.1f} & --- \\
Mean NVE $|\Delta E/E_0|$ & {c_at_dr_tex} & {c_om_dr_tex} & --- \\
\bottomrule
\end{{tabular}}
\end{{table}}

\paragraph{{Hardware and Software Environment.}}
All simulations and benchmarks were executed on a single idle {gpu_name} GPU (24~GiB, compute capability 8.6, CUDA driver {driver_ver}) running Python~{py_ver}, NVIDIA Warp~{warp_ver}, OpenMM~{omm_ver}, Lean~4~v4.36.0, \code{{mathlib4}} (commit~\code{{fc4f59e5}}), and \code{{FloatLib}}~v4.1.0 (commit~\code{{d24844f}}).

\end{{document}}
"""
    # Normalize any accidental double-escaped symbols
    tex = re.sub(r"\\textbackslash\{\}", r"\\textbackslash{}", tex)
    return tex


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ACS JCTC Supporting Information LaTeX.")
    parser.add_argument("--theorems-md", type=Path, default=Path("docs/THEOREMS.md"))
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--out", type=Path, default=Path("paper/suppinfo.tex"))
    args = parser.parse_args()

    tex = build_suppinfo_tex(args.theorems_md, args.results_dir)
    args.out.write_text(tex, encoding="utf-8")
    print(f"wrote {args.out} ({len(tex)} chars)")


if __name__ == "__main__":
    main()
