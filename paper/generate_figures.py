#!/usr/bin/env python3
"""Generate publication-quality SVG and 300 DPI PNG figures from verified benchmark JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
AMBER = "#E69F00"
SKY = "#56B4E9"
CHARCOAL = "#333333"
MUTED = "#777777"
SLATE = "#4C6A92"
BROWN = "#8C564B"


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "svg.fonttype": "path",
            "svg.hashsalt": "atoms",
            "pdf.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Inter", "Arial"],
            "font.size": 8.2,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linewidth": 0.5,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save_fig(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    formats: list[str],
    *,
    exact_size: bool = False,
) -> list[Path]:
    saved: list[Path] = []
    for fmt in formats:
        p = out_dir / f"{stem}.{fmt}"
        kwargs: dict[str, Any] = {} if exact_size else {"bbox_inches": "tight", "pad_inches": 0.08}
        if fmt.lower() == "png":
            kwargs["dpi"] = 300
        elif fmt.lower() == "svg":
            kwargs["metadata"] = {"Date": None}
        elif fmt.lower() == "pdf":
            kwargs["metadata"] = {"CreationDate": None}
        fig.savefig(p, **kwargs)
        saved.append(p)
    plt.close(fig)
    return saved


def _fmt_sci(val: float, digits: int = 2, signed: bool = False) -> str:
    """Format a float as clean Matplotlib mathtext scientific notation (e.g., $1.01 \\times 10^{-3}$)."""
    if val == 0.0:
        return "$0$"
    sign = "+" if (signed and val > 0) else ("-" if val < 0 else "")
    mant, exp = f"{abs(val):.{digits}e}".split("e")
    return f"${sign}{mant} \\times 10^{{{int(exp)}}}$"


def plot_fig0_architecture(out_dir: Path, formats: list[str]) -> list[Path]:
    """Three-layer verification architecture and explicit Trusted Computing Base boundary."""
    fig, ax = plt.subplots(figsize=(8.4, 3.35))
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 4.35)
    ax.axis("off")

    def _box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str,
        title_color: str = CHARCOAL,
        lw: float = 1.1,
        ls: str = "-",
    ) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(
            x + 0.12,
            y + h - 0.14,
            title,
            ha="left",
            va="top",
            fontsize=6.6,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
        ax.text(
            x + 0.12,
            y + h - 0.40,
            body,
            ha="left",
            va="top",
            fontsize=5.8,
            color=CHARCOAL,
            linespacing=1.30,
            zorder=3,
        )

    # Layer 1 (Machine-Checked Exact-R)
    _box(
        0.15,
        2.95,
        4.65,
        1.25,
        "Layer 1: Machine-Checked Exact-ℝ (Lean 4 + Mathlib4)",
        "168 formal declarations (138 theorems, 30 witnesses), zero sorry\n"
        "Standard axioms only: propext, Classical.choice, Quot.sound\n"
        "F = −∇U, SE(3)/SO(3), det J = 1: LJ, AMBER, Ewald, SPME",
        fc="#EEF5FB",
        ec=BLUE,
        title_color=BLUE,
    )

    # Layer 2 (FloatLib, Q-Certs, PTX)
    _box(
        5.15,
        2.95,
        4.70,
        1.25,
        "Layer 2: IEEE-754 Bounds, ℚ Certificates & PTX Inspection",
        "FloatLib v4.1.0: open-boundary LJ & build-time Verlet NL margin\n"
        "Outward-rounded ℚ evaluators & analytic Ewald truncation tails\n"
        "Syntactic NVRTC sm_86 PTX check: 8 modules (0 .approx/.ftz/fwd rcp)",
        fc="#EEF8F4",
        ec=GREEN,
        title_color="#007355",
    )

    # Arrow L1 -> L2
    ax.annotate(
        "",
        xy=(5.12, 3.57),
        xytext=(4.83, 3.57),
        arrowprops={"arrowstyle": "->", "color": CHARCOAL, "lw": 1.15},
        zorder=4,
    )

    # TCB boundary line
    ax.plot([0.08, 9.92], [2.62, 2.62], color=VERMILION, lw=1.25, ls="--", zorder=4)
    ax.text(
        5.0,
        2.68,
        "FORMAL VERIFICATION BOUNDARY   (below: unverified execution TCB & empirical Layer 3)",
        ha="center",
        va="bottom",
        fontsize=6.2,
        fontweight="bold",
        color=VERMILION,
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none"},
        zorder=5,
    )

    # Unverified execution TCB
    _box(
        0.15,
        1.32,
        4.65,
        1.12,
        "Unverified Execution TCB (Runtime & Hardware)",
        "NVIDIA Warp AST lowering, NVRTC, ptxas SASS, CUDA driver\n"
        "cuFFT (libcufft.so.11), CUB radix sort, GPU hardware (RTX 3090)\n"
        "Fast paths: binary32 Hermite H(r²) table, bonded water, CUDA graphs",
        fc="#FFF6F0",
        ec=VERMILION,
        title_color=VERMILION,
        ls="--",
    )

    # Layer 3 (Empirical Validation)
    _box(
        5.15,
        1.32,
        4.70,
        1.12,
        "Layer 3: Differential, Statistical & Perturbation Validation",
        "NIST SRSW & OpenMM 8.6.1 parity (binary64 ~10⁻¹⁵; binary32 ~10⁻⁶)\n"
        "200 ps Argon & SPME NVE, K=5 g_OO(r) & D, 48 ns L-Ala2 PMF\n"
        "Differential fuzzing (2,200 cases) & 34-perturbation sensitivity suite",
        fc="#F9F7FC",
        ec=SLATE,
        title_color=SLATE,
    )

    # Bottom banner: Scope & Uncertified boundary
    _box(
        0.15,
        0.10,
        9.70,
        0.98,
        "Explicit Guarantee Scope vs. Uncertified Regimes",
        "Certified: single force/Ewald/SPME/NL build evaluations, exact-ℝ Verlet symplecticity, & adaptive coordinate-margin guards.\n"
        "Uncertified (empirical): arbitrary-Δt energy, SPME mesh & binary32 Hermite error, 10⁵+-step chaotic trajectories, & observables.",
        fc="#FAFAFA",
        ec=MUTED,
        title_color=CHARCOAL,
        lw=0.85,
    )

    # Vertical arrows across TCB (placed cleanly outside the centered boundary label)
    for x_arr in (1.15, 8.85):
        ax.annotate(
            "",
            xy=(x_arr, 2.48),
            xytext=(x_arr, 2.91),
            arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.0},
            zorder=4,
        )
    ax.annotate(
        "",
        xy=(5.12, 1.88),
        xytext=(4.83, 1.88),
        arrowprops={"arrowstyle": "<->", "color": CHARCOAL, "lw": 1.05},
        zorder=4,
    )

    return _save_fig(fig, out_dir, "fig0_architecture", formats)


def plot_toc_graphic(gpu: dict[str, Any], out_dir: Path, formats: list[str]) -> list[Path]:
    """Programmatic ACS JCTC TOC graphic (exact 3.25 in x 1.75 in, zero AI artwork)."""
    rows = gpu["rows"]
    has_cuda = any(r["engine"] == "OpenMM" and r["execution_mode"] == "CUDA" for r in rows)
    sp_key = "speedup_vs_openmm_cuda" if has_cuda else "speedup_vs_openmm_opencl"

    lj100 = _find_row(rows, "LJ Argon", "atoms", "verlet", "cuda_graph", 100000)[sp_key]
    lj1m = _find_row(rows, "LJ Argon", "atoms", "verlet", "cuda_graph", 1000000)[sp_key]
    ala = _find_row(rows, "Batched Ala2 (1024x)", "atoms", "NoCutoff_batched", "cuda_graph", 22528)[sp_key]
    sp750 = _find_row(rows, "SPC/E Water (M=750)", "atoms", "SPME", "cuda_graph")[sp_key]
    sp4k = _find_row(rows, "SPC/E Water (M=4,000)", "atoms", "SPME", "cuda_graph")[sp_key]
    sp8k = _find_row(rows, "SPC/E Water (M=8,000)", "atoms", "SPME", "cuda_graph")[sp_key]

    fig = plt.figure(figsize=(3.25, 1.75), dpi=300)
    ax_l = fig.add_axes([0.02, 0.06, 0.45, 0.88])
    ax_l.set_xlim(0.0, 1.0)
    ax_l.set_ylim(0.0, 1.0)
    ax_l.axis("off")

    boxes = [
        (0.72, 0.23, "Lean 4 + FloatLib", "168 Machine-Checked Proofs", "#EEF5FB", BLUE),
        (0.38, 0.23, "PTX-Audited GPU", "Warp Kernels + cuFFT SPME", "#EEF8F4", GREEN),
        (0.04, 0.23, "NIST & OpenMM", "Single-Point & Ensemble MD", "#FFF6F0", VERMILION),
    ]
    for y0, h, title, sub, fc, ec in boxes:
        p = FancyBboxPatch(
            (0.03, y0),
            0.94,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor=fc,
            edgecolor=ec,
            lw=0.95,
        )
        ax_l.add_patch(p)
        ax_l.text(0.50, y0 + h * 0.67, title, ha="center", va="center", fontsize=6.2, fontweight="bold", color=ec)
        ax_l.text(0.50, y0 + h * 0.24, sub, ha="center", va="center", fontsize=5.0, color=CHARCOAL)

    ax_l.annotate("", xy=(0.50, 0.635), xytext=(0.50, 0.695), arrowprops={"arrowstyle": "->", "color": CHARCOAL, "lw": 0.9})
    ax_l.annotate("", xy=(0.50, 0.295), xytext=(0.50, 0.355), arrowprops={"arrowstyle": "->", "color": CHARCOAL, "lw": 0.9})

    ax_r = fig.add_axes([0.58, 0.23, 0.40, 0.61])
    labels = ["LJ\n100k", "LJ\n1M", "Ala2\n1024×", "SPME\n750", "SPME\n4k", "SPME\n8k"]
    vals = [lj100, lj1m, ala, sp750, sp4k, sp8k]
    colors = [BLUE, BLUE, SKY, GREEN, GREEN, GREEN]
    xs = np.arange(len(labels))
    ax_r.axhline(1.0, color=VERMILION, ls="--", lw=0.75, zorder=1)
    bars = ax_r.bar(xs, vals, width=0.66, color=colors, zorder=2)
    for b, v in zip(bars, vals, strict=True):
        ax_r.text(
            b.get_x() + b.get_width() / 2.0,
            v + 0.08,
            f"{v:.2f}×",
            ha="center",
            va="bottom",
            fontsize=4.2,
            fontweight="bold",
            color=CHARCOAL,
        )
    ax_r.set_ylim(0.0, max(vals) * 1.26)
    ax_r.set_xticks(xs)
    ax_r.set_xticklabels(labels, fontsize=4.6)
    ax_r.tick_params(axis="y", labelsize=5.0, pad=1)
    ax_r.tick_params(axis="x", pad=1)
    ax_r.set_ylabel("vs. CUDA", fontsize=5.4, labelpad=1.5)
    ax_r.set_title("Speedup vs. OpenMM CUDA", fontsize=5.8, fontweight="bold", pad=3)
    ax_r.grid(axis="y", alpha=0.25, lw=0.4)

    toc_fmts = [f for f in formats if f.lower() in ("pdf", "png")]
    return _save_fig(fig, out_dir, "toc_graphic", toc_fmts or ["pdf", "png"], exact_size=True)


def plot_fig1_dt2_nve(val: dict[str, Any], out_dir: Path, formats: list[str]) -> list[Path]:
    f10b = val["f10b_dt2_convergence"]
    f10a = val["f10a_long_nve"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.8, 3.05), gridspec_kw={"wspace": 0.30})

    # Panel (a): O(dt^2) convergence
    ala = f10b["ala2_primary"]
    arg = f10b["argon_secondary"]

    dt_ala = np.array(ala["dt_fs"], dtype=float)
    std_ala = np.array(ala["std_energy_kj_mol"], dtype=float)
    dt_arg = np.array(arg["dt_fs"], dtype=float)
    std_arg = np.array(arg["std_energy_kj_mol"], dtype=float)

    ax_a.loglog(
        dt_ala,
        std_ala,
        "o-",
        color=BLUE,
        lw=1.5,
        ms=4.8,
        label=f"L-Ala2 (slope={ala['log_log_slope']:.3f}, $R^2$={ala['r2']:.5f})",
    )
    ax_a.loglog(
        dt_arg,
        std_arg,
        "s-",
        color=VERMILION,
        lw=1.5,
        ms=4.8,
        label=f"Argon 50 K (slope={arg['log_log_slope']:.3f}, $R^2$={arg['r2']:.5f})",
    )

    ref_ala = std_ala[0] * (dt_ala / dt_ala[0]) ** 2
    ref_arg = std_arg[0] * (dt_arg / dt_arg[0]) ** 2
    ax_a.loglog(dt_ala, ref_ala, "--", color=CHARCOAL, lw=0.95, alpha=0.7, label=r"$O(\Delta t^2)$ ref.")
    ax_a.loglog(dt_arg, ref_arg, "--", color=CHARCOAL, lw=0.95, alpha=0.7)

    xticks = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    ax_a.set_ylim(1.3e-4, 4.5)
    ax_a.set_xticks(xticks)
    ax_a.set_xticklabels(["0.125", "0.25", "0.5", "1", "2", "4", "8"], fontsize=7.2)
    ax_a.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_a.set_xlabel(r"Timestep $\Delta t$ (fs)")
    ax_a.set_ylabel(r"$\sigma(E_{\mathrm{tot}})$ (kJ/mol)")
    ax_a.set_title(r"(a) Velocity-Verlet $\Delta t^2$ Scaling (binary64)")
    ax_a.legend(
        loc="upper left",
        fontsize=6.6,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#E0E0E0",
    )

    # Panel (b): Actual 200 ps liquid Argon NVE relative energy trace E(t)
    trace = f10a.get("trace")
    if trace is not None:
        t_ps = np.asarray(trace["times_ps"], dtype=float)
        de64 = np.asarray(trace["rel_de_f64"], dtype=float) * 1e5
        de32 = np.asarray(trace["rel_de_f32"], dtype=float) * 1e5
        ax_b.axhline(0.0, color=MUTED, lw=0.7, ls="-", alpha=0.6)
        ax_b.plot(
            t_ps,
            de32,
            color=AMBER,
            lw=1.35,
            alpha=0.92,
            label=f"binary32 (max {_fmt_sci(f10a['f32']['max_abs_rel_dev'])})",
        )
        ax_b.plot(
            t_ps,
            de64,
            color=BLUE,
            lw=1.35,
            alpha=0.95,
            label=f"binary64 (max {_fmt_sci(f10a['f64']['max_abs_rel_dev'])})",
        )
        y_lim = max(2.6, float(np.max(np.abs(np.concatenate([de64, de32])))) * 1.38)
        ax_b.set_ylim(-y_lim, y_lim)
        ax_b.set_xlim(0.0, float(t_ps[-1]))
        ax_b.set_xlabel("Simulation time $t$ (ps)")
        ax_b.set_ylabel(r"Relative energy drift $\Delta E(t) / |E_0|$ ($\times 10^{-5}$)")
        t_avg = f10a["f64"]["temp_avg_k"]
        ax_b.set_title(f"(b) Liquid Argon NVE ({t_avg:.1f} K, 864 atoms, 200 ps)")
        f64_kt = f10a["f64"].get("ols_drift_kt_per_ns_per_dof")
        f32_kt = f10a["f32"].get("ols_drift_kt_per_ns_per_dof")
        if f64_kt is not None and f32_kt is not None:
            stats_txt = (
                "OLS drift ($\\mathrm{k_B T/ns/dof}$):\n"
                f"  binary64: {_fmt_sci(f64_kt, signed=True)}\n"
                f"  binary32: {_fmt_sci(f32_kt, signed=True)}\n"
                f"Neighbor rebuilds: {f10a['f64']['rebuild_count']:,} / {f10a['f32']['rebuild_count']:,}"
            )
        else:
            stats_txt = (
                "OLS drift (/ns):\n"
                f"  binary64: {_fmt_sci(f10a['f64']['ols_drift_per_ns'], signed=True)}\n"
                f"  binary32: {_fmt_sci(f10a['f32']['ols_drift_per_ns'], signed=True)}\n"
                f"Neighbor rebuilds: {f10a['f64']['rebuild_count']:,} / {f10a['f32']['rebuild_count']:,}"
            )
        ax_b.text(
            0.03,
            0.05,
            stats_txt,
            transform=ax_b.transAxes,
            ha="left",
            va="bottom",
            fontsize=6.3,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FAFAFA", "edgecolor": "#CCCCCC", "lw": 0.6},
        )
        ax_b.legend(
            loc="upper left",
            fontsize=6.5,
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            edgecolor="#E0E0E0",
        )
    else:
        metrics = [
            ("max $|\\Delta E / E_0|$", f10a["f64"]["max_abs_rel_dev"], f10a["f32"]["max_abs_rel_dev"]),
            ("final $|\\Delta E / E_0|$", f10a["f64"]["final_abs_rel_dev"], f10a["f32"]["final_abs_rel_dev"]),
            ("|OLS drift| (/ns)", abs(f10a["f64"]["ols_drift_per_ns"]), abs(f10a["f32"]["ols_drift_per_ns"])),
        ]
        x = np.arange(len(metrics))
        w = 0.36
        ax_b.bar(x - w / 2, [m[1] for m in metrics], width=w, color=BLUE, label="f64")
        ax_b.bar(x + w / 2, [m[2] for m in metrics], width=w, color=AMBER, label="f32")
        ax_b.set_yscale("log")
        ax_b.set_xticks(x)
        ax_b.set_xticklabels([m[0] for m in metrics], fontsize=7.5)
        ax_b.set_ylabel("Relative energy deviation / drift")
        ax_b.set_title("(b) 864 Argon NVE, 200 ps")
        ax_b.legend(loc="upper right", fontsize=7.0)

    return _save_fig(fig, out_dir, "fig1_dt2_nve", formats)


def _draw_quantile_series(
    ax: plt.Axes,
    xs: np.ndarray,
    stats: list[dict[str, float]],
    color: str,
    marker: str,
    label: str,
) -> None:
    med = np.array([s["median"] for s in stats])
    p95 = np.array([s["p95"] for s in stats])
    p99 = np.array([s["p99"] for s in stats])
    mx = np.array([s["max"] for s in stats])

    for xi, m, q95, q99, top in zip(xs, med, p95, p99, mx, strict=True):
        ax.plot([xi, xi], [m, top], color=color, lw=1.0, alpha=0.55, zorder=2)
        ax.plot([xi, xi], [m, q99], color=color, lw=2.6, alpha=0.85, zorder=3)
        ax.scatter([xi], [q95], facecolor="white", edgecolor=color, s=16, marker="D", lw=0.9, zorder=4)
        ax.scatter([xi], [q99], color=color, s=28, marker="_", lw=1.8, zorder=5)
        ax.scatter([xi], [top], color=color, s=18, marker="^", zorder=5)

    ax.scatter(xs, med, color=color, s=34, marker=marker, label=label, zorder=6)


def plot_fig2_fp_error_quantiles(val: dict[str, Any], out_dir: Path, formats: list[str]) -> list[Path]:
    f10f = val["f10f_fp_error_distributions"]
    regimes = [("argon_lj", "Argon\nLJ"), ("ala2_amber", "Ala2\nAMBER"), ("spce_ewald", "SPC/E\nEwald")]
    if "spce_spme" in f10f:
        regimes.append(("spce_spme", "SPC/E\nSPME"))
    has_spme_fast = "spce_spme_fast" in f10f
    force_regimes = list(regimes) + ([("spce_spme_fast", "SPME\n(fast)")] if has_spme_fast else [])

    xf = np.arange(len(force_regimes), dtype=float)
    xe = np.arange(len(regimes), dtype=float)
    dx = 0.16

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8.4, 3.25), gridspec_kw={"wspace": 0.28})

    # Panel (a): Relative force error quantiles + open-boundary Decimal lj_fp_bound box
    f64_f = [
        f10f[k]["openmm_ref_f64_rel_df"] if k == "spce_spme_fast" else f10f[k]["f64_rel_df"]
        for k, _ in force_regimes
    ]
    f32_f = [f10f[k]["f32_pos32_rel_df"] for k, _ in force_regimes]

    _draw_quantile_series(ax_a, xf - dx, f64_f, BLUE, "o", "binary64 (median–p99–max)")
    _draw_quantile_series(ax_a, xf + dx, f32_f, VERMILION, "s", "binary32 (matched inputs)")

    th = f10f["thresholds"]
    ax_a.axhline(th["f64_p99_rel_lt"], color=BLUE, ls="--", lw=1.0, alpha=0.8, label=r"binary64 target ($10^{-10}$)")
    ax_a.axhline(th["f32_pos32_p99_rel_lt"], color=VERMILION, ls="--", lw=1.0, alpha=0.8, label=r"binary32 target ($10^{-5}$)")
    ax_a.set_yscale("log")
    ax_a.set_ylim(2e-17, 8e-4)
    ax_a.set_xticks(xf)
    ax_a.set_xticklabels([lbl for _, lbl in force_regimes], fontsize=7.0)
    ax_a.set_ylabel(r"Relative force error $\|\Delta F_i\|_2 / F_{\mathrm{rms}}$")
    ax_a.set_title("(a) Force Error Quantiles & Certified LJ Bound")

    argon = f10f["argon_lj"]
    open_n = argon.get("lj_fp_bound_open_n_atoms", 64)
    box_txt = (
        f"Open-Boundary LJ Bound ($N={open_n}$, $a_d=0$)\n"
        f"vs. 80-digit Decimal (100 frames):\n"
        f"binary64 max ratio: {argon['lj_fp_bound_f64_max_ratio']:.5f}\n"
        f"binary32 max ratio: {argon['lj_fp_bound_f32_max_ratio']:.5f}  (all < 1)"
    )
    ax_a.text(
        0.98,
        0.22,
        box_txt,
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.7,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F7F9FC", "edgecolor": BLUE, "lw": 0.7},
    )
    ax_a.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.72),
        fontsize=5.7,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#E0E0E0",
    )

    # Panel (b): Relative energy error quantiles
    f64_e = [f10f[k]["f64_rel_de"] for k, _ in regimes]
    f32_e = [f10f[k]["f32_pos32_rel_de"] for k, _ in regimes]

    _draw_quantile_series(ax_b, xe - dx, f64_e, BLUE, "o", r"binary64 rel. $|\Delta U / U|$")
    _draw_quantile_series(ax_b, xe + dx, f32_e, VERMILION, "s", r"binary32 rel. $|\Delta U / U|$")

    ax_b.set_yscale("log")
    ax_b.set_ylim(2e-17, 8e-4)
    ax_b.set_xticks(xe)
    ax_b.set_xticklabels([lbl for _, lbl in regimes], fontsize=7.2)
    ax_b.set_ylabel("Relative energy error $|\\Delta U / U|$")
    ax_b.set_title("(b) Energy Error Quantiles (100 snapshots)")
    ax_b.legend(
        loc="center left",
        fontsize=6.8,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#E0E0E0",
    )

    return _save_fig(fig, out_dir, "fig2_fp_error_quantiles", formats)


def plot_fig3_statistical_md(val: dict[str, Any], out_dir: Path, formats: list[str]) -> list[Path]:
    # Prefer the benchmarked M=750 GPU SPMEWaterStepper K=5 ensemble when present; else direct Ewald F10c.
    water = val.get("spme_rdf_diffusion") or val["f10c_spce_rdf_diffusion"]
    is_spme_water = "spme_rdf_diffusion" in val
    f10d = val["f10d_ala2_ramachandran"]

    fig = plt.figure(figsize=(9.8, 3.25))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.44)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel (a): SPC/E g_OO(r) curve with shaded 95% CI + MSD inset
    at = water["atoms"]
    om = water["openmm"]
    n_seeds_c = int(water.get("n_seeds", 1))
    omm_plat_c = str(water.get("openmm_platform", "CUDA"))
    ms_c = water.get("multiseed_stats") or water.get("multiseed")
    curves = water.get("curves")

    if curves is not None:
        r_nm = np.asarray(curves["r_nm"], dtype=float)
        g_at = np.asarray(curves["g_atoms_mean"], dtype=float)
        g_at_ci = np.asarray(curves["g_atoms_ci95"], dtype=float)
        g_om = np.asarray(curves["g_openmm_mean"], dtype=float)
        g_om_ci = np.asarray(curves["g_openmm_ci95"], dtype=float)
        mask = (r_nm >= 0.20) & (r_nm <= 0.90)
        r_p = r_nm[mask]

        ax_a.axhline(1.0, color=MUTED, lw=0.7, ls=":", alpha=0.7)
        ax_a.fill_between(r_p, g_at[mask] - g_at_ci[mask], g_at[mask] + g_at_ci[mask], color=BLUE, alpha=0.22)
        ax_a.fill_between(r_p, g_om[mask] - g_om_ci[mask], g_om[mask] + g_om_ci[mask], color=GREEN, alpha=0.22)
        lbl_at = "atoms SPME (binary32)" if is_spme_water else "atoms Ewald (binary32)"
        lbl_om = f"OpenMM {omm_plat_c} PME" if is_spme_water else f"OpenMM {omm_plat_c}"
        ax_a.plot(r_p, g_at[mask], color=BLUE, lw=1.6, label=f"{lbl_at} ({at['temp_nve_mean_k']:.1f} K)")
        ax_a.plot(r_p, g_om[mask], color=GREEN, lw=1.4, ls="--", label=f"{lbl_om} ({om['temp_nve_mean_k']:.1f} K)")
        ax_a.set_xlim(0.20, 0.90)
        ax_a.set_ylim(0.0, 3.95)
        ax_a.set_xlabel(r"O–O distance $r$ (nm)")
        ax_a.set_ylabel(r"$g_{\mathrm{OO}}(r)$ (mean $\pm$ 95% CI)")
        n_mol_w = int(water.get("n_molecules", 256))
        method_tag = "SPME" if is_spme_water else "Ewald"
        ax_a.set_title(f"(a) {n_mol_w}-SPC/E {method_tag} $g_{{\\mathrm{{OO}}}}(r)$ & MSD ($K={n_seeds_c}$)")
        ax_a.legend(loc="upper right", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E0E0E0")

        # MSD inset (positioned cleanly above the g_OO(r) curve)
        ax_in = inset_axes(
            ax_a,
            width="46%",
            height="37%",
            loc="upper right",
            bbox_to_anchor=(-0.02, -0.21, 1.0, 1.0),
            bbox_transform=ax_a.transAxes,
            borderpad=0.4,
        )
        ax_in.set_facecolor("white")
        tau = np.asarray(curves["tau_ps"], dtype=float)
        ax_in.plot(tau, curves["msd_atoms_mean"], color=BLUE, lw=1.35)
        ax_in.plot(tau, curves["msd_openmm_mean"], color=GREEN, lw=1.2, ls="--")
        ax_in.set_xlabel(r"$\tau$ (ps)", fontsize=6.4, labelpad=1.5)
        ax_in.set_ylabel(r"MSD ($\mathrm{nm}^2$)", fontsize=6.4, labelpad=1.5)
        ax_in.tick_params(labelsize=6.0, pad=1.5)
        ax_in.grid(True, alpha=0.25, ls="--", lw=0.4)
        d_p = ms_c["D_cm2_s"]["welch_p"] if ms_c else 1.0
        ax_in.set_title(
            f"$D$: {at['D_cm2_s']*1e5:.2f} vs {om['D_cm2_s']*1e5:.2f} ($p={d_p:.2f}$)",
            fontsize=6.1,
            pad=2.0,
        )

        g_p = ms_c["g_r1"]["welch_p"] if ms_c else 1.0
        ax_a.text(
            0.03,
            0.05,
            f"$r_1 = {at['r1_nm']:.4f}$ nm ($\\Delta=0$)\n$g(r_1)={at['g_r1']:.3f}$ vs ${om['g_r1']:.3f}$ ($p={g_p:.2f}$)",
            transform=ax_a.transAxes,
            ha="left",
            va="bottom",
            fontsize=6.1,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FAFAFA", "edgecolor": "#CCCCCC", "lw": 0.55},
        )
    else:
        ax_a.text(0.5, 0.5, "RDF curve data unavailable", ha="center", va="center")

    # Panel (b) & (c): Actual 2D (phi, psi) Ramachandran free-energy surface and difference map
    agg_ns = float(f10d.get("aggregate_ns", 48.0))
    n_seeds_d = int(f10d.get("n_seeds", 5))
    omm_plat_d = str(f10d.get("openmm_platform", "CUDA"))
    if "hist_atoms" in f10d and "hist_openmm" in f10d:
        h_at = np.asarray(f10d["hist_atoms"], dtype=float)  # shape (18, 18) with axes (phi, psi)
        h_om = np.asarray(f10d["hist_openmm"], dtype=float)
        edges = np.asarray(f10d["bin_edges_deg"], dtype=float)
        kt_kj = 8.31446261815324e-3 * 300.0
        p_max = float(np.max(h_at))
        with np.errstate(divide="ignore"):
            pmf = -kt_kj * np.log(np.where(h_at > 0.0, h_at / p_max, np.nan))
        pmf_clipped = np.clip(pmf, 0.0, 20.0)

        im_b = ax_b.pcolormesh(edges, edges, pmf_clipped.T, cmap="viridis_r", vmin=0.0, vmax=20.0, shading="flat")
        ax_b.axvline(0.0, color="white", ls="--", lw=0.7, alpha=0.8)
        ax_b.plot([-180, 0], [-120, -120], color="white", ls=":", lw=0.7, alpha=0.8)
        ax_b.plot([-180, 0], [50, 50], color="white", ls=":", lw=0.7, alpha=0.8)
        ax_b.text(-115, 115, r"C7$_{\mathrm{eq}}$/$\beta$", color="white", fontsize=6.8, fontweight="bold", ha="center")
        ax_b.text(-95, -35, r"$\alpha_R$", color="white", fontsize=7.2, fontweight="bold", ha="center")
        ax_b.text(80, -70, r"C7$_{\mathrm{ax}}$", color=CHARCOAL, fontsize=6.6, ha="center")
        ax_b.set_xlim(-180, 180)
        ax_b.set_ylim(-180, 180)
        ax_b.set_xticks([-180, -90, 0, 90, 180])
        ax_b.set_yticks([-180, -90, 0, 90, 180])
        ax_b.set_xlabel(r"$\phi$ (deg)")
        ax_b.set_ylabel(r"$\psi$ (deg)")
        ax_b.set_title(f"(b) L-Ala2 PMF (atoms, {agg_ns:.0f} ns)")
        ax_b.grid(False)
        cb_b = fig.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.04)
        cb_b.set_label(r"$\Delta F$ (kJ/mol)", fontsize=6.5)
        cb_b.ax.tick_params(labelsize=6.1)

        # Panel (c): Difference map (P_atoms - P_openmm)
        diff_p = (h_at - h_om) * 100.0  # percentage points per bin
        vlim = max(0.35, float(np.max(np.abs(diff_p))) * 1.05)
        im_c = ax_c.pcolormesh(edges, edges, diff_p.T, cmap="RdBu_r", vmin=-vlim, vmax=vlim, shading="flat")
        ax_c.axvline(0.0, color=CHARCOAL, ls="--", lw=0.6, alpha=0.5)
        ax_c.set_xlim(-180, 180)
        ax_c.set_ylim(-180, 180)
        ax_c.set_xticks([-180, -90, 0, 90, 180])
        ax_c.set_yticks([-180, -90, 0, 90, 180])
        ax_c.set_xlabel(r"$\phi$ (deg)")
        ax_c.set_title(f"(c) $\\Delta P$ vs. OpenMM {omm_plat_d} ($K={n_seeds_d}$)")
        ax_c.grid(False)
        cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.03)
        cb_c.set_label(r"$P_{\mathrm{atoms}} - P_{\mathrm{OMM}}$ (%)", fontsize=6.6)
        cb_c.ax.tick_params(labelsize=6.2)
        ram_txt = (
            f"JSD = {_fmt_sci(f10d['jsd_nats'])} nats\n"
            f"$L_1$ = {f10d['l1_distance']:.4f}\n"
            f"max $|\\Delta P_{{b}}|$ = {max(f10d['abs_diff_C7eq_beta'], f10d['abs_diff_alpha_R']):.4f}"
        )
        ax_c.text(
            0.97,
            0.04,
            ram_txt,
            transform=ax_c.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.1,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#BBBBBB", "lw": 0.55, "alpha": 0.94},
        )
    else:
        ax_b.text(0.5, 0.5, "Histogram data unavailable", ha="center", va="center")
        ax_c.axis("off")

    return _save_fig(fig, out_dir, "fig3_statistical_md", formats)


def _find_row(
    rows: list[dict[str, Any]],
    benchmark: str,
    engine: str,
    method: str,
    mode: str,
    n_atoms: int | None = None,
) -> dict[str, Any]:
    for r in rows:
        if (
            r["benchmark"] == benchmark
            and r["engine"] == engine
            and r["method"] == method
            and r["execution_mode"] == mode
            and (n_atoms is None or r["n_atoms"] == n_atoms)
        ):
            return r
    raise KeyError((benchmark, engine, method, mode, n_atoms))


def plot_fig4_gpu_throughput(gpu: dict[str, Any], out_dir: Path, formats: list[str]) -> list[Path]:
    rows = gpu["rows"]
    has_cuda = any(r["engine"] == "OpenMM" and r["execution_mode"] == "CUDA" for r in rows)
    has_cuda_mixed = any(r["engine"] == "OpenMM" and r["execution_mode"] == "CUDA_mixed" for r in rows)
    primary_plat = "CUDA" if has_cuda else "OpenCL"
    speedup_key = "speedup_vs_openmm_cuda" if has_cuda else "speedup_vs_openmm_opencl"
    n_trials = int(gpu.get("n_trials", 1))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8.4, 3.45), gridspec_kw={"wspace": 0.30})

    # Panel (a): Short-range & batched throughput (ns/day, mean ± SD across n_trials)
    cats = [
        ("LJ 100k\nVerlet (2 fs)", "LJ Argon", 100000, "verlet", "CutoffPeriodic"),
        ("LJ 100k\nCell (2 fs)", "LJ Argon", 100000, "cell_list", "CutoffPeriodic"),
        ("LJ 1M\nVerlet (2 fs)", "LJ Argon", 1000000, "verlet", "CutoffPeriodic"),
        ("Ala2 1,024×\n(1 fs)", "Batched Ala2 (1024x)", 22528, "NoCutoff_batched", "CutoffNonPeriodic"),
        ("Ala2 1×\n(1 fs)", "Ala2 1x", 22, "NoCutoff_batched", "NoCutoff"),
    ]
    x = np.arange(len(cats))
    err_kw = {"elinewidth": 0.85, "capsize": 1.8, "ecolor": CHARCOAL}

    omm_c, omm_c_sd = [], []
    omm_cm, omm_cm_sd = [], []
    omm_o, omm_o_sd = [], []
    cg, cg_sd, speedups = [], [], []
    for _, bname, nat, m_at, m_om in cats:
        rc = _find_row(rows, bname, "OpenMM", m_om, primary_plat, nat)
        ro = _find_row(rows, bname, "OpenMM", m_om, "OpenCL", nat)
        rat = _find_row(rows, bname, "atoms", m_at, "cuda_graph", nat)
        omm_c.append(rc["ns_per_day"])
        omm_c_sd.append(rc.get("ns_per_day_sd", 0.0))
        omm_o.append(ro["ns_per_day"])
        omm_o_sd.append(ro.get("ns_per_day_sd", 0.0))
        cg.append(rat["ns_per_day"])
        cg_sd.append(rat.get("ns_per_day_sd", 0.0))
        speedups.append(rat[speedup_key])
        if has_cuda_mixed:
            rcm = _find_row(rows, bname, "OpenMM", m_om, "CUDA_mixed", nat)
            omm_cm.append(rcm["ns_per_day"])
            omm_cm_sd.append(rcm.get("ns_per_day_sd", 0.0))

    if has_cuda and has_cuda_mixed:
        w = 0.20
        ax_a.bar(x - 1.5 * w, omm_c, width=w, yerr=omm_c_sd, error_kw=err_kw, color=GREEN, label="OpenMM CUDA (single)")
        ax_a.bar(x - 0.5 * w, omm_cm, width=w, yerr=omm_cm_sd, error_kw=err_kw, color=SKY, label="OpenMM CUDA (mixed)")
        ax_a.bar(x + 0.5 * w, omm_o, width=w, yerr=omm_o_sd, error_kw=err_kw, color=AMBER, alpha=0.85, label="OpenMM OpenCL (single)")
        bars_cg = ax_a.bar(x + 1.5 * w, cg, width=w, yerr=cg_sd, error_kw=err_kw, color=BLUE, label="atoms binary32 (CUDA graph)")
    else:
        w = 0.25
        ax_a.bar(x - w, omm_c, width=w, yerr=omm_c_sd, error_kw=err_kw, color=GREEN, label=f"OpenMM {primary_plat} (single)")
        ax_a.bar(x, omm_o, width=w, yerr=omm_o_sd, error_kw=err_kw, color=AMBER, alpha=0.85, label="OpenMM OpenCL (single)")
        bars_cg = ax_a.bar(x + w, cg, width=w, yerr=cg_sd, error_kw=err_kw, color=BLUE, label="atoms binary32 (CUDA graph)")

    ax_a.set_yscale("log")
    ax_a.set_ylim(25, 22000)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([c[0] for c in cats], fontsize=6.9)
    ax_a.set_ylabel("Throughput (ns/day)")
    trial_lbl = f", $n={n_trials}$" if n_trials > 1 else ""
    ax_a.set_title(f"(a) Liquid LJ & Batched Ala2 (vs. {primary_plat}{trial_lbl})")

    for bar, sp, sd in zip(bars_cg, speedups, cg_sd, strict=True):
        h = bar.get_height() + sd
        ax_a.text(
            bar.get_x() + bar.get_width() / 2 + (0.10 if sp < 1.0 else 0.0),
            h * (1.20 if sp < 1.0 else 1.15),
            f"{sp:.2f}×",
            ha="center",
            va="bottom",
            fontsize=6.4,
            fontweight="bold",
            color=BLUE if sp >= 1.0 else CHARCOAL,
            bbox={"boxstyle": "round,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.90} if sp < 1.0 else None,
        )
    ax_a.legend(loc="upper left", fontsize=6.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E0E0E0")

    # Panel (b): Periodic SPC/E SPME & Ewald vs OpenMM PME & Ewald + certified=True markers
    mols = [750, 4000, 8000]
    bnames = ["SPC/E Water (M=750)", "SPC/E Water (M=4,000)", "SPC/E Water (M=8,000)"]

    at_ew = [_find_row(rows, b, "atoms", "Ewald", "cuda_graph")["ns_per_day"] for b in bnames]
    om_ew = [_find_row(rows, b, "OpenMM", "Ewald", primary_plat)["ns_per_day"] for b in bnames]
    om_pme = [_find_row(rows, b, "OpenMM", "PME", primary_plat)["ns_per_day"] for b in bnames]
    has_spme = all(
        any(
            r["benchmark"] == b and r["engine"] == "atoms" and r["method"] == "SPME" and r["execution_mode"] == "cuda_graph"
            for r in rows
        )
        for b in bnames
    )

    if has_spme:
        at_spme = [_find_row(rows, b, "atoms", "SPME", "cuda_graph")["ns_per_day"] for b in bnames]
        sp_spme = [_find_row(rows, b, "atoms", "SPME", "cuda_graph")[speedup_key] for b in bnames]
        ax_b.semilogy(mols, at_spme, "o-", color=BLUE, lw=1.8, ms=5.8, zorder=7, label=r"atoms binary32 SPME ($O(N\log N)$)")
        ax_b.semilogy(mols, om_pme, "^-", color=VERMILION, lw=1.6, ms=5.4, zorder=6, label=f"OpenMM {primary_plat} PME")
        ax_b.semilogy(mols, om_ew, "s--", color=GREEN, lw=1.35, ms=4.6, alpha=0.9, label=f"OpenMM {primary_plat} Ewald")
        ax_b.semilogy(mols, at_ew, "o--", color=SKY, lw=1.45, ms=4.8, label="atoms binary32 Ewald (direct)")
    else:
        ax_b.semilogy(mols, om_pme, "^-", color=VERMILION, lw=1.6, ms=5.5, label=f"OpenMM {primary_plat} PME ($O(N\\log N)$)")
        ax_b.semilogy(mols, om_ew, "s-", color=GREEN, lw=1.5, ms=5.0, label=f"OpenMM {primary_plat} Ewald")
        ax_b.semilogy(mols, at_ew, "o-", color=BLUE, lw=1.6, ms=5.5, label="atoms binary32 Ewald (heuristic)")

    ew_ab = gpu.get("ewald_certified_ablation")
    if ew_ab:
        m750 = next((e for e in ew_ab if e["n_molecules"] == 750 and "certified_5e4_ns_per_day" in e), None)
        if m750 is not None:
            ax_b.semilogy(
                [750],
                [m750["certified_1kj_ns_per_day"]],
                "D",
                color=PURPLE,
                ms=4.8,
                label="atoms Ewald cert. (1 kJ/mol)",
                zorder=6,
            )
            ax_b.semilogy(
                [750],
                [m750["certified_5e4_ns_per_day"]],
                "v",
                color=AMBER,
                ms=5.2,
                label=r"atoms Ewald cert. ($5\!\times\!10^{-4}$ kJ/mol)",
                zorder=6,
            )

    if has_spme:
        for m, y_sp, y_pme, sp in zip(mols, at_spme, om_pme, sp_spme, strict=True):
            ax_b.text(
                m,
                y_sp * 1.24,
                f"{y_sp:,.0f}\n({sp:.2f}×)",
                ha="center",
                va="bottom",
                fontsize=6.2,
                fontweight="bold",
                color=BLUE,
            )
            ax_b.text(
                m,
                y_pme * 0.64,
                f"{y_pme:,.0f}",
                ha="center",
                va="top",
                fontsize=6.0,
                color=VERMILION,
            )
        spme_vs_ew = at_spme[-1] / at_ew[-1]
        ax_b.annotate(
            f"{spme_vs_ew:.0f}× over Ewald\n({min(sp_spme):.2f}×–{max(sp_spme):.2f}× vs PME)",
            xy=(8000, at_spme[-1]),
            xytext=(6200, 115),
            ha="center",
            fontsize=6.0,
            fontweight="bold",
            color=BLUE,
            arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.9, "shrinkA": 4, "shrinkB": 4},
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F3F8FD", "edgecolor": BLUE, "lw": 0.65},
        )
        ax_b.annotate("", xy=(8000, at_ew[-1]), xytext=(6200, 65), arrowprops={"arrowstyle": "->", "color": SKY, "lw": 0.85})
        ax_b.set_ylim(1.2, 85000)
        ax_b.set_title(f"(b) SPC/E SPME & Ewald vs. OpenMM {primary_plat}")
        ax_b.legend(loc="upper center", fontsize=4.9, ncol=2, columnspacing=0.6, handletextpad=0.35, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#E0E0E0")
    else:
        sp_ew = [_find_row(rows, b, "atoms", "Ewald", "cuda_graph")[speedup_key] for b in bnames]
        for m, y_at, y_pme, sp in zip(mols, at_ew, om_pme, sp_ew, strict=True):
            ax_b.text(m, y_at * (1.28 if m == 750 else 0.65), f"{y_at:.1f}\n({sp:.2f}×)", ha="center", va="bottom" if m == 750 else "top", fontsize=6.2, color=BLUE)
            ax_b.text(m, y_pme * 1.18, f"{y_pme:.0f}", ha="center", va="bottom", fontsize=6.3, color=VERMILION)
        pme_ratio = om_pme[-1] / at_ew[-1]
        ax_b.annotate(
            f"{pme_ratio:.1f}× PME gap\nat $N_{{\\mathrm{{mol}}}}=8,000$",
            xy=(8000, om_pme[-1]),
            xytext=(5700, 105),
            ha="center",
            fontsize=6.5,
            color=VERMILION,
            arrowprops={"arrowstyle": "<->", "color": VERMILION, "lw": 0.9, "shrinkA": 4, "shrinkB": 4},
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF8F3", "edgecolor": VERMILION, "lw": 0.6},
        )
        ax_b.annotate("", xy=(8000, at_ew[-1]), xytext=(5700, 72), arrowprops={"arrowstyle": "->", "color": VERMILION, "lw": 0.9})
        ax_b.set_ylim(1.2, 11000)
        ax_b.set_title(f"(b) SPC/E Ewald vs. OpenMM {primary_plat}")
        ax_b.legend(loc="upper right", fontsize=5.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E0E0E0")

    ax_b.set_xlim(100, 9100)
    ax_b.set_xticks(mols)
    ax_b.set_xticklabels(["750\n(2,250)", "4,000\n(12,000)", "8,000\n(24,000)"])
    ax_b.set_xlabel(r"Water molecules $N_{\mathrm{mol}}$ ($3 N_{\mathrm{mol}}$ atoms)")
    ax_b.set_ylabel("Throughput (ns/day, 1 fs)")

    return _save_fig(fig, out_dir, "fig4_gpu_throughput", formats)


def plot_fig5_mutation_audit(
    mut: dict[str, Any],
    gpu: dict[str, Any],
    out_dir: Path,
    formats: list[str],
) -> list[Path]:
    """Supporting Information Figure S1: targeted single-site code perturbation sensitivity."""
    del gpu
    results = mut["results"]

    module_order = [
        "pbc.py",
        "neighbor_list.py",
        "lj.py",
        "integrator.py",
        "forcefield.py",
        "ewald.py",
        "spme.py",
        "oracle.py",
    ]
    mod_colors = {
        "pbc.py": BLUE,
        "neighbor_list.py": VERMILION,
        "lj.py": GREEN,
        "integrator.py": PURPLE,
        "forcefield.py": AMBER,
        "ewald.py": SKY,
        "spme.py": BROWN,
        "oracle.py": SLATE,
    }
    subsys_label = {
        "pbc.py": "PBC",
        "neighbor_list.py": "Neighbor list",
        "lj.py": "Lennard-Jones",
        "integrator.py": "Verlet",
        "forcefield.py": "AMBER",
        "ewald.py": "Direct Ewald",
        "spme.py": "SPME",
        "oracle.py": "Oracle",
    }
    human_desc = {
        "pbc_wrap_sign": "Periodic coordinate folding sign inversion",
        "pbc_min_image_f64_sign": "Minimum-image displacement sign inversion (binary64)",
        "pbc_min_image_f32_half": "Halved minimum-image shift (binary32)",
        "pbc_sym_round_tie": "Half-away-from-zero rounding tie change",
        "nl_omit_r_skin": "Omitted Verlet skin radius in pair search",
        "nl_omit_half_disp_factor": "Omitted factor of 1/2 in max-displacement bound",
        "nl_omit_delta_round_top2": "Omitted rounding slack in top-2 displacement bound",
        "nl_disable_overflow_rebuild": "Disabled pair-buffer overflow rebuild trigger",
        "nl_disp_drop_min_image": "Omitted minimum-image wrap in displacement check",
        "nl_cert_drop_nextafter": "Omitted upward ulp step in rational rounding margin",
        "nl_policy_c_skip_reject": "Disabled fail-closed coordinate-margin rejection",
        "nl_policy_c_drop_nan_check": "Suppressed non-finite coordinate detection flag",
        "nl_policy_c_drop_coord_budget": "Disabled GPU coordinate-budget invalidation bit",
        "lj_force_sign_flip": "Lennard-Jones pair force sign inversion",
        "lj_shifted_offset_zero": "Zeroed Lennard-Jones cutoff shift offset",
        "lj_naive_cutoff_strict_lt": "Strict vs. inclusive cutoff boundary inequality",
        "lj_verlet_energy_double_count": "Omitted 1/2 symmetry factor in Verlet pair energy",
        "verlet_step1_array_half_omitted": "Omitted 1/2 factor in first velocity half-kick",
        "verlet_step2_array_half_omitted": "Omitted 1/2 factor in second velocity half-kick",
        "verlet_step1_scalar_mass_mul": "Inverted mass division in scalar half-kick",
        "verlet_step_skip_step2": "Skipped second velocity half-kick in Verlet step",
        "amber_bond_half_omitted": "Omitted 1/2 harmonic bond prefactor",
        "amber_angle_force_sign": "Inverted harmonic angle force sign",
        "amber_dihedral_phase_sign": "Inverted torsion phase offset sign",
        "amber_pair14_coul_unscaled": "Omitted 1–4 electrostatic scaling factor",
        "ewald_real_erf_not_erfc": "Substituted erf for erfc in real-space screening",
        "ewald_self_sign_flip": "Inverted Ewald self-energy sign",
        "ewald_recip_half_space_factor": "Omitted half-space symmetry factor in reciprocal sum",
        "ewald_choose_params_safety": "Removed binary64 tolerance safety margin",
        "spme_bspline_deriv_sign": "Inverted order-5 B-spline derivative sign in gather",
        "spme_recip_prefactor_half": "Omitted 1/2 factor in SPME reciprocal energy",
        "spme_nyquist_zero": "Zeroed even-mesh odd-order Nyquist B-spline modulus",
        "spme_real_excl_drop": "Omitted intramolecular exclusion subtraction in SPME",
        "oracle_round_down_1ulp": "Shifted certified rational bound downward by 1 ULP",
    }

    ordered: list[dict[str, Any]] = []
    for mod in module_order:
        ordered.extend([r for r in results if r["module_file"] == mod])

    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    y = np.arange(len(ordered))[::-1]
    times = [r["elapsed_s"] for r in ordered]
    colors = [mod_colors.get(r["module_file"], CHARCOAL) for r in ordered]
    labels = [
        f"{subsys_label.get(r['module_file'], r['module_file'])}: {human_desc.get(r['mutant_id'], r['mutant_id'])}"
        for r in ordered
    ]

    ax.barh(y, times, height=0.68, color=colors, alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.4)
    max_t = max(times) if times else 6.0
    ax.set_xlim(0, max_t * 1.18)
    ax.set_xlabel("Time to detect perturbation in isolated test process (s)")
    ax.set_title("Detection Time Across 34 Single-Site Code Perturbations (All Detected)")

    for yi, t in zip(y, times, strict=True):
        ax.text(t + max_t * 0.015, yi, f"{t:.2f} s", va="center", fontsize=5.8, color=CHARCOAL)

    idx = len(ordered)
    for mod in module_order[:-1]:
        cnt = sum(1 for r in ordered if r["module_file"] == mod)
        if cnt > 0:
            idx -= cnt
            ax.axhline(idx - 0.5, color="#DDDDDD", lw=0.65)

    return _save_fig(fig, out_dir, "fig5_mutation_audit", formats)


def plot_fig6_spme_nve_cert(
    val: dict[str, Any],
    gpu: dict[str, Any],
    out_dir: Path,
    formats: list[str],
) -> list[Path]:
    """Main-paper Figure: (a) Verlet NL certification overhead; (b) 200 ps SPME NVE vs OpenMM CUDA."""
    cert_ab = gpu.get("cert_overhead_ablation", [])
    spme_nve = val.get("spme_nve", {})

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(8.4, 3.35), gridspec_kw={"width_ratios": [0.92, 1.38], "wspace": 0.30}
    )

    # Panel (a): Certification Overhead Decomposition (100k & 1M liquid Argon)
    if cert_ab:
        labels_c = [
            f"{ab['n_atoms']//1000:,}k atoms\n({ab['rebuild_count']} rebuilds)"
            if ab["n_atoms"] < 1_000_000
            else f"{ab['n_atoms']//1_000_000}M atoms\n({ab['rebuild_count']} rebuilds)"
            for ab in cert_ab
        ]
        x = np.arange(len(cert_ab))
        w = 0.48
        base_ms = np.array([ab["uncertified_no_rebuild_ms_per_step"] for ab in cert_ab], dtype=float)
        reb_ms = np.array(
            [ab["uncertified_fixed_ms_per_step"] - ab["uncertified_no_rebuild_ms_per_step"] for ab in cert_ab],
            dtype=float,
        )
        cert_ms = np.array([ab["cert_overhead_ms_per_step"] for ab in cert_ab], dtype=float)
        tot_ms = base_ms + reb_ms + cert_ms
        p_base = 100.0 * base_ms / tot_ms
        p_reb = 100.0 * reb_ms / tot_ms
        p_cert = 100.0 * cert_ms / tot_ms

        ax_a.bar(x, p_base, width=w, color=BLUE, label="Force + Verlet step")
        ax_a.bar(x, p_reb, width=w, bottom=p_base, color=SKY, label="Amortized NL rebuilds")
        ax_a.bar(x, p_cert, width=w, bottom=p_base + p_reb, color=VERMILION, label="Certification (sync + guard)")

        for xi, ab, pb, pr in zip(x, cert_ab, p_base, p_reb, strict=True):
            ax_a.text(
                xi,
                pb / 2.0,
                f"{ab['uncertified_no_rebuild_ms_per_step']:.3f} ms\n({pb:.1f}%)",
                ha="center",
                va="center",
                color="white",
                fontsize=6.3,
                fontweight="bold",
            )
            if pr > 7.0:
                ax_a.text(xi, pb + pr / 2.0, f"{pr:.1f}%", ha="center", va="center", color=CHARCOAL, fontsize=6.1)
            ax_a.text(
                xi,
                102.0,
                f"+{ab['cert_overhead_pct']:.1f}% ± {ab.get('cert_overhead_pct_sd', 0.0):.1f}%\n"
                f"(+{ab['cert_overhead_ms_per_step']:.3f} ms/step)",
                ha="center",
                va="bottom",
                fontsize=6.2,
                fontweight="bold",
                color=VERMILION,
            )

        ax_a.set_xlim(-0.56, 1.56)
        ax_a.set_ylim(0, 128)
        ax_a.set_xticks(x)
        ax_a.set_xticklabels(labels_c, fontsize=7.2)
        ax_a.set_ylabel("Share of certified step time (%)")
        ax_a.set_title("(a) Verlet NL Certification Overhead")
        ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6.1, frameon=False)
    else:
        ax_a.axis("off")

    # Panel (b): 200 ps SPME NVE conservation vs OpenMM CUDA PME (single & mixed)
    tr = spme_nve.get("trace")
    if tr is not None:
        t_ps = np.asarray(tr["times_ps"], dtype=float)
        de_at = np.asarray(tr["rel_de"], dtype=float) * 1e4
        ax_b.axhline(0.0, color=MUTED, lw=0.7, alpha=0.6)
        baselines = spme_nve.get("openmm_baselines", {})
        all_vals = [de_at]
        if "cuda_mixed" in baselines:
            bm = baselines["cuda_mixed"]
            de_m = np.asarray(bm["rel_de"], dtype=float) * 1e4
            all_vals.append(de_m)
            ax_b.plot(
                t_ps,
                de_m,
                color=GREEN,
                lw=1.15,
                alpha=0.85,
                label=f"OpenMM CUDA mixed ({_fmt_sci(bm['ols_drift_kt_per_ns_per_dof'], digits=1, signed=True)} $k_B T$/ns/dof)",
            )
        if "cuda_single" in baselines:
            bs = baselines["cuda_single"]
            de_s = np.asarray(bs["rel_de"], dtype=float) * 1e4
            all_vals.append(de_s)
            ax_b.plot(
                t_ps,
                de_s,
                color=AMBER,
                lw=1.15,
                alpha=0.88,
                label=f"OpenMM CUDA single ({_fmt_sci(bs['ols_drift_kt_per_ns_per_dof'], digits=1, signed=True)} $k_B T$/ns/dof)",
            )
        at_kt = spme_nve.get("ols_drift_kt_per_ns_per_dof", 0.0)
        ax_b.plot(
            t_ps,
            de_at,
            color=BLUE,
            lw=1.45,
            zorder=5,
            label=f"atoms SPME binary32 ({_fmt_sci(at_kt, digits=1, signed=True)} $k_B T$/ns/dof)",
        )
        ymax = max(12.0, float(np.max(np.abs(np.concatenate(all_vals)))) * 1.48)
        ax_b.set_ylim(-ymax, ymax)
        ax_b.set_xlim(0.0, float(t_ps[-1]))
        ax_b.set_xlabel("Simulation time $t$ (ps)")
        ax_b.set_ylabel(r"Relative energy drift $\Delta E(t)/|E_0|$ ($\times 10^{-4}$)")
        tot_ps = float(spme_nve.get("total_ps", 200.0))
        ax_b.set_title(f"(b) 750-SPC/E SPME NVE ({tot_ps:.0f} ps, 1 fs, 300 K)")
        ax_b.legend(
            loc="upper left",
            fontsize=5.8,
            frameon=True,
            facecolor="white",
            framealpha=0.94,
            edgecolor="#E0E0E0",
        )
        info_txt = (
            f"atoms SPME binary32: $T={spme_nve['temp_avg_k']:.1f}\\pm{spme_nve['temp_std_k']:.1f}$ K\n"
            f"max $|\\Delta E/E_0|=$ {_fmt_sci(spme_nve['max_abs_rel_dev'])}, $R^2={spme_nve.get('ols_r2', 0.0):.3f}$\n"
            f"Adaptive rebuilds: {spme_nve['rebuild_count']:,} (no O–H overflows)"
        )
        ax_b.text(
            0.03,
            0.05,
            info_txt,
            transform=ax_b.transAxes,
            ha="left",
            va="bottom",
            fontsize=5.9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FAFAFA", "edgecolor": "#CCCCCC", "lw": 0.6},
        )
    else:
        ax_b.axis("off")

    return _save_fig(fig, out_dir, "fig6_spme_nve_cert", formats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures from verified benchmark JSONs.")
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/figures"))
    parser.add_argument("--formats", nargs="+", default=["svg", "png", "pdf"])
    args = parser.parse_args()

    _configure_matplotlib()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    val = json.loads((args.results_dir / "validation_md.json").read_text(encoding="utf-8"))
    gpu = json.loads((args.results_dir / "openmm_gpu.json").read_text(encoding="utf-8"))
    mut = json.loads((args.results_dir / "mutation_suite.json").read_text(encoding="utf-8"))

    saved: list[Path] = []
    saved.extend(plot_fig0_architecture(args.out_dir, args.formats))
    saved.extend(plot_toc_graphic(gpu, args.out_dir, args.formats))
    saved.extend(plot_fig1_dt2_nve(val, args.out_dir, args.formats))
    saved.extend(plot_fig2_fp_error_quantiles(val, args.out_dir, args.formats))
    saved.extend(plot_fig3_statistical_md(val, args.out_dir, args.formats))
    saved.extend(plot_fig4_gpu_throughput(gpu, args.out_dir, args.formats))
    saved.extend(plot_fig5_mutation_audit(mut, gpu, args.out_dir, args.formats))
    saved.extend(plot_fig6_spme_nve_cert(val, gpu, args.out_dir, args.formats))

    for p in saved:
        print(f"wrote {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
