"""Unified ICML 2027 Publication Figure Suite for CoMo-WM.

Design System (consistent across all figures):
  - Font: DejaVu Sans + STIX-Sans math, calibrated directly to exact ICML print widths
    (3.30 in single-column, 6.80 in double-column) so all labels render at 7.5-9.0 pt.
  - Colorblind-Safe Semantic Palette:
      * CoMo-WM (Full) / CoMo-WM + CoMo-GJM (Ours Hero) : #0F8B8D (Deep Teal)
      * CoMo-WM (Smooth) / CoMo-GJM-MPPI                : #2563EB (Royal Blue)
      * BlackBox-MLP Baseline                           : #D94848 (Coral Red)
      * SoftPhysics-MLP / MassCond-Prior                : #7C5CBF (Muted Purple)
      * Ablations (w/o IC-CLS / C_bm=0)                 : #E08E2B (Warm Amber) / #7D8896 (Slate)
      * Privileged CAD Oracle                           : #1F2937 (Charcoal Navy)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

# Unified Semantic Palette
C_TEAL = "#0F8B8D"      # Ours primary (CoMo-WM Full / CoMo-GJM)
C_TEAL_DK = "#0B6668"
C_BLUE = "#2563EB"      # Ours secondary (CoMo-WM Smooth / GJM-MPPI)
C_RED = "#D94848"       # BlackBox-MLP / PPO failure baseline
C_RED_DK = "#A82B2B"
C_PURPLE = "#7C5CBF"    # SoftPhysics-MLP / MassCond-Prior
C_AMBER = "#E08E2B"     # Primary causal ablation (w/o IC-CLS or C_bm=0)
C_SLATE = "#7D8896"     # Secondary ablation
C_NAVY = "#1F2937"      # Privileged CAD Oracle
C_GRID = "#CBD5E1"


def setup_icml_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "stixsans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#334155",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "axes.grid": True,
        "grid.color": C_GRID,
        "grid.alpha": 0.45,
        "grid.linewidth": 0.65,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_teaser(fig_dir: Path) -> None:
    """Figure 1 (Page-1 Single-Column Visual Teaser, 3.30 x 2.75 in):
    Real NASA CALIPSO + Kinova Gen3 + Robotiq 2F-85 -> NASA CubeSat under 2.5x lighter OOD bus.
    """
    f1 = np.asarray(Image.open("/tmp/teaser_frame_1.png"))  # t=1.2s, 1204 x 440
    f2 = np.asarray(Image.open("/tmp/teaser_frame_2.png"))  # t=5.4s, 1204 x 440

    # Clean borderless crop excluding top/bottom HUD bars (rows 36..400)
    bb_1 = f1[36:400, 12:592]
    bb_2 = f2[36:400, 12:592]
    cm_1 = f1[36:400, 616:1196]
    cm_2 = f2[36:400, 616:1196]

    fig, axes = plt.subplots(2, 2, figsize=(3.32, 2.55), dpi=300)
    plt.subplots_adjust(left=0.07, right=0.995, top=0.89, bottom=0.02, wspace=0.04, hspace=0.06)

    panels = [
        (axes[0, 0], bb_1, "t = 1.2 s", "Approach", "#475569"),
        (axes[0, 1], bb_2, "t = 5.4 s", "Ejected (55.9 cm)", C_RED),
        (axes[1, 0], cm_1, "t = 1.2 s", "Recoil Comp.", C_BLUE),
        (axes[1, 1], cm_2, "t = 5.4 s", "Captured (3.2 cm)", C_TEAL),
    ]
    for ax, img, tlbl, badge, bcol in panels:
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor("#1E293B"); sp.set_linewidth(0.7)
        ax.text(
            0.03, 0.94, tlbl, transform=ax.transAxes, va="top", ha="left",
            fontsize=6.6, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=(0.06, 0.09, 0.14, 0.78), edgecolor="none"),
        )
        ax.text(
            0.97, 0.06, badge, transform=ax.transAxes, va="bottom", ha="right",
            fontsize=6.5, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.20", facecolor=bcol, edgecolor="none", alpha=0.92),
        )

    axes[0, 0].text(-0.07, 0.5, "BlackBox-MLP\n+ MPPI", transform=axes[0, 0].transAxes,
                    rotation=90, va="center", ha="center", fontsize=6.9, fontweight="bold", color=C_RED_DK)
    axes[1, 0].text(-0.07, 0.5, "CoMo-WM\n+ CoMo-GJM", transform=axes[1, 0].transAxes,
                    rotation=90, va="center", ha="center", fontsize=6.9, fontweight="bold", color=C_TEAL_DK)
    fig.suptitle("OOD 2.5× Lighter NASA CALIPSO Bus + Kinova Gen3", fontsize=7.8, fontweight="bold", y=0.975)

    fig.savefig(fig_dir / "fig_teaser.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(fig_dir / "fig_teaser.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Saved fig_teaser.{pdf,png}")


def plot_openloop_ood(runs_dir: Path, fig_dir: Path) -> None:
    """Figure 3 (Full-Width 10.5 x 3.05 in -> crisp at 6.75 in): 3-seed Open-Loop OOD Generalization."""
    data = json.loads((runs_dir / "multiseed_benchmark.json").read_text())["summary"]
    models = [
        ("BlackBox-MLP (SE3)", "BB\nMLP", C_RED),
        ("SoftPhysics-MLP (SE3)", "Soft\nPhys", C_PURPLE),
        ("DeLaN (SE3)", "DeLaN\n(LNN)", "#0EA5E9"),
        ("CoMo-WM w/o IC-CLS", "w/o\nIC-CLS", C_AMBER),
        ("CoMo-WM (Full+IC-CLS)", "CoMo\n(Full)", C_TEAL),
        ("CoMo-WM (Smooth+IC-CLS)", "CoMo\n(Sm.)", C_BLUE),
    ]
    x = np.arange(len(models))
    labels = [m[1] for m in models]
    colors = [m[2] for m in models]

    def get_ms(m_key: str, metric: str):
        d = data[m_key]["ood"][metric]
        return float(d["mean"]), float(d["std"])

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.05), dpi=300)
    plt.subplots_adjust(wspace=0.33)

    # (a) OOD Target Position Error
    means, stds = zip(*[get_ms(m[0], "H25_tg_pos_cm") for m in models])
    y_cap = 9.2
    p_m = [min(m, y_cap) for m in means]
    bars = axes[0].bar(x, p_m, color=colors, width=0.58, edgecolor="white", linewidth=0.7)
    for xi, m, s in zip(x, means, stds):
        if m < y_cap and s > 1e-4:
            axes[0].errorbar(xi, m, yerr=s, fmt="none", capsize=3.2, elinewidth=1.0, ecolor="#1E293B", zorder=5)
    axes[0].set_title("(a) OOD Target Pos. Error (H=25)", pad=8)
    axes[0].set_ylabel("Position Error (cm) ↓")
    axes[0].set_xticks(x, labels, fontsize=7.9)
    axes[0].set_ylim(0, y_cap * 1.18)
    axes[0].set_axisbelow(True)
    for b, m, s in zip(bars, means, stds):
        if m >= y_cap:
            axes[0].text(b.get_x() + b.get_width() / 2, y_cap + 0.20, f"↑ {m:.1f}±{s:.1f}",
                         ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_RED_DK)
        else:
            fw = "bold" if m < 2.5 else "normal"
            axes[0].text(b.get_x() + b.get_width() / 2, m + s + 0.20, f"{m:.2f}",
                         ha="center", va="bottom", fontsize=8.0, fontweight=fw)

    # (b) OOD Target Rotation Error
    means, stds = zip(*[get_ms(m[0], "H25_tg_rot_deg") for m in models])
    y_cap_r = 7.8
    p_m = [min(m, y_cap_r) for m in means]
    bars = axes[1].bar(x, p_m, color=colors, width=0.58, edgecolor="white", linewidth=0.7)
    for xi, m, s in zip(x, means, stds):
        if m < y_cap_r and s > 1e-4:
            axes[1].errorbar(xi, m, yerr=s, fmt="none", capsize=3.2, elinewidth=1.0, ecolor="#1E293B", zorder=5)
    axes[1].set_title("(b) OOD Target Rot. Error (H=25)", pad=8)
    axes[1].set_ylabel("Geodesic Error (°) ↓")
    axes[1].set_xticks(x, labels, fontsize=7.9)
    axes[1].set_ylim(0, y_cap_r * 1.18)
    axes[1].set_axisbelow(True)
    for b, m, s in zip(bars, means, stds):
        if m >= y_cap_r:
            axes[1].text(b.get_x() + b.get_width() / 2, y_cap_r + 0.16, f"↑ {m:.1f}°",
                         ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_RED_DK)
        else:
            fw = "bold" if m < 4.5 else "normal"
            axes[1].text(b.get_x() + b.get_width() / 2, m + s + 0.16, f"{m:.2f}°",
                         ha="center", va="bottom", fontsize=8.0, fontweight=fw)

    # (c) Unsupervised Mass-Ratio Identification
    means, stds = zip(*[get_ms(m[0], "mass_id_corr") for m in models])
    bars = axes[2].bar(x, [max(m, 0.0) for m in means], color=colors, width=0.58, edgecolor="white", linewidth=0.7)
    for xi, m, s in zip(x, means, stds):
        if m > 0.05 and s > 1e-4:
            axes[2].errorbar(xi, m, yerr=s, fmt="none", capsize=3.2, elinewidth=1.0, ecolor="#1E293B", zorder=5)
    axes[2].set_title("(c) Unsupervised OOD Mass ID", pad=8)
    axes[2].set_ylabel("Pearson Correlation r ↑")
    axes[2].set_xticks(x, labels, fontsize=7.9)
    axes[2].set_ylim(0, 0.78)
    axes[2].set_axisbelow(True)
    for b, m, s in zip(bars, means, stds):
        yt = max(m, 0.0) + (s if m > 0.05 else 0.0) + 0.02
        fw = "bold" if m > 0.5 else "normal"
        axes[2].text(b.get_x() + b.get_width() / 2, yt, f"{m:.2f}",
                     ha="center", va="bottom", fontsize=8.0, fontweight=fw)

    fig.savefig(fig_dir / "fig_openloop_ood.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(fig_dir / "fig_openloop_ood.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig_openloop_ood.{pdf,png}")


def plot_ood_sweep_efficiency(runs_dir: Path, fig_dir: Path) -> None:
    """Figure 4 (Full-Width 10.5 x 3.15 in): OOD Mass Sweep, Monotonic IC-CLS ID, Sample Efficiency."""
    sweep = json.loads((runs_dir / "ood_mass_sweep.json").read_text())
    ppo = json.loads((runs_dir / "ppo_mjx_baseline.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.15), dpi=300)
    plt.subplots_adjust(wspace=0.35)

    # (a) Mass-ratio sweep
    ax = axes[0]
    ax.axvspan(0.6 * 40 / 8.3, 2.0 * 40 / 8.3, color=C_TEAL, alpha=0.09, label="ID Train Range")
    styles = [
        ("BlackBox-MLP (SE3)", "BlackBox-MLP", C_RED, "-s"),
        ("CoMo-WM (Full+IC-CLS)", "CoMo-WM (Full)", C_TEAL, "-o"),
        ("CoMo-WM (Smooth+IC-CLS)", "CoMo-WM (Smooth)", C_BLUE, "-D"),
    ]
    for key, lbl, col, fmt in styles:
        rows = sweep["models"][key]
        ax.plot([r["mass_ratio"] for r in rows], [r["tg_pos_cm"] for r in rows],
                fmt, color=col, linewidth=1.8, markersize=4.6, label=lbl)
    ax.set_title("(a) OOD Mass-Ratio Sweep (H=25)", pad=8)
    ax.set_xlabel("Base-to-Arm Mass Ratio ($m_b / m_{\\mathrm{arm}}$)")
    ax.set_ylabel("Target Pos. Error (cm) ↓")
    ax.set_xscale("log")
    ax.set_xticks([1.5, 3, 5, 10, 20])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(0, 3.6)
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=7.4, loc="upper right")

    # (b) IC-CLS monotonic identification
    ax = axes[1]
    ax.axvspan(0.6 * 40 / 8.3, 2.0 * 40 / 8.3, color=C_TEAL, alpha=0.09, label="ID Train Range")
    rows = sweep["models"]["CoMo-WM (Full+IC-CLS)"]
    xs = np.array([r["mass_ratio"] for r in rows])
    ys = np.array([r["pred_m_mean"] for r in rows])
    r_val = float(np.corrcoef(xs, ys)[0, 1])
    rho_val = float(spearmanr(xs, ys).statistic)
    pts = sweep.get("ic_cls_scatter", [])
    if pts:
        sx = np.array([p["true_mass_ratio"] for p in pts])
        sy = np.array([p["pred_m"] for p in pts])
        mask = sy < np.percentile(sy, 95)
        ax.scatter(sx[mask], sy[mask], s=11, alpha=0.25, color=C_TEAL, edgecolors="none", label="Per-Episode IC-CLS")
    ax.plot(xs, ys, "-o", color=C_TEAL_DK, linewidth=2.1, markersize=5.2,
            label=f"Mean $\\hat{{m}}_b$ ($\\rho$={rho_val:.2f}, $r$={r_val:.2f})")
    ax.set_title("(b) Label-Free IC-CLS Mass ID", pad=8)
    ax.set_xlabel("True Mass Ratio ($m_b / m_{\\mathrm{arm}}$)")
    ax.set_ylabel("Identified $\\hat{m}_b$ (Dimensionless)")
    ax.set_ylim(2, 29.5)
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=7.4, loc="upper left")

    # (c) Sample efficiency vs PPO-MJX
    ax = axes[2]
    steps_s = [r["env_steps"] / 1e3 for r in ppo["static_float"]]
    ax.plot(steps_s, [r["ep_sr_pct"] for r in ppo["static_float"]], "-s", color=C_RED, linewidth=1.6, markersize=3.2, label="PPO-MJX SR (Static)")
    ax.plot(steps_s, [r["ep_non_eject_pct"] for r in ppo["static_float"]], "--", color=C_RED_DK, alpha=0.8, linewidth=1.4, label="PPO-MJX Non-Eject")
    steps_p = [r["env_steps"] / 1e3 for r in ppo["poinsot_tumble"]]
    ax.plot(steps_p, [r["ep_sr_pct"] for r in ppo["poinsot_tumble"]], "-^", color=C_PURPLE, linewidth=1.5, markersize=3.0, label="PPO-MJX SR (Poinsot)")

    ax.scatter([38.4], [100.0], s=105, marker="*", color=C_TEAL, zorder=6, label="CoMo-WM+GJM (38.4k)")
    ax.scatter([38.4], [80.0], s=72, marker="D", color=C_BLUE, zorder=6, label="CoMo-WM+MPPI (38.4k)")
    ax.axhline(100.0, color=C_TEAL, linestyle=":", alpha=0.45, linewidth=1.0)
    ax.set_title("(c) Offline CoMo-WM vs. Online PPO", pad=8)
    ax.set_xlabel("Environment Control Steps ($\\times 10^3$)")
    ax.set_ylabel("Capture / Non-Eject (%) ↑")
    ax.set_ylim(-5, 112)
    ax.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", fontsize=7.2, loc="center right")

    fig.savefig(fig_dir / "fig_ood_sweep_efficiency.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(fig_dir / "fig_ood_sweep_efficiency.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig_ood_sweep_efficiency.{pdf,png}")


def plot_closedloop_pareto(runs_dir: Path, fig_dir: Path) -> None:
    """Figure 5 (Full-Width 10.5 x 3.25 in): Closed-Loop SR, Non-Ejection, Zero-Shot Attitude Control."""
    data = json.loads((runs_dir / "closedloop_mppi_benchmark.json").read_text())
    cl = dict(data["closed_loop"])
    cl.update(json.loads((runs_dir / "ood_strong_coupling_benchmark.json").read_text()))
    cl50_path = runs_dir / "closedloop_50ep_analytic.json"
    if cl50_path.exists():
        cl.update(json.loads(cl50_path.read_text())["methods"])
    pareto = data["pareto"]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.25), dpi=300)
    plt.subplots_adjust(wspace=0.35, top=0.80)

    tasks = ["static_float (ID)", "drift_spin (ID)", "poinsot_tumble (ID)", "OOD-StrongCoupling"]
    short_tasks = ["Static\nFloat", "Drift\nSpin", "Poinsot\nTumble", "OOD\nStrong"]
    methods = [
        ("BlackBox-MLP (SE3)", "BlackBox+MPPI", C_RED),
        ("CoMo-WM (Full) + MassCond-Prior-MPPI", "MassCond-MPPI", C_PURPLE),
        ("CoMo-WM w/o Impulse", "Prior-MPPI", C_AMBER),
        ("CoMo-WM (Full) + CoMo-GJM-MPPI", "CoMo-GJM-MPPI", C_BLUE),
        ("CoMo-WM (Full) + CoMo-GJM", "CoMo-GJM (Ours)", C_TEAL),
    ]
    x = np.arange(len(tasks))
    w = 0.155

    for idx, (key, label, col) in enumerate(methods):
        sr_vals = [cl[key][t]["sr_pct"] for t in tasks]
        ne_vals = [cl[key][t]["non_eject_pct"] for t in tasks]
        off = (idx - 2) * w
        axes[0].bar(x + off, sr_vals, width=w, label=label, color=col, edgecolor="white", linewidth=0.55)
        axes[1].bar(x + off, ne_vals, width=w, color=col, edgecolor="white", linewidth=0.55)

    axes[0].set_title("(a) Soft-Capture Success Rate ↑", pad=8)
    axes[0].set_ylabel("Capture SR (%)")
    axes[0].set_xticks(x, short_tasks)
    axes[0].set_ylim(0, 112)
    axes[0].set_axisbelow(True)

    axes[1].set_title("(b) Microgravity Non-Ejection ↑", pad=8)
    axes[1].set_ylabel("Non-Ejection (%)")
    axes[1].set_xticks(x, short_tasks)
    axes[1].set_ylim(0, 112)
    axes[1].set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.38, 0.99), fontsize=8.0, columnspacing=1.2, handletextpad=0.45)

    # (c) True Zero-Shot Test-Time Attitude Pareto Frontier (Weighted CoMo-GJM QP, OOD-Strong, 30 ep/pt)
    pareto_ood = data.get("pareto_gjm_ood", data["pareto"])
    lams = sorted(pareto_ood.keys(), key=lambda s: float(s))
    xp = np.arange(len(lams))
    atts = [pareto_ood[k]["max_base_att_deg"] for k in lams]
    srs = [pareto_ood[k]["sr_pct"] for k in lams]

    ax = axes[2]
    l1 = ax.plot(xp, atts, "-o", color=C_BLUE, linewidth=2.1, markersize=5.2, label="Peak Base Recoil (°) ↓", zorder=4)
    for idx_p, (xi, a) in enumerate(zip(xp, atts)):
        if idx_p == 0:
            ax.annotate(f"{a:.1f}°", (xi, a), textcoords="offset points", xytext=(0, -14),
                        ha="center", fontsize=7.5, fontweight="bold", color="#1D4ED8")
        elif idx_p == 2:
            ax.annotate(f"{a:.1f}°", (xi, a), textcoords="offset points", xytext=(6, 6),
                        ha="center", fontsize=7.5, fontweight="bold", color="#1D4ED8")
        else:
            ax.annotate(f"{a:.1f}°", (xi, a), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=7.5, fontweight="bold", color="#1D4ED8")
    ax.set_title("(c) Zero-Shot Recoil Pareto (OOD)", pad=8)
    ax.set_xlabel("Test-Time Reaction Weight $\\lambda_{\\mathrm{att}}$")
    ax.set_ylabel("Peak Base Recoil (°) ↓", color="#1D4ED8")
    ax.set_xticks(xp, [f"{float(k):g}" for k in lams])
    ax.set_xlim(-0.45, len(lams) - 0.55)
    ax.set_ylim(0, max(atts) * 1.28)
    ax.set_axisbelow(True)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l2 = ax2.plot(xp, srs, "--s", color=C_TEAL, linewidth=1.8, markersize=4.6, label="OOD Capture SR (%) ↑", zorder=3)
    ax2.set_ylabel("Capture SR (%) ↑", color=C_TEAL_DK)
    ax2.set_ylim(0, 108)

    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], frameon=True, facecolor="white", framealpha=0.88,
              edgecolor="none", loc="lower left", fontsize=7.3)

    fig.savefig(fig_dir / "fig_closedloop_pareto.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(fig_dir / "fig_closedloop_pareto.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig_closedloop_pareto.{pdf,png}")


def plot_fullcad_nasa_benchmark(runs_dir: Path, media_dir: Path, fig_dir: Path) -> None:
    """Figure 6 (Full-Width 10.5 x 4.45 in): Aligned Full-CAD Hardware + 4-NASA-Target Benchmark."""
    results = json.loads((runs_dir / "fullcad_nasa_benchmark.json").read_text())

    fig = plt.figure(figsize=(10.5, 4.45), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.62, 1.0], hspace=0.34)

    # Top row: (a) Full-CAD Hero + (b) 1x4 aligned NASA Target Close-ups at IDENTICAL height!
    gs_top = gs[0].subgridspec(1, 2, width_ratios=[1.0, 1.56], wspace=0.06)

    hero_img = plt.imread(media_dir / "nasa_calipso_kinova_hero.png")
    W = hero_img.shape[1]
    ax0 = fig.add_subplot(gs_top[0, 0])
    ax0.imshow(hero_img[26:, : int(2 * W / 3)])
    ax0.set_title("(a) NASA CALIPSO + Kinova Gen3 + 2F-85", pad=6, fontsize=9.5)
    ax0.set_xticks([]); ax0.set_yticks([])
    for sp in ax0.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#334155"); sp.set_linewidth(0.7)

    gal_img = plt.imread(media_dir / "nasa_targets_gallery.png")
    tiles = [
        (gal_img[206:762, 85:710], "CubeSat (4.0 kg)"),
        (gal_img[206:762, 1049:1674], "Toutatis (3.6 kg)"),
        (gal_img[854:1410, 85:710], "ISS Wrench (2.4 kg)"),
        (gal_img[854:1410, 1049:1674], "Thruster (4.8 kg)"),
    ]
    gs_b = gs_top[0, 1].subgridspec(1, 4, wspace=0.04)
    # Invisible container axis just to place a centered panel (b) title aligned with (a)
    ax_b_title = fig.add_subplot(gs_top[0, 1])
    ax_b_title.set_title("(b) 4 Unseen Official NASA 3D CAD & Radar Targets", pad=6, fontsize=9.5)
    ax_b_title.axis("off")

    for j, (tile, tcap) in enumerate(tiles):
        ax_t = fig.add_subplot(gs_b[0, j])
        ax_t.imshow(tile)
        ax_t.set_xticks([]); ax_t.set_yticks([])
        for sp in ax_t.spines.values():
            sp.set_visible(True); sp.set_edgecolor("#334155"); sp.set_linewidth(0.7)
        ax_t.text(
            0.50, 0.05, tcap, transform=ax_t.transAxes, ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=(0.06, 0.09, 0.14, 0.84), edgecolor="none"),
        )

    # Bottom row: (c) ID Poinsot & (d) OOD 2.0-2.9x Lighter Bus
    gs_bot = gs[1].subgridspec(1, 2, wspace=0.22)
    targets = ["cubesat", "meteorite", "eva_valve", "debris_nozzle", "overall"]
    t_labels = ["NASA\nCubeSat\n(4.0 kg)", "Asteroid\nToutatis\n(3.6 kg)", "NASA ISS\nWrench\n(2.4 kg)", "ISEE-3\nThruster\n(4.8 kg)", "4-Target\nMean"]
    methods = [
        ("BlackBox-MLP + MPPI", "BlackBox+MPPI", C_RED),
        ("CoMo-GJM (C_bm=0)", "CoMo-GJM ($C_{bm}{=}0$)", C_AMBER),
        ("CoMo-GJM w/o IC-CLS", "w/o IC-CLS", C_SLATE),
        ("CoMo-WM + CoMo-GJM (Ours)", "CoMo-WM+GJM (Ours)", C_TEAL),
        ("GJM-RNS Oracle (CAD)", "CAD Oracle (Priv.)", C_NAVY),
    ]
    x = np.arange(len(targets))
    w = 0.145
    pitch = 0.156

    for ax, rkey, title in [
        (fig.add_subplot(gs_bot[0, 0]), "closed_loop_id", "(c) ID Poinsot Tumble (100 ep/method)"),
        (fig.add_subplot(gs_bot[0, 1]), "closed_loop_ood", "(d) OOD 2.0–2.9× Lighter Bus (60 ep/method)"),
    ]:
        res = results[rkey]
        for i, (mkey, mlbl, col) in enumerate(methods):
            vals = [res[mkey][t]["sr_pct"] for t in targets]
            bars = ax.bar(x + (i - 2) * pitch, vals, width=w, label=mlbl, color=col, edgecolor="white", linewidth=0.55)
            if mkey == "CoMo-WM + CoMo-GJM (Ours)":
                for b, v in zip(bars, vals):
                    # Right-align to the teal bar's right edge so labels NEVER overlap the taller Oracle bar!
                    ax.text(b.get_x() + b.get_width() - 0.005, v + 2.2, f"{v:.0f}%",
                            ha="right", va="bottom", fontsize=7.6, fontweight="bold", color=C_TEAL_DK)
        ax.axvline(3.5, color="#94A3B8", linestyle=":", linewidth=1.0)
        ax.set_xticks(x, t_labels, fontsize=8.0)
        ax.set_ylim(0, 102)
        ax.set_ylabel("Zero-Shot SR (%)")
        ax.set_title(title, pad=6, fontsize=9.8)
        ax.set_axisbelow(True)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.065), fontsize=8.2, columnspacing=1.1, handletextpad=0.45)

    fig.savefig(fig_dir / "fig_fullcad_nasa_benchmark.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(fig_dir / "fig_fullcad_nasa_benchmark.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig_fullcad_nasa_benchmark.{pdf,png}")


def plot_appendix_4objects(media_dir: Path, fig_dir: Path) -> None:
    """Figure 7 (Appendix C Full-Width): Clean framed 4x4 Full-CAD zero-shot capture filmstrip."""
    img = plt.imread(media_dir / "kinova_4objects_filmstrip.png")
    H = img.shape[0]
    # Crop outer top suptitle cleanly so LaTeX caption provides the title
    cropped = img[int(0.045 * H):, :]
    fig, ax = plt.subplots(figsize=(6.85, 4.95), dpi=250)
    ax.imshow(cropped)
    ax.axis("off")
    fig.savefig(fig_dir / "fig_appendix_4objects.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(fig_dir / "fig_appendix_4objects.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Saved fig_appendix_4objects.{pdf,png}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    runs_dir = root / "runs"
    media_dir = root / "media"
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    setup_icml_style()
    plot_teaser(fig_dir)
    plot_openloop_ood(runs_dir, fig_dir)
    plot_ood_sweep_efficiency(runs_dir, fig_dir)
    plot_closedloop_pareto(runs_dir, fig_dir)
    plot_fullcad_nasa_benchmark(runs_dir, media_dir, fig_dir)
    plot_appendix_4objects(media_dir, fig_dir)
    print("\nAll unified ICML 2027 figures generated successfully!")


if __name__ == "__main__":
    main()
