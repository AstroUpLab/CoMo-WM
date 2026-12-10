"""Generate Minimalist Top-Conference (ICML/NeurIPS/RSS 2025-2026) Figure 2: CoMo-WM Overview.

Design principles:
  - Open pure-white editorial canvas (zero nested boxes, zero heavy colored header bars)
  - Strictly 3 harmonized accent colors (Deep Teal, Cobalt Blue, Warm Vermilion) + neutral charcoal
  - Transparent-background floating Full-CAD NASA CALIPSO + Kinova Gen3 + CubeSat cutout
  - 3 high-signal visual centerpieces (one per column), <60 total words:
      1. Label-Free IC-CLS: floating spacecraft -> analytic conservation regression (0 labels)
      2. Exact se(3)* Hybrid Step: Strang-split timeline + Newton's 3rd Law action-reaction + drift sparkline
      3. Dual Control: >1 kHz analytic CoMo-GJM + GPU Latent MPPI trajectory fan
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Strictly 3-accent minimalist palette
TEAL = "#0D9488"
TEAL_DK = "#0F766E"
TEAL_SOFT = "#F0FDFA"
TEAL_LINE = "#5EEAD4"

BLUE = "#2563EB"
BLUE_DK = "#1D4ED8"
BLUE_SOFT = "#EFF6FF"
BLUE_LINE = "#93C5FD"

ORANGE = "#EA580C"
ORANGE_DK = "#C2410C"
ORANGE_SOFT = "#FFF7ED"
ORANGE_LINE = "#FDBA74"

RED = "#DC2626"
INK = "#0F172A"
SUB = "#475569"
MUTED = "#94A3B8"
DIVIDER = "#E2E8F0"


def arrow(ax, p0, p1, color=INK, lw=1.4, rad=0.0, ls="-", ms=10, z=7):
    arr = FancyArrowPatch(
        p0, p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={ms*0.46},head_width={ms*0.26}",
        color=color, linewidth=lw, linestyle=ls, zorder=z, shrinkA=1, shrinkB=1
    )
    ax.add_patch(arr)
    return arr


def soft_node(ax, x, y, w, h, fc, ec, lw=1.1, r=0.14, z=3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(box)
    return box


def step_header(ax, x, y, num, title, accent):
    ax.add_patch(Circle((x + 0.16, y), 0.15, fc=accent, ec="none", zorder=6))
    ax.text(x + 0.16, y - 0.005, num, ha="center", va="center",
            fontsize=8.5, fontweight="bold", color="white", zorder=7)
    ax.text(x + 0.40, y, title, ha="left", va="center",
            fontsize=10.0, fontweight="bold", color=INK, zorder=6)


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(13.6, 4.75), dpi=300)
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 4.75)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Subtle vertical editorial hairlines separating the 3 columns
    ax.plot([4.12, 4.12], [0.22, 4.52], color=DIVIDER, lw=1.0, ls=(0, (3, 3)), zorder=1)
    ax.plot([9.98, 9.98], [0.22, 4.52], color=DIVIDER, lw=1.0, ls=(0, (3, 3)), zorder=1)

    # =========================================================================
    # COLUMN 1: LABEL-FREE PHYSICS ID (IC-CLS)
    # =========================================================================
    step_header(ax, 0.14, 4.44, "1", "Label-Free Physics ID (IC-CLS)", BLUE)

    # Floating transparent Full-CAD NASA CALIPSO + Kinova Gen3 + CubeSat (zero box!)
    sc_img = np.asarray(Image.open("/tmp/floating_spacecraft.png"))
    # Aspect ratio 876 x 397 -> w=3.65, h=1.65
    ax.imshow(sc_img, extent=[0.18, 3.83, 2.38, 4.03], aspect="auto", zorder=3)

    # Minimal crisp physics annotations directly around floating hardware
    arrow(ax, (1.42, 3.55), (0.82, 3.74), color=RED, lw=1.55, rad=-0.22, ms=9, z=6)
    ax.text(0.84, 3.92, r"Base Recoil $\nu_b^b$", fontsize=7.6, fontweight="bold", color=RED, ha="center", zorder=7)

    arrow(ax, (2.18, 3.62), (2.68, 3.74), color=BLUE, lw=1.45, rad=-0.28, ms=9, z=6)
    ax.text(2.86, 3.96, r"Joints $(q, a_t)$", fontsize=7.6, fontweight="bold", color=BLUE_DK, ha="center", zorder=7)

    arrow(ax, (3.24, 2.86), (3.62, 3.22), color=ORANGE, lw=1.45, rad=0.42, ms=9, z=6)
    ax.text(3.38, 2.52, r"Tumble $\nu_o^o$", fontsize=7.6, fontweight="bold", color=ORANGE_DK, ha="center", zorder=7)

    # Clean arrow down from K-step free-flight history to IC-CLS linear regression
    arrow(ax, (1.98, 2.34), (1.98, 1.98), color=BLUE, lw=1.35, ms=9, z=6)
    ax.text(2.08, 2.16, r"$K$-step history $h_{t-K:t}$", fontsize=7.4, color=SUB, va="center", ha="left", zorder=6)

    # Open minimalist IC-CLS linear regression graphic (NO cluttering card!)
    rx0, ry0, rw, rh = 0.42, 0.72, 1.72, 1.12
    ax.plot([rx0, rx0 + rw], [ry0, ry0], color=SUB, lw=0.95, zorder=4)
    ax.plot([rx0, rx0], [ry0, ry0 + rh], color=SUB, lw=0.95, zorder=4)
    ax.text(rx0 + rw / 2, ry0 - 0.16, r"Base accel. $a_{\mathrm{lin},\tau}$", ha="center", fontsize=7.0, color=SUB)
    ax.text(rx0 - 0.14, ry0 + rh / 2, r"Arm $b_{\mathrm{lin},\tau}$", ha="center", va="center", rotation=90, fontsize=7.0, color=SUB)

    rng = np.random.default_rng(11)
    sx = np.linspace(0.10, 0.90, 13)
    sy = 0.08 + 0.78 * sx + rng.normal(0, 0.045, size=len(sx))
    ax.scatter(rx0 + sx * rw, ry0 + sy * rh, s=18, color=BLUE, alpha=0.72, edgecolors="none", zorder=5)
    ax.plot([rx0 + 0.04 * rw, rx0 + 0.96 * rw], [ry0 + 0.11 * rh, ry0 + 0.84 * rh], color=TEAL, lw=2.3, zorder=6)
    ax.text(rx0 + rw * 0.68, ry0 + rh * 0.25, r"slope $=\hat{m}_b$", fontsize=7.8, fontweight="bold", color=TEAL_DK, ha="center")

    # Right side of Column 1 bottom: clean equation outputs
    ax.text(2.38, 1.62, "Analytic Ridge", fontsize=8.4, fontweight="bold", color=BLUE_DK, ha="left", va="center")
    ax.text(2.38, 1.32, r"$\hat{\theta}_b = (\hat{m}_b, \hat{I}_b)$", fontsize=8.4, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(2.38, 1.00, r"$M_g(q;\hat{\theta}_b) \succeq S_{\mathrm{arm}} \succ 0$", fontsize=7.6, color=SUB, ha="left", va="center")
    ax.text(2.38, 0.72, "0 mass labels · Prop. 5.3", fontsize=7.0, color=TEAL_DK, fontweight="bold", ha="left", va="center")

    # Subtle bottom caption note
    ax.text(2.04, 0.28, r"Scale anchor $m_{\mathrm{arm}}\!\equiv\!1$  $\Rightarrow$  OOD Schur extrapolation (Lem. 5.2)",
            ha="center", va="center", fontsize=7.0, color=SUB)

    # =========================================================================
    # COLUMN 2: CONSERVATION-STRUCTURED HYBRID STEP (HERO CENTERPIECE!)
    # =========================================================================
    step_header(ax, 4.34, 4.44, "2", r"Exact $\mathfrak{se}(3)^*$ Hybrid Step (Strang Split)", TEAL)

    # --- Top Hero Micro-Illustration: Action-Reaction Symmetric Impulse ---
    cx_imp = 7.05
    cy_imp = 3.52
    # Soft ambient contact glow
    ax.add_patch(Circle((cx_imp, cy_imp), 0.36, fc="#FFEDD5", ec="none", alpha=0.80, zorder=2))
    ax.add_patch(Circle((cx_imp, cy_imp), 0.20, fc="#FDBA74", ec="none", alpha=0.55, zorder=3))

    # Minimalist Agent (Bus + Arm + Parallel Jaw) on left
    soft_node(ax, 4.80, cy_imp - 0.24, 0.56, 0.48, fc=TEAL_SOFT, ec=TEAL, lw=1.25, r=0.08, z=4)
    ax.text(5.08, cy_imp, r"$T_b$", ha="center", va="center", fontsize=8.4, fontweight="bold", color=TEAL_DK, zorder=5)
    # Sleek 2-link arm + U-jaw reaching toward contact zone
    ax.plot([5.36, 5.74, 6.14], [cy_imp, cy_imp + 0.16, cy_imp], color=INK, lw=2.2, solid_capstyle="round", zorder=4)
    ax.scatter([5.74], [cy_imp + 0.16], s=18, color=BLUE, zorder=5)
    ax.plot([6.14, 6.14, 6.32], [cy_imp, cy_imp + 0.14, cy_imp + 0.14], color=INK, lw=1.9, zorder=5)
    ax.plot([6.14, 6.14, 6.32], [cy_imp, cy_imp - 0.14, cy_imp - 0.14], color=INK, lw=1.9, zorder=5)

    # Minimalist Floating Target on right
    soft_node(ax, 7.92, cy_imp - 0.23, 0.52, 0.46, fc=ORANGE_SOFT, ec=ORANGE, lw=1.25, r=0.08, z=4)
    ax.text(8.18, cy_imp, r"$T_o$", ha="center", va="center", fontsize=8.4, fontweight="bold", color=ORANGE_DK, zorder=5)

    # Bold Mirrored Newton's 3rd Law Action-Reaction Force Vectors!
    arrow(ax, (6.98, cy_imp + 0.08), (6.36, cy_imp + 0.08), color=TEAL_DK, lw=2.4, ms=11, z=7)
    arrow(ax, (7.12, cy_imp - 0.08), (7.86, cy_imp - 0.08), color=ORANGE_DK, lw=2.4, ms=11, z=7)
    ax.text(6.62, cy_imp + 0.24, r"$+\gamma_t \hat{\Lambda}_t^b$", ha="center", fontsize=8.4, fontweight="bold", color=TEAL_DK, zorder=7)
    ax.text(7.56, cy_imp - 0.34, r"$-\gamma_t \mathrm{Ad}^*_{T_{b\to o}^{-1}}(\hat{\Lambda}_t^b)$", ha="center", fontsize=8.4, fontweight="bold", color=ORANGE_DK, zorder=7)
    ax.text(cx_imp, cy_imp + 0.56, r"Proximity Gate $\gamma_t(d_{\min})\in[0,1]$  $\cdot$  Newton's 3rd Law",
            ha="center", fontsize=7.6, fontweight="bold", color=ORANGE_DK, zorder=7)

    # Subtle vertical dashed link down from contact diagram to Symmetric Impulse node
    ax.plot([cx_imp, cx_imp], [3.08, 2.66], color=ORANGE, lw=1.1, ls=":", zorder=3)

    # --- Center Clean Horizontal Strang-Split Timeline ---
    ty = 2.26
    # Input state label
    ax.text(4.42, ty, r"$s_t$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK)
    arrow(ax, (4.58, ty), (4.86, ty), color=INK, lw=1.35, ms=9)

    # Node 1: Half-Drift 1
    soft_node(ax, 4.88, ty - 0.34, 1.32, 0.68, fc=TEAL_SOFT, ec=TEAL, lw=1.2, r=0.14, z=4)
    ax.text(5.54, ty + 0.12, r"$\frac{\Delta t}{2}$ Drift", ha="center", va="center", fontsize=8.6, fontweight="bold", color=TEAL_DK, zorder=5)
    ax.text(5.54, ty - 0.14, r"$\ddot{q}{=}M_g^{-1}\tau,\;\mathrm{Ad}^*$", ha="center", va="center", fontsize=7.2, color=SUB, zorder=5)
    arrow(ax, (6.20, ty), (6.44, ty), color=TEAL_DK, lw=1.45, ms=9)

    # Node 2: Symmetric Impulse Kick (Focal Accent)
    soft_node(ax, 6.46, ty - 0.34, 1.24, 0.68, fc=ORANGE_SOFT, ec=ORANGE, lw=1.5, r=0.14, z=4)
    ax.text(7.08, ty + 0.12, "Impulse", ha="center", va="center", fontsize=8.6, fontweight="bold", color=ORANGE_DK, zorder=5)
    ax.text(7.08, ty - 0.14, r"$\mathcal{P}_a^+,\mathcal{P}_o^+$ kick", ha="center", va="center", fontsize=7.2, color=SUB, zorder=5)
    arrow(ax, (7.70, ty), (7.94, ty), color=ORANGE_DK, lw=1.45, ms=9)

    # Node 3: Cholesky Solve + Half-Drift 2
    soft_node(ax, 7.96, ty - 0.34, 1.34, 0.68, fc=TEAL_SOFT, ec=TEAL, lw=1.2, r=0.14, z=4)
    ax.text(8.63, ty + 0.12, r"Solve + $\frac{\Delta t}{2}$", ha="center", va="center", fontsize=8.6, fontweight="bold", color=TEAL_DK, zorder=5)
    ax.text(8.63, ty - 0.14, r"$H_b^{-1},\; \mathrm{Ad}^*$", ha="center", va="center", fontsize=7.2, color=SUB, zorder=5)
    arrow(ax, (9.30, ty), (9.56, ty), color=INK, lw=1.35, ms=9)
    ax.text(9.74, ty, r"$s_{t+1}$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK)

    # Incoming learned-operator arrow from Column 1 -> Column 2 timeline & Column 3 CoMo-GJM
    ax.plot([3.95, 9.52], [1.46, 1.46], color=BLUE, lw=1.25, ls="-", zorder=4)
    arrow(ax, (5.54, 1.46), (5.54, 1.91), color=BLUE, lw=1.25, ms=8, z=5)
    arrow(ax, (8.63, 1.46), (8.63, 1.91), color=BLUE, lw=1.25, ms=8, z=5)
    ax.plot([9.52, 9.52], [1.46, 3.38], color=BLUE, lw=1.20, ls="--", zorder=3)
    arrow(ax, (9.52, 3.38), (10.22, 3.38), color=BLUE, lw=1.35, ms=9, z=6)
    ax.text(9.45, 3.55, r"$\hat{C}_{bm}, M_g$", fontsize=7.3, fontweight="bold", color=BLUE_DK, ha="right")
    ax.text(7.08, 1.56, r"Injected $(\hat{\theta}_b, H_b, H_{bm}, M_g)$", ha="center", va="bottom",
            fontsize=7.1, fontweight="bold", color=BLUE_DK, zorder=6)

    # --- Bottom Mini Contrast Sparkline: Why Exact Conservation Matters ---
    sx0, sy0, sw, sh = 4.66, 0.44, 2.38, 0.74
    ax.plot([sx0, sx0 + sw], [sy0, sy0], color=SUB, lw=0.85, zorder=4)
    ax.plot([sx0, sx0], [sy0, sy0 + sh], color=SUB, lw=0.85, zorder=4)
    ht = np.linspace(0, 1, 40)
    # Unstructured quadratic secular drift
    ax.plot(sx0 + ht * sw, sy0 + 0.22 + 0.50 * (ht ** 1.55), color=RED, lw=1.6, ls="--", zorder=5)
    # CoMo-WM exact zero momentum drift
    ax.plot(sx0 + ht * sw, np.full_like(ht, sy0 + 0.05), color=TEAL, lw=2.3, zorder=6)
    ax.text(sx0 + sw * 0.42, sy0 + sh * 0.90, r"Unstructured: $\Omega(H^2/m_b)$", fontsize=6.8, color=RED, fontweight="bold", ha="center")
    ax.text(sx0 + sw * 0.65, sy0 + 0.11, r"CoMo-WM: exact $0$ drift", fontsize=6.8, color=TEAL_DK, fontweight="bold", ha="center")
    ax.text(sx0 + sw / 2, sy0 - 0.16, "Rollout Horizon $H$", ha="center", fontsize=6.8, color=SUB)
    ax.text(sx0 - 0.13, sy0 + sh / 2, r"$|\Delta\mathcal{P}^w|$", ha="center", va="center", rotation=90, fontsize=7.0, color=SUB)

    # Crisp theoretical guarantee callout beside sparkline
    ax.text(7.32, 0.98, r"All-Regime Conservation (Prop. 5.1)", fontsize=8.0, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(7.32, 0.70, r"$\Delta\mathcal{P}_{\mathrm{tot}}^w \equiv 0$  across free flight & contact", fontsize=7.4, color=TEAL_DK, fontweight="bold", ha="left", va="center")
    ax.text(7.32, 0.44, r"Exact $SE(3)$-equivariance ($|dP|{=}5.20{\times}10^{-15}$)", fontsize=7.1, color=SUB, ha="left", va="center")

    # =========================================================================
    # COLUMN 3: PHYSICS-GROUNDED CONTROL (DUAL OUTPUTS)
    # =========================================================================
    step_header(ax, 10.22, 4.44, "3", "Zero-Inertial-CAD Control", TEAL_DK)

    # --- Branch A: Analytic CoMo-GJM (>1 kHz) ---
    ax.plot([10.30, 10.30], [2.72, 3.96], color=BLUE, lw=3.0, solid_capstyle="round", zorder=5)
    ax.text(10.48, 3.84, "CoMo-GJM", fontsize=9.2, fontweight="bold", color=INK, va="center")
    ax.text(11.78, 3.84, ">1.1 kHz", fontsize=7.6, fontweight="bold", color=BLUE_DK, va="center",
            bbox=dict(boxstyle="round,pad=0.20", fc=BLUE_SOFT, ec=BLUE_LINE, lw=0.7))
    ax.text(10.48, 3.38, r"$\hat{J}_g = J_m - J_b H_b(\hat{\theta}_b)^{-1} H_{bm}$",
            fontsize=8.3, fontweight="bold", color=BLUE_DK, va="center")
    ax.text(10.48, 2.94, r"Learned GJM + reaction QP ($\lambda_{\mathrm{att}}$)" + "\n" + "2-step GN torque inv. (0 inertial CAD)",
            fontsize=7.2, color=SUB, va="center", linespacing=1.35)

    # Subtle horizontal separator inside Column 3
    ax.plot([10.30, 13.40], [2.46, 2.46], color=DIVIDER, lw=0.9, zorder=2)

    # --- Branch B: GPU Latent MPPI (Minimalist Trajectory Fan!) ---
    ax.plot([10.30, 10.30], [0.46, 2.18], color=TEAL, lw=3.0, solid_capstyle="round", zorder=5)
    ax.text(10.48, 2.08, "GPU Latent MPPI", fontsize=9.2, fontweight="bold", color=INK, va="center")
    ax.text(12.42, 2.08, "43–71 Hz", fontsize=7.4, fontweight="bold", color=TEAL_DK, va="center",
            bbox=dict(boxstyle="round,pad=0.20", fc=TEAL_SOFT, ec=TEAL_LINE, lw=0.7))

    # Minimalist open trajectory rollout fan
    fx0, fy0 = 10.56, 1.40
    ts = np.linspace(0, 1.0, 40)
    for dy, col, a in [(0.42, RED, 0.45), (0.24, RED, 0.30), (-0.34, MUTED, 0.45), (-0.17, ORANGE, 0.40)]:
        ax.plot(fx0 + ts * 2.15, fy0 + dy * (ts ** 1.45), color=col, lw=1.15, alpha=a, zorder=4)
    ax.plot(fx0 + ts * 2.15, fy0 + 0.05 * np.sin(np.pi * ts), color=TEAL, lw=2.6, zorder=6)
    ax.scatter([fx0], [fy0], s=26, color=INK, zorder=7)
    ax.scatter([fx0 + 2.15], [fy0], s=58, marker="*", color=TEAL, zorder=7)
    ax.text(fx0 + 2.30, fy0 + 0.01, r"$a_t^*$", fontsize=9.0, fontweight="bold", color=TEAL_DK, va="center")
    ax.text(fx0 + 1.85, fy0 + 0.40, "Ejected", fontsize=6.7, color=RED, ha="center")

    ax.text(10.48, 0.72, r"Anti-ejection $\lambda_{\mathrm{imp}}\gamma^{\mathrm{pre}}\|\hat{\Lambda}\|$" + "\n" + r"GPU rollouts ($N{=}256, H{=}12$)",
            fontsize=7.2, color=SUB, va="center", linespacing=1.35)

    # Clean rollout arrow Column 2 -> MPPI
    arrow(ax, (9.88, 2.10), (10.22, 1.62), color=TEAL, lw=1.4, rad=-0.15, ms=9, z=6)

    out_dir = Path(__file__).resolve().parent.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out_dir / f"fig_method_overview.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved minimalist top-conf Figure 2 -> {out_dir / 'fig_method_overview.pdf'}")


if __name__ == "__main__":
    main()
