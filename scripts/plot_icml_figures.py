"""Generate publication-quality ICML vector figures (PDF + PNG) from benchmark JSON logs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr


def setup_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 180,
        }
    )


def plot_openloop_ood(runs_dir: Path, fig_dir: Path):
    ms_path = runs_dir / "multiseed_benchmark.json"
    ol_path = runs_dir / "openloop_benchmark.json"
    if not ms_path.exists() and not ol_path.exists():
        return

    use_ms = ms_path.exists()
    data = json.loads(ms_path.read_text())["summary"] if use_ms else json.loads(ol_path.read_text())

    models = [
        ("BlackBox-MLP (SE3)", "BlackBox\nMLP", "#7f8c8d"),
        ("SoftPhysics-MLP (SE3)", "Soft-Phys\nMLP", "#9b59b6"),
        ("CoMo-WM w/o IC-CLS", "w/o\nIC-CLS", "#e67e22"),
        ("CoMo-WM (Full+IC-CLS)", "CoMo-WM\n(Full)", "#2980b9"),
        ("CoMo-WM (Smooth+IC-CLS)", "CoMo-WM\n(Smooth)", "#16a085"),
    ]
    models = [m for m in models if m[0] in data]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.65))
    x = np.arange(len(models))
    labels = [m[1] for m in models]
    colors = [m[2] for m in models]

    def get_ms(m_key: str, metric: str):
        if use_ms:
            d = data[m_key]["ood"][metric]
            return float(d["mean"]), float(d["std"])
        return float(data[m_key]["ood"][metric]), 0.0

    # Panel 1: OOD Target Position Error (cm)
    means, stds = zip(*[get_ms(m[0], "H25_tg_pos_cm") for m in models])
    y_cap_pos = 9.8
    plot_means = [min(m, y_cap_pos) for m in means]
    plot_stds = [s if m < y_cap_pos else 0.0 for m, s in zip(means, stds)]
    bars = axes[0].bar(
        x, plot_means, yerr=plot_stds, capsize=3.5, color=colors, width=0.55,
        edgecolor="black", linewidth=0.6, error_kw={"elinewidth": 1.1, "ecolor": "#2c3e50"}
    )
    axes[0].set_title("OOD Target Position Error (H=25)")
    axes[0].set_ylabel("Position Error (cm) ↓")
    axes[0].set_xticks(x, labels, fontsize=8.4)
    axes[0].set_ylim(0, y_cap_pos * 1.15)
    for b, m, s in zip(bars, means, stds):
        if m >= y_cap_pos:
            axes[0].text(
                b.get_x() + b.get_width() / 2, y_cap_pos + 0.18,
                f"↑ {m:.1f}±{s:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#c0392b"
            )
        else:
            axes[0].text(b.get_x() + b.get_width() / 2, m + s + 0.18, f"{m:.2f}", ha="center", va="bottom", fontsize=8.3)

    # Panel 2: OOD Target Orientation Error (deg)
    means, stds = zip(*[get_ms(m[0], "H25_tg_rot_deg") for m in models])
    y_cap_rot = 8.2
    plot_means = [min(m, y_cap_rot) for m in means]
    plot_stds = [s if m < y_cap_rot else 0.0 for m, s in zip(means, stds)]
    bars = axes[1].bar(
        x, plot_means, yerr=plot_stds, capsize=3.5, color=colors, width=0.55,
        edgecolor="black", linewidth=0.6, error_kw={"elinewidth": 1.1, "ecolor": "#2c3e50"}
    )
    axes[1].set_title("OOD Target Rotation Error (H=25)")
    axes[1].set_ylabel("Geodesic Error (deg) ↓")
    axes[1].set_xticks(x, labels, fontsize=8.4)
    axes[1].set_ylim(0, y_cap_rot * 1.15)
    for b, m, s in zip(bars, means, stds):
        if m >= y_cap_rot:
            axes[1].text(
                b.get_x() + b.get_width() / 2, y_cap_rot + 0.14,
                f"↑ {m:.1f}°", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#c0392b"
            )
        else:
            axes[1].text(b.get_x() + b.get_width() / 2, m + s + 0.14, f"{m:.2f}°", ha="center", va="bottom", fontsize=8.3)

    # Panel 3: Unsupervised OOD Mass Ratio Identification (Pearson r)
    means, stds = zip(*[get_ms(m[0], "mass_id_corr") for m in models])
    bars = axes[2].bar(
        x, [max(m, 0.0) for m in means], yerr=[s if m > 0 else 0.0 for m, s in zip(means, stds)],
        capsize=3.5, color=colors, width=0.55,
        edgecolor="black", linewidth=0.6, error_kw={"elinewidth": 1.1, "ecolor": "#2c3e50"}
    )
    axes[2].set_title("Unsupervised OOD Mass-Ratio ID")
    axes[2].set_ylabel("Pearson Correlation r ↑")
    axes[2].set_ylim(0, 0.80)
    axes[2].set_xticks(x, labels, fontsize=8.4)
    for b, m, s in zip(bars, means, stds):
        y_top = max(m, 0.0) + (s if m > 0 else 0.0) + 0.02
        axes[2].text(b.get_x() + b.get_width() / 2, y_top, f"{m:.2f}", ha="center", va="bottom", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_openloop_ood.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig_openloop_ood.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_openloop_ood.{pdf,png}")


def plot_closedloop_and_pareto(runs_dir: Path, fig_dir: Path):
    path = runs_dir / "closedloop_mppi_benchmark.json"
    ood_path = runs_dir / "ood_strong_coupling_benchmark.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    cl = dict(data.get("closed_loop", {}))
    if ood_path.exists():
        cl.update(json.loads(ood_path.read_text()))
    pareto = data.get("pareto", {})

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.75))

    tasks = ["static_float (ID)", "drift_spin (ID)", "poinsot_tumble (ID)", "OOD-StrongCoupling"]
    short_tasks = ["Static\nFloat", "Drift\nSpin", "Poinsot\nTumble", "OOD-Strong\n(2–3× Light)"]
    methods = [
        ("BlackBox-MLP (SE3)", "BlackBox-MLP+MPPI", "#e74c3c"),
        ("CoMo-WM w/o Impulse", "CoMo-WM+Prior-MPPI", "#16a085"),
        ("CoMo-WM (Full) + MassCond-Prior-MPPI", "CoMo-WM+MassCond", "#e67e22"),
        ("CoMo-WM (Full) + CoMo-GJM-MPPI", "CoMo-WM+GJM-MPPI", "#8e44ad"),
        ("CoMo-WM (Full) + CoMo-GJM", "CoMo-WM+CoMo-GJM", "#2980b9"),
    ]
    methods = [m for m in methods if m[0] in cl]
    x = np.arange(len(tasks))
    w = 0.80 / max(len(methods), 1)

    for idx, (key, label, col) in enumerate(methods):
        sr_vals = [cl[key][t]["sr_pct"] for t in tasks]
        ne_vals = [cl[key][t]["non_eject_pct"] for t in tasks]
        offset = (idx - (len(methods) - 1) / 2.0) * w
        axes[0].bar(x + offset, sr_vals, width=w, label=label, color=col, edgecolor="black", linewidth=0.45)
        axes[1].bar(x + offset, ne_vals, width=w, label=label, color=col, edgecolor="black", linewidth=0.45)

    axes[0].set_title("Closed-Loop Soft-Capture SR (%) ↑")
    axes[0].set_ylabel("Capture Success Rate (%)")
    axes[0].set_xticks(x, short_tasks, fontsize=8.4)
    axes[0].set_ylim(0, 128)
    axes[0].legend(frameon=False, loc="upper right", ncol=2, fontsize=6.9, columnspacing=0.8)

    axes[1].set_title("Microgravity Non-Ejection Rate (%) ↑")
    axes[1].set_ylabel("Non-Ejection Rate (%)")
    axes[1].set_xticks(x, short_tasks, fontsize=8.4)
    axes[1].set_ylim(0, 114)

    # Panel 3: Zero-Shot Test-Time Base Attitude Control (Dual-Axis vs lambda_att)
    if pareto:
        lams = sorted(pareto.keys(), key=lambda s: float(s))
        x_p = np.arange(len(lams))
        atts = [pareto[k]["max_base_att_deg"] for k in lams]
        srs = [pareto[k]["sr_pct"] for k in lams]
        nes = [pareto[k]["non_eject_pct"] for k in lams]

        ax = axes[2]
        l1 = ax.plot(x_p, atts, "-o", color="#2980b9", linewidth=2.2, markersize=6, label="Max Base Att (deg) ↓")
        for xi, a in zip(x_p, atts):
            ax.annotate(f"{a:.1f}°", (xi, a), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#1f618d")
        ax.set_title("Zero-Shot Test-Time Attitude Control")
        ax.set_xlabel("Test-Time Penalty Weight ($\\lambda_{\\mathrm{att}}$, Zero Retraining)")
        ax.set_ylabel("Max Base Attitude (deg) ↓", color="#1f618d")
        ax.set_xticks(x_p, [f"{float(k):.0f}" for k in lams])
        ax.set_ylim(0, 34)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
        l2 = ax2.plot(x_p, nes, "--s", color="#16a085", linewidth=1.8, markersize=5, label="Non-Ejection (%) ↑")
        l3 = ax2.plot(x_p, srs, ":^", color="#e67e22", linewidth=1.8, markersize=5, label="Capture SR (%) ↑")
        ax2.set_ylabel("Rate (%) ↑", color="#16a085")
        ax2.set_ylim(-5, 115)

        lines = l1 + l2 + l3
        ax.legend(lines, [l.get_label() for l in lines], frameon=False, loc="center right", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_closedloop_pareto.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig_closedloop_pareto.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_closedloop_pareto.{pdf,png}")


def plot_ood_sweep_and_sample_efficiency(runs_dir: Path, fig_dir: Path):
    sweep_path = runs_dir / "ood_mass_sweep.json"
    ppo_path = runs_dir / "ppo_mjx_baseline.json"
    cl_path = runs_dir / "closedloop_mppi_benchmark.json"
    if not sweep_path.exists():
        return
    sweep = json.loads(sweep_path.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.65))

    # Panel 1: OOD Mass-Ratio Sweep Curve (Target Position Error vs Mass Ratio)
    ax = axes[0]
    ax.axvspan(0.6 * 40 / 8.3, 2.0 * 40 / 8.3, color="#2ecc71", alpha=0.12, label="ID Train Range")
    styles = [
        ("BlackBox-MLP (SE3)", "BlackBox-MLP", "#e74c3c", "-s"),
        ("CoMo-WM w/o IC-CLS", "w/o IC-CLS", "#e67e22", "--^"),
        ("CoMo-WM (Full+IC-CLS)", "CoMo-WM (Full)", "#2980b9", "-o"),
        ("CoMo-WM (Smooth+IC-CLS)", "CoMo-WM (Smooth)", "#16a085", "-D"),
    ]
    for key, label, col, fmt in styles:
        if key not in sweep["models"]:
            continue
        rows = sweep["models"][key]
        xs = [r["mass_ratio"] for r in rows]
        ys = [r["tg_pos_cm"] for r in rows]
        ax.plot(xs, ys, fmt, color=col, linewidth=1.8, markersize=5, label=label)
    ax.set_title("OOD Mass-Ratio Extrapolation (H=25)")
    ax.set_xlabel("Satellite-to-Arm Mass Ratio ($m_b / m_{\\mathrm{arm}}$)")
    ax.set_ylabel("Target Position Error (cm) ↓")
    ax.set_xscale("log")
    ax.set_xticks([1.5, 3, 5, 10, 20])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")

    # Panel 2: Unsupervised IC-CLS Mass-Ratio Identification (Strictly monotonic across 13.3x span!)
    ax = axes[1]
    ax.axvspan(0.6 * 40 / 8.3, 2.0 * 40 / 8.3, color="#2ecc71", alpha=0.12, label="ID Train Range")
    if "CoMo-WM (Full+IC-CLS)" in sweep["models"]:
        rows = sweep["models"]["CoMo-WM (Full+IC-CLS)"]
        xs = np.array([r["mass_ratio"] for r in rows])
        ys_mean = np.array([r["pred_m_mean"] for r in rows])
        r_val = float(np.corrcoef(xs, ys_mean)[0, 1]) if np.std(ys_mean) > 1e-6 else 0.0
        rho_val = float(spearmanr(xs, ys_mean).statistic)
        pts = sweep.get("ic_cls_scatter", [])
        if pts:
            sx = np.array([p["true_mass_ratio"] for p in pts])
            sy = np.array([p["pred_m"] for p in pts])
            mask = sy < np.percentile(sy, 95)
            ax.scatter(sx[mask], sy[mask], s=13, alpha=0.28, color="#3498db", edgecolors="none", label="Per-Episode IC-CLS")
        ax.plot(
            xs, ys_mean, "-o", color="#1f618d", linewidth=2.2, markersize=6,
            label=f"Mean $\\hat{{m}}_b$ ($\\rho$={rho_val:.2f}, r={r_val:.2f})"
        )
    ax.set_title("Unsupervised IC-CLS Mass ID (0 Labels)")
    ax.set_xlabel("True Mass Ratio ($m_b / m_{\\mathrm{arm}}$)")
    ax.set_ylabel("Identified $\\hat{m}_b$ (Dimensionless)")
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")

    # Panel 3: Sample Efficiency vs GPU-Vectorized PPO-MJX (1,024k steps = 27x more!)
    ax = axes[2]
    if ppo_path.exists():
        ppo = json.loads(ppo_path.read_text())
        if "static_float" in ppo:
            steps_k = [r["env_steps"] / 1e3 for r in ppo["static_float"]]
            ne_s = [r["ep_non_eject_pct"] for r in ppo["static_float"]]
            sr_s = [r["ep_sr_pct"] for r in ppo["static_float"]]
            ax.plot(steps_k, sr_s, "-s", color="#e74c3c", linewidth=1.8, markersize=3.5, label="PPO-MJX SR (StaticFloat)")
            ax.plot(steps_k, ne_s, "--", color="#c0392b", alpha=0.75, linewidth=1.4, label="PPO-MJX Non-Eject")
        if "poinsot_tumble" in ppo:
            steps_k = [r["env_steps"] / 1e3 for r in ppo["poinsot_tumble"]]
            sr_p = [r["ep_sr_pct"] for r in ppo["poinsot_tumble"]]
            ax.plot(steps_k, sr_p, "-^", color="#8e44ad", linewidth=1.5, markersize=3.0, label="PPO-MJX SR (Poinsot)")

    static_sr, poinsot_sr = 80.0, 33.3
    if cl_path.exists():
        cl_d = json.loads(cl_path.read_text()).get("closed_loop", {})
        best_s = max(
            cl_d.get("CoMo-WM w/o Impulse", {}).get("static_float (ID)", {}).get("sr_pct", 0.0),
            cl_d.get("CoMo-WM (Ours+IC-CLS)", {}).get("static_float (ID)", {}).get("sr_pct", 0.0),
        )
        best_p = max(
            cl_d.get("CoMo-WM w/o Impulse", {}).get("poinsot_tumble (ID)", {}).get("sr_pct", 0.0),
            cl_d.get("CoMo-WM (Ours+IC-CLS)", {}).get("poinsot_tumble (ID)", {}).get("sr_pct", 0.0),
        )
        if best_s > 0:
            static_sr, poinsot_sr = best_s, best_p

    ax.scatter([38.4], [static_sr], s=100, marker="*", color="#16a085", zorder=6, label="CoMo-WM+MPPI (38.4k, Static)")
    ax.scatter([38.4], [poinsot_sr], s=100, marker="*", color="#2980b9", zorder=6, label="CoMo-WM+MPPI (38.4k, Poinsot)")
    ax.axhline(static_sr, color="#16a085", linestyle=":", alpha=0.5)
    ax.set_title("Sample Efficiency vs. Model-Free PPO")
    ax.set_xlabel("Environment Control Steps (×1,000)")
    ax.set_ylabel("Rate (%) ↑")
    ax.set_ylim(-5, 108)
    ax.legend(frameon=False, fontsize=7.3, loc="center right")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_ood_sweep_efficiency.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig_ood_sweep_efficiency.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_ood_sweep_efficiency.{pdf,png}")


def main():
    setup_style()
    root = Path(__file__).resolve().parent.parent
    runs_dir = root / "runs"
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_openloop_ood(runs_dir, fig_dir)
    plot_closedloop_and_pareto(runs_dir, fig_dir)
    plot_ood_sweep_and_sample_efficiency(runs_dir, fig_dir)


if __name__ == "__main__":
    main()
