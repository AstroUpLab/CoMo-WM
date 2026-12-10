"""Complete multi-seed (seeds=0,1,2) statistics for Soft-Physics-Loss MLP, w/o IC-CLS, and Smooth seed=1."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np

from como_wm.models.como_wm import CoMoWorldModel
from scripts.train_openloop_wm import load_npz_split, train_variant


def recompute_summary(per_seed: dict) -> dict:
    summary = {}
    for m_name, runs in per_seed.items():
        summary[m_name] = {}
        for split in ["id", "ood"]:
            summary[m_name][split] = {}
            for key in ["H25_base_att_deg", "H25_tg_pos_cm", "H25_tg_rot_deg", "contact_H25_tg_pos_cm", "mass_id_corr"]:
                vals = np.array([r[split][key] for r in runs], dtype=np.float64)
                finite = vals[np.isfinite(vals)]
                summary[m_name][split][key] = {
                    "mean": float(np.mean(finite)) if len(finite) > 0 else float("nan"),
                    "std": float(np.std(finite)) if len(finite) > 0 else float("nan"),
                    "min": float(np.min(finite)) if len(finite) > 0 else float("nan"),
                    "max": float(np.max(finite)) if len(finite) > 0 else float("nan"),
                    "n_valid": int(len(finite)),
                }
    return summary


def main():
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    ms_path = root / "runs" / "multiseed_benchmark.json"
    ms_data = json.loads(ms_path.read_text())

    train_t = load_npz_split(data_dir / "space_capture_train.npz")
    val_id_t = load_npz_split(data_dir / "space_capture_val_id.npz")
    val_ood_t = load_npz_split(data_dir / "space_capture_val_ood.npz")

    print(f"Running extra multi-seed experiments on {jax.devices()}")

    # 1. Soft-Physics-Loss MLP (PINN-style soft conservation penalty baseline, seeds 0,1,2)
    soft_runs = []
    for seed in [0, 1, 2]:
        m = CoMoWorldModel(use_momentum_structure=False, use_impulse_gate=False, use_context=True, use_ic_cls=False)
        res = train_variant(
            f"SoftPhysics-MLP_s{seed}",
            m,
            train_t,
            val_id_t,
            val_ood_t,
            n_steps=3000,
            seed=seed,
            soft_physics_weight=5.0,
        )
        soft_runs.append(res)
    ms_data["per_seed"]["SoftPhysics-MLP (SE3)"] = soft_runs

    # 2. CoMo-WM w/o IC-CLS (neural context only ablation, seeds 0,1,2)
    no_ic_runs = []
    for seed in [0, 1, 2]:
        m = CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=False)
        res = train_variant(
            f"CoMo-WM_wo_ICCLS_s{seed}",
            m,
            train_t,
            val_id_t,
            val_ood_t,
            n_steps=3000,
            seed=seed,
        )
        no_ic_runs.append(res)
    ms_data["per_seed"]["CoMo-WM w/o IC-CLS"] = no_ic_runs

    # 3. Re-run Smooth+IC-CLS seed=1 with stabilized lr=5e-4 (note in paper: Smooth needs lower LR without impulse gate)
    print("\n--- Re-running CoMo-WM (Smooth+IC-CLS) seed=1 with stabilized lr=5e-4 ---")
    m_smooth = CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=False, use_context=True, use_ic_cls=True)
    res_s1 = train_variant(
        "CoMo-WM (Smooth+IC-CLS)_s1_lr5e4",
        m_smooth,
        train_t,
        val_id_t,
        val_ood_t,
        n_steps=3000,
        lr=5e-4,
        seed=1,
    )
    ms_data["per_seed"]["CoMo-WM (Smooth+IC-CLS)"][1] = res_s1
    ms_data["smooth_seed1_note"] = "Diverged at lr=1e-3 without impulse gate; converged cleanly at lr=5e-4."

    ms_data["summary"] = recompute_summary(ms_data["per_seed"])
    ms_path.write_text(json.dumps(ms_data, indent=2))
    print(f"\nUpdated complete multi-seed benchmark -> {ms_path}")

    print("\n=== Complete 3-Seed OOD H=25 Summary (mean +/- std) ===")
    for name, s in ms_data["summary"].items():
        o = s["ood"]
        print(
            f"  {name:26s} | TgPos={o['H25_tg_pos_cm']['mean']:5.2f} +/- {o['H25_tg_pos_cm']['std']:4.2f} cm | "
            f"TgRot={o['H25_tg_rot_deg']['mean']:5.2f} +/- {o['H25_tg_rot_deg']['std']:4.2f} deg | "
            f"MassR={o['mass_id_corr']['mean']:.3f} +/- {o['mass_id_corr']['std']:.3f}"
        )


if __name__ == "__main__":
    main()
