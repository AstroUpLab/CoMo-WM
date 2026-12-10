"""Week 5 Multi-Domain Generalization Benchmark: AquaGrasp (Dissipative) & AeroGrasp (Gravity-Coupled).

Verifies that CoMo-WM (with regularized external dissipation d_ext) is NOT limited to zero-gravity
space robotics, but generalizes cleanly across all free-base coupled manipulation regimes:
  - AquaGrasp-MJX: Neutrally buoyant ROV + 7-DoF arm + quadratic hydrodynamic drag
  - AeroGrasp-MJX: 9.81 m/s^2 gravity-coupled heavy-lift UAV + 7-DoF arm
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Tuple

import jax
import mujoco
import numpy as np

from como_wm.baselines.gjm_rns_oracle import GJMRNSConfig, GJMRNSOracle
from como_wm.envs.multi_domain import DomainName, apply_domain_external_forces, get_domain_xml
from como_wm.envs.space_capture import SpaceCaptureConfig
from como_wm.models.como_wm import CoMoWorldModel
from scripts.collect_offline_data import _extract_structured_step
from scripts.train_openloop_wm import load_npz_split, train_variant


def _collect_domain_episode(args: Tuple[DomainName, int, bool, int]) -> Dict[str, np.ndarray]:
    domain, ep_idx, is_ood, horizon = args
    rng = np.random.default_rng(50000 * int(is_ood) + 1000 * (0 if domain == "aqua" else 1) + ep_idx)
    cfg = SpaceCaptureConfig(task_mode="poinsot_tumble")

    xml = get_domain_xml(domain)
    model = mujoco.MjModel.from_xml_path(str(xml))
    sat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
    tg_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_body")

    if not is_ood:
        bm_scale = float(rng.uniform(0.7, 1.8))
        tm_scale = float(rng.uniform(0.6, 1.8))
        spin_max = 0.20
    else:
        bm_scale = float(rng.uniform(0.40, 0.55) if rng.random() < 0.6 else rng.uniform(2.2, 3.2))
        tm_scale = float(rng.uniform(0.4, 2.5))
        spin_max = 0.35

    model.body_mass[sat_id] *= bm_scale
    model.body_inertia[sat_id] *= bm_scale
    model.body_mass[tg_id] *= tm_scale
    model.body_inertia[tg_id] *= tm_scale

    oracle = GJMRNSOracle(model, GJMRNSConfig())
    data = mujoco.MjData(model)
    z0 = 2.0 if domain == "aero" else 0.0

    data.qpos[0:7] = [0.0, 0.0, z0, 1.0, 0.0, 0.0, 0.0]
    data.qpos[7:14] = oracle.q_nom + rng.uniform(-0.10, 0.10, size=7)
    data.qpos[14:16] = [0.055, 0.055]

    t_pos = rng.uniform(cfg.target_pos_min, cfg.target_pos_max)
    t_pos[2] += z0
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax) + 1e-8
    ang = rng.uniform(-0.4, 0.4)
    t_quat = np.concatenate([[np.cos(0.5 * ang)], ax * np.sin(0.5 * ang)])
    data.qpos[16:23] = np.concatenate([t_pos, t_quat])
    data.qvel[15:18] = rng.uniform(-0.03, 0.03, size=3)
    data.qvel[18:21] = rng.uniform(-spin_max, spin_max, size=3)
    mujoco.mj_forward(model, data)

    u = rng.random()
    behavior = 0 if u < 0.55 else (1 if u < 0.85 else 2)
    freq = rng.uniform(1.0, 3.0, size=7)
    phase = rng.uniform(0.0, 2 * np.pi, size=7)
    amp = rng.uniform(0.2, 0.5, size=7)

    keys = ["p_b", "R_b", "v_b_body", "w_b_body", "q", "qd", "p_o", "R_o", "v_o_body", "w_o_body", "in_contact"]
    buf = {k: [] for k in keys}
    acts = []

    s0 = _extract_structured_step(model, data)
    for k in keys:
        buf[k].append(s0[k])

    for step in range(horizon):
        if behavior == 0:
            act = oracle.act(data)
        elif behavior == 1:
            act = oracle.act(data)
            act[:7] = np.clip(act[:7] + rng.normal(0.0, 0.18, size=7), -1.0, 1.0)
        else:
            t = step * (cfg.n_substeps * model.opt.timestep)
            arm_a = amp * np.sin(freq * t + phase)
            act = np.concatenate([arm_a, [0.8]]).astype(np.float32)

        data.ctrl[:7] = act[:7]
        data.ctrl[7:9] = 0.5 * (act[7] + 1.0) * 0.065

        had_c = False
        for _ in range(cfg.n_substeps):
            apply_domain_external_forces(domain, model, data, sat_id, tg_id, hover_z_ref=z0)
            mujoco.mj_step(model, data)
            if data.ncon > 0:
                had_c = True
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)

        sn = _extract_structured_step(model, data)
        if had_c:
            sn["in_contact"] = np.float32(1.0)
        for k in keys:
            buf[k].append(sn[k])
        acts.append(act)

    out = {k: np.stack(buf[k], axis=0) for k in keys}
    out["actions"] = np.stack(acts, axis=0)
    out["base_mass_scale"] = np.float32(bm_scale)
    out["target_mass_scale"] = np.float32(tm_scale)
    return out


def collect_domain_dataset(domain: DomainName, out_dir: Path, n_workers: int = 16):
    for split, n_ep, is_ood in [("train", 200, False), ("val_id", 40, False), ("val_ood", 40, True)]:
        path = out_dir / f"{domain}_{split}.npz"
        if path.exists():
            continue
        tasks = [(domain, i, is_ood, 100) for i in range(n_ep)]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            eps = list(pool.map(_collect_domain_episode, tasks))
        stacked = {k: np.stack([e[k] for e in eps], axis=0) for k in eps[0].keys()}
        np.savez_compressed(path, **stacked)
        print(f"  Saved {path.name}: episodes={n_ep}, contact={100*float(np.mean(stacked['in_contact'])):.1f}%")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["aqua", "aero"])
    parser.add_argument("--force-recollect", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    n_workers = min(16, os.cpu_count() or 8)

    out_path = root / "runs" / "multidomain_benchmark.json"
    all_results = json.loads(out_path.read_text()) if out_path.exists() else {}

    for domain in args.domains:
        print(f"\n==================== Domain: {domain.upper()} ====================")
        if args.force_recollect:
            for split in ["train", "val_id", "val_ood"]:
                p = data_dir / f"{domain}_{split}.npz"
                if p.exists():
                    p.unlink()
        collect_domain_dataset(domain, data_dir, n_workers=n_workers)
        tr = load_npz_split(data_dir / f"{domain}_train.npz")
        vi = load_npz_split(data_dir / f"{domain}_val_id.npz")
        vo = load_npz_split(data_dir / f"{domain}_val_ood.npz")

        variants = [
            (
                f"{domain}_CoMo-WM (d_ext)",
                CoMoWorldModel(
                    use_momentum_structure=True,
                    use_impulse_gate=True,
                    use_context=True,
                    use_ic_cls=True,
                    allow_external_dissipation=True,
                ),
            ),
            (
                f"{domain}_BlackBox-MLP",
                CoMoWorldModel(
                    use_momentum_structure=False,
                    use_impulse_gate=False,
                    use_context=True,
                    use_ic_cls=False,
                    allow_external_dissipation=False,
                ),
            ),
        ]
        all_results[domain] = {}
        for name, model in variants:
            print(f"\n--- Training {name} ---")
            all_results[domain][name] = train_variant(name, model, tr, vi, vo, n_steps=3000)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved multi-domain benchmark results -> {out_path}")


if __name__ == "__main__":
    main()
