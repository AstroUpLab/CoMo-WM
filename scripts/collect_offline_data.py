"""Fast parallel offline trajectory collector for SpaceCapture open-loop World Model benchmarks.

Generates:
  - Train / ID-Val split: randomized base_mass_scale in [0.6, 2.0], target_mass_scale in [0.5, 2.0],
    spin in [-0.22, 0.22] rad/s across mixed behaviors (50% clean GJM-RNS oracle, 30% noisy contact/bump,
    20% smooth sinusoidal excitation).
  - OOD-Physics test split: extreme mass ratios [0.35, 0.5] U [2.5, 4.0] & faster Poinsot tumbling
    spin in [-0.40, 0.40] rad/s to rigorously evaluate physical out-of-distribution generalization.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Tuple

import mujoco
import numpy as np

from como_wm.baselines.gjm_rns_oracle import GJMRNSConfig, GJMRNSOracle
from como_wm.envs.space_capture import ASSET_PATH, SpaceCaptureConfig


def _quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    q = q / (np.linalg.norm(q) + 1e-8)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _extract_structured_step(model: mujoco.MjModel, data: mujoco.MjData) -> Dict[str, np.ndarray]:
    p_b = data.qpos[0:3].astype(np.float32)
    R_b = _quat_to_rotmat_np(data.qpos[3:7])
    v_b_body = (R_b.T @ data.qvel[0:3]).astype(np.float32)
    w_b_body = data.qvel[3:6].astype(np.float32)

    q = data.qpos[7:16].astype(np.float32)
    qd = data.qvel[6:15].astype(np.float32)

    p_o = data.qpos[16:19].astype(np.float32)
    R_o = _quat_to_rotmat_np(data.qpos[19:23])
    v_o_body = (R_o.T @ data.qvel[15:18]).astype(np.float32)
    w_o_body = data.qvel[18:21].astype(np.float32)

    lt_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "left_touch")])
    rt_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "right_touch")])
    in_contact = np.float32((data.sensordata[lt_adr] + data.sensordata[rt_adr]) > 0.1 or data.ncon > 0)

    return {
        "p_b": p_b,
        "R_b": R_b,
        "v_b_body": v_b_body,
        "w_b_body": w_b_body,
        "q": q,
        "qd": qd,
        "p_o": p_o,
        "R_o": R_o,
        "v_o_body": v_o_body,
        "w_o_body": w_o_body,
        "in_contact": in_contact,
    }


def _collect_episode(args: Tuple[int, bool, int]) -> Dict[str, np.ndarray]:
    ep_idx, is_ood, horizon = args
    rng = np.random.default_rng(10000 * int(is_ood) + ep_idx)
    cfg = SpaceCaptureConfig(task_mode="poinsot_tumble")

    model = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
    sat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
    tg_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_body")

    if not is_ood:
        bm_scale = float(rng.uniform(0.6, 2.0))
        tm_scale = float(rng.uniform(0.5, 2.0))
        spin_max = 0.22
    else:
        # Strict OOD mass ratio: either ultra-light satellite (strong coupling) or heavy satellite
        if rng.random() < 0.6:
            bm_scale = float(rng.uniform(0.30, 0.50))  # mass ratio 1.5:1 to 2.5:1 (very strong coupling!)
        else:
            bm_scale = float(rng.uniform(2.5, 4.0))
        tm_scale = float(rng.uniform(0.35, 3.0))
        spin_max = 0.40

    model.body_mass[sat_id] *= bm_scale
    model.body_inertia[sat_id] *= bm_scale
    model.body_mass[tg_id] *= tm_scale
    model.body_inertia[tg_id] *= tm_scale

    oracle = GJMRNSOracle(model, GJMRNSConfig())
    data = mujoco.MjData(model)

    data.qpos[0:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    data.qpos[7:14] = oracle.q_nom + rng.uniform(-0.12, 0.12, size=7)
    data.qpos[14:16] = [0.055, 0.055]

    t_pos = rng.uniform(cfg.target_pos_min, cfg.target_pos_max)
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax) + 1e-8
    ang = rng.uniform(-0.45, 0.45)
    t_quat = np.concatenate([[np.cos(0.5 * ang)], ax * np.sin(0.5 * ang)])
    data.qpos[16:23] = np.concatenate([t_pos, t_quat])

    data.qvel[15:18] = rng.uniform(-cfg.drift_vel_max, cfg.drift_vel_max, size=3)
    data.qvel[18:21] = rng.uniform(-spin_max, spin_max, size=3)
    mujoco.mj_forward(model, data)

    # Behavior type: 0 = clean oracle, 1 = noisy/contact bump oracle, 2 = smooth exploratory excitation
    u = rng.random()
    behavior = 0 if u < 0.50 else (1 if u < 0.80 else 2)
    freq = rng.uniform(1.0, 3.5, size=7)
    phase = rng.uniform(0.0, 2 * np.pi, size=7)
    amp = rng.uniform(0.25, 0.65, size=7)

    T = horizon + 1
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
            act[:7] = np.clip(act[:7] + rng.normal(0.0, 0.22, size=7), -1.0, 1.0)
            if rng.random() < 0.08:
                act[7] = -act[7]
        else:
            t = step * (cfg.n_substeps * model.opt.timestep)
            arm_a = amp * np.sin(freq * t + phase)
            grip_a = 0.8 if (step % 40 < 20) else -0.8
            act = np.concatenate([arm_a, [grip_a]]).astype(np.float32)

        grip_pos = 0.5 * (act[7] + 1.0) * 0.065
        data.ctrl[:7] = act[:7]
        data.ctrl[7:9] = grip_pos

        had_sub_contact = False
        for _ in range(cfg.n_substeps):
            mujoco.mj_step(model, data)
            if data.ncon > 0:
                had_sub_contact = True
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)

        s_next = _extract_structured_step(model, data)
        if had_sub_contact:
            s_next["in_contact"] = np.float32(1.0)
        for k in keys:
            buf[k].append(s_next[k])
        acts.append(act)

    out = {k: np.stack(buf[k], axis=0) for k in keys}
    out["actions"] = np.stack(acts, axis=0)
    out["base_mass_scale"] = np.float32(bm_scale)
    out["target_mass_scale"] = np.float32(tm_scale)
    return out


def collect_split(n_episodes: int, is_ood: bool, horizon: int = 120, n_workers: int = 16) -> Dict[str, np.ndarray]:
    tasks = [(i, is_ood, horizon) for i in range(n_episodes)]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        episodes = list(pool.map(_collect_episode, tasks))
    keys = episodes[0].keys()
    return {k: np.stack([ep[k] for ep in episodes], axis=0) for k in keys}


def main():
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = min(16, os.cpu_count() or 8)
    print(f"Collecting offline SpaceCapture trajectories using {n_workers} CPU workers...")

    train_data = collect_split(n_episodes=320, is_ood=False, horizon=120, n_workers=n_workers)
    val_id_data = collect_split(n_episodes=60, is_ood=False, horizon=120, n_workers=n_workers)
    val_ood_data = collect_split(n_episodes=60, is_ood=True, horizon=120, n_workers=n_workers)

    for name, d in [("train", train_data), ("val_id", val_id_data), ("val_ood", val_ood_data)]:
        path = out_dir / f"space_capture_{name}.npz"
        np.savez_compressed(path, **d)
        contact_rate = float(np.mean(d["in_contact"])) * 100.0
        size_mb = path.stat().st_size / (1024 * 1024)
        print(
            f"  Saved {path.name}: episodes={d['actions'].shape[0]}, "
            f"steps={d['actions'].shape[1]}, contact_frames={contact_rate:.1f}%, size={size_mb:.1f} MB"
        )


if __name__ == "__main__":
    main()
