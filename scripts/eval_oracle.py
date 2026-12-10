"""Evaluate Privileged Analytic GJM-RNS Oracle across all SpaceCapture task modes."""

from __future__ import annotations

import mujoco
import numpy as np

from como_wm.baselines.gjm_rns_oracle import GJMRNSConfig, GJMRNSOracle
from como_wm.envs.space_capture import ASSET_PATH, SpaceCaptureConfig


def run_eval(task_mode: str, n_episodes: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    cfg = SpaceCaptureConfig(task_mode=task_mode)
    model = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
    oracle = GJMRNSOracle(model, GJMRNSConfig())

    ee_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    tg_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "target_grasp_site")
    lt_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "left_touch")])
    rt_adr = int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "right_touch")])

    captured_list = []
    ejected_list = []
    max_att_list = []
    peak_force_list = []
    min_pos_list = []

    for _ in range(n_episodes):
        data = mujoco.MjData(model)
        data.qpos[0:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        data.qpos[7:14] = oracle.q_nom + rng.uniform(-0.08, 0.08, size=7)
        data.qpos[14:16] = [0.055, 0.055]

        t_pos = rng.uniform(cfg.target_pos_min, cfg.target_pos_max)
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax) + 1e-8
        ang = rng.uniform(-0.4, 0.4)
        t_quat = np.concatenate([[np.cos(0.5 * ang)], ax * np.sin(0.5 * ang)])
        data.qpos[16:23] = np.concatenate([t_pos, t_quat])

        if task_mode == "drift_spin":
            data.qvel[15:18] = rng.uniform(-cfg.drift_vel_max, cfg.drift_vel_max, size=3)
            data.qvel[18:21] = [0.0, 0.0, rng.uniform(-cfg.spin_vel_max, cfg.spin_vel_max)]
        elif task_mode == "poinsot_tumble":
            data.qvel[15:18] = rng.uniform(-cfg.drift_vel_max, cfg.drift_vel_max, size=3)
            data.qvel[18:21] = rng.uniform(-cfg.spin_vel_max, cfg.spin_vel_max, size=3)

        mujoco.mj_forward(model, data)

        had_contact = False
        hold = 0
        captured = False
        ejected = False
        max_att = 0.0
        peak_f = 0.0
        min_pos = 10.0

        for _step in range(cfg.max_steps):
            act = oracle.act(data)
            grip_pos = 0.5 * (act[7] + 1.0) * 0.065
            data.ctrl[:7] = act[:7]
            data.ctrl[7:9] = grip_pos

            for _sub in range(cfg.n_substeps):
                mujoco.mj_step(model, data)
                f = float(data.sensordata[lt_adr] + data.sensordata[rt_adr])
                peak_f = max(peak_f, f)
                if f > 0.2:
                    had_contact = True

            p_ee = data.site_xpos[ee_sid]
            p_tg = data.site_xpos[tg_sid]
            dist = float(np.linalg.norm(p_tg - p_ee))
            min_pos = min(min_pos, dist)

            v_ee_6 = np.zeros(6)
            v_tg_6 = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, ee_sid, v_ee_6, 0)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, tg_sid, v_tg_6, 0)
            rel_vel = float(np.linalg.norm(v_tg_6[3:6] - v_ee_6[3:6]))

            w_b = np.clip(abs(data.qpos[3]), 0.0, 1.0)
            att_deg = float(2.0 * np.arccos(w_b) * 180.0 / np.pi)
            max_att = max(max_att, att_deg)

            both_f = (data.sensordata[lt_adr] > 0.1) and (data.sensordata[rt_adr] > 0.1)
            closed = (data.qpos[14] < 0.025) and (data.qpos[15] < 0.025)
            inst_cap = (dist < cfg.capture_pos_tol) and (rel_vel < cfg.capture_vel_tol) and both_f and closed
            hold = hold + 1 if inst_cap else 0
            if hold >= 10:
                captured = True
            if had_contact and (dist > cfg.ejection_dist_tol) and not inst_cap:
                ejected = True
                break

        captured_list.append(float(captured))
        ejected_list.append(float(ejected))
        max_att_list.append(max_att)
        peak_force_list.append(peak_f)
        min_pos_list.append(min_pos)

    print(
        f"[{task_mode:14s}] SR={100*np.mean(captured_list):5.1f}% | "
        f"Non-Eject={100*(1-np.mean(ejected_list)):5.1f}% | "
        f"MaxBaseAtt={np.mean(max_att_list):5.2f} deg | "
        f"PeakForce={np.mean(peak_force_list):6.2f} N | "
        f"MinDist={np.mean(min_pos_list):.3f} m"
    )


if __name__ == "__main__":
    for mode in ["static_float", "drift_spin", "poinsot_tumble"]:
        run_eval(mode, n_episodes=15)
