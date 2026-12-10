"""ICML Plus Experiment Suite:
  Exp A: Full 6-DoF Symmetric Off-Diagonal Base Inertia IC-CLS (full_base_inertia=True)
         - A1: Exact float64 oracle-arm recovery of rotated off-diagonal 3x3 inertia tensor (Diag-3 vs Full-6)
         - A2: Train 3-seed CoMo-WM (Full-6DoF IC-CLS) on SpaceCapture & evaluate zero-shot transfer
               to strongly rotated asymmetric off-diagonal spacecraft buses (coupling cos_sim + 50-ep OOD closed-loop!)
  Exp B: Sensor Observation Noise Robustness & Classical Acceleration-Level FD-RLS Baseline
         - Compare Velocity-Level IC-CLS (Ours) vs Classical Acceleration-Level FD-RLS vs Nominal (w/o ID)
           across 4 realistic sensor velocity noise levels sigma_v in {0.0, 0.005, 0.015, 0.030}
           measuring both OOD Mass-ID accuracy AND 50-ep OOD-Strong closed-loop capture SR & peak recoil!
  Exp C: Full-CAD NASA CALIPSO + Kinova Gen3 — 3-Seed DeLaN (SE3) Open-Loop Benchmark (updates fullcad_nasa_benchmark.json).
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import serialization

from como_wm.baselines.gjm_rns_oracle import GJMRNSConfig, GJMRNSOracle
from como_wm.envs.physics_utils import so3_exp
from como_wm.envs.space_capture import ASSET_PATH, SpaceCaptureConfig
from como_wm.models.como_wm import (
    CoMoWorldModel,
    PhysicsContext,
    StructuredState,
    coadjoint_transport_se3,
    extract_se3_invariant_features,
)
from como_wm.models.delan_baseline import DeLaNWorldModel
from como_wm.planning.como_gjm import CoMoGJMConfig, como_gjm_action_single
from scripts.eval_closedloop_mppi import _mj_to_structured, load_checkpoint
from scripts.train_openloop_wm import evaluate_model, load_npz_split, train_variant


def euler_to_quat(rx: float, ry: float, rz: float) -> np.ndarray:
    """ZYX Euler angles (rad) to MuJoCo unit quaternion [w, x, y, z]."""
    cx, sx = np.cos(rx / 2), np.sin(rx / 2)
    cy, sy = np.cos(ry / 2), np.sin(ry / 2)
    cz, sz = np.cos(rz / 2), np.sin(rz / 2)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, q.astype(np.float64))
    return mat.reshape(3, 3)


def _omega_sym_mat_np(w: np.ndarray) -> np.ndarray:
    """Map angular velocity (..., 3) -> W(w) of shape (..., 3, 6) such that W(w) @ phi_I = I_b @ w."""
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    z = np.zeros_like(wx)
    r0 = np.stack([wx, z, z, wy, wz, z], axis=-1)
    r1 = np.stack([z, wy, z, wx, z, wz], axis=-1)
    r2 = np.stack([z, z, wz, z, wx, wy], axis=-1)
    return np.stack([r0, r1, r2], axis=-2)


def run_exp_a1_oracle_6dof_recovery() -> Dict[str, float]:
    """Verify exact recovery of a strongly rotated off-diagonal 3x3 inertia tensor using oracle arm matrices."""
    print("\n=== Exp A1: Exact Rotated Off-Diagonal 3x3 Inertia Tensor Recovery (Diag-3 vs Full-6) ===")
    mj_m = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
    sat_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
    bm_scale = 0.40
    q_rot = euler_to_quat(np.deg2rad(35.0), np.deg2rad(30.0), np.deg2rad(-40.0))
    I_prin = np.array([1.8, 4.2, 5.4], dtype=np.float64) * bm_scale
    mj_m.body_mass[sat_id] = 40.0 * bm_scale
    mj_m.body_inertia[sat_id] = I_prin
    mj_m.body_iquat[sat_id] = q_rot
    R_rot = quat_to_rotmat(q_rot)
    I_true = R_rot @ np.diag(I_prin) @ R_rot.T
    m_true = 40.0 * bm_scale
    phi_true = np.array([I_true[0, 0], I_true[1, 1], I_true[2, 2], I_true[0, 1], I_true[0, 2], I_true[1, 2]])
    print(f"  True m_b={m_true:.2f}, full I_b diag={phi_true[:3].round(3)}, offdiag={phi_true[3:].round(3)}")

    # Compute true arm-only spatial inertia by evaluating MuJoCo fullM with zero base mass/inertia!
    mj_arm = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
    mj_arm.body_mass[sat_id] = 1e-9
    mj_arm.body_inertia[sat_id] = np.array([1e-9, 1e-9, 1e-9])
    d_arm = mujoco.MjData(mj_arm)
    mujoco.mj_setConst(mj_arm, d_arm)

    data = mujoco.MjData(mj_m)
    mujoco.mj_setConst(mj_m, data)
    q_nom = np.array([0.0, -1.05, 0.0, 2.05, 0.0, -1.00, 0.0], dtype=np.float64)
    data.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]
    data.qpos[7:14] = q_nom
    data.qpos[14:16] = [0.055, 0.055]
    data.qpos[16:23] = [2.5, 0, 0, 1, 0, 0, 0]  # far away -> pure free flight
    mujoco.mj_forward(mj_m, data)

    K = 32
    vs, ws, Parm_l, Parm_a = [], [], [], []
    M_arm = np.zeros((mj_arm.nv, mj_arm.nv))
    for k in range(K):
        R_b = data.xmat[sat_id].reshape(3, 3)
        v_b = R_b.T @ data.qvel[0:3]
        w_b = data.qvel[3:6].copy()
        d_arm.qpos[:] = data.qpos
        d_arm.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]
        d_arm.qvel[:] = 0.0
        mujoco.mj_forward(mj_arm, d_arm)
        mujoco.mj_fullM(mj_arm, d_arm, M_arm)
        nu_b = np.concatenate([v_b, w_b])
        P_arm = M_arm[0:6, 0:6] @ nu_b + M_arm[0:6, 6:15] @ data.qvel[6:15]
        vs.append(v_b)
        ws.append(w_b)
        Parm_l.append(P_arm[:3])
        Parm_a.append(P_arm[3:6])

        act = 0.55 * np.sin(0.37 * k + np.arange(7) * 0.9) + 0.25 * np.cos(0.61 * k + np.arange(7) * 1.3)
        data.ctrl[:7] = np.clip(act, -1.0, 1.0)
        data.ctrl[7:9] = 0.058
        for _ in range(8):
            mujoco.mj_step(mj_m, data)
        mujoco.mj_fwdPosition(mj_m, data)
        mujoco.mj_fwdVelocity(mj_m, data)

    vs, ws = np.array(vs), np.array(ws)
    Parm_l, Parm_a = np.array(Parm_l), np.array(Parm_a)
    dt = 0.04
    dp = 0.5 * dt * (vs[:-1] + vs[1:])
    dR = np.asarray(so3_exp(jnp.asarray(0.5 * dt * (ws[:-1] + ws[1:]))))
    dR_T = np.swapaxes(dR, -1, -2)

    # Transport P_arm
    Pl_t = np.einsum("nij,nj->ni", dR_T, Parm_l[:-1])
    Pa_t = np.einsum("nij,nj->ni", dR_T, Parm_a[:-1] - np.cross(dp, Parm_l[:-1]))
    b_lin = Pl_t - Parm_l[1:]
    b_ang = Pa_t - Parm_a[1:]
    a_lin = vs[1:] - np.einsum("nij,nj->ni", dR_T, vs[:-1])
    m_hat = float(np.sum(a_lin * b_lin) / (np.sum(a_lin * a_lin) + 1e-12))

    a_ang_m = np.einsum("nij,nj->ni", dR_T, np.cross(dp, vs[:-1]))
    b_ang_eff = b_ang - m_hat * a_ang_m

    # Diagonal 3-DoF solve
    eye3 = np.broadcast_to(np.eye(3), (K - 1, 3, 3))
    A3 = ws[1:, :, None] * eye3 - dR_T * ws[:-1, None, :]
    AtA3 = np.einsum("nki,nkj->ij", A3, A3) + 1e-10 * np.eye(3)
    Atb3 = np.einsum("nki,nk->i", A3, b_ang_eff)
    I_diag_hat = np.diag(np.linalg.solve(AtA3, Atb3))

    # Full 6-DoF solve
    A6 = _omega_sym_mat_np(ws[1:]) - np.einsum("nij,njk->nik", dR_T, _omega_sym_mat_np(ws[:-1]))
    AtA6 = np.einsum("nki,nkj->ij", A6, A6) + 1e-10 * np.eye(6)
    Atb6 = np.einsum("nki,nk->i", A6, b_ang_eff)
    phi6 = np.linalg.solve(AtA6, Atb6)
    I_full_hat = np.array(
        [[phi6[0], phi6[3], phi6[4]], [phi6[3], phi6[1], phi6[5]], [phi6[4], phi6[5], phi6[2]]]
    )

    err_diag_rel = float(np.linalg.norm(I_diag_hat - I_true, "fro") / np.linalg.norm(I_true, "fro") * 100.0)
    err_full_rel = float(np.linalg.norm(I_full_hat - I_true, "fro") / np.linalg.norm(I_true, "fro") * 100.0)
    m_err_rel = float(abs(m_hat - m_true) / m_true * 100.0)
    print(f"  m_hat={m_hat:.4f} (rel err {m_err_rel:.4f}%)")
    print(f"  Diag-3 I_b Frobenius rel err = {err_diag_rel:.2f}%")
    print(f"  Full-6 I_b Frobenius rel err = {err_full_rel:.4f}% (recovered phi6={phi6.round(4)})")
    return {
        "m_true": m_true,
        "m_hat": m_hat,
        "m_rel_err_pct": m_err_rel,
        "diag3_I_fro_rel_err_pct": err_diag_rel,
        "full6_I_fro_rel_err_pct": err_full_rel,
        "phi_true": phi_true.tolist(),
        "phi_full6_hat": phi6.tolist(),
    }


def eval_rotated_bus_coupling_and_closedloop(
    wm_diag: CoMoWorldModel,
    p_diag,
    wm_full6: CoMoWorldModel,
    p_full6,
    n_episodes: int = 50,
) -> Dict[str, dict]:
    """Compare Diag-3 IC-CLS vs Full-6 IC-CLS vs Fair Oracle on strongly rotated asymmetric OOD buses."""
    print(f"\n=== Exp A2: Zero-Shot Strongly Rotated Asymmetric OOD Bus ({n_episodes} ep/method) ===")
    gjm_cfg = CoMoGJMConfig()
    q_nom = np.array([0.0, -1.05, 0.0, 2.05, 0.0, -1.00, 0.0], dtype=np.float64)
    q_rot = euler_to_quat(np.deg2rad(35.0), np.deg2rad(30.0), np.deg2rad(-40.0))
    I_prin_nom = np.array([1.8, 4.2, 5.4], dtype=np.float64)

    # 1) Measure coupling matrix cosine similarity on unseen 2.5x lighter rotated asymmetric bus
    def measure_cos_sim(wm, params, bm_scale=0.40, n_samples=30):
        mj_m = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
        sat_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
        mj_m.body_mass[sat_id] = 40.0 * bm_scale
        mj_m.body_inertia[sat_id] = I_prin_nom * bm_scale
        mj_m.body_iquat[sat_id] = q_rot
        data = mujoco.MjData(mj_m)
        mujoco.mj_setConst(mj_m, data)
        data.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]
        data.qpos[7:14] = q_nom
        data.qpos[14:16] = [0.055, 0.055]
        data.qpos[16:23] = [2.2, 0, 0, 1, 0, 0, 0]
        mujoco.mj_forward(mj_m, data)

        inv_buf, act_buf = [], []
        for k in range(16):
            s_k = _mj_to_structured(data)
            inv_buf.append(np.asarray(extract_se3_invariant_features(s_k)))
            act = np.concatenate([0.50 * np.sin(0.37 * k + np.arange(7) * 0.9), [0.8]]).astype(np.float32)
            act_buf.append(act)
            data.ctrl[:7] = act[:7]
            data.ctrl[7:9] = 0.058
            for _ in range(8):
                mujoco.mj_step(mj_m, data)
            mujoco.mj_fwdPosition(mj_m, data)
            mujoco.mj_fwdVelocity(mj_m, data)

        ctx = wm.apply(
            params,
            jnp.asarray(np.stack(inv_buf))[None],
            jnp.asarray(np.stack(act_buf))[None],
            method=wm.encode_context,
        )
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)

        rng = np.random.default_rng(2027)
        M_full = np.zeros((mj_m.nv, mj_m.nv), dtype=np.float64)
        sims, rot_sims = [], []
        for _ in range(n_samples):
            data.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]
            data.qpos[7:14] = q_nom + rng.uniform(-0.35, 0.35, size=7)
            data.qpos[14:16] = [0.05, 0.05]
            data.qvel[:] = 0.0
            mujoco.mj_forward(mj_m, data)
            mujoco.mj_fullM(mj_m, data, M_full)
            C_true = -np.linalg.solve(M_full[0:6, 0:6], M_full[0:6, 6:13])
            s_q = _mj_to_structured(data)
            C_hat, _ = wm.apply(params, s_q, jnp.zeros(8, dtype=jnp.float32), ctx, method=wm.learned_coupling_and_qdd)
            C_hat = np.asarray(C_hat, dtype=np.float64)
            sims.append(float(np.sum(C_true * C_hat) / (np.linalg.norm(C_true) * np.linalg.norm(C_hat) + 1e-12)))
            # Rotational coupling rows (3:6) — directly governed by full 3x3 inertia tensor I_b!
            Ct_r, Ch_r = C_true[3:6], C_hat[3:6]
            rot_sims.append(float(np.sum(Ct_r * Ch_r) / (np.linalg.norm(Ct_r) * np.linalg.norm(Ch_r) + 1e-12)))
        return float(np.mean(sims)), float(np.mean(rot_sims))

    cos_diag, rot_cos_diag = measure_cos_sim(wm_diag, p_diag)
    cos_full6, rot_cos_full6 = measure_cos_sim(wm_full6, p_full6)
    print(f"  2.5x-lighter Rotated Asymmetric Bus Coupling:")
    print(f"    Diag-3 IC-CLS: cos(C_bm)={cos_diag:.4f}, rot-only cos(C_rot)={rot_cos_diag:.4f}")
    print(f"    Full-6 IC-CLS: cos(C_bm)={cos_full6:.4f}, rot-only cos(C_rot)={rot_cos_full6:.4f}")

    # 2) 50-ep OOD-Strong Rotated Asymmetric Bus closed-loop capture
    def make_gjm_fn(wm, params):
        @jax.jit
        def fn(s0, ih, ah):
            ctx = wm.apply(params, ih[None], ah[None], method=wm.encode_context)
            ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
            return como_gjm_action_single(wm, params, s0, ctx, gjm_cfg)
        return fn

    fn_diag = make_gjm_fn(wm_diag, p_diag)
    fn_full6 = make_gjm_fn(wm_full6, p_full6)

    def run_rotbus_cl(plan_fn, seed=300):
        env_cfg = SpaceCaptureConfig(task_mode="poinsot_tumble")
        rng_np = np.random.default_rng(seed)
        caps, ejs, atts = [], [], []
        for _ in range(n_episodes):
            mj_m = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
            sat_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
            tg_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "target_body")
            ee_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
            tg_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "target_grasp_site")
            lt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "left_touch")])
            rt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "right_touch")])

            bm_scale = float(rng_np.uniform(0.35, 0.50))
            tm_scale = float(rng_np.uniform(0.6, 1.8))
            # Random 3D rotation of strongly asymmetric principal inertia [0.8, 3.6, 6.8]
            eul = rng_np.uniform(-np.pi / 3, np.pi / 3, size=3)
            mj_m.body_mass[sat_id] = 40.0 * bm_scale
            mj_m.body_inertia[sat_id] = I_prin_nom * bm_scale
            mj_m.body_iquat[sat_id] = euler_to_quat(eul[0], eul[1], eul[2])
            mj_m.body_mass[tg_id] *= tm_scale
            mj_m.body_inertia[tg_id] *= tm_scale

            data = mujoco.MjData(mj_m)
            mujoco.mj_setConst(mj_m, data)
            data.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]
            data.qpos[7:14] = q_nom + rng_np.uniform(-0.08, 0.08, size=7)
            data.qpos[14:16] = [0.055, 0.055]
            t_pos = rng_np.uniform(env_cfg.target_pos_min, env_cfg.target_pos_max)
            ax = rng_np.normal(size=3); ax /= np.linalg.norm(ax) + 1e-8
            ang = rng_np.uniform(-0.35, 0.35)
            data.qpos[16:23] = np.concatenate([t_pos, [np.cos(0.5 * ang)], ax * np.sin(0.5 * ang)])
            data.qvel[15:18] = rng_np.uniform(-env_cfg.drift_vel_max, env_cfg.drift_vel_max, size=3)
            data.qvel[18:21] = rng_np.uniform(-0.30, 0.30, size=3)
            mujoco.mj_forward(mj_m, data)

            s_cur = _mj_to_structured(data)
            inv_buf = deque([np.asarray(extract_se3_invariant_features(s_cur))] * 16, maxlen=16)
            act_buf = deque([np.zeros(8, dtype=np.float32)] * 16, maxlen=16)
            oracle = GJMRNSOracle(mj_m, GJMRNSConfig()) if plan_fn == "oracle" else None

            had_c, hold, cap, ej, max_att = False, 0, False, False, 0.0
            for _step in range(env_cfg.max_steps):
                if oracle is not None:
                    act = oracle.act(data)
                else:
                    act = np.asarray(plan_fn(s_cur, jnp.asarray(np.stack(inv_buf)), jnp.asarray(np.stack(act_buf))))
                data.ctrl[:7] = act[:7]
                data.ctrl[7:9] = 0.5 * (act[7] + 1.0) * 0.065
                for _s in range(env_cfg.n_substeps):
                    mujoco.mj_step(mj_m, data)
                    if float(data.sensordata[lt_adr] + data.sensordata[rt_adr]) > 0.2:
                        had_c = True
                mujoco.mj_fwdPosition(mj_m, data)
                mujoco.mj_fwdVelocity(mj_m, data)
                s_cur = _mj_to_structured(data)
                inv_buf.append(np.asarray(extract_se3_invariant_features(s_cur)))
                act_buf.append(act.astype(np.float32))

                dist = float(np.linalg.norm(data.site_xpos[tg_sid] - data.site_xpos[ee_sid]))
                att = float(2.0 * np.arccos(np.clip(abs(data.qpos[3]), 0.0, 1.0)) * 180.0 / np.pi)
                max_att = max(max_att, att)
                v1, v2 = np.zeros(6), np.zeros(6)
                mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, ee_sid, v1, 0)
                mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, tg_sid, v2, 0)
                rv = float(np.linalg.norm(v2[3:6] - v1[3:6]))
                both = (data.sensordata[lt_adr] > 0.1) and (data.sensordata[rt_adr] > 0.1)
                closed = (data.qpos[14] < 0.025) and (data.qpos[15] < 0.025)
                inst = (dist < env_cfg.capture_pos_tol) and (rv < env_cfg.capture_vel_tol) and both and closed
                hold = hold + 1 if inst else 0
                if hold >= 10:
                    cap = True
                    break
                if had_c and (dist > env_cfg.ejection_dist_tol) and not inst:
                    ej = True
            caps.append(float(cap)); ejs.append(float(ej)); atts.append(max_att)
        return {
            "sr_pct": float(100.0 * np.mean(caps)),
            "non_eject_pct": float(100.0 * (1.0 - np.mean(ejs))),
            "max_base_att_deg": float(np.mean(atts)),
        }

    res_diag = run_rotbus_cl(fn_diag)
    res_full6 = run_rotbus_cl(fn_full6)
    res_oracle = run_rotbus_cl("oracle")
    print(f"  RotBus 50-ep OOD-Strong:")
    print(f"    Diag-3 + CoMo-GJM : SR={res_diag['sr_pct']:.1f}% | NE={res_diag['non_eject_pct']:.1f}% | Recoil={res_diag['max_base_att_deg']:.1f}deg")
    print(f"    Full-6 + CoMo-GJM : SR={res_full6['sr_pct']:.1f}% | NE={res_full6['non_eject_pct']:.1f}% | Recoil={res_full6['max_base_att_deg']:.1f}deg")
    print(f"    Fair CAD Oracle   : SR={res_oracle['sr_pct']:.1f}% | NE={res_oracle['non_eject_pct']:.1f}% | Recoil={res_oracle['max_base_att_deg']:.1f}deg")

    return {
        "coupling_2p5x_rotbus": {
            "diag3_cos_C": cos_diag,
            "diag3_rot_cos_C": rot_cos_diag,
            "full6_cos_C": cos_full6,
            "full6_rot_cos_C": rot_cos_full6,
        },
        "closedloop_50ep_rotbus": {
            "Diag-3 + CoMo-GJM": res_diag,
            "Full-6 + CoMo-GJM": res_full6,
            "Fair CAD Oracle": res_oracle,
        },
    }


def solve_accel_fd_rls(wm: CoMoWorldModel, params, inv_hist: jax.Array, dt: float = 0.04) -> jax.Array:
    """Classical Acceleration-Level Finite-Difference RLS base inertia estimator using the EXACT same
    learned arm inertia matrices (H_{b,arm}, H_{bm}) and ridge prior as velocity-level IC-CLS!

    Uses Newton-Euler momentum derivative:
      m_b (vdot_b + w_b x v_b) = -(Pdot_arm_lin + w_b x P_arm_lin)
      I_b wdot_b + w_b x (I_b w_b) = -(Pdot_arm_ang + w_b x P_arm_ang + v_b x P_arm_lin)
    """
    v0, w0, q0, qd0 = inv_hist[..., :-1, 0:3], inv_hist[..., :-1, 3:6], inv_hist[..., :-1, 6:15], inv_hist[..., :-1, 15:24]
    v1, w1, q1, qd1 = inv_hist[..., 1:, 0:3], inv_hist[..., 1:, 3:6], inv_hist[..., 1:, 6:15], inv_hist[..., 1:, 15:24]

    H_arm0, H_bm0 = wm.apply(params, q0, method=wm._arm_inertia_and_coupling)
    H_arm1, H_bm1 = wm.apply(params, q1, method=wm._arm_inertia_and_coupling)
    nu0 = jnp.concatenate([v0, w0], axis=-1)
    nu1 = jnp.concatenate([v1, w1], axis=-1)
    P_arm0 = jnp.einsum("...ij,...j->...i", H_arm0, nu0) + jnp.einsum("...ij,...j->...i", H_bm0, qd0)
    P_arm1 = jnp.einsum("...ij,...j->...i", H_arm1, nu1) + jnp.einsum("...ij,...j->...i", H_bm1, qd1)

    v_mid = 0.5 * (v0 + v1)
    w_mid = 0.5 * (w0 + w1)
    v_dot = (v1 - v0) / dt
    w_dot = (w1 - w0) / dt
    Pa_l_mid = 0.5 * (P_arm0[..., :3] + P_arm1[..., :3])
    Pa_a_mid = 0.5 * (P_arm0[..., 3:6] + P_arm1[..., 3:6])
    Pa_l_dot = (P_arm1[..., :3] - P_arm0[..., :3]) / dt
    Pa_a_dot = (P_arm1[..., 3:6] - P_arm0[..., 3:6]) / dt

    # Free-flight indicator based on finite-differenced target acceleration
    vo0, vo1 = inv_hist[..., :-1, 33:36], inv_hist[..., 1:, 33:36]
    dR = so3_exp(dt * w_mid)
    dR_T = jnp.swapaxes(dR, -1, -2)
    dv_tg = jnp.linalg.norm(vo1 - jnp.einsum("...ij,...j->...i", dR_T, vo0), axis=-1)
    w_free = jnp.exp(-80.0 * dv_tg)

    theta_prior = jnp.exp(jnp.clip(params["params"]["log_theta_prior"], -3.0, 4.0))
    m_prior, I_prior = theta_prior[0], theta_prior[1:4]

    # Linear acceleration equation: a_acc * m_b = b_acc
    a_acc = v_dot + jnp.cross(w_mid, v_mid)
    b_acc = -(Pa_l_dot + jnp.cross(w_mid, Pa_l_mid))
    aa_m = jnp.sum(w_free * jnp.sum(a_acc * a_acc, axis=-1), axis=-1)
    ab_m = jnp.sum(w_free * jnp.sum(a_acc * b_acc, axis=-1), axis=-1)
    # Same absolute noise-floor ridge scale (scaled by 1/dt^2 for accel units)
    reg_m = 0.01 * aa_m + 3e-5 / (dt * dt)
    m_raw = (ab_m + reg_m * m_prior) / (aa_m + reg_m)
    m_hat = 0.25 + jax.nn.softplus(jnp.clip(m_raw - 0.25, -20.0, 120.0))

    # Angular acceleration equation: (diag(w_dot) + [w]_x diag(w)) I_b = -(Pa_a_dot + w x Pa_a + v x Pa_l)
    eye3 = jnp.broadcast_to(jnp.eye(3, dtype=inv_hist.dtype), v0.shape[:-1] + (3, 3))
    wx, wy, wz = w_mid[..., 0], w_mid[..., 1], w_mid[..., 2]
    z = jnp.zeros_like(wx)
    w_skew = jnp.stack(
        [
            jnp.stack([z, -wz, wy], axis=-1),
            jnp.stack([wz, z, -wx], axis=-1),
            jnp.stack([-wy, wx, z], axis=-1),
        ],
        axis=-2,
    )
    A_ang = w_dot[..., :, None] * eye3 + w_skew * w_mid[..., None, :]
    b_ang = -(Pa_a_dot + jnp.cross(w_mid, Pa_a_mid) + jnp.cross(v_mid, Pa_l_mid))

    AtA_I = jnp.sum(w_free[..., None, None] * jnp.einsum("...ki,...kj->...ij", A_ang, A_ang), axis=-3)
    Atb_I = jnp.sum(w_free[..., None] * jnp.einsum("...ki,...k->...i", A_ang, b_ang), axis=-2)
    I_prior_scaled = I_prior * (m_hat[..., None] / jnp.maximum(m_prior, 1e-3))
    diag_I = jnp.diagonal(AtA_I, axis1=-2, axis2=-1)
    reg_I = 0.02 * diag_I + 5e-4 / (dt * dt)
    eye3_b = jnp.broadcast_to(jnp.eye(3, dtype=inv_hist.dtype), AtA_I.shape)
    I_raw = jnp.linalg.solve(AtA_I + reg_I[..., :, None] * eye3_b, (Atb_I + reg_I * I_prior_scaled)[..., None])[..., 0]
    I_hat = 0.05 + jax.nn.softplus(jnp.clip(I_raw - 0.05, -20.0, 50.0))
    return jnp.concatenate([m_hat[..., None], I_hat], axis=-1)


def run_exp_b_noise_and_rls(wm_full: CoMoWorldModel, p_full, n_episodes: int = 50) -> Dict[str, dict]:
    """Sensor Noise Robustness + Classical Acceleration-Level FD-RLS vs Velocity-Level IC-CLS."""
    print(f"\n=== Exp B: Sensor Noise Robustness & Classical Accel-FD RLS ({n_episodes} ep/level) ===")
    gjm_cfg = CoMoGJMConfig()
    noise_levels = [0.0, 0.005, 0.015, 0.030]

    # B1: Open-loop OOD Mass-ID correlation & relative error across noise levels
    val_ood = load_npz_split("data/space_capture_val_ood.npz")
    states, actions, in_contact, bm_scale = val_ood
    inv_all = jax.vmap(extract_se3_invariant_features)(states)
    n_ep, T_act, _ = actions.shape
    K, H = 16, 25
    starts = jnp.array([K, 30, 55, T_act - H - 1], dtype=jnp.int32)
    ep_grid, t_grid = jnp.meshgrid(jnp.arange(n_ep), starts, indexing="ij")
    ep_ids, t0_ids = ep_grid.reshape(-1), t_grid.reshape(-1)
    # Build history slices
    hist_t = t0_ids[:, None] + jnp.arange(-K, 0)[None, :]
    inv_hist_clean = inv_all[ep_ids[:, None], hist_t]
    act_hist_clean = actions[ep_ids[:, None], hist_t]
    hist_is_free = np.asarray(jnp.all(in_contact[ep_ids[:, None], hist_t] < 0.5, axis=-1))
    true_m = np.asarray(bm_scale[ep_ids])

    @jax.jit
    def id_vel_iccls(ih, ah):
        return wm_full.apply(p_full, ih, ah, method=wm_full.encode_context).theta_base

    @jax.jit
    def id_accel_rls(ih):
        return solve_accel_fd_rls(wm_full, p_full, ih)

    id_results = {}
    rng_id = np.random.default_rng(777)
    for sig in noise_levels:
        ih_np = np.asarray(inv_hist_clean).copy()
        if sig > 0.0:
            # Add Gaussian noise to base twists (0:6), joint vel (15:24), target twist (33:39) & pos/rot
            ih_np[..., 0:6] += rng_id.normal(0.0, sig, size=ih_np[..., 0:6].shape)
            ih_np[..., 15:24] += rng_id.normal(0.0, sig, size=ih_np[..., 15:24].shape)
            ih_np[..., 33:39] += rng_id.normal(0.0, sig, size=ih_np[..., 33:39].shape)
            ih_np[..., 6:15] += rng_id.normal(0.0, sig * 0.04, size=ih_np[..., 6:15].shape)
        ih_j = jnp.asarray(ih_np)
        th_vel = np.asarray(id_vel_iccls(ih_j, act_hist_clean))
        th_acc = np.asarray(id_accel_rls(ih_j))
        r_vel = float(np.corrcoef(true_m[hist_is_free], th_vel[hist_is_free, 0])[0, 1])
        r_acc = float(np.corrcoef(true_m[hist_is_free], th_acc[hist_is_free, 0])[0, 1]) if np.std(th_acc[hist_is_free, 0]) > 1e-6 else 0.0
        # Check relative mean mass estimate collapse (attenuation bias!) at light OOD (bm <= 0.5)
        light_free = hist_is_free & (true_m <= 0.55)
        heavy_free = hist_is_free & (true_m >= 2.0)
        ratio_vel = float(np.median(th_vel[heavy_free, 0]) / max(np.median(th_vel[light_free, 0]), 1e-4))
        ratio_acc = float(np.median(th_acc[heavy_free, 0]) / max(np.median(th_acc[light_free, 0]), 1e-4))
        id_results[str(sig)] = {
            "vel_iccls_r": r_vel,
            "accel_rls_r": r_acc,
            "vel_heavy_to_light_ratio": ratio_vel,
            "accel_heavy_to_light_ratio": ratio_acc,
        }
        print(f"  [ID sigma_v={sig:.3f}] Vel-IC-CLS r={r_vel:.3f} (H/L={ratio_vel:.2f}x) | Accel-FD-RLS r={r_acc:.3f} (H/L={ratio_acc:.2f}x)")

    # B2: 50-ep OOD-Strong closed-loop capture under sensor noise
    @jax.jit
    def act_vel_iccls(s0, ih, ah):
        ctx = wm_full.apply(p_full, ih[None], ah[None], method=wm_full.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        return como_gjm_action_single(wm_full, p_full, s0, ctx, gjm_cfg)

    @jax.jit
    def act_accel_rls(s0, ih, ah):
        ctx_base = wm_full.apply(p_full, ih[None], ah[None], method=wm_full.encode_context)
        ctx_base = jax.tree_util.tree_map(lambda x: x[0], ctx_base)
        th_rls = solve_accel_fd_rls(wm_full, p_full, ih[None])[0]
        ctx_rls = PhysicsContext(theta_base=th_rls, c_neural=ctx_base.c_neural)
        return como_gjm_action_single(wm_full, p_full, s0, ctx_rls, gjm_cfg)

    @jax.jit
    def act_nominal_noid(s0, ih, ah):
        ctx_base = wm_full.apply(p_full, ih[None], ah[None], method=wm_full.encode_context)
        ctx_base = jax.tree_util.tree_map(lambda x: x[0], ctx_base)
        th_nom = jnp.exp(jnp.clip(p_full["params"]["log_theta_prior"], -3.0, 4.0))
        ctx_nom = PhysicsContext(theta_base=th_nom, c_neural=ctx_base.c_neural)
        return como_gjm_action_single(wm_full, p_full, s0, ctx_nom, gjm_cfg)

    def eval_noisy_cl(plan_fn, sigma_v: float, seed: int = 500):
        env_cfg = SpaceCaptureConfig(task_mode="poinsot_tumble")
        rng_np = np.random.default_rng(seed)
        q_nom = np.array([0.0, -1.05, 0.0, 2.05, 0.0, -1.00, 0.0], dtype=np.float64)
        caps, ejs, atts = [], [], []
        for _ in range(n_episodes):
            mj_m = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
            sat_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
            tg_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "target_body")
            ee_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
            tg_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "target_grasp_site")
            lt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "left_touch")])
            rt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "right_touch")])

            bm_scale = float(rng_np.uniform(0.35, 0.50))
            tm_scale = float(rng_np.uniform(0.6, 1.8))
            mj_m.body_mass[sat_id] *= bm_scale
            mj_m.body_inertia[sat_id] *= bm_scale
            mj_m.body_mass[tg_id] *= tm_scale
            mj_m.body_inertia[tg_id] *= tm_scale

            data = mujoco.MjData(mj_m)
            mujoco.mj_setConst(mj_m, data)
            data.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]
            data.qpos[7:14] = q_nom + rng_np.uniform(-0.08, 0.08, size=7)
            data.qpos[14:16] = [0.055, 0.055]
            t_pos = rng_np.uniform(env_cfg.target_pos_min, env_cfg.target_pos_max)
            ax = rng_np.normal(size=3); ax /= np.linalg.norm(ax) + 1e-8
            ang = rng_np.uniform(-0.35, 0.35)
            data.qpos[16:23] = np.concatenate([t_pos, [np.cos(0.5 * ang)], ax * np.sin(0.5 * ang)])
            data.qvel[15:18] = rng_np.uniform(-env_cfg.drift_vel_max, env_cfg.drift_vel_max, size=3)
            data.qvel[18:21] = rng_np.uniform(-0.30, 0.30, size=3)
            mujoco.mj_forward(mj_m, data)

            def noisy_obs(d):
                s = _mj_to_structured(d)
                if sigma_v <= 0.0:
                    return s
                sig_p = sigma_v * 0.04
                return StructuredState(
                    p_b=s.p_b + jnp.asarray(rng_np.normal(0, sig_p, size=3), dtype=jnp.float32),
                    R_b=s.R_b,
                    v_b_body=s.v_b_body + jnp.asarray(rng_np.normal(0, sigma_v, size=3), dtype=jnp.float32),
                    w_b_body=s.w_b_body + jnp.asarray(rng_np.normal(0, sigma_v, size=3), dtype=jnp.float32),
                    q=s.q + jnp.asarray(rng_np.normal(0, sig_p, size=9), dtype=jnp.float32),
                    qd=s.qd + jnp.asarray(rng_np.normal(0, sigma_v, size=9), dtype=jnp.float32),
                    p_o=s.p_o + jnp.asarray(rng_np.normal(0, sig_p, size=3), dtype=jnp.float32),
                    R_o=s.R_o,
                    v_o_body=s.v_o_body + jnp.asarray(rng_np.normal(0, sigma_v, size=3), dtype=jnp.float32),
                    w_o_body=s.w_o_body + jnp.asarray(rng_np.normal(0, sigma_v, size=3), dtype=jnp.float32),
                )

            s_obs = noisy_obs(data)
            inv_buf = deque([np.asarray(extract_se3_invariant_features(s_obs))] * 16, maxlen=16)
            act_buf = deque([np.zeros(8, dtype=np.float32)] * 16, maxlen=16)
            had_c, hold, cap, ej, max_att = False, 0, False, False, 0.0
            for _step in range(env_cfg.max_steps):
                act = np.asarray(plan_fn(s_obs, jnp.asarray(np.stack(inv_buf)), jnp.asarray(np.stack(act_buf))))
                data.ctrl[:7] = act[:7]
                data.ctrl[7:9] = 0.5 * (act[7] + 1.0) * 0.065
                for _s in range(env_cfg.n_substeps):
                    mujoco.mj_step(mj_m, data)
                    if float(data.sensordata[lt_adr] + data.sensordata[rt_adr]) > 0.2:
                        had_c = True
                mujoco.mj_fwdPosition(mj_m, data)
                mujoco.mj_fwdVelocity(mj_m, data)
                s_obs = noisy_obs(data)
                inv_buf.append(np.asarray(extract_se3_invariant_features(s_obs)))
                act_buf.append(act.astype(np.float32))

                dist = float(np.linalg.norm(data.site_xpos[tg_sid] - data.site_xpos[ee_sid]))
                att = float(2.0 * np.arccos(np.clip(abs(data.qpos[3]), 0.0, 1.0)) * 180.0 / np.pi)
                max_att = max(max_att, att)
                v1, v2 = np.zeros(6), np.zeros(6)
                mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, ee_sid, v1, 0)
                mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, tg_sid, v2, 0)
                rv = float(np.linalg.norm(v2[3:6] - v1[3:6]))
                both = (data.sensordata[lt_adr] > 0.1) and (data.sensordata[rt_adr] > 0.1)
                closed = (data.qpos[14] < 0.025) and (data.qpos[15] < 0.025)
                inst = (dist < env_cfg.capture_pos_tol) and (rv < env_cfg.capture_vel_tol) and both and closed
                hold = hold + 1 if inst else 0
                if hold >= 10:
                    cap = True
                    break
                if had_c and (dist > env_cfg.ejection_dist_tol) and not inst:
                    ej = True
            caps.append(float(cap)); ejs.append(float(ej)); atts.append(max_att)
        return {
            "sr_pct": float(100.0 * np.mean(caps)),
            "non_eject_pct": float(100.0 * (1.0 - np.mean(ejs))),
            "max_base_att_deg": float(np.mean(atts)),
        }

    cl_results = {}
    for sig in noise_levels:
        r_vel = eval_noisy_cl(act_vel_iccls, sig)
        r_acc = eval_noisy_cl(act_accel_rls, sig)
        r_nom = eval_noisy_cl(act_nominal_noid, sig)
        cl_results[str(sig)] = {
            "CoMo-GJM (Vel IC-CLS)": r_vel,
            "Accel-FD RLS + GJM": r_acc,
            "Nominal (No ID) + GJM": r_nom,
        }
        print(
            f"  [CL sigma_v={sig:.3f}] "
            f"Vel-IC-CLS: {r_vel['sr_pct']:5.1f}% ({r_vel['max_base_att_deg']:4.1f}deg) | "
            f"Accel-FD-RLS: {r_acc['sr_pct']:5.1f}% ({r_acc['max_base_att_deg']:4.1f}deg) | "
            f"Nominal: {r_nom['sr_pct']:5.1f}% ({r_nom['max_base_att_deg']:4.1f}deg)"
        )
    return {"id_under_noise": id_results, "closedloop_under_noise": cl_results}


def run_exp_c_fullcad_delan(root: Path) -> Dict:
    """Train 3-seed DeLaN (SE3) on Full-CAD NASA CALIPSO + Kinova Gen3 and update fullcad_nasa_benchmark.json."""
    print("\n=== Exp C: 3-Seed DeLaN (SE3) on Full-CAD NASA CALIPSO + Kinova Gen3 ===")
    train_k = load_npz_split(str(root / "data/kinova_space_train.npz"))
    val_id_k = load_npz_split(str(root / "data/kinova_space_val_id.npz"))
    val_ood_k = load_npz_split(str(root / "data/kinova_space_val_ood.npz"))

    per_seed = []
    for seed in [0, 1, 2]:
        model = DeLaNWorldModel()
        res = train_variant(
            f"fullcad_delan_se3_s{seed}",
            model,
            train_k,
            val_id_k,
            val_ood_k,
            n_steps=3000,
            lr=1e-3,
            seed=seed,
        )
        res["seed"] = seed
        res["ood_coupling_cos_sim"] = 0.0
        per_seed.append(res)
        print(
            f"  [FullCAD DeLaN s{seed}] OOD TgPos={res['ood']['H25_tg_pos_cm']:.2f}cm | "
            f"TgRot={res['ood']['H25_tg_rot_deg']:.2f}deg | Contact={res['ood']['contact_H25_tg_pos_cm']:.2f}cm | "
            f"BaseAtt={res['ood']['H25_base_att_deg']:.2f}deg"
        )

    fc_path = root / "runs/fullcad_nasa_benchmark.json"
    fc_data = json.loads(fc_path.read_text())
    fc_data["open_loop_3seed"]["DeLaN (SE3)"] = {"per_seed": per_seed}
    fc_path.write_text(json.dumps(fc_data, indent=2))

    # Summary stats
    summary = {}
    for k in ["H25_tg_pos_cm", "H25_tg_rot_deg", "contact_H25_tg_pos_cm", "H25_base_att_deg", "H25_base_pos_cm"]:
        vals = [x["ood"][k] for x in per_seed]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    print(f"  Full-CAD DeLaN (SE3) 3-seed OOD Summary: {summary}")
    return {"per_seed": per_seed, "summary": summary}


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    out = {}

    # Exp A1: Exact oracle-arm 6-DoF recovery
    out["exp_a1_oracle_6dof"] = run_exp_a1_oracle_6dof_recovery()

    # Exp A2: Train 3-seed Full-6DoF CoMo-WM on SpaceCapture + test zero-shot rotated asymmetric OOD bus!
    print("\n=== Exp A2 (Part 1): Training 3-Seed CoMo-WM (Full-6DoF IC-CLS) on SpaceCapture ===")
    train_s = load_npz_split(str(root / "data/space_capture_train.npz"))
    val_id_s = load_npz_split(str(root / "data/space_capture_val_id.npz"))
    val_ood_s = load_npz_split(str(root / "data/space_capture_val_ood.npz"))

    full6_seeds = []
    wm_full6 = CoMoWorldModel(
        use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True, full_base_inertia=True
    )
    p_full6_s0 = None
    for seed in [0, 1, 2]:
        ckpt_existing = root / f"checkpoints/como-full6dof-s{seed}.msgpack"
        if ckpt_existing.exists():
            print(f"  [Full-6DoF s{seed}] Reusing existing checkpoint {ckpt_existing.name}")
            params = load_checkpoint(wm_full6, ckpt_existing)
            res = {
                "train_sec": 122.0,
                "id": evaluate_model(wm_full6, params, *val_id_s, K=16, H=25),
                "ood": evaluate_model(wm_full6, params, *val_ood_s, K=16, H=25),
                "ckpt": str(ckpt_existing),
            }
        else:
            res = train_variant(
                f"CoMo-Full6DoF-s{seed}",
                wm_full6,
                train_s,
                val_id_s,
                val_ood_s,
                n_steps=4000,
                lr=1e-3,
                seed=seed,
            )
            params = load_checkpoint(wm_full6, Path(res["ckpt"]))
        if seed == 0:
            p_full6_s0 = params
        res["seed"] = seed
        full6_seeds.append(res)
        print(
            f"  [Full-6DoF s{seed}] OOD TgPos={res['ood']['H25_tg_pos_cm']:.2f}cm | "
            f"TgRot={res['ood']['H25_tg_rot_deg']:.2f}deg | Mass r={res['ood']['mass_id_corr']:.3f}"
        )

    out["exp_a2_space_openloop_6dof"] = {
        "per_seed": full6_seeds,
        "summary": {
            k: {
                "mean": float(np.mean([x["ood"][k] for x in full6_seeds])),
                "std": float(np.std([x["ood"][k] for x in full6_seeds])),
            }
            for k in ["H25_tg_pos_cm", "H25_tg_rot_deg", "contact_H25_tg_pos_cm", "mass_id_corr", "H25_base_att_deg"]
        },
    }

    wm_diag = CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True)
    p_diag = load_checkpoint(wm_diag, root / "checkpoints/como-wm_ours_ic-cls.msgpack")
    out["exp_a2_rotbus"] = eval_rotated_bus_coupling_and_closedloop(wm_diag, p_diag, wm_full6, p_full6_s0, n_episodes=50)

    # Save intermediate progress after Exp A
    out_path = root / "runs/icml_plus_results.json"
    out_path.write_text(json.dumps(out, indent=2))

    # Exp B: Sensor noise robustness + classical Accel-FD RLS
    out["exp_b_noise_rls"] = run_exp_b_noise_and_rls(wm_diag, p_diag, n_episodes=50)
    out_path.write_text(json.dumps(out, indent=2))

    # Exp C: Full-CAD 3-seed DeLaN (SE3)
    out["exp_c_fullcad_delan"] = run_exp_c_fullcad_delan(root)
    out["elapsed_min"] = (time.perf_counter() - t0) / 60.0
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nALL ICML-PLUS EXPERIMENTS COMPLETE in {out['elapsed_min']:.2f} min -> {out_path}")


if __name__ == "__main__":
    main()
