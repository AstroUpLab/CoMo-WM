"""Privileged Analytic Generalized Jacobian Matrix (GJM) + Reaction Null-Space (RNS) Oracle.

Uses exact ground-truth mass matrix M(q) and site Jacobians from MuJoCo to serve as:
  1. The privileged analytical upper-bound baseline for ICML comparisons.
  2. A clean trajectory generator for initial offline World Model open-loop diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class GJMRNSConfig:
    kp_pos: float = 2.0
    kp_rot: float = 2.0
    vel_track_tau: float = 0.10  # Time constant (s) for generalized-inertia velocity tracking
    rns_weight: float = 2.5  # Null-space base angular reaction suppression gain
    posture_weight: float = 0.15  # Null-space nominal posture regularization
    damping_pinv: float = 0.03  # Damped least squares regularization near dynamic singularities
    standoff_dist: float = 0.08  # Pre-grasp approach standoff along target handle -X axis
    close_pos_thresh: float = 0.045
    close_vel_thresh: float = 0.06
    max_qd: float = 1.2


def _rot_err_vec(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """Compute world-frame orientation error vector omega_err such that R_des ≈ exp([omega_err]_x) R_cur."""
    R_err = R_des @ R_cur.T
    trace = np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0 + 1e-7, 1.0 - 1e-7)
    theta = np.arccos(trace)
    vee = 0.5 * np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ]
    )
    if theta < 1e-4:
        return vee
    return vee * (theta / np.sin(theta))


class GJMRNSOracle:
    """Privileged GJM + Reaction Null-Space controller for free-floating soft capture."""

    def __init__(self, mj_model: mujoco.MjModel, config: GJMRNSConfig | None = None):
        self.model = mj_model
        self.cfg = config or GJMRNSConfig()
        self.ee_site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.tg_site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "target_grasp_site")
        self.gear = np.array(mj_model.actuator_gear[:7, 0], dtype=np.float64)
        self.q_nom = np.array([0.0, -1.05, 0.0, 2.05, 0.0, -1.00, 0.0], dtype=np.float64)
        self.nv = mj_model.nv

    def compute_gjm_and_coupling(
        self, mj_data: mujoco.MjData
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact Generalized Jacobian J_g (6x7), base coupling C_bm (6x7), and generalized inertia M_g (7x7)."""
        M = np.zeros((self.nv, self.nv), dtype=np.float64)
        mujoco.mj_fullM(self.model, mj_data, M)

        H_b = M[0:6, 0:6]
        H_bm = M[0:6, 6:13]
        H_m = M[6:13, 6:13]
        C_bm = -np.linalg.solve(H_b + 1e-8 * np.eye(6), H_bm)  # (6, 7): nu_b = C_bm @ qd_arm
        M_g = H_m + H_bm.T @ C_bm  # (7, 7) Schur complement generalized manipulator inertia

        jacp = np.zeros((3, self.nv), dtype=np.float64)
        jacr = np.zeros((3, self.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, mj_data, jacp, jacr, self.ee_site_id)
        J_full = np.vstack([jacp, jacr])  # (6, nv)

        J_b = J_full[:, 0:6]
        J_m = J_full[:, 6:13]
        J_g = J_m + J_b @ C_bm  # (6, 7)
        return J_g, C_bm, M_g

    def act(self, mj_data: mujoco.MjData) -> np.ndarray:
        """Compute 8D normalized action [7 arm torques, 1 gripper cmd] in [-1, 1]."""
        mujoco.mj_forward(self.model, mj_data)
        J_g, C_bm, M_g = self.compute_gjm_and_coupling(mj_data)

        p_ee = mj_data.site_xpos[self.ee_site_id].copy()
        R_ee = mj_data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        p_tg = mj_data.site_xpos[self.tg_site_id].copy()
        R_tg = mj_data.site_xmat[self.tg_site_id].reshape(3, 3).copy()

        # Target grasp site spatial velocity in world frame
        v_tg_6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, mj_data, mujoco.mjtObj.mjOBJ_SITE, self.tg_site_id, v_tg_6, 0
        )
        w_tg_w = v_tg_6[:3]
        v_tg_w = v_tg_6[3:6]

        v_ee_6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, mj_data, mujoco.mjtObj.mjOBJ_SITE, self.ee_site_id, v_ee_6, 0
        )
        v_ee_w = v_ee_6[3:6]

        pos_err_vec = p_tg - p_ee
        dist = np.linalg.norm(pos_err_vec)
        rel_speed = np.linalg.norm(v_tg_w - v_ee_w)

        # Two-stage soft-approach waypoint: align slightly in front of handle (-X in target frame)
        # before smoothly collapsing standoff to 0 once aligned.
        approach_axis = -R_tg[:, 0]
        align_err = np.linalg.norm(pos_err_vec - np.dot(pos_err_vec, approach_axis) * approach_axis)
        standoff = self.cfg.standoff_dist * np.clip(align_err / 0.12, 0.0, 1.0)
        p_des = p_tg + standoff * approach_axis

        # Feedforward target velocity + PD tracking for zero-relative-velocity soft rendezvous
        v_des = v_tg_w + self.cfg.kp_pos * (p_des - p_ee)
        v_des_norm = np.linalg.norm(v_des)
        if v_des_norm > 0.45:
            v_des = v_des * (0.45 / v_des_norm)

        rot_err = _rot_err_vec(R_ee, R_tg)
        rot_mag = np.linalg.norm(rot_err)
        w_des = w_tg_w + self.cfg.kp_rot * rot_err
        w_des_norm = np.linalg.norm(w_des)
        if w_des_norm > 0.8:
            w_des = w_des * (0.8 / w_des_norm)

        x_dot_des = np.concatenate([v_des, w_des])

        # Damped least-squares pseudoinverse of GJM
        lam = self.cfg.damping_pinv
        J_pinv = J_g.T @ np.linalg.inv(J_g @ J_g.T + (lam**2) * np.eye(6))
        N_g = np.eye(7) - J_pinv @ J_g  # 1-DoF+ Generalized Null-Space projector

        qd_task = J_pinv @ x_dot_des

        # Reaction Null-Space optimization: choose qd_null to minimize ||C_bm_rot @ (qd_task + N_g qd_null)||^2
        # plus gentle nominal posture return
        C_rot = C_bm[3:6, :]  # Angular reaction rows (3x7)
        q_arm = mj_data.qpos[7:14]
        qd_arm = mj_data.qvel[6:13]

        A_rns = C_rot @ N_g  # (3, 7)
        b_rns = -C_rot @ qd_task  # (3,)
        # Solve damped normal equations for null-space velocity
        H_null = self.cfg.rns_weight * (A_rns.T @ A_rns) + self.cfg.posture_weight * np.eye(7)
        g_null = self.cfg.rns_weight * (A_rns.T @ b_rns) + self.cfg.posture_weight * (self.q_nom - q_arm)
        qd_null = np.linalg.solve(H_null, g_null)

        qd_des = np.clip(qd_task + N_g @ qd_null, -self.cfg.max_qd, self.cfg.max_qd)

        # Identical soft-capture gripper latch & compliant post-capture damping as CoMo-GJM for fair comparison
        already_closed = (mj_data.qpos[14] < 0.025) and (mj_data.qpos[15] < 0.025) and (dist < 0.06)
        ready_to_close = (
            (dist < self.cfg.close_pos_thresh)
            and (rel_speed < self.cfg.close_vel_thresh)
            and (rot_mag < 0.48)
        )
        grip_action = -1.0 if (ready_to_close or already_closed) else 0.85

        if grip_action < 0.0:
            arm_action = np.clip(-0.08 * qd_arm, -0.10, 0.10)
        else:
            # Generalized-inertia-scaled velocity tracking torque + internal damping & Coriolis compensation
            qdd_des = (qd_des - qd_arm) / self.cfg.vel_track_tau
            damping = self.model.dof_damping[6:13]
            tau = M_g @ qdd_des + damping * qd_arm + mj_data.qfrc_bias[6:13]
            arm_action = np.clip(tau / self.gear, -1.0, 1.0)

        return np.concatenate([arm_action, [grip_action]]).astype(np.float32)
