"""SpaceCapture-MJX: Pure-JAX vectorized Free-Floating Space Manipulator Capture Environment.

Supports:
  - StaticFloat: stationary free-floating target, varying satellite/arm mass ratios
  - DriftSpin: linear drift + single-axis target spin
  - PoinsotTumble: full 3-axis asymmetric rigid-body tumbling
  - OOD evaluation sweeps over mass ratio, target inertia scale, and spin velocity
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, NamedTuple, Tuple

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

from como_wm.envs.physics_utils import (
    compute_body_group_momentum,
    quat_from_axis_angle,
    quat_mul,
    quat_to_rotmat,
    rot_error_angle,
    rotmat_to_6d,
)

ASSET_PATH = Path(__file__).resolve().parent.parent / "assets" / "space_capture.xml"


class SpaceCaptureConfig(NamedTuple):
    """Configuration for SpaceCapture-MJX."""

    task_mode: str = "poinsot_tumble"  # "static_float" | "drift_spin" | "poinsot_tumble"
    n_substeps: int = 8  # 8 * 0.005s = 0.04s control step (25 Hz)
    max_steps: int = 200  # 8.0 seconds horizon
    # Initial target CoM sampling ranges (shifted +0.08m since CoM is now at target_body origin)
    target_pos_min: Tuple[float, float, float] = (1.38, -0.22, -0.20)
    target_pos_max: Tuple[float, float, float] = (1.56, 0.22, 0.20)
    drift_vel_max: float = 0.04  # m/s
    spin_vel_max: float = 0.22  # rad/s (~12.6 deg/s)
    # Physical randomization bounds (base_mass_scale=1.0 -> 40 kg base, ~5:1 base:arm ratio)
    base_mass_scale_range: Tuple[float, float] = (0.6, 2.0)  # mass ratio ~3.0 to 10.0
    target_mass_scale_range: Tuple[float, float] = (0.5, 2.0)
    # Capture & ejection thresholds
    capture_pos_tol: float = 0.055  # m
    capture_vel_tol: float = 0.06  # m/s
    ejection_dist_tol: float = 0.75  # m from EE after contact
    # Reward weights
    w_pos: float = 2.0
    w_rot: float = 0.4
    w_vel: float = 1.0
    w_base_att: float = 0.8
    w_action: float = 0.02
    w_capture_bonus: float = 5.0
    w_ejection_penalty: float = 4.0


class SpaceCaptureState(NamedTuple):
    """Full pure-JAX environment state."""

    mjx_data: mjx.Data
    obs: jax.Array  # SE(3)-invariant base-frame observation
    step_count: jax.Array
    init_base_rot: jax.Array  # (3, 3) initial base orientation for attitude disturbance metric
    init_lin_mom: jax.Array  # (3,)
    init_ang_mom: jax.Array  # (3,)
    had_contact: jax.Array  # bool
    capture_hold_steps: jax.Array  # int32
    max_base_att_deg: jax.Array  # float32
    peak_touch_force: jax.Array  # float32
    base_mass_scale: jax.Array  # float32 (privileged ground truth, NOT exposed in obs)
    target_mass_scale: jax.Array  # float32 (privileged ground truth, NOT exposed in obs)


class SpaceCaptureMJX:
    """Vectorized pure-JAX Free-Floating Space Manipulator Capture environment."""

    def __init__(self, config: SpaceCaptureConfig | None = None):
        self.config = config or SpaceCaptureConfig()
        self.mj_model = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
        self.mjx_model = mjx.put_model(self.mj_model)

        # Indices for bodies, joints, and sites
        self.sat_base_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
        self.target_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "target_body")
        self.ee_site_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.target_site_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, "target_grasp_site")

        # Touch sensor addresses
        self.left_touch_adr = self._sensor_adr("left_touch")
        self.right_touch_adr = self._sensor_adr("right_touch")

        # Body groups for exact momentum diagnostics
        # Body 0 is world; agent bodies are all bodies rooted at sat_base; target body is target_body
        agent_ids = [
            b for b in range(1, self.mj_model.nbody) if self.mj_model.body_rootid[b] == self.sat_base_id
        ]
        target_ids = [
            b for b in range(1, self.mj_model.nbody) if self.mj_model.body_rootid[b] == self.target_body_id
        ]
        self.agent_body_ids = jnp.array(agent_ids, dtype=jnp.int32)
        self.target_body_ids = jnp.array(target_ids, dtype=jnp.int32)
        self.all_body_ids = jnp.array(agent_ids + target_ids, dtype=jnp.int32)

        # Joint qpos / qvel slices
        # qpos: [0:7] base freejoint, [7:14] 7 arm joints, [14:16] 2 fingers, [16:23] target freejoint
        # qvel: [0:6] base twist, [6:13] 7 arm qvel, [13:15] 2 finger qvel, [15:21] target twist
        self.base_qpos_slice = slice(0, 7)
        self.arm_qpos_slice = slice(7, 14)
        self.finger_qpos_slice = slice(14, 16)
        self.target_qpos_slice = slice(16, 23)

        self.base_qvel_slice = slice(0, 6)
        self.arm_qvel_slice = slice(6, 13)
        self.finger_qvel_slice = slice(13, 15)
        self.target_qvel_slice = slice(15, 21)

        # Nominal folded arm ready pose (ee_site ~ x=1.04m, giving 25-45cm clean approach workspace)
        self.nominal_arm_q = jnp.array([0.0, -1.05, 0.0, 2.05, 0.0, -1.00, 0.0], dtype=jnp.float32)

        # Action space: 7 arm torque commands in [-1, 1] + 1 gripper command in [-1, 1] (-1=close, +1=open)
        self.action_dim = 8

    def _sensor_adr(self, name: str) -> int:
        sid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return int(self.mj_model.sensor_adr[sid])

    def _make_randomized_model(
        self, base_mass_scale: jax.Array, target_mass_scale: jax.Array
    ) -> mjx.Model:
        """Return an MJX model with randomized satellite base & target mass/inertia."""
        body_mass = self.mjx_model.body_mass
        body_inertia = self.mjx_model.body_inertia

        body_mass = body_mass.at[self.sat_base_id].multiply(base_mass_scale)
        body_inertia = body_inertia.at[self.sat_base_id].multiply(base_mass_scale)

        body_mass = body_mass.at[self.target_body_id].multiply(target_mass_scale)
        body_inertia = body_inertia.at[self.target_body_id].multiply(target_mass_scale)

        return self.mjx_model.replace(body_mass=body_mass, body_inertia=body_inertia)

    def _compute_se3_invariant_obs(self, d: mjx.Data) -> jax.Array:
        """Extract SE(3)-invariant observation in the instantaneous satellite base frame F_b.

        Returns (52,) vector:
          - base body-frame linear & angular velocity nu_b^b (6)
          - arm joint positions q (7), arm joint velocities dq (7)
          - finger positions (2), finger velocities (2)
          - EE pose in base frame: pos (3) + rot6d (6)
          - Target grasp site pose in base frame: pos (3) + rot6d (6)
          - Target twist expressed in base frame: linvel (3) + angvel (3)
          - EE-to-target relative position in base frame (3)
          - Normalized finger touch forces (2) -- total = 53 dims
        """
        p_b = d.qpos[0:3]
        q_b = d.qpos[3:7]
        R_b = quat_to_rotmat(q_b)  # world_R_base
        R_b_T = R_b.T

        # Base velocities in base frame (note: MuJoCo freejoint qvel[0:3] is world linvel, qvel[3:6] is body angvel!)
        v_b_world = d.qvel[0:3]
        w_b_body = d.qvel[3:6]
        v_b_body = R_b_T @ v_b_world

        # Arm & gripper proprioception (intrinsically SE(3)-invariant)
        q_arm = d.qpos[self.arm_qpos_slice]
        dq_arm = d.qvel[self.arm_qvel_slice]
        q_fin = d.qpos[self.finger_qpos_slice]
        dq_fin = d.qvel[self.finger_qvel_slice]

        # End-effector site in base frame
        p_ee_w = d.site_xpos[self.ee_site_id]
        R_ee_w = d.site_xmat[self.ee_site_id]
        p_ee_b = R_b_T @ (p_ee_w - p_b)
        r6_ee_b = rotmat_to_6d(R_b_T @ R_ee_w)

        # Target grasp site in base frame
        p_tg_w = d.site_xpos[self.target_site_id]
        R_tg_w = d.site_xmat[self.target_site_id]
        p_tg_b = R_b_T @ (p_tg_w - p_b)
        r6_tg_b = rotmat_to_6d(R_b_T @ R_tg_w)

        # Target CoM linear & angular velocity expressed in base frame
        v_o_world = d.qvel[15:18]
        w_o_body = d.qvel[18:21]
        R_o = quat_to_rotmat(d.qpos[19:23])
        w_o_world = R_o @ w_o_body
        v_o_in_b = R_b_T @ (v_o_world - v_b_world)
        w_o_in_b = R_b_T @ w_o_world

        rel_p_b = p_tg_b - p_ee_b

        touch = jnp.array(
            [d.sensordata[self.left_touch_adr], d.sensordata[self.right_touch_adr]],
            dtype=jnp.float32,
        )
        touch_norm = jnp.tanh(touch / 20.0)

        return jnp.concatenate(
            [
                v_b_body,
                w_b_body,
                q_arm,
                dq_arm,
                q_fin,
                dq_fin,
                p_ee_b,
                r6_ee_b,
                p_tg_b,
                r6_tg_b,
                v_o_in_b,
                w_o_in_b,
                rel_p_b,
                touch_norm,
            ],
            axis=0,
        )

    def _compute_total_momentum(self, sys: mjx.Model, d: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        return compute_body_group_momentum(
            xipos=d.xipos,
            ximat=d.ximat,
            cvel=d.cvel,
            subtree_com=d.subtree_com,
            body_mass=sys.body_mass,
            body_inertia=sys.body_inertia,
            body_rootid=sys.body_rootid,
            body_ids=self.all_body_ids,
        )

    def reset(
        self,
        rng: jax.Array,
        base_mass_scale: jax.Array | None = None,
        target_mass_scale: jax.Array | None = None,
    ) -> SpaceCaptureState:
        """Reset environment with randomized initial target pose, spin, and inertia."""
        rng, k_pos, k_rot_ax, k_rot_ang, k_vel, k_spin, k_bm, k_tm, k_arm = jax.random.split(rng, 9)

        if base_mass_scale is None:
            base_mass_scale = jax.random.uniform(
                k_bm,
                minval=self.config.base_mass_scale_range[0],
                maxval=self.config.base_mass_scale_range[1],
            )
        if target_mass_scale is None:
            target_mass_scale = jax.random.uniform(
                k_tm,
                minval=self.config.target_mass_scale_range[0],
                maxval=self.config.target_mass_scale_range[1],
            )
        base_mass_scale = jnp.asarray(base_mass_scale, dtype=jnp.float32)
        target_mass_scale = jnp.asarray(target_mass_scale, dtype=jnp.float32)

        sys = self._make_randomized_model(base_mass_scale, target_mass_scale)
        d = mjx.make_data(sys)

        # Initial arm pose with small perturbation + open gripper
        arm_q = self.nominal_arm_q + jax.random.uniform(k_arm, (7,), minval=-0.08, maxval=0.08)
        finger_q = jnp.array([0.055, 0.055], dtype=jnp.float32)

        # Initial target pose
        pos_min = jnp.array(self.config.target_pos_min, dtype=jnp.float32)
        pos_max = jnp.array(self.config.target_pos_max, dtype=jnp.float32)
        t_pos = jax.random.uniform(k_pos, (3,), minval=pos_min, maxval=pos_max)
        axis = jax.random.normal(k_rot_ax, (3,))
        angle = jax.random.uniform(k_rot_ang, (), minval=-0.5, maxval=0.5)
        t_quat = quat_from_axis_angle(axis, angle)

        # Task-mode-dependent initial target twist
        if self.config.task_mode == "static_float":
            t_linvel = jnp.zeros(3, dtype=jnp.float32)
            t_angvel = jnp.zeros(3, dtype=jnp.float32)
        elif self.config.task_mode == "drift_spin":
            t_linvel = jax.random.uniform(
                k_vel, (3,), minval=-self.config.drift_vel_max, maxval=self.config.drift_vel_max
            )
            spin_z = jax.random.uniform(
                k_spin, (), minval=-self.config.spin_vel_max, maxval=self.config.spin_vel_max
            )
            t_angvel = jnp.array([0.0, 0.0, spin_z], dtype=jnp.float32)
        else:  # "poinsot_tumble"
            t_linvel = jax.random.uniform(
                k_vel, (3,), minval=-self.config.drift_vel_max, maxval=self.config.drift_vel_max
            )
            t_angvel = jax.random.uniform(
                k_spin, (3,), minval=-self.config.spin_vel_max, maxval=self.config.spin_vel_max
            )

        qpos = d.qpos.at[self.base_qpos_slice].set(jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
        qpos = qpos.at[self.arm_qpos_slice].set(arm_q)
        qpos = qpos.at[self.finger_qpos_slice].set(finger_q)
        qpos = qpos.at[self.target_qpos_slice].set(jnp.concatenate([t_pos, t_quat]))

        qvel = jnp.zeros_like(d.qvel)
        qvel = qvel.at[15:18].set(t_linvel)
        qvel = qvel.at[18:21].set(t_angvel)

        ctrl = jnp.zeros_like(d.ctrl).at[7:9].set(0.055)
        d = d.replace(qpos=qpos, qvel=qvel, ctrl=ctrl)
        d = mjx.forward(sys, d)

        init_P, init_L = self._compute_total_momentum(sys, d)
        init_base_rot = quat_to_rotmat(d.qpos[3:7])
        obs = self._compute_se3_invariant_obs(d)

        return SpaceCaptureState(
            mjx_data=d,
            obs=obs,
            step_count=jnp.array(0, dtype=jnp.int32),
            init_base_rot=init_base_rot,
            init_lin_mom=init_P,
            init_ang_mom=init_L,
            had_contact=jnp.array(False),
            capture_hold_steps=jnp.array(0, dtype=jnp.int32),
            max_base_att_deg=jnp.array(0.0, dtype=jnp.float32),
            peak_touch_force=jnp.array(0.0, dtype=jnp.float32),
            base_mass_scale=base_mass_scale,
            target_mass_scale=target_mass_scale,
        )

    def step(
        self, state: SpaceCaptureState, action: jax.Array
    ) -> Tuple[SpaceCaptureState, jax.Array, jax.Array, Dict[str, jax.Array]]:
        """Step the coupled satellite-arm-target system forward."""
        action = jnp.clip(action, -1.0, 1.0)
        arm_cmd = action[:7]
        # Map gripper command [-1, 1] -> [0.0 (closed), 0.065 (open)]
        grip_pos = 0.5 * (action[7] + 1.0) * 0.065
        ctrl = jnp.concatenate([arm_cmd, jnp.array([grip_pos, grip_pos], dtype=jnp.float32)])

        sys = self._make_randomized_model(state.base_mass_scale, state.target_mass_scale)
        d0 = state.mjx_data.replace(ctrl=ctrl)

        def substep_fn(d: mjx.Data, _):
            d_next = mjx.step(sys, d)
            touch = d_next.sensordata[self.left_touch_adr] + d_next.sensordata[self.right_touch_adr]
            return d_next, touch

        d, touch_trace = jax.lax.scan(substep_fn, d0, None, length=self.config.n_substeps)
        step_peak_touch = jnp.max(touch_trace)

        # Compute geometry & relative velocities
        p_ee = d.site_xpos[self.ee_site_id]
        R_ee = d.site_xmat[self.ee_site_id]
        p_tg = d.site_xpos[self.target_site_id]
        R_tg = d.site_xmat[self.target_site_id]

        pos_err = jnp.linalg.norm(p_tg - p_ee)
        rot_err = rot_error_angle(R_ee, R_tg)

        # Approximate EE & target grasp site world velocities from body cvel
        ee_body_id = self.mj_model.site_bodyid[self.ee_site_id]
        ee_root = sys.body_rootid[ee_body_id]
        v_ee = d.cvel[ee_body_id, 3:6] + jnp.cross(
            d.cvel[ee_body_id, :3], p_ee - d.subtree_com[ee_root]
        )
        tg_root = sys.body_rootid[self.target_body_id]
        v_tg = d.cvel[self.target_body_id, 3:6] + jnp.cross(
            d.cvel[self.target_body_id, :3], p_tg - d.subtree_com[tg_root]
        )
        rel_vel = jnp.linalg.norm(v_tg - v_ee)

        # Base attitude disturbance
        R_b = quat_to_rotmat(d.qpos[3:7])
        base_att_rad = rot_error_angle(state.init_base_rot, R_b)
        base_att_deg = base_att_rad * (180.0 / jnp.pi)
        max_base_att_deg = jnp.maximum(state.max_base_att_deg, base_att_deg)

        # Contact, soft-capture, and ejection diagnostics
        left_f = d.sensordata[self.left_touch_adr]
        right_f = d.sensordata[self.right_touch_adr]
        in_contact = (left_f + right_f) > 0.2
        both_fingers = (left_f > 0.1) & (right_f > 0.1)
        had_contact = state.had_contact | in_contact
        peak_touch_force = jnp.maximum(state.peak_touch_force, step_peak_touch)

        gripper_closed = (d.qpos[14] < 0.025) & (d.qpos[15] < 0.025)
        instant_capture = (
            (pos_err < self.config.capture_pos_tol)
            & (rel_vel < self.config.capture_vel_tol)
            & both_fingers
            & gripper_closed
        )
        capture_hold_steps = jnp.where(instant_capture, state.capture_hold_steps + 1, 0)
        captured = capture_hold_steps >= 10  # held stably for 0.4s

        # Target ejected: touched previously, now drifting away beyond reach
        ejected = had_contact & (pos_err > self.config.ejection_dist_tol) & (~instant_capture)

        # Momentum audit
        cur_P, cur_L = self._compute_total_momentum(sys, d)
        lin_mom_err = jnp.linalg.norm(cur_P - state.init_lin_mom)
        ang_mom_err = jnp.linalg.norm(cur_L - state.init_ang_mom)

        # Dense soft-capture reward
        reward = (
            -self.config.w_pos * pos_err
            - self.config.w_rot * rot_err
            - self.config.w_vel * rel_vel * jnp.exp(-2.0 * pos_err)
            - self.config.w_base_att * base_att_rad
            - self.config.w_action * jnp.sum(arm_cmd * arm_cmd)
            + self.config.w_capture_bonus * instant_capture.astype(jnp.float32)
            - self.config.w_ejection_penalty * ejected.astype(jnp.float32)
        )

        step_count = state.step_count + 1
        done = (step_count >= self.config.max_steps) | ejected

        next_obs = self._compute_se3_invariant_obs(d)
        next_state = SpaceCaptureState(
            mjx_data=d,
            obs=next_obs,
            step_count=step_count,
            init_base_rot=state.init_base_rot,
            init_lin_mom=state.init_lin_mom,
            init_ang_mom=state.init_ang_mom,
            had_contact=had_contact,
            capture_hold_steps=capture_hold_steps,
            max_base_att_deg=max_base_att_deg,
            peak_touch_force=peak_touch_force,
            base_mass_scale=state.base_mass_scale,
            target_mass_scale=state.target_mass_scale,
        )

        info = {
            "pos_err": pos_err,
            "rot_err": rot_err,
            "rel_vel": rel_vel,
            "base_att_deg": base_att_deg,
            "max_base_att_deg": max_base_att_deg,
            "base_angvel_norm": jnp.linalg.norm(d.qvel[3:6]),
            "step_peak_touch": step_peak_touch,
            "peak_touch_force": peak_touch_force,
            "captured": captured,
            "ejected": ejected,
            "lin_mom_err": lin_mom_err,
            "ang_mom_err": ang_mom_err,
        }
        return next_state, reward, done, info
