"""Week 3 Core Experiment: Closed-Loop Pure-JAX Latent MPPI Capture & Zero-Shot Pareto Frontier.

Evaluates the EXACT SAME GPU-accelerated MPPI planner powered by:
  1. CoMo-WM (Ours: IC-CLS + ProxImpulse)
  2. CoMo-WM w/o Impulse (IC-CLS)
  3. BlackBox-MLP (SE3-invariant)
across:
  - ID: static_float, drift_spin, poinsot_tumble
  - OOD-StrongCoupling: bm_scale in [0.35, 0.50] (satellite 2-3x lighter!) + fast Poinsot tumble
And sweeps test-time lambda_att on a SINGLE CoMo-WM checkpoint (zero retraining) for ICML Fig. 5!
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Dict, Tuple

import flax.serialization as fser
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from como_wm.envs.space_capture import ASSET_PATH, SpaceCaptureConfig
from como_wm.models.como_wm import (
    CoMoWorldModel,
    StructuredState,
    extract_se3_invariant_features,
)
from como_wm.planning.mppi import MPPIConfig, mppi_init, mppi_plan
from como_wm.planning.policy_prior import (
    PolicyPriorNet,
    extract_policy_features,
    load_policy_prior,
    train_policy_prior,
)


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


def _mj_to_structured(data: mujoco.MjData) -> StructuredState:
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
    return StructuredState(
        p_b=jnp.asarray(p_b),
        R_b=jnp.asarray(R_b),
        v_b_body=jnp.asarray(v_b_body),
        w_b_body=jnp.asarray(w_b_body),
        q=jnp.asarray(q),
        qd=jnp.asarray(qd),
        p_o=jnp.asarray(p_o),
        R_o=jnp.asarray(R_o),
        v_o_body=jnp.asarray(v_o_body),
        w_o_body=jnp.asarray(w_o_body),
    )


def load_checkpoint(model: CoMoWorldModel, ckpt_path: Path, K: int = 16):
    """Initialize model structure and deserialize msgpack parameters."""
    mj_model = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)
    s0 = _mj_to_structured(mj_data)
    s0_b = jax.tree_util.tree_map(lambda x: x[None, ...], s0)
    inv_h = jnp.zeros((1, K, 42), dtype=jnp.float32)
    act_h = jnp.zeros((1, K, 8), dtype=jnp.float32)
    act0 = jnp.zeros((1, 8), dtype=jnp.float32)
    template = model.init(
        jax.random.PRNGKey(0),
        method=lambda m: m.step(s0_b, act0, m.encode_context(inv_h, act_h)),
    )
    return fser.from_bytes(template, ckpt_path.read_bytes())


def evaluate_closedloop(
    model: CoMoWorldModel | None,
    params,
    task_mode: str,
    mppi_cfg: MPPIConfig,
    n_episodes: int = 15,
    is_ood_strong: bool = False,
    K: int = 16,
    seed: int = 100,
    policy_net: PolicyPriorNet | None = None,
    policy_params=None,
) -> Dict[str, float]:
    """Run closed-loop true-MuJoCo simulation controlled by GPU-JITted Latent MPPI (or Policy Prior only)."""
    env_cfg = SpaceCaptureConfig(task_mode=task_mode)
    rng_np = np.random.default_rng(seed)
    rng_jax = jax.random.PRNGKey(seed)

    if model is not None:
        @jax.jit
        def plan_step(s0, inv_hist, act_hist, mppi_state, R_b_ref, step_rng):
            ctx = model.apply(params, inv_hist[None], act_hist[None], method=model.encode_context)
            ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
            return mppi_plan(
                model,
                params,
                s0,
                ctx,
                mppi_state,
                R_b_ref,
                step_rng,
                mppi_cfg,
                policy_net=policy_net,
                policy_params=policy_params,
            )
    else:
        @jax.jit
        def plan_step(s0, inv_hist, act_hist, mppi_state, R_b_ref, step_rng):
            feat = extract_policy_features(s0)
            act = policy_net.apply(policy_params, feat)
            return act, mppi_state, {}

    base_model = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
    sat_id = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
    tg_id = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_BODY, "target_body")
    ee_sid = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    tg_sid = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_SITE, "target_grasp_site")
    lt_adr = int(base_model.sensor_adr[mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_SENSOR, "left_touch")])
    rt_adr = int(base_model.sensor_adr[mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_SENSOR, "right_touch")])
    q_nom = np.array([0.0, -1.05, 0.0, 2.05, 0.0, -1.00, 0.0], dtype=np.float64)

    captured_list, ejected_list, max_att_list, peak_f_list, min_dist_list = [], [], [], [], []
    plan_times_ms = []

    for ep in range(n_episodes):
        mj_m = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
        if is_ood_strong:
            bm_scale = float(rng_np.uniform(0.35, 0.50))  # 2-3x lighter satellite (strong OOD coupling!)
            tm_scale = float(rng_np.uniform(0.6, 1.8))
            spin_max = 0.30
        else:
            bm_scale = float(rng_np.uniform(0.7, 1.6))
            tm_scale = float(rng_np.uniform(0.7, 1.5))
            spin_max = env_cfg.spin_vel_max

        mj_m.body_mass[sat_id] *= bm_scale
        mj_m.body_inertia[sat_id] *= bm_scale
        mj_m.body_mass[tg_id] *= tm_scale
        mj_m.body_inertia[tg_id] *= tm_scale

        data = mujoco.MjData(mj_m)
        data.qpos[0:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        data.qpos[7:14] = q_nom + rng_np.uniform(-0.08, 0.08, size=7)
        data.qpos[14:16] = [0.055, 0.055]

        t_pos = rng_np.uniform(env_cfg.target_pos_min, env_cfg.target_pos_max)
        ax = rng_np.normal(size=3)
        ax /= np.linalg.norm(ax) + 1e-8
        ang = rng_np.uniform(-0.35, 0.35)
        t_quat = np.concatenate([[np.cos(0.5 * ang)], ax * np.sin(0.5 * ang)])
        data.qpos[16:23] = np.concatenate([t_pos, t_quat])

        if task_mode == "drift_spin":
            data.qvel[15:18] = rng_np.uniform(-env_cfg.drift_vel_max, env_cfg.drift_vel_max, size=3)
            data.qvel[18:21] = [0.0, 0.0, rng_np.uniform(-spin_max, spin_max)]
        elif task_mode == "poinsot_tumble":
            data.qvel[15:18] = rng_np.uniform(-env_cfg.drift_vel_max, env_cfg.drift_vel_max, size=3)
            data.qvel[18:21] = rng_np.uniform(-spin_max, spin_max, size=3)

        mujoco.mj_forward(mj_m, data)
        R_b_ref = jnp.eye(3, dtype=jnp.float32)

        s_cur = _mj_to_structured(data)
        inv0 = np.asarray(extract_se3_invariant_features(s_cur))
        inv_buf = deque([inv0] * K, maxlen=K)
        act_buf = deque([np.zeros(8, dtype=np.float32)] * K, maxlen=K)
        mppi_st = mppi_init(mppi_cfg)

        had_contact = False
        hold = 0
        captured = False
        ejected = False
        max_att = 0.0
        peak_f = 0.0
        min_dist = 10.0

        for step in range(env_cfg.max_steps):
            inv_hist = jnp.asarray(np.stack(inv_buf, axis=0))
            act_hist = jnp.asarray(np.stack(act_buf, axis=0))
            rng_jax, k_plan = jax.random.split(rng_jax)

            t0 = time.perf_counter()
            act_jax, mppi_st, _ = plan_step(s_cur, inv_hist, act_hist, mppi_st, R_b_ref, k_plan)
            act = np.asarray(act_jax)
            if ep > 0 or step > 0:  # exclude first JIT compilation step from latency timing
                plan_times_ms.append((time.perf_counter() - t0) * 1e3)

            grip_pos = 0.5 * (act[7] + 1.0) * 0.065
            data.ctrl[:7] = act[:7]
            data.ctrl[7:9] = grip_pos

            for _ in range(env_cfg.n_substeps):
                mujoco.mj_step(mj_m, data)
                f = float(data.sensordata[lt_adr] + data.sensordata[rt_adr])
                peak_f = max(peak_f, f)
                if f > 0.2:
                    had_contact = True
            mujoco.mj_fwdPosition(mj_m, data)
            mujoco.mj_fwdVelocity(mj_m, data)

            s_cur = _mj_to_structured(data)
            inv_buf.append(np.asarray(extract_se3_invariant_features(s_cur)))
            act_buf.append(act.astype(np.float32))

            p_ee = data.site_xpos[ee_sid]
            p_tg = data.site_xpos[tg_sid]
            dist = float(np.linalg.norm(p_tg - p_ee))
            min_dist = min(min_dist, dist)

            v_ee_6 = np.zeros(6)
            v_tg_6 = np.zeros(6)
            mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, ee_sid, v_ee_6, 0)
            mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, tg_sid, v_tg_6, 0)
            rel_vel = float(np.linalg.norm(v_tg_6[3:6] - v_ee_6[3:6]))

            w_b = np.clip(abs(data.qpos[3]), 0.0, 1.0)
            att_deg = float(2.0 * np.arccos(w_b) * 180.0 / np.pi)
            max_att = max(max_att, att_deg)

            both_f = (data.sensordata[lt_adr] > 0.1) and (data.sensordata[rt_adr] > 0.1)
            closed = (data.qpos[14] < 0.025) and (data.qpos[15] < 0.025)
            inst_cap = (
                (dist < env_cfg.capture_pos_tol)
                and (rel_vel < env_cfg.capture_vel_tol)
                and both_f
                and closed
            )
            hold = hold + 1 if inst_cap else 0
            if hold >= 10:
                captured = True
            if had_contact and (dist > env_cfg.ejection_dist_tol) and not inst_cap:
                ejected = True
                break

        captured_list.append(float(captured))
        ejected_list.append(float(ejected))
        max_att_list.append(max_att)
        peak_f_list.append(peak_f)
        min_dist_list.append(min_dist)

    return {
        "sr_pct": float(100.0 * np.mean(captured_list)),
        "non_eject_pct": float(100.0 * (1.0 - np.mean(ejected_list))),
        "max_base_att_deg": float(np.mean(max_att_list)),
        "peak_force_N": float(np.mean(peak_f_list)),
        "min_dist_m": float(np.mean(min_dist_list)),
        "plan_ms": float(np.mean(plan_times_ms)) if plan_times_ms else 0.0,
    }


def main():
    root = Path(__file__).resolve().parent.parent
    ckpt_dir = root / "checkpoints"
    policy_ckpt = ckpt_dir / "policy_prior.msgpack"
    if not policy_ckpt.exists():
        policy_net, policy_params = train_policy_prior(
            root / "data" / "space_capture_train.npz", policy_ckpt
        )
    else:
        policy_net, policy_params = load_policy_prior(policy_ckpt)

    models_to_eval = [
        ("PolicyPrior Only (No WM)", None, None, policy_params),
        (
            "CoMo-WM (Ours+IC-CLS)",
            CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True),
            ckpt_dir / "como-wm_ours_ic-cls.msgpack",
            policy_params,
        ),
        (
            "CoMo-WM (Online-MBRL)",
            CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True),
            ckpt_dir / "como-wm_online_mbrl.msgpack",
            load_policy_prior(ckpt_dir / "policy_prior_online.msgpack")[1]
            if (ckpt_dir / "policy_prior_online.msgpack").exists()
            else policy_params,
        ),
        (
            "CoMo-WM w/o Impulse",
            CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=False, use_context=True, use_ic_cls=True),
            ckpt_dir / "como-wm_w_o_impulse.msgpack",
            policy_params,
        ),
        (
            "BlackBox-MLP (SE3)",
            CoMoWorldModel(use_momentum_structure=False, use_impulse_gate=False, use_context=True, use_ic_cls=False),
            ckpt_dir / "blackbox-mlp_se3.msgpack",
            policy_params,
        ),
    ]

    base_mppi_cfg = MPPIConfig(lambda_att=3.0)
    results = {"closed_loop": {}, "pareto": {}}

    print(f"\n=== Experiment 1: Closed-Loop Latent MPPI Benchmark on {jax.devices()} ===")
    for name, model, ckpt_path, cur_policy_params in models_to_eval:
        if model is not None:
            if not ckpt_path.exists():
                print(f"Skipping {name}: checkpoint not found at {ckpt_path}")
                continue
            params = load_checkpoint(model, ckpt_path)
        else:
            params = None
        results["closed_loop"][name] = {}
        print(f"\n--- {name} ---")
        for label, mode, is_ood in [
            ("static_float (ID)", "static_float", False),
            ("drift_spin (ID)", "drift_spin", False),
            ("poinsot_tumble (ID)", "poinsot_tumble", False),
            ("OOD-StrongCoupling", "poinsot_tumble", True),
        ]:
            m = evaluate_closedloop(
                model,
                params,
                task_mode=mode,
                mppi_cfg=base_mppi_cfg,
                n_episodes=15,
                is_ood_strong=is_ood,
                policy_net=policy_net,
                policy_params=cur_policy_params,
            )
            results["closed_loop"][name][label] = m
            print(
                f"  [{label:20s}] SR={m['sr_pct']:5.1f}% | NonEject={m['non_eject_pct']:5.1f}% | "
                f"MaxBaseAtt={m['max_base_att_deg']:5.2f} deg | PeakF={m['peak_force_N']:5.1f} N | "
                f"MinDist={m['min_dist_m']:.3f} m | {m['plan_ms']:.2f} ms/step"
            )

    # Experiment 2: Zero-Shot Test-Time Pareto Frontier (ICML Fig. 5!)
    ours_name, ours_model, ours_ckpt, ours_pi = models_to_eval[1]
    if ours_ckpt.exists():
        print(f"\n=== Experiment 2: Zero-Shot Test-Time Base Attitude Pareto Frontier ({ours_name}) ===")
        ours_params = load_checkpoint(ours_model, ours_ckpt)
        for lam in [0.0, 4.0, 12.0, 30.0, 60.0]:
            cfg_lam = base_mppi_cfg._replace(lambda_att=lam)
            m = evaluate_closedloop(
                ours_model,
                ours_params,
                task_mode="poinsot_tumble",
                mppi_cfg=cfg_lam,
                n_episodes=15,
                is_ood_strong=False,
                policy_net=policy_net,
                policy_params=ours_pi,
            )
            results["pareto"][str(lam)] = m
            print(
                f"  lambda_att={lam:5.1f} -> SR={m['sr_pct']:5.1f}% | "
                f"MaxBaseAtt={m['max_base_att_deg']:5.2f} deg | NonEject={m['non_eject_pct']:5.1f}%"
            )

    out_path = Path(__file__).resolve().parent.parent / "runs" / "closedloop_mppi_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved closed-loop MPPI & Pareto results to {out_path}")


if __name__ == "__main__":
    main()
