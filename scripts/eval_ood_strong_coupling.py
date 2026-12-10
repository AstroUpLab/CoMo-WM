"""Direction 2 Benchmark: Solving OOD-StrongCoupling Closed-Loop Soft Capture via IC-CLS & CoMo-GJM.

Compares three zero-privileged physics-adaptive control strategies built on top of CoMo-WM:
  1. CoMo-WM (Full) + MassCond-Prior-MPPI : IC-CLS log(theta_b_hat)-conditioned neural PolicyPrior + MPPI
  2. CoMo-WM (Full) + CoMo-GJM            : Zero-privileged Learned GJM-RNS derived directly from CoMo-WM's
                                            learned (H_b, H_bm, M_g, tau_net) + IC-CLS (>1.1 kHz)
  3. CoMo-WM (Smooth) + CoMo-GJM          : Smooth CoMo-WM variant of CoMo-GJM
  4. CoMo-WM (Full) + CoMo-GJM-MPPI       : CoMo-GJM physics proposal inside GPU-parallel Latent MPPI
Also records the Privileged GJM-RNS Oracle ceiling on OOD-StrongCoupling.
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Dict

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from como_wm.baselines.gjm_rns_oracle import GJMRNSConfig, GJMRNSOracle
from como_wm.envs.space_capture import ASSET_PATH, SpaceCaptureConfig
from como_wm.models.como_wm import CoMoWorldModel, extract_se3_invariant_features
from como_wm.planning.como_gjm import CoMoGJMConfig, como_gjm_action_single
from como_wm.planning.mppi import MPPIConfig, mppi_init, mppi_plan
from como_wm.planning.policy_prior import (
    load_mass_conditioned_policy_prior,
    train_mass_conditioned_policy_prior,
)
from scripts.eval_closedloop_mppi import _mj_to_structured, load_checkpoint


def eval_controller(
    plan_step_fn,
    task_mode: str,
    n_episodes: int = 15,
    is_ood_strong: bool = False,
    K: int = 16,
    seed: int = 100,
    mppi_cfg: MPPIConfig | None = None,
) -> Dict[str, float]:
    env_cfg = SpaceCaptureConfig(task_mode=task_mode)
    rng_np = np.random.default_rng(seed)
    rng_jax = jax.random.PRNGKey(seed)
    q_nom = np.array([0.0, -1.05, 0.0, 2.05, 0.0, -1.00, 0.0], dtype=np.float64)

    captured_list, ejected_list, max_att_list, peak_f_list, min_dist_list = [], [], [], [], []
    plan_times_ms = []

    for ep in range(n_episodes):
        mj_m = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
        sat_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
        tg_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "target_body")
        ee_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        tg_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "target_grasp_site")
        lt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "left_touch")])
        rt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "right_touch")])

        if is_ood_strong:
            bm_scale = float(rng_np.uniform(0.35, 0.50))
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
        mppi_st = mppi_init(mppi_cfg) if mppi_cfg is not None else None
        oracle_obj = GJMRNSOracle(mj_m, GJMRNSConfig()) if plan_step_fn == "oracle" else None

        had_contact, hold, captured, ejected = False, 0, False, False
        max_att, peak_f, min_dist = 0.0, 0.0, 10.0

        for step in range(env_cfg.max_steps):
            t0 = time.perf_counter()
            if oracle_obj is not None:
                act = oracle_obj.act(data)
            else:
                inv_hist = jnp.asarray(np.stack(inv_buf, axis=0))
                act_hist = jnp.asarray(np.stack(act_buf, axis=0))
                rng_jax, k_plan = jax.random.split(rng_jax)
                act_jax, mppi_st = plan_step_fn(s_cur, inv_hist, act_hist, mppi_st, R_b_ref, k_plan)
                act = np.asarray(act_jax)
            if ep > 0 or step > 0:
                plan_times_ms.append((time.perf_counter() - t0) * 1e3)

            data.ctrl[:7] = act[:7]
            data.ctrl[7:9] = 0.5 * (act[7] + 1.0) * 0.065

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

            dist = float(np.linalg.norm(data.site_xpos[tg_sid] - data.site_xpos[ee_sid]))
            min_dist = min(min_dist, dist)

            v_ee_6, v_tg_6 = np.zeros(6), np.zeros(6)
            mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, ee_sid, v_ee_6, 0)
            mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, tg_sid, v_tg_6, 0)
            rel_vel = float(np.linalg.norm(v_tg_6[3:6] - v_ee_6[3:6]))

            att_deg = float(2.0 * np.arccos(np.clip(abs(data.qpos[3]), 0.0, 1.0)) * 180.0 / np.pi)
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

    wm_full = CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True)
    params_full = load_checkpoint(wm_full, ckpt_dir / "como-wm_ours_ic-cls.msgpack")

    wm_smooth = CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=False, use_context=True, use_ic_cls=True)
    params_smooth = load_checkpoint(wm_smooth, ckpt_dir / "como-wm_w_o_impulse.msgpack")

    # 1. Train IC-CLS Mass-Conditioned PolicyPriorNet strictly on offline SpaceCapture train split
    mc_ckpt = ckpt_dir / "policy_prior_masscond.msgpack"
    if not mc_ckpt.exists():
        mc_net, mc_params = train_mass_conditioned_policy_prior(
            root / "data" / "space_capture_train.npz", wm_full, params_full, mc_ckpt
        )
    else:
        mc_net, mc_params = load_mass_conditioned_policy_prior(mc_ckpt)

    mppi_cfg_mc = MPPIConfig(lambda_att=3.0)
    mppi_cfg_gjm = MPPIConfig(
        num_samples=160,
        num_policy_samples=24,
        num_iters=2,
        lambda_att=4.0,
        policy_noise_sigma=0.14,
    )
    gjm_cfg = CoMoGJMConfig()

    @jax.jit
    def plan_mc_mppi(s0, ih, ah, st, R_ref, rng):
        ctx = wm_full.apply(params_full, ih[None], ah[None], method=wm_full.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        a, nst, _ = mppi_plan(
            wm_full, params_full, s0, ctx, st, R_ref, rng, mppi_cfg_mc,
            policy_net=mc_net, policy_params=mc_params, mass_conditioned_policy=True,
        )
        return a, nst

    @jax.jit
    def plan_gjm_full(s0, ih, ah, st, R_ref, rng):
        ctx = wm_full.apply(params_full, ih[None], ah[None], method=wm_full.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        return como_gjm_action_single(wm_full, params_full, s0, ctx, gjm_cfg), st

    @jax.jit
    def plan_gjm_smooth(s0, ih, ah, st, R_ref, rng):
        ctx = wm_smooth.apply(params_smooth, ih[None], ah[None], method=wm_smooth.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        return como_gjm_action_single(wm_smooth, params_smooth, s0, ctx, gjm_cfg), st

    @jax.jit
    def plan_gjm_mppi_full(s0, ih, ah, st, R_ref, rng):
        ctx = wm_full.apply(params_full, ih[None], ah[None], method=wm_full.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        a, nst, _ = mppi_plan(
            wm_full, params_full, s0, ctx, st, R_ref, rng, mppi_cfg_gjm,
            use_como_gjm_prior=True, gjm_cfg=gjm_cfg,
        )
        return a, nst

    tasks = [
        ("static_float (ID)", "static_float", False),
        ("drift_spin (ID)", "drift_spin", False),
        ("poinsot_tumble (ID)", "poinsot_tumble", False),
        ("OOD-StrongCoupling", "poinsot_tumble", True),
    ]

    controllers = [
        ("CoMo-WM (Full) + MassCond-Prior-MPPI", plan_mc_mppi, mppi_cfg_mc),
        ("CoMo-WM (Full) + CoMo-GJM", plan_gjm_full, None),
        ("CoMo-WM (Smooth) + CoMo-GJM", plan_gjm_smooth, None),
        ("CoMo-WM (Full) + CoMo-GJM-MPPI", plan_gjm_mppi_full, mppi_cfg_gjm),
        ("GJM-RNS Oracle (Privileged)", "oracle", None),
    ]

    results = {}
    for name, fn, cfg in controllers:
        print(f"\n--- {name} ---")
        results[name] = {}
        for label, mode, is_ood in tasks:
            if name == "GJM-RNS Oracle (Privileged)" and not is_ood:
                continue  # ID already evaluated; record OOD-StrongCoupling cleanly
            m = eval_controller(fn, task_mode=mode, n_episodes=15, is_ood_strong=is_ood, mppi_cfg=cfg)
            results[name][label] = m
            print(
                f"  [{label:20s}] SR={m['sr_pct']:5.1f}% | NonEject={m['non_eject_pct']:5.1f}% | "
                f"MaxBaseAtt={m['max_base_att_deg']:5.2f} deg | PeakF={m['peak_force_N']:5.1f} N | "
                f"MinDist={m['min_dist_m']:.3f} m | {m['plan_ms']:.2f} ms/step"
            )

    out_path = root / "runs" / "ood_strong_coupling_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Direction-2 OOD-StrongCoupling benchmark -> {out_path}")


if __name__ == "__main__":
    main()
