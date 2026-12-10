"""End-to-End Official CAD Kinova Gen3 7-DoF Free-Floating Space Capture Benchmark & 3D Video Render.

Validates CoMo-WM on a real commercial 7-DoF manipulator from DeepMind's MuJoCo Menagerie
(Kinova Gen3: authentic off-axis link geometry & rotated CAD inertia tensors, 8.8 kg total):
  1. Offline mixed-behavior dataset collection (240 train / 40 ID / 40 OOD episodes)
  2. Open-loop OOD generalization (CoMo-WM Full+IC-CLS vs BlackBox-MLP)
  3. Closed-loop soft capture (20 episodes each across StaticFloat, DriftSpin, Poinsot, OOD-Strong):
     - BlackBox-MLP + MPPI
     - Kinematic-Only Jacobian (C_bm = 0 ablation)
     - CoMo-WM (Full) + CoMo-GJM w/o IC-CLS (fixed nominal theta_prior ablation)
     - CoMo-WM (Full) + CoMo-GJM (Ours, zero-privileged >1 kHz)
     - GJM-RNS Oracle (Privileged CAD upper bound)
  4. HD 3D rendered MP4 showcase videos & 5-frame side-by-side OOD comparison filmstrip.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import flax.serialization as fser
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import optax

from como_wm.baselines.gjm_rns_oracle import GJMRNSConfig, GJMRNSOracle
from como_wm.envs.space_capture import SpaceCaptureConfig
from como_wm.models.como_wm import CoMoWorldModel, StructuredState, extract_se3_invariant_features
from como_wm.planning.como_gjm import CoMoGJMConfig, como_gjm_action_single
from como_wm.planning.mppi import MPPIConfig, mppi_init, mppi_plan
from como_wm.planning.policy_prior import PolicyPriorNet, extract_policy_features
from scripts.collect_offline_data import _extract_structured_step
from scripts.eval_closedloop_mppi import _mj_to_structured
from scripts.render_showcase_videos import add_hud, make_camera, write_mp4
from scripts.train_openloop_wm import load_npz_split, train_variant

KINOVA_XML = Path(__file__).resolve().parent.parent / "como_wm" / "assets" / "space_capture_kinova.xml"
KINOVA_Q_NOM = np.array([0.0, -1.20, 0.0, 2.30, 0.0, -1.10, 0.0], dtype=np.float64)
KINOVA_TG_MIN = np.array([1.46, -0.20, -0.18], dtype=np.float64)
KINOVA_TG_MAX = np.array([1.62, 0.20, 0.18], dtype=np.float64)


def _collect_kinova_episode(args: Tuple[int, bool, int]) -> Dict[str, np.ndarray]:
    ep_idx, is_ood, horizon = args
    rng = np.random.default_rng(70000 * int(is_ood) + ep_idx)
    cfg = SpaceCaptureConfig(task_mode="poinsot_tumble", n_substeps=16)

    model = mujoco.MjModel.from_xml_path(str(KINOVA_XML))
    sat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
    tg_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_body")

    if not is_ood:
        bm_scale = float(rng.uniform(0.6, 2.0))
        tm_scale = float(rng.uniform(0.5, 2.0))
        spin_max = 0.22
    else:
        bm_scale = float(rng.uniform(0.30, 0.50) if rng.random() < 0.55 else rng.uniform(2.5, 4.0))
        tm_scale = float(rng.uniform(0.4, 2.5))
        spin_max = 0.35

    model.body_mass[sat_id] *= bm_scale
    model.body_inertia[sat_id] *= bm_scale
    model.body_mass[tg_id] *= tm_scale
    model.body_inertia[tg_id] *= tm_scale

    oracle = GJMRNSOracle(model, GJMRNSConfig())
    oracle.q_nom = KINOVA_Q_NOM.copy()
    data = mujoco.MjData(model)

    data.qpos[0:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    data.qpos[7:14] = KINOVA_Q_NOM + rng.uniform(-0.10, 0.10, size=7)
    data.qpos[14:16] = [0.055, 0.055]

    t_pos = rng.uniform(KINOVA_TG_MIN, KINOVA_TG_MAX)
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax) + 1e-8
    ang = rng.uniform(-0.4, 0.4)
    t_quat = np.concatenate([[np.cos(0.5 * ang)], ax * np.sin(0.5 * ang)])
    data.qpos[16:23] = np.concatenate([t_pos, t_quat])
    data.qvel[15:18] = rng.uniform(-cfg.drift_vel_max, cfg.drift_vel_max, size=3)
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
            act = np.concatenate([amp * np.sin(freq * t + phase), [0.8]]).astype(np.float32)

        data.ctrl[:7] = act[:7]
        data.ctrl[7:9] = 0.5 * (act[7] + 1.0) * 0.065
        had_c = False
        for _ in range(cfg.n_substeps):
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


def collect_kinova_datasets(data_dir: Path, n_workers: int = 16):
    for split, n_ep, is_ood in [("train", 240, False), ("val_id", 40, False), ("val_ood", 40, True)]:
        path = data_dir / f"kinova_space_{split}.npz"
        if path.exists():
            continue
        tasks = [(i, is_ood, 110) for i in range(n_ep)]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            eps = list(pool.map(_collect_kinova_episode, tasks))
        stacked = {k: np.stack([e[k] for e in eps], axis=0) for k in eps[0].keys()}
        np.savez_compressed(path, **stacked)
        print(f"  Saved {path.name}: episodes={n_ep}, contact={100*float(np.mean(stacked['in_contact'])):.1f}%")


def train_kinova_policy_prior(train_npz: Path, save_path: Path):
    if save_path.exists():
        net = PolicyPriorNet()
        tmpl = net.init(jax.random.PRNGKey(0), jnp.zeros((1, 46), dtype=jnp.float32))
        return net, fser.from_bytes(tmpl, save_path.read_bytes())

    d = np.load(train_npz)
    states = StructuredState(
        p_b=jnp.asarray(d["p_b"][:, :-1]),
        R_b=jnp.asarray(d["R_b"][:, :-1]),
        v_b_body=jnp.asarray(d["v_b_body"][:, :-1]),
        w_b_body=jnp.asarray(d["w_b_body"][:, :-1]),
        q=jnp.asarray(d["q"][:, :-1]),
        qd=jnp.asarray(d["qd"][:, :-1]),
        p_o=jnp.asarray(d["p_o"][:, :-1]),
        R_o=jnp.asarray(d["R_o"][:, :-1]),
        v_o_body=jnp.asarray(d["v_o_body"][:, :-1]),
        w_o_body=jnp.asarray(d["w_o_body"][:, :-1]),
    )
    actions = jnp.asarray(d["actions"])
    feats = jax.vmap(lambda s: extract_policy_features(s, fk_mode="kinova"))(states)
    good = np.asarray(feats[:, -1, -1]) < 0.12
    if np.sum(good) < 20:
        good = np.ones(actions.shape[0], dtype=bool)
    X = feats[good].reshape(-1, 46)
    Y = actions[good].reshape(-1, 8)
    n_s = X.shape[0]
    print(f"Training Kinova PolicyPriorNet on {int(np.sum(good))} episodes ({n_s} transitions)...")

    net = PolicyPriorNet()
    rng = jax.random.PRNGKey(0)
    params = net.init(rng, X[:2])
    opt = optax.adamw(optax.warmup_cosine_decay_schedule(1e-4, 1e-3, 150, 2500, 3e-5), weight_decay=1e-4)
    ost = opt.init(params)

    @jax.jit
    def step_fn(p, st, kr):
        idx = jax.random.randint(kr, (256,), 0, n_s)
        xb, yb = X[idx], Y[idx]
        l, g = jax.value_and_grad(lambda p_: jnp.mean((net.apply(p_, xb) - yb) ** 2))(p)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st, l

    for i in range(1, 2501):
        rng, kr = jax.random.split(rng)
        params, ost, l = step_fn(params, ost, kr)
    save_path.write_bytes(fser.to_bytes(params))
    print(f"  Saved {save_path.name} (final mse={float(l):.5f})")
    return net, params


def eval_kinova_controller(plan_step_fn, task_mode: str, n_episodes: int = 20, is_ood_strong: bool = False, mppi_cfg=None):
    env_cfg = SpaceCaptureConfig(task_mode=task_mode, n_substeps=16)
    rng_np = np.random.default_rng(100)
    rng_jax = jax.random.PRNGKey(100)

    caps, ejs, atts, dists, times = [], [], [], [], []
    for ep in range(n_episodes):
        mj_m = mujoco.MjModel.from_xml_path(str(KINOVA_XML))
        sat_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
        tg_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "target_body")
        ee_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        tg_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "target_grasp_site")
        lt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "left_touch")])
        rt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "right_touch")])

        if is_ood_strong:
            bm = float(rng_np.uniform(0.35, 0.50))
            tm = float(rng_np.uniform(0.6, 1.8))
            spin_max = 0.30
        else:
            bm = float(rng_np.uniform(0.7, 1.6))
            tm = float(rng_np.uniform(0.7, 1.5))
            spin_max = env_cfg.spin_vel_max

        mj_m.body_mass[sat_id] *= bm
        mj_m.body_inertia[sat_id] *= bm
        mj_m.body_mass[tg_id] *= tm
        mj_m.body_inertia[tg_id] *= tm

        data = mujoco.MjData(mj_m)
        data.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]
        data.qpos[7:14] = KINOVA_Q_NOM + rng_np.uniform(-0.08, 0.08, size=7)
        data.qpos[14:16] = [0.055, 0.055]
        t_pos = rng_np.uniform(KINOVA_TG_MIN, KINOVA_TG_MAX)
        ax = rng_np.normal(size=3)
        ax /= np.linalg.norm(ax) + 1e-8
        ang = rng_np.uniform(-0.35, 0.35)
        data.qpos[16:23] = np.concatenate([t_pos, [np.cos(0.5 * ang)], ax * np.sin(0.5 * ang)])
        if task_mode == "drift_spin":
            data.qvel[15:18] = rng_np.uniform(-env_cfg.drift_vel_max, env_cfg.drift_vel_max, size=3)
            data.qvel[18:21] = [0.0, 0.0, rng_np.uniform(-spin_max, spin_max)]
        elif task_mode == "poinsot_tumble":
            data.qvel[15:18] = rng_np.uniform(-env_cfg.drift_vel_max, env_cfg.drift_vel_max, size=3)
            data.qvel[18:21] = rng_np.uniform(-spin_max, spin_max, size=3)
        mujoco.mj_forward(mj_m, data)

        R_ref = jnp.eye(3, dtype=jnp.float32)
        s_cur = _mj_to_structured(data)
        inv0 = np.asarray(extract_se3_invariant_features(s_cur))
        inv_buf = deque([inv0] * 16, maxlen=16)
        act_buf = deque([np.zeros(8, dtype=np.float32)] * 16, maxlen=16)
        mppi_st = mppi_init(mppi_cfg) if mppi_cfg is not None else None
        oracle_obj = GJMRNSOracle(mj_m, GJMRNSConfig()) if plan_step_fn == "oracle" else None
        if oracle_obj is not None:
            oracle_obj.q_nom = KINOVA_Q_NOM.copy()

        had_c, hold, cap, ej, max_a, min_d = False, 0, False, False, 0.0, 10.0
        for step in range(env_cfg.max_steps):
            t0 = time.perf_counter()
            if oracle_obj is not None:
                act = oracle_obj.act(data)
            else:
                ih = jnp.asarray(np.stack(inv_buf))
                ah = jnp.asarray(np.stack(act_buf))
                rng_jax, kp = jax.random.split(rng_jax)
                act_j, mppi_st = plan_step_fn(s_cur, ih, ah, mppi_st, R_ref, kp)
                act = np.asarray(act_j)
            if ep > 0 or step > 0:
                times.append((time.perf_counter() - t0) * 1e3)

            data.ctrl[:7] = act[:7]
            data.ctrl[7:9] = 0.5 * (act[7] + 1.0) * 0.065
            for _ in range(env_cfg.n_substeps):
                mujoco.mj_step(mj_m, data)
                if float(data.sensordata[lt_adr] + data.sensordata[rt_adr]) > 0.2:
                    had_c = True
            mujoco.mj_fwdPosition(mj_m, data)
            mujoco.mj_fwdVelocity(mj_m, data)

            s_cur = _mj_to_structured(data)
            inv_buf.append(np.asarray(extract_se3_invariant_features(s_cur)))
            act_buf.append(act.astype(np.float32))

            dist = float(np.linalg.norm(data.site_xpos[tg_sid] - data.site_xpos[ee_sid]))
            min_d = min(min_d, dist)
            v1, v2 = np.zeros(6), np.zeros(6)
            mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, ee_sid, v1, 0)
            mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, tg_sid, v2, 0)
            rv = float(np.linalg.norm(v2[3:6] - v1[3:6]))
            max_a = max(max_a, float(2.0 * np.arccos(np.clip(abs(data.qpos[3]), 0.0, 1.0)) * 180.0 / np.pi))
            both = (data.sensordata[lt_adr] > 0.1) and (data.sensordata[rt_adr] > 0.1)
            closed = (data.qpos[14] < 0.025) and (data.qpos[15] < 0.025)
            inst = (dist < env_cfg.capture_pos_tol) and (rv < env_cfg.capture_vel_tol) and both and closed
            hold = hold + 1 if inst else 0
            if hold >= 10:
                cap = True
            if had_c and (dist > env_cfg.ejection_dist_tol) and not inst:
                ej = True
                break
        caps.append(float(cap))
        ejs.append(float(ej))
        atts.append(max_a)
        dists.append(min_d)
    return {
        "sr_pct": float(100.0 * np.mean(caps)),
        "non_eject_pct": float(100.0 * (1.0 - np.mean(ejs))),
        "max_base_att_deg": float(np.mean(atts)),
        "min_dist_m": float(np.mean(dists)),
        "plan_ms": float(np.mean(times)) if times else 0.0,
    }


def render_kinova_episode(title, title_color, plan_step_fn, spec, mppi_cfg=None, width=640, height=440, max_steps=160):
    env_cfg = SpaceCaptureConfig(task_mode="poinsot_tumble", n_substeps=16)
    mj_m = mujoco.MjModel.from_xml_path(str(KINOVA_XML))
    sat_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
    tg_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "target_body")
    ee_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    tg_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "target_grasp_site")
    lt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "left_touch")])
    rt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "right_touch")])

    mj_m.body_mass[sat_id] *= spec["bm_scale"]
    mj_m.body_inertia[sat_id] *= spec["bm_scale"]
    mj_m.body_mass[tg_id] *= spec["tm_scale"]
    mj_m.body_inertia[tg_id] *= spec["tm_scale"]

    data = mujoco.MjData(mj_m)
    data.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]
    data.qpos[7:14] = spec["q_arm0"]
    data.qpos[14:16] = [0.055, 0.055]
    data.qpos[16:23] = spec["tg_qpos0"]
    data.qvel[15:18] = spec["tg_v0"]
    data.qvel[18:21] = spec["tg_w0"]
    mujoco.mj_forward(mj_m, data)

    R_ref = jnp.eye(3, dtype=jnp.float32)
    s_cur = _mj_to_structured(data)
    inv0 = np.asarray(extract_se3_invariant_features(s_cur))
    inv_buf = deque([inv0] * 16, maxlen=16)
    act_buf = deque([np.zeros(8, dtype=np.float32)] * 16, maxlen=16)
    mppi_st = mppi_init(mppi_cfg) if mppi_cfg is not None else None
    rng_jax = jax.random.PRNGKey(42)

    renderer = mujoco.Renderer(mj_m, height=height, width=width)
    cam = make_camera(lookat=(0.72, 0.0, 0.02), distance=2.55, azimuth=136.0, elevation=-21.0)
    frames = []
    had_c, hold, cap, ej = False, 0, False, False

    for step in range(max_steps):
        t_sec = step * 0.04
        dist_m = float(np.linalg.norm(data.site_xpos[tg_sid] - data.site_xpos[ee_sid]))
        att_deg = float(2.0 * np.arccos(np.clip(abs(data.qpos[3]), 0.0, 1.0)) * 180.0 / np.pi)
        f_l, f_r = float(data.sensordata[lt_adr]), float(data.sensordata[rt_adr])
        if cap:
            status, scol = "CAPTURED!", (22, 160, 133)
        elif ej:
            status, scol = "EJECTED!", (192, 57, 43)
        elif hold > 0:
            status, scol = f"HOLDING ({hold}/10)", (41, 128, 185)
        else:
            status, scol = "APPROACHING", (90, 105, 125)
        renderer.update_scene(data, camera=cam)
        frames.append(add_hud(renderer.render(), title, title_color, t_sec, dist_m * 100.0, att_deg, f_l, f_r, status, scol))

        ih = jnp.asarray(np.stack(inv_buf))
        ah = jnp.asarray(np.stack(act_buf))
        rng_jax, kp = jax.random.split(rng_jax)
        act_j, mppi_st = plan_step_fn(s_cur, ih, ah, mppi_st, R_ref, kp)
        act = np.asarray(act_j)

        data.ctrl[:7] = act[:7]
        data.ctrl[7:9] = 0.5 * (act[7] + 1.0) * 0.065
        for _ in range(env_cfg.n_substeps):
            mujoco.mj_step(mj_m, data)
            if float(data.sensordata[lt_adr] + data.sensordata[rt_adr]) > 0.2:
                had_c = True
        mujoco.mj_fwdPosition(mj_m, data)
        mujoco.mj_fwdVelocity(mj_m, data)
        s_cur = _mj_to_structured(data)
        inv_buf.append(np.asarray(extract_se3_invariant_features(s_cur)))
        act_buf.append(act.astype(np.float32))

        dist_n = float(np.linalg.norm(data.site_xpos[tg_sid] - data.site_xpos[ee_sid]))
        v1, v2 = np.zeros(6), np.zeros(6)
        mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, ee_sid, v1, 0)
        mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, tg_sid, v2, 0)
        rv = float(np.linalg.norm(v2[3:6] - v1[3:6]))
        both = (data.sensordata[lt_adr] > 0.1) and (data.sensordata[rt_adr] > 0.1)
        closed = (data.qpos[14] < 0.025) and (data.qpos[15] < 0.025)
        inst = (dist_n < env_cfg.capture_pos_tol) and (rv < env_cfg.capture_vel_tol) and both and closed
        hold = hold + 1 if inst else 0
        if hold >= 10:
            cap = True
        if had_c and (dist_n > env_cfg.ejection_dist_tol) and not inst:
            ej = True
    renderer.close()
    return frames, cap, ej


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    ckpt_dir = root / "checkpoints"
    media_dir = root / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    out_json = root / "runs" / "kinova_space_benchmark.json"

    print("=== Step 1: Collect Official Kinova Gen3 CAD SpaceCapture Datasets ===")
    collect_kinova_datasets(data_dir, n_workers=min(16, os.cpu_count() or 8))
    tr = load_npz_split(data_dir / "kinova_space_train.npz")
    vi = load_npz_split(data_dir / "kinova_space_val_id.npz")
    vo = load_npz_split(data_dir / "kinova_space_val_ood.npz")

    wm_full = CoMoWorldModel(
        use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True, fk_mode="kinova"
    )
    wm_bb = CoMoWorldModel(
        use_momentum_structure=False, use_impulse_gate=False, use_context=True, use_ic_cls=False, fk_mode="kinova"
    )

    if args.skip_train and out_json.exists():
        res_ol = json.loads(out_json.read_text())["open_loop"]
        print("\n=== Step 2: Loaded existing Kinova Gen3 World Model checkpoints ===")
    else:
        print("\n=== Step 2: Train World Models on Official Kinova Gen3 Dynamics ===")
        res_ol = {}
        res_ol["Kinova_CoMo-WM (Full+IC-CLS)"] = train_variant("Kinova_CoMo-WM_Full", wm_full, tr, vi, vo, n_steps=3000)
        res_ol["Kinova_BlackBox-MLP"] = train_variant("Kinova_BlackBox-MLP", wm_bb, tr, vi, vo, n_steps=3000)

    # Load trained params cleanly
    def _load(m, path):
        mj_m = mujoco.MjModel.from_xml_path(str(KINOVA_XML))
        d = mujoco.MjData(mj_m)
        mujoco.mj_forward(mj_m, d)
        s0 = jax.tree_util.tree_map(lambda x: x[None, ...], _mj_to_structured(d))
        tmpl = m.init(
            jax.random.PRNGKey(0),
            method=lambda mod: mod.step(s0, jnp.zeros((1, 8)), mod.encode_context(jnp.zeros((1, 16, 42)), jnp.zeros((1, 16, 8)))),
        )
        return fser.from_bytes(tmpl, Path(path).read_bytes())

    p_full = _load(wm_full, res_ol["Kinova_CoMo-WM (Full+IC-CLS)"]["ckpt"])
    p_bb = _load(wm_bb, res_ol["Kinova_BlackBox-MLP"]["ckpt"])
    pi_net, pi_params = train_kinova_policy_prior(data_dir / "kinova_space_train.npz", ckpt_dir / "kinova_policy_prior.msgpack")

    gjm_cfg = CoMoGJMConfig(fk_mode="kinova", q_nom=tuple(float(v) for v in KINOVA_Q_NOM))
    mppi_cfg = MPPIConfig(lambda_att=3.0, fk_mode="kinova")

    @jax.jit
    def plan_como_gjm(s0, ih, ah, st, R_ref, rng):
        ctx = wm_full.apply(p_full, ih[None], ah[None], method=wm_full.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        return como_gjm_action_single(wm_full, p_full, s0, ctx, gjm_cfg), st

    @jax.jit
    def plan_como_gjm_no_iccls(s0, ih, ah, st, R_ref, rng):
        ctx = wm_full.apply(p_full, ih[None], ah[None], method=wm_full.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        # Ablation: replace IC-CLS theta_base with fixed nominal prior!
        prior_tb = jnp.exp(p_full["params"]["log_theta_prior"])
        ctx_fixed = ctx._replace(theta_base=prior_tb)
        return como_gjm_action_single(wm_full, p_full, s0, ctx_fixed, gjm_cfg), st

    @jax.jit
    def plan_bb_mppi(s0, ih, ah, st, R_ref, rng):
        ctx = wm_bb.apply(p_bb, ih[None], ah[None], method=wm_bb.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        a, nst, _ = mppi_plan(
            wm_bb, p_bb, s0, ctx, st, R_ref, rng, mppi_cfg, policy_net=pi_net, policy_params=pi_params
        )
        return a, nst

    print("\n=== Step 3: Closed-Loop Kinova Gen3 Soft Capture Benchmark (20 episodes/task) ===")
    res_cl = {}
    for name, fn, cfg in [
        ("Kinova_BlackBox-MLP + MPPI", plan_bb_mppi, mppi_cfg),
        ("Kinova_CoMo-GJM w/o IC-CLS (Nominal Mass)", plan_como_gjm_no_iccls, None),
        ("Kinova_CoMo-WM (Full) + CoMo-GJM", plan_como_gjm, None),
        ("Kinova_GJM-RNS Oracle (Privileged)", "oracle", None),
    ]:
        print(f"\n--- {name} ---")
        res_cl[name] = {}
        for label, mode, is_ood in [
            ("static_float (ID)", "static_float", False),
            ("drift_spin (ID)", "drift_spin", False),
            ("poinsot_tumble (ID)", "poinsot_tumble", False),
            ("OOD-StrongCoupling", "poinsot_tumble", True),
        ]:
            m = eval_kinova_controller(fn, mode, n_episodes=20, is_ood_strong=is_ood, mppi_cfg=cfg)
            res_cl[name][label] = m
            print(
                f"  [{label:20s}] SR={m['sr_pct']:5.1f}% | NonEject={m['non_eject_pct']:5.1f}% | "
                f"MaxBaseAtt={m['max_base_att_deg']:5.2f} deg | MinDist={m['min_dist_m']:.3f} m | {m['plan_ms']:.2f} ms"
            )

    out_json = root / "runs" / "kinova_space_benchmark.json"
    out_json.write_text(json.dumps({"open_loop": res_ol, "closed_loop": res_cl}, indent=2))
    print(f"\nSaved Kinova Gen3 benchmark -> {out_json}")

    print("\n=== Step 4: Render HD 3D Kinova Gen3 Showcase Videos & Filmstrip ===")
    id_spec = {
        "bm_scale": 1.0,
        "tm_scale": 1.0,
        "q_arm0": KINOVA_Q_NOM + np.array([0.03, -0.04, 0.02, 0.03, -0.02, 0.02, 0.0]),
        "tg_qpos0": np.array([1.56, 0.12, 0.08, 0.985, 0.10, -0.10, 0.09]),
        "tg_v0": np.array([-0.015, -0.02, 0.01]),
        "tg_w0": np.array([0.16, -0.18, 0.15]),
    }
    id_spec["tg_qpos0"][3:7] /= np.linalg.norm(id_spec["tg_qpos0"][3:7])
    f_id, cap_id, ej_id = render_kinova_episode(
        "Kinova Gen3 | CoMo-WM + CoMo-GJM (3-Axis Poinsot Tumble)", (95, 230, 195), plan_como_gjm, id_spec, max_steps=150
    )
    print(f"Kinova ID Poinsot video -> cap={cap_id}, ej={ej_id}")
    write_mp4(f_id, media_dir / "kinova_poinsot_como_gjm.mp4", fps=25)

    ood_spec = {
        "bm_scale": 0.40,
        "tm_scale": 1.15,
        "q_arm0": KINOVA_Q_NOM + np.array([-0.03, 0.04, -0.02, 0.03, 0.02, -0.02, 0.01]),
        "tg_qpos0": np.array([1.54, -0.10, 0.09, 0.98, -0.12, 0.11, -0.10]),
        "tg_v0": np.array([-0.01, 0.02, -0.01]),
        "tg_w0": np.array([0.22, -0.24, 0.20]),
    }
    ood_spec["tg_qpos0"][3:7] /= np.linalg.norm(ood_spec["tg_qpos0"][3:7])
    f_bb, cap_bb, ej_bb = render_kinova_episode(
        "Kinova Gen3 | BlackBox-MLP (OOD 2.5x Light)", (255, 120, 110), plan_bb_mppi, ood_spec,
        mppi_cfg=mppi_cfg, width=600, height=420, max_steps=160
    )
    f_co, cap_co, ej_co = render_kinova_episode(
        "Kinova Gen3 | CoMo-WM + CoMo-GJM (OOD 2.5x)", (95, 230, 195), plan_como_gjm, ood_spec,
        width=600, height=420, max_steps=160
    )
    print(f"Kinova OOD-Strong video -> BlackBox cap={cap_bb}, ej={ej_bb} | CoMo-WM cap={cap_co}, ej={ej_co}")
    div = np.full((420, 4, 3), 240, dtype=np.uint8)
    write_mp4([np.concatenate([a, div, b], axis=1) for a, b in zip(f_bb, f_co)], media_dir / "kinova_ood_side_by_side.mp4", fps=25)

    key_steps = [0, 30, 60, 95, 145]
    fig, axes = plt.subplots(2, len(key_steps), figsize=(15.0, 5.4), dpi=180)
    for col, st in enumerate(key_steps):
        axes[0, col].imshow(f_bb[st])
        axes[0, col].set_title(f"t = {st * 0.04:.1f} s", fontsize=10, fontweight="bold")
        axes[0, col].axis("off")
        axes[1, col].imshow(f_co[st])
        axes[1, col].axis("off")
    axes[0, 0].text(-0.06, 0.5, "BlackBox-MLP\n+ MPPI", transform=axes[0, 0].transAxes,
                    rotation=90, va="center", ha="center", fontsize=10.5, fontweight="bold", color="#c0392b")
    axes[1, 0].text(-0.06, 0.5, "CoMo-WM (Ours)\n+ CoMo-GJM", transform=axes[1, 0].transAxes,
                    rotation=90, va="center", ha="center", fontsize=10.5, fontweight="bold", color="#16a085")
    fig.suptitle(
        "Official CAD Kinova Gen3 7-DoF Arm on 2.5× Lighter Free-Floating Satellite (3-Axis Poinsot Tumble)",
        fontsize=12.2, fontweight="bold", y=0.99
    )
    fig.tight_layout(rect=[0.02, 0.0, 1.0, 0.96])
    fig.savefig(media_dir / "kinova_filmstrip_ood.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Kinova filmstrip -> {media_dir / 'kinova_filmstrip_ood.png'}")


if __name__ == "__main__":
    main()
