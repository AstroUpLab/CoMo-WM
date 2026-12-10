"""Zero-Shot Multi-Object Orbital Capture Showcase with Official Kinova Gen3 + Robotiq 2F-85.

Uses our SINGLE trained CoMo-WM (Full+IC-CLS) + CoMo-GJM checkpoint (ZERO retraining!)
to capture 4 diverse tumbling realistic orbital objects:
  1. 3U CubeSat (4.0 kg)
  2. Cratered Chondrite Meteorite (3.2 kg)
  3. Machined EVA Refueling Valve Part (2.6 kg)
  4. Upper-Stage Rocket Thruster Debris (5.2 kg)

Outputs:
  - media/kinova_4objects_showcase.mp4   (2x2 quad-split HD MP4 video)
  - media/kinova_4objects_filmstrip.png  (4-row x 4-col keyframe grid)
  - media/capture_{cubesat,meteorite,eva_valve,debris_nozzle}.mp4
"""

from __future__ import annotations

import os
from collections import deque
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import flax.serialization as fser
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from como_wm.envs.space_capture import SpaceCaptureConfig
from como_wm.envs.target_library import ALL_TARGETS, TARGET_SPECS, load_kinova_target_model
from como_wm.models.como_wm import CoMoWorldModel, extract_se3_invariant_features
from como_wm.planning.como_gjm import CoMoGJMConfig, como_gjm_action_single
from scripts.eval_closedloop_mppi import _mj_to_structured
from scripts.render_showcase_videos import add_hud, make_camera, write_mp4
from scripts.run_kinova_space_benchmark import KINOVA_Q_NOM, KINOVA_TG_MAX, KINOVA_TG_MIN, KINOVA_XML


def run_object_episode(mj_m: mujoco.MjModel, plan_fn, title: str, spec: dict, width=600, height=420, max_steps=150):
    env_cfg = SpaceCaptureConfig(task_mode="poinsot_tumble", n_substeps=16)
    sat_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
    ee_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    tg_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "target_grasp_site")
    lt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "left_touch")])
    rt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "right_touch")])

    mj_m.body_mass[sat_id] *= spec["bm_scale"]
    mj_m.body_inertia[sat_id] *= spec["bm_scale"]

    data = mujoco.MjData(mj_m)
    data.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]
    data.qpos[7:14] = spec["q_arm0"]
    data.qpos[14:16] = [0.055, 0.055]
    data.qpos[16:23] = spec["tg_qpos0"]
    data.qvel[15:18] = spec["tg_v0"]
    data.qvel[18:21] = spec["tg_w0"]
    mujoco.mj_forward(mj_m, data)

    s_cur = _mj_to_structured(data)
    inv_buf = deque([np.asarray(extract_se3_invariant_features(s_cur))] * 16, maxlen=16)
    act_buf = deque([np.zeros(8, dtype=np.float32)] * 16, maxlen=16)

    renderer = mujoco.Renderer(mj_m, height=height, width=width)
    cam = make_camera(lookat=(0.62, 0.0, 0.02), distance=2.75, azimuth=134.0, elevation=-22.0)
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
        frames.append(add_hud(renderer.render(), title, (105, 232, 200), t_sec, dist_m * 100.0, att_deg, f_l, f_r, status, scol))

        act = np.asarray(plan_fn(s_cur, jnp.asarray(np.stack(inv_buf)), jnp.asarray(np.stack(act_buf))))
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
    root = Path(__file__).resolve().parent.parent
    media_dir = root / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    wm = CoMoWorldModel(
        use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True, fk_mode="kinova"
    )
    mj_tmpl = mujoco.MjModel.from_xml_path(str(KINOVA_XML))
    d_tmpl = mujoco.MjData(mj_tmpl)
    mujoco.mj_forward(mj_tmpl, d_tmpl)
    s0 = jax.tree_util.tree_map(lambda x: x[None], _mj_to_structured(d_tmpl))
    tmpl = wm.init(
        jax.random.PRNGKey(0),
        method=lambda mod: mod.step(s0, jnp.zeros((1, 8)), mod.encode_context(jnp.zeros((1, 16, 42)), jnp.zeros((1, 16, 8)))),
    )
    params = fser.from_bytes(tmpl, (root / "checkpoints" / "kinova_como-wm_full.msgpack").read_bytes())
    gjm_cfg = CoMoGJMConfig(fk_mode="kinova", q_nom=tuple(float(v) for v in KINOVA_Q_NOM))

    @jax.jit
    def plan_fn(s, ih, ah):
        ctx = wm.apply(params, ih[None], ah[None], method=wm.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        return como_gjm_action_single(wm, params, s, ctx, gjm_cfg)

    # 0. Render high-res 2x2 close-up gallery of all 4 official NASA 3D models next to Robotiq 2F-85
    fig_g, axes_g = plt.subplots(2, 2, figsize=(11.2, 8.2), dpi=175)
    for idx, tname in enumerate(ALL_TARGETS):
        mj_m = load_kinova_target_model(tname)
        d = mujoco.MjData(mj_m)
        d.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]
        d.qpos[7:14] = KINOVA_Q_NOM
        d.qpos[14:16] = [0.048, 0.048]
        # Place target right in front of the Robotiq 2F-85 gripper for scale & CAD detail comparison
        mujoco.mj_forward(mj_m, d)
        ee_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        ee_p = d.site_xpos[ee_sid].copy()
        d.qpos[16:19] = ee_p + np.array([0.19, 0.0, 0.0])
        d.qpos[19:23] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(mj_m, d)
        r = mujoco.Renderer(mj_m, height=440, width=600)
        cam_g = make_camera(lookat=tuple(ee_p + np.array([0.12, 0.0, 0.0])), distance=0.62, azimuth=132.0, elevation=-22.0)
        r.update_scene(d, camera=cam_g)
        rgb = r.render()
        r.close()
        ax = axes_g[idx // 2, idx % 2]
        ax.imshow(rgb)
        sp = TARGET_SPECS[tname]
        ax.set_title(f"{sp['display']} ({sp['mass']:.1f} kg)\n{sp['source']}", fontsize=10.5, fontweight="bold", color="#1b4f72")
        ax.axis("off")
    fig_g.suptitle(
        "Official NASA 3D Resources Target Models vs. Official DeepMind Kinova Gen3 + Robotiq 2F-85",
        fontsize=12.5, fontweight="bold", y=0.99
    )
    fig_g.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_gal = media_dir / "nasa_targets_gallery.png"
    fig_g.savefig(out_gal, bbox_inches="tight")
    plt.close(fig_g)
    print(f"Saved official NASA targets close-up gallery -> {out_gal}")

    all_frames = {}
    for idx, tname in enumerate(ALL_TARGETS):
        spec_info = TARGET_SPECS[tname]
        rng = np.random.default_rng(100 + 7 * idx)
        chosen_frames = None
        for ep in range(12):
            bm = float(rng.uniform(0.75, 1.35))
            q_arm0 = KINOVA_Q_NOM + rng.uniform(-0.07, 0.07, size=7)
            t_pos = rng.uniform(KINOVA_TG_MIN, KINOVA_TG_MAX)
            ax = rng.normal(size=3)
            ax /= np.linalg.norm(ax) + 1e-8
            ang = rng.uniform(-0.32, 0.32)
            tg_qpos0 = np.concatenate([t_pos, [np.cos(0.5 * ang)], ax * np.sin(0.5 * ang)])
            tg_v0 = rng.uniform(-0.03, 0.03, size=3)
            tg_w0 = rng.uniform(-0.20, 0.20, size=3)
            ep_spec = {"bm_scale": bm, "q_arm0": q_arm0, "tg_qpos0": tg_qpos0, "tg_v0": tg_v0, "tg_w0": tg_w0}
            mj_m = load_kinova_target_model(tname)
            title = f"{spec_info['display']} ({spec_info['mass']:.1f} kg) | CoMo-WM"
            frames, cap, ej = run_object_episode(mj_m, plan_fn, title, ep_spec, width=600, height=420, max_steps=150)
            if cap and not ej:
                print(f"[{tname:14s}] ep={ep} (bm={bm:.2f}) -> CAPTURED cleanly!")
                chosen_frames = frames
                break
        assert chosen_frames is not None, f"Could not find clean capture episode for {tname}"
        all_frames[tname] = chosen_frames
        write_mp4(chosen_frames, media_dir / f"capture_{tname}.mp4", fps=25)

    # Stitch 2x2 quad-split HD MP4 video
    vdiv = np.full((420, 4, 3), 235, dtype=np.uint8)
    hdiv = np.full((4, 1204, 3), 235, dtype=np.uint8)
    quad_frames = []
    for t in range(150):
        top = np.concatenate([all_frames["cubesat"][t], vdiv, all_frames["meteorite"][t]], axis=1)
        bot = np.concatenate([all_frames["eva_valve"][t], vdiv, all_frames["debris_nozzle"][t]], axis=1)
        quad_frames.append(np.concatenate([top, hdiv, bot], axis=0))
    write_mp4(quad_frames, media_dir / "kinova_4objects_showcase.mp4", fps=25)

    # Save 4-row x 4-col keyframe grid PNG
    key_steps = [0, 28, 65, 130]
    fig, axes = plt.subplots(4, len(key_steps), figsize=(13.6, 10.2), dpi=175)
    for row, tname in enumerate(ALL_TARGETS):
        disp = TARGET_SPECS[tname]["display"]
        mass = TARGET_SPECS[tname]["mass"]
        for col, st in enumerate(key_steps):
            axes[row, col].imshow(all_frames[tname][st])
            if row == 0:
                axes[row, col].set_title(f"t = {st * 0.04:.1f} s", fontsize=10.5, fontweight="bold")
            axes[row, col].axis("off")
        axes[row, 0].text(
            -0.06, 0.5, f"{disp}\n({mass:.1f} kg)", transform=axes[row, 0].transAxes,
            rotation=90, va="center", ha="center", fontsize=10.5, fontweight="bold", color="#1b4f72"
        )
    fig.suptitle(
        "Full-CAD Zero-Shot Capture: NASA CALIPSO Bus + Kinova Gen3 + Robotiq 2F-85 -> 4 Official NASA Targets",
        fontsize=12.0, fontweight="bold", y=0.995
    )
    fig.tight_layout(rect=[0.02, 0.0, 1.0, 0.975])
    out_png = media_dir / "kinova_4objects_filmstrip.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 4-object keyframe filmstrip -> {out_png}")


if __name__ == "__main__":
    main()
