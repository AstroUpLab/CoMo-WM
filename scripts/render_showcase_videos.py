"""Render high-resolution 3D MuJoCo showcase videos (MP4) and keyframe filmstrips (PNG).

Generates:
  1. media/space_poinsot_como_gjm.mp4      : 3-axis Poinsot tumbling soft capture by CoMo-WM (Full) + CoMo-GJM
  2. media/ood_strong_side_by_side.mp4     : Side-by-side OOD-StrongCoupling (2.5x lighter base):
                                             BlackBox-MLP+MPPI (Left) vs CoMo-WM (Full)+CoMo-GJM (Right)
  3. media/filmstrip_ood_capture.png       : 5-frame publication filmstrip of the side-by-side OOD comparison
  4. media/three_domains_gallery.png       : 3D visual gallery of SpaceCapture, AquaGrasp, and AeroGrasp
"""

from __future__ import annotations

import os
import subprocess
from collections import deque
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from como_wm.envs.multi_domain import get_domain_xml
from como_wm.envs.space_capture import ASSET_PATH, SpaceCaptureConfig
from como_wm.models.como_wm import CoMoWorldModel, extract_se3_invariant_features
from como_wm.planning.como_gjm import CoMoGJMConfig, como_gjm_action_single
from como_wm.planning.mppi import MPPIConfig, mppi_init, mppi_plan
from como_wm.planning.policy_prior import load_policy_prior
from scripts.eval_closedloop_mppi import _mj_to_structured, load_checkpoint


def make_camera(lookat=(0.68, 0.0, 0.0), distance=2.65, azimuth=132.0, elevation=-22.0) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def _load_font(size: int):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def add_hud(
    frame: np.ndarray,
    title: str,
    title_color: tuple[int, int, int],
    t_sec: float,
    dist_cm: float,
    att_deg: float,
    f_left: float,
    f_right: float,
    status: str,
    status_color: tuple[int, int, int],
) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    H, W = frame.shape[:2]

    # Top banner
    draw.rectangle([(0, 0), (W, 42)], fill=(12, 18, 28, 205))
    f_title = _load_font(15)
    f_sub = _load_font(13)
    draw.text((12, 11), title, fill=title_color, font=f_title)
    draw.text((W - 88, 13), f"t = {t_sec:4.2f} s", fill=(230, 236, 245, 255), font=f_sub)

    # Bottom telemetry bar
    draw.rectangle([(0, H - 38), (W, H)], fill=(12, 18, 28, 205))
    telem = f"Dist: {dist_cm:5.1f} cm   |   Base Recoil: {att_deg:4.1f}°   |   Touch L/R: {f_left:3.1f}/{f_right:3.1f} N"
    draw.text((12, H - 27), telem, fill=(225, 232, 240, 255), font=f_sub)

    # Status pill
    pill_w = 128
    draw.rounded_rectangle([(W - pill_w - 10, H - 33), (W - 10, H - 6)], radius=6, fill=status_color + (235,))
    draw.text((W - pill_w + 4, H - 27), status, fill=(255, 255, 255, 255), font=f_sub)
    return np.asarray(img)


def write_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 25):
    H, W = frames[0].shape[:2]
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-preset",
        "medium",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()
    assert proc.returncode == 0, f"ffmpeg failed for {out_path}"
    print(f"Saved video -> {out_path} ({len(frames)} frames, {out_path.stat().st_size / 1024:.1f} KB)")


def run_and_render_episode(
    controller_name: str,
    title_color: tuple[int, int, int],
    plan_step_fn,
    init_spec: dict,
    mppi_cfg: MPPIConfig | None = None,
    width: int = 640,
    height: int = 440,
    max_steps: int = 160,
):
    env_cfg = SpaceCaptureConfig(task_mode="poinsot_tumble")
    mj_m = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
    sat_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
    tg_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "target_body")
    ee_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    tg_sid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SITE, "target_grasp_site")
    lt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "left_touch")])
    rt_adr = int(mj_m.sensor_adr[mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_SENSOR, "right_touch")])

    mj_m.body_mass[sat_id] *= init_spec["bm_scale"]
    mj_m.body_inertia[sat_id] *= init_spec["bm_scale"]
    mj_m.body_mass[tg_id] *= init_spec["tm_scale"]
    mj_m.body_inertia[tg_id] *= init_spec["tm_scale"]

    data = mujoco.MjData(mj_m)
    data.qpos[0:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    data.qpos[7:14] = init_spec["q_arm0"]
    data.qpos[14:16] = [0.055, 0.055]
    data.qpos[16:23] = init_spec["tg_qpos0"]
    data.qvel[15:18] = init_spec["tg_v0"]
    data.qvel[18:21] = init_spec["tg_w0"]
    mujoco.mj_forward(mj_m, data)

    R_b_ref = jnp.eye(3, dtype=jnp.float32)
    s_cur = _mj_to_structured(data)
    inv0 = np.asarray(extract_se3_invariant_features(s_cur))
    inv_buf = deque([inv0] * 16, maxlen=16)
    act_buf = deque([np.zeros(8, dtype=np.float32)] * 16, maxlen=16)
    mppi_st = mppi_init(mppi_cfg) if mppi_cfg is not None else None
    rng_jax = jax.random.PRNGKey(42)

    renderer = mujoco.Renderer(mj_m, height=height, width=width)
    cam = make_camera(lookat=(0.68, 0.0, 0.0), distance=2.55, azimuth=134.0, elevation=-22.0)

    frames = []
    had_contact, hold, captured, ejected = False, 0, False, False

    for step in range(max_steps):
        t_sec = step * 0.04
        dist_m = float(np.linalg.norm(data.site_xpos[tg_sid] - data.site_xpos[ee_sid]))
        att_deg = float(2.0 * np.arccos(np.clip(abs(data.qpos[3]), 0.0, 1.0)) * 180.0 / np.pi)
        f_l = float(data.sensordata[lt_adr])
        f_r = float(data.sensordata[rt_adr])

        if captured:
            status, scol = "CAPTURED!", (22, 160, 133)
        elif ejected:
            status, scol = "EJECTED!", (192, 57, 43)
        elif hold > 0:
            status, scol = f"HOLDING ({hold}/10)", (41, 128, 185)
        else:
            status, scol = "APPROACHING", (90, 105, 125)

        renderer.update_scene(data, camera=cam)
        rgb = renderer.render()
        frames.append(add_hud(rgb, controller_name, title_color, t_sec, dist_m * 100.0, att_deg, f_l, f_r, status, scol))

        inv_hist = jnp.asarray(np.stack(inv_buf, axis=0))
        act_hist = jnp.asarray(np.stack(act_buf, axis=0))
        rng_jax, k_plan = jax.random.split(rng_jax)
        act_jax, mppi_st = plan_step_fn(s_cur, inv_hist, act_hist, mppi_st, R_b_ref, k_plan)
        act = np.asarray(act_jax)

        data.ctrl[:7] = act[:7]
        data.ctrl[7:9] = 0.5 * (act[7] + 1.0) * 0.065
        for _ in range(env_cfg.n_substeps):
            mujoco.mj_step(mj_m, data)
            if float(data.sensordata[lt_adr] + data.sensordata[rt_adr]) > 0.2:
                had_contact = True
        mujoco.mj_fwdPosition(mj_m, data)
        mujoco.mj_fwdVelocity(mj_m, data)

        s_cur = _mj_to_structured(data)
        inv_buf.append(np.asarray(extract_se3_invariant_features(s_cur)))
        act_buf.append(act.astype(np.float32))

        dist_new = float(np.linalg.norm(data.site_xpos[tg_sid] - data.site_xpos[ee_sid]))
        v_ee_6, v_tg_6 = np.zeros(6), np.zeros(6)
        mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, ee_sid, v_ee_6, 0)
        mujoco.mj_objectVelocity(mj_m, data, mujoco.mjtObj.mjOBJ_SITE, tg_sid, v_tg_6, 0)
        rel_vel = float(np.linalg.norm(v_tg_6[3:6] - v_ee_6[3:6]))
        both_f = (data.sensordata[lt_adr] > 0.1) and (data.sensordata[rt_adr] > 0.1)
        closed = (data.qpos[14] < 0.025) and (data.qpos[15] < 0.025)
        inst_cap = (dist_new < env_cfg.capture_pos_tol) and (rel_vel < env_cfg.capture_vel_tol) and both_f and closed
        hold = hold + 1 if inst_cap else 0
        if hold >= 10:
            captured = True
        if had_contact and (dist_new > env_cfg.ejection_dist_tol) and not inst_cap:
            ejected = True

    renderer.close()
    return frames, captured, ejected


def render_three_domains_gallery(out_path: Path):
    domains = [
        ("space", "1. SpaceCapture-MJX\n(Zero-G, Exact Conservation)", (0.68, 0.0, 0.0), 2.55),
        ("aqua", "2. AquaGrasp\n(ROV + Quadratic Hydro Drag)", (0.68, 0.0, 0.0), 2.55),
        ("aero", "3. AeroGrasp\n(9.81 m/s² Gravity UAV)", (0.68, 0.0, 2.0), 2.65),
    ]
    q_nom = np.array([0.0, -1.05, 0.0, 2.05, 0.0, -1.00, 0.0], dtype=np.float64)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=200)
    for ax, (dom, title, lookat, dist) in zip(axes, domains):
        m = mujoco.MjModel.from_xml_path(str(get_domain_xml(dom)))
        m.vis.headlight.diffuse[:] = [0.85, 0.85, 0.90]
        m.vis.headlight.ambient[:] = [0.35, 0.35, 0.40]
        if dom == "aqua":
            m.vis.rgba.haze[:] = [0.04, 0.16, 0.28, 1.0]
        elif dom == "aero":
            m.vis.rgba.haze[:] = [0.16, 0.22, 0.30, 1.0]
        d = mujoco.MjData(m)
        z0 = 2.0 if dom == "aero" else 0.0
        d.qpos[0:7] = [0.0, 0.0, z0, 1.0, 0.0, 0.0, 0.0]
        d.qpos[7:14] = q_nom
        d.qpos[14:16] = [0.055, 0.055]
        d.qpos[16:23] = [1.46, 0.06, z0 + 0.05, 0.98, 0.12, -0.14, 0.08]
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, height=440, width=600)
        r.update_scene(d, camera=make_camera(lookat=lookat, distance=dist, azimuth=135.0, elevation=-22.0))
        img = r.render()
        r.close()
        ax.imshow(img)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.axis("off")
    fig.tight_layout(pad=0.6)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 3-domain gallery -> {out_path}")


def main():
    root = Path(__file__).resolve().parent.parent
    media_dir = root / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = root / "checkpoints"

    # 1. Three-domain 3D visual gallery
    render_three_domains_gallery(media_dir / "three_domains_gallery.png")

    # Load models
    wm_full = CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True)
    p_full = load_checkpoint(wm_full, ckpt_dir / "como-wm_ours_ic-cls.msgpack")
    wm_bb = CoMoWorldModel(use_momentum_structure=False, use_impulse_gate=False, use_context=True, use_ic_cls=False)
    p_bb = load_checkpoint(wm_bb, ckpt_dir / "blackbox-mlp_se3.msgpack")
    pi_net, pi_params = load_policy_prior(ckpt_dir / "policy_prior.msgpack")

    gjm_cfg = CoMoGJMConfig()
    mppi_cfg = MPPIConfig(lambda_att=3.0)

    @jax.jit
    def plan_como_gjm(s0, ih, ah, st, R_ref, rng):
        ctx = wm_full.apply(p_full, ih[None], ah[None], method=wm_full.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        return como_gjm_action_single(wm_full, p_full, s0, ctx, gjm_cfg), st

    @jax.jit
    def plan_bb_mppi(s0, ih, ah, st, R_ref, rng):
        ctx = wm_bb.apply(p_bb, ih[None], ah[None], method=wm_bb.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        a, nst, _ = mppi_plan(
            wm_bb, p_bb, s0, ctx, st, R_ref, rng, mppi_cfg, policy_net=pi_net, policy_params=pi_params
        )
        return a, nst

    q_nom = np.array([0.0, -1.05, 0.0, 2.05, 0.0, -1.00, 0.0], dtype=np.float64)

    # 2. Video 1: ID PoinsotTumble clean soft capture (CoMo-WM Full + CoMo-GJM)
    id_spec = {
        "bm_scale": 1.0,
        "tm_scale": 1.0,
        "q_arm0": q_nom + np.array([0.03, -0.04, 0.02, 0.03, -0.02, 0.02, 0.0]),
        "tg_qpos0": np.array([1.48, 0.12, 0.08, 0.985, 0.10, -0.10, 0.09]),
        "tg_v0": np.array([-0.015, -0.02, 0.01]),
        "tg_w0": np.array([0.16, -0.18, 0.15]),
    }
    id_spec["tg_qpos0"][3:7] /= np.linalg.norm(id_spec["tg_qpos0"][3:7])
    frames_id, cap_id, ej_id = run_and_render_episode(
        "CoMo-WM (Full) + CoMo-GJM  |  3-Axis Poinsot Tumble",
        (100, 230, 195),
        plan_como_gjm,
        id_spec,
        max_steps=150,
    )
    print(f"ID Poinsot video -> captured={cap_id}, ejected={ej_id}")
    write_mp4(frames_id, media_dir / "space_poinsot_como_gjm.mp4", fps=25)

    # 3. Video 2: Side-by-Side OOD-StrongCoupling (bm_scale=0.40 -> 2.5x lighter satellite!)
    ood_spec = {
        "bm_scale": 0.40,
        "tm_scale": 1.15,
        "q_arm0": q_nom + np.array([-0.03, 0.04, -0.02, 0.03, 0.02, -0.02, 0.01]),
        "tg_qpos0": np.array([1.46, -0.10, 0.09, 0.98, -0.12, 0.11, -0.10]),
        "tg_v0": np.array([-0.01, 0.02, -0.01]),
        "tg_w0": np.array([0.22, -0.24, 0.20]),
    }
    ood_spec["tg_qpos0"][3:7] /= np.linalg.norm(ood_spec["tg_qpos0"][3:7])

    frames_bb, cap_bb, ej_bb = run_and_render_episode(
        "BlackBox-MLP + MPPI (OOD 2.5x Light Base)",
        (255, 120, 110),
        plan_bb_mppi,
        ood_spec,
        mppi_cfg=mppi_cfg,
        width=600,
        height=420,
        max_steps=160,
    )
    frames_co, cap_co, ej_co = run_and_render_episode(
        "CoMo-WM + CoMo-GJM (Ours, OOD 2.5x Light Base)",
        (95, 225, 195),
        plan_como_gjm,
        ood_spec,
        width=600,
        height=420,
        max_steps=160,
    )
    print(f"OOD-Strong (2.5x light): BlackBox cap={cap_bb}, ej={ej_bb} | CoMo-WM cap={cap_co}, ej={ej_co}")

    # Stitch side-by-side with a crisp 4px white divider
    divider = np.full((420, 4, 3), 240, dtype=np.uint8)
    sbs_frames = [np.concatenate([fb, divider, fc], axis=1) for fb, fc in zip(frames_bb, frames_co)]
    write_mp4(sbs_frames, media_dir / "ood_strong_side_by_side.mp4", fps=25)

    # 4. Save 5-frame publication filmstrip PNG (top row = BlackBox-MLP, bottom row = CoMo-WM Ours)
    key_steps = [0, 30, 60, 95, 145]
    fig, axes = plt.subplots(2, len(key_steps), figsize=(15.0, 5.4), dpi=180)
    for col, st in enumerate(key_steps):
        axes[0, col].imshow(frames_bb[st])
        axes[0, col].set_title(f"t = {st * 0.04:.1f} s", fontsize=10, fontweight="bold")
        axes[0, col].axis("off")
        axes[1, col].imshow(frames_co[st])
        axes[1, col].axis("off")
    axes[0, 0].text(
        -0.06, 0.5, "BlackBox-MLP\n+ MPPI", transform=axes[0, 0].transAxes,
        rotation=90, va="center", ha="center", fontsize=10.5, fontweight="bold", color="#c0392b"
    )
    axes[1, 0].text(
        -0.06, 0.5, "CoMo-WM (Ours)\n+ CoMo-GJM", transform=axes[1, 0].transAxes,
        rotation=90, va="center", ha="center", fontsize=10.5, fontweight="bold", color="#16a085"
    )
    fig.suptitle(
        "OOD-StrongCoupling (2.5× Lighter Satellite + 3-Axis Poinsot Tumble): Side-by-Side Rollout Keyframes",
        fontsize=12.5, fontweight="bold", y=0.99
    )
    fig.tight_layout(rect=[0.02, 0.0, 1.0, 0.96])
    film_path = media_dir / "filmstrip_ood_capture.png"
    fig.savefig(film_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 5-frame filmstrip -> {film_path}")


if __name__ == "__main__":
    main()
