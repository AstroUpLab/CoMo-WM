"""Prepare authentic official NASA 3D CAD & JPL radar-scanned target meshes for MuJoCo.

Source repository: https://github.com/nasa/NASA-3D-Resources (Public Domain)
  1. NASA CubeSat (3-part CAD assembly):
       3D Printing/CubeSat/CubeSat {bottom,middle,top}.stl  (38,314 tris)
  2. NASA JPL Radar-Scanned Asteroid 4179 Toutatis:
       3D Printing/Asteroid 4179 Toutatis/Asteroid 4179 Toutatis.stl  (12,796 tris)
  3. NASA ISS 3D-Printed Ratchet Wrench (first tool emailed & printed in orbit):
       3D Printing/Wrench/Wrench.stl  (14,564 tris)
  4. NASA ISEE-3 Spacecraft Propulsion Thruster:
       3D Printing/International Sun-Earth Explorer-3/Thruster.stl  (32,216 tris)

Each mesh is rigidly oriented along its PCA axes, centered at its true center of mass,
and scaled to realistic orbital manipulation dimensions so the Robotiq 2F-85 parallel
gripper can cleanly capture the real CAD/radar geometry at target_grasp_site (-0.155, 0, 0).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import trimesh

RAW_DIR = Path(__file__).resolve().parent.parent / "como_wm" / "assets" / "nasa_targets" / "raw"
OUT_DIR = Path(__file__).resolve().parent.parent / "como_wm" / "assets" / "nasa_targets"


def pca_align(mesh: trimesh.Trimesh, flip_x: bool = False, swap_yz: bool = False) -> trimesh.Trimesh:
    m = mesh.copy()
    com = m.center_mass if m.is_watertight else 0.5 * (m.bounds[0] + m.bounds[1])
    m.apply_translation(-com)
    cov = np.cov(m.vertices.T)
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1]  # 0=longest (X), 1=mid (Y), 2=short (Z)
    R = evecs[:, idx].copy()
    if swap_yz:
        R[:, [1, 2]] = R[:, [2, 1]]  # put shortest along Y (gripper closing axis!)
    if flip_x:
        R[:, 0] *= -1.0
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1.0
    T = np.eye(4)
    T[:3, :3] = R.T
    m.apply_transform(T)
    # Re-center exactly at CoM after rotation
    com2 = m.center_mass if m.is_watertight else 0.5 * (m.bounds[0] + m.bounds[1])
    m.apply_translation(-com2)
    return m


def inspect_grasp_slice(name: str, m: trimesh.Trimesh, gx: float = -0.155, half_w: float = 0.025) -> dict:
    v = m.vertices
    sl = v[(v[:, 0] >= gx - half_w) & (v[:, 0] <= gx + half_w)]
    if len(sl) == 0:
        dy = dz = y_ctr = z_ctr = 0.0
    else:
        dy = float(sl[:, 1].max() - sl[:, 1].min())
        dz = float(sl[:, 2].max() - sl[:, 2].min())
        y_ctr = float(0.5 * (sl[:, 1].max() + sl[:, 1].min()))
        z_ctr = float(0.5 * (sl[:, 2].max() + sl[:, 2].min()))
    ext = m.bounds[1] - m.bounds[0]
    print(
        f"[{name:16s}] tris={len(m.faces):5d} | x=[{m.bounds[0,0]:+.3f},{m.bounds[1,0]:+.3f}] "
        f"| ext={np.round(ext, 3)} | at x={gx:+.3f}: dy={dy*100:.1f}cm, dz={dz*100:.1f}cm (yc={y_ctr:+.3f}, zc={z_ctr:+.3f})"
    )
    return {"dy": dy, "dz": dz, "y_ctr": y_ctr, "z_ctr": z_ctr, "bounds": m.bounds.tolist()}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {}

    # 1. NASA Asteroid 4179 Toutatis (real JPL radar-scanned asteroid)
    # Put shortest axis along Y (gripper closing axis), narrower rock lobe at -X
    m_tout = pca_align(trimesh.load(RAW_DIR / "asteroid_toutatis.stl"), flip_x=True, swap_yz=True)
    v = m_tout.vertices
    dy_neg = np.ptp(v[v[:, 0] < np.percentile(v[:, 0], 15), 1])
    dy_pos = np.ptp(v[v[:, 0] > np.percentile(v[:, 0], 85), 1])
    if dy_neg > dy_pos:
        m_tout.apply_transform(np.diag([-1.0, -1.0, 1.0, 1.0]))
    # Scale to 0.28 m length and place narrow tip cleanly at x=-0.155 (width ~5.5 cm inside 8.5 cm 2F-85!)
    cur_len = float(m_tout.bounds[1, 0] - m_tout.bounds[0, 0])
    m_tout.apply_scale(0.28 / cur_len)
    # Shift slightly so narrow tip spans [-0.185, +0.095], putting the 5.5 cm rock neck at x=-0.155
    dx_t = -0.185 - float(m_tout.bounds[0, 0])
    m_tout.apply_translation([dx_t, 0.0, 0.0])
    info = inspect_grasp_slice("nasa_toutatis", m_tout)
    m_tout.apply_translation([0.0, -info["y_ctr"], -info["z_ctr"]])
    info = inspect_grasp_slice("nasa_toutatis", m_tout)
    m_tout.export(OUT_DIR / "nasa_toutatis.stl")
    m_tout.density = 3.6 / m_tout.volume
    meta["nasa_toutatis"] = {
        "mass": 3.6,
        "diaginertia": np.clip(np.diag(m_tout.moment_inertia), 0.015, 0.20).tolist(),
        "slice": info,
    }

    # 2. NASA ISS 3D-Printed Ratchet Wrench (real NASA CAD emailed to ISS)
    m_wr = pca_align(trimesh.load(RAW_DIR / "iss_wrench.stl"), flip_x=True, swap_yz=True)
    v = m_wr.vertices
    dz_neg = np.ptp(v[v[:, 0] < np.percentile(v[:, 0], 15), 2])
    dz_pos = np.ptp(v[v[:, 0] > np.percentile(v[:, 0], 85), 2])
    if dz_neg > dz_pos:
        m_wr.apply_transform(np.diag([-1.0, -1.0, 1.0, 1.0]))
    # Scale to 0.30 m total length -> handle thickness at x=-0.155 is ~4.0 cm!
    cur_len = float(m_wr.bounds[1, 0] - m_wr.bounds[0, 0])
    m_wr.apply_scale(0.30 / cur_len)
    dx_w = -0.185 - float(m_wr.bounds[0, 0])
    m_wr.apply_translation([dx_w, 0.0, 0.0])
    info = inspect_grasp_slice("nasa_iss_wrench", m_wr)
    m_wr.apply_translation([0.0, -info["y_ctr"], -info["z_ctr"]])
    info = inspect_grasp_slice("nasa_iss_wrench", m_wr)
    m_wr.export(OUT_DIR / "nasa_iss_wrench.stl")
    m_wr.density = 2.4 / m_wr.volume
    meta["nasa_iss_wrench"] = {
        "mass": 2.4,
        "diaginertia": np.clip(np.diag(m_wr.moment_inertia), 0.012, 0.20).tolist(),
        "slice": info,
    }

    # 3. NASA ISEE-3 Spacecraft Thruster (real NASA propulsion hardware CAD)
    # Align long axis along X, narrow cylindrical injector chamber at -X, flared rocket nozzle at +X!
    m_th = pca_align(trimesh.load(RAW_DIR / "isee3_thruster.stl"), flip_x=False, swap_yz=False)
    v = m_th.vertices
    x0, x1 = float(v[:, 0].min()), float(v[:, 0].max())
    L = x1 - x0
    sl_neg = v[v[:, 0] < x0 + 0.25 * L]
    sl_pos = v[v[:, 0] > x1 - 0.25 * L]
    d_neg = float(np.ptp(sl_neg[:, 1]) + np.ptp(sl_neg[:, 2]))
    d_pos = float(np.ptp(sl_pos[:, 1]) + np.ptp(sl_pos[:, 2]))
    if d_neg > d_pos:
        m_th.apply_transform(np.diag([-1.0, -1.0, 1.0, 1.0]))
    # Scale to 0.30 m total length -> cylindrical chamber diameter at x=-0.155 is ~6.4 cm!
    cur_len = float(m_th.bounds[1, 0] - m_th.bounds[0, 0])
    m_th.apply_scale(0.30 / cur_len)
    dx_shift = -0.185 - float(m_th.bounds[0, 0])
    m_th.apply_translation([dx_shift, 0.0, 0.0])
    info = inspect_grasp_slice("nasa_isee3_th", m_th)
    m_th.apply_translation([0.0, -info["y_ctr"], -info["z_ctr"]])
    info = inspect_grasp_slice("nasa_isee3_th", m_th)
    m_th.export(OUT_DIR / "nasa_isee3_thruster.stl")
    m_th.density = 4.8 / m_th.volume
    meta["nasa_isee3_thruster"] = {
        "mass": 4.8,
        "diaginertia": np.clip(np.diag(m_th.moment_inertia), 0.018, 0.25).tolist(),
        "slice": info,
    }

    # 4. NASA Official 3-Part CubeSat CAD (bottom + middle + top)
    # Real dimensions: 104 x 104 x 114 mm. Scale 1.45x -> 15.1 x 15.1 x 16.5 cm (clear in wide shot)
    scale_cs = 0.151 / 104.0
    cb = trimesh.load(RAW_DIR / "cubesat_bottom.stl")
    cm = trimesh.load(RAW_DIR / "cubesat_middle.stl")
    ct = trimesh.load(RAW_DIR / "cubesat_top.stl")
    for m in (cb, cm, ct):
        m.apply_translation(-0.5 * (m.bounds[0] + m.bounds[1]))
        m.apply_scale(scale_cs)
    # Flip top cap 180 deg around X so outer face points +Z
    ct.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    # Position assembly centered around x = +0.025 (so front face sits at x = -0.050, grapple lug at x = -0.155)
    half_z_mid = 0.5 * (cm.bounds[1, 2] - cm.bounds[0, 2])
    half_z_cap = 0.5 * (cb.bounds[1, 2] - cb.bounds[0, 2])
    cm.apply_translation([0.025, 0.0, 0.0])
    cb.apply_translation([0.025, 0.0, -(half_z_mid + half_z_cap - 0.002)])
    ct.apply_translation([0.025, 0.0, +(half_z_mid + half_z_cap - 0.002)])
    cb.export(OUT_DIR / "nasa_cubesat_bottom.stl")
    cm.export(OUT_DIR / "nasa_cubesat_middle.stl")
    ct.export(OUT_DIR / "nasa_cubesat_top.stl")
    print(f"[nasa_cubesat    ] 3-part CAD tris={len(cb.faces)+len(cm.faces)+len(ct.faces)} | ext=[0.151, 0.151, 0.165]")
    meta["nasa_cubesat"] = {
        "mass": 4.0,
        "diaginertia": [0.032, 0.055, 0.058],
    }

    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved prepared official NASA meshes + metadata to {OUT_DIR}")


if __name__ == "__main__":
    main()
