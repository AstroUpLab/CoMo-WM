"""Unified 1+2 Multi-Domain Free-Base Coupled Manipulation Suite (SpaceCapture, AquaGrasp, AeroGrasp).

Provides domain-specific external physics forces (0 in SpaceCapture, quadratic hydrodynamic drag +
gentle current in AquaGrasp, underactuated hover lift + weak roll/pitch PD in AeroGrasp) under a
single unified MuJoCo step interface for apples-to-apples multi-domain ICML benchmarking.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import mujoco
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
DomainName = Literal["space", "aqua", "aero"]


def get_domain_xml(domain: DomainName) -> Path:
    mapping = {
        "space": ASSETS_DIR / "space_capture.xml",
        "aqua": ASSETS_DIR / "aqua_grasp.xml",
        "aero": ASSETS_DIR / "aero_grasp.xml",
    }
    return mapping[domain]


def apply_domain_external_forces(
    domain: DomainName,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sat_id: int,
    tg_id: int,
    hover_z_ref: float = 2.0,
) -> None:
    """Apply domain-specific non-conservative external wrenches to `data.xfrc_applied`.

    - space: strictly zero (exact momentum conservation!)
    - aqua: quadratic hydrodynamic drag on ROV base and drifting target (-c_lin |v| v, -c_ang |w| w)
    - aero: underactuated vertical hover thrust + gentle roll/pitch attitude restoring torque on UAV
            (gravity compensation on base + hovering target drone; arm reaction still induces strong pitch/roll!)
    """
    data.xfrc_applied[:] = 0.0
    if domain == "space":
        return

    if domain == "aqua":
        # Quadratic hydrodynamic drag in world frame on ROV base & submerged target
        v_b = data.qvel[0:3]
        R_b = data.xmat[sat_id].reshape(3, 3)
        w_b_w = R_b @ data.qvel[3:6]
        f_drag_b = -8.0 * np.linalg.norm(v_b) * v_b - 1.5 * v_b
        t_drag_b = -1.8 * np.linalg.norm(w_b_w) * w_b_w - 0.5 * w_b_w
        data.xfrc_applied[sat_id, :3] = f_drag_b
        data.xfrc_applied[sat_id, 3:6] = t_drag_b

        v_o = data.qvel[15:18]
        R_o = data.xmat[tg_id].reshape(3, 3)
        w_o_w = R_o @ data.qvel[18:21]
        data.xfrc_applied[tg_id, :3] = -2.0 * np.linalg.norm(v_o) * v_o - 0.35 * v_o
        data.xfrc_applied[tg_id, 3:6] = -0.25 * np.linalg.norm(w_o_w) * w_o_w - 0.08 * w_o_w
        return

    if domain == "aero":
        # Total agent mass (base + 7-DoF arm + fingers) for hover feedforward
        agent_mass = float(
            sum(model.body_mass[b] for b in range(1, model.nbody) if model.body_rootid[b] == sat_id)
        )
        z_err = hover_z_ref - data.qpos[2]
        vz = data.qvel[2]
        thrust_z = np.clip(agent_mass * 9.81 + 240.0 * z_err - 60.0 * vz, 0.0, 2.5 * agent_mass * 9.81)

        # Thrust directed along UAV body +Z axis (underactuated! Tilting couples into horizontal drift)
        R_b = data.xmat[sat_id].reshape(3, 3)
        z_axis_w = R_b[:, 2]
        f_uav = thrust_z * z_axis_w - 4.0 * data.qvel[0:3]

        # Heavy-lift hexacopter attitude PD + static arm-weight CoM trim feedforward
        # (prevents nose-down flip under 8.3kg cantilevered arm while preserving dynamic pitch/roll coupling)
        tilt_err = np.cross(z_axis_w, np.array([0.0, 0.0, 1.0]))
        w_b_w = R_b @ data.qvel[3:6]
        # Compute static CoM moment offset from base origin to counteract cantilevered arm weight
        com_offset = data.subtree_com[sat_id] - data.xpos[sat_id]
        t_trim = -np.cross(com_offset, np.array([0.0, 0.0, -agent_mass * 9.81]))
        t_uav = np.clip(t_trim + 140.0 * tilt_err - 28.0 * w_b_w, -140.0, 140.0)
        f_uav = np.clip(f_uav, -600.0, 600.0)
        data.xfrc_applied[sat_id, :3] = f_uav
        data.xfrc_applied[sat_id, 3:6] = t_uav

        # Hovering target drone gravity compensation + gentle vertical damping
        tg_mass = float(model.body_mass[tg_id])
        tz_err = hover_z_ref - data.qpos[18]
        data.xfrc_applied[tg_id, 2] = np.clip(tg_mass * 9.81 + 30.0 * tz_err - 10.0 * data.qvel[17], -120.0, 180.0)
        data.xfrc_applied[tg_id, :2] = np.clip(-0.3 * data.qvel[15:17], -30.0, 30.0)
        return
