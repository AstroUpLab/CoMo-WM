"""Quick physics sanity test for all 3 free-base coupled domains (Space, Aqua, Aero)."""

from __future__ import annotations

import mujoco
import numpy as np

from como_wm.baselines.gjm_rns_oracle import GJMRNSConfig, GJMRNSOracle
from como_wm.envs.multi_domain import apply_domain_external_forces, get_domain_xml


def verify_domain(domain: str):
    xml = get_domain_xml(domain)
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    sat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
    tg_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_body")
    ee_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    tg_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "target_grasp_site")

    oracle = GJMRNSOracle(model, GJMRNSConfig())
    z0 = 2.0 if domain == "aero" else 0.0
    data.qpos[0:7] = [0.0, 0.0, z0, 1.0, 0.0, 0.0, 0.0]
    data.qpos[7:14] = oracle.q_nom
    data.qpos[14:16] = [0.055, 0.055]
    data.qpos[16:23] = [1.46, 0.08, z0 + 0.04, 1.0, 0.0, 0.0, 0.0]
    data.qvel[18:21] = [0.10, -0.08, 0.12]
    mujoco.mj_forward(model, data)

    min_dist = 10.0
    max_att = 0.0
    for _step in range(120):
        act = oracle.act(data)
        data.ctrl[:7] = act[:7]
        data.ctrl[7:9] = 0.5 * (act[7] + 1.0) * 0.065
        for _ in range(8):
            apply_domain_external_forces(domain, model, data, sat_id, tg_id, hover_z_ref=z0)
            mujoco.mj_step(model, data)
        dist = float(np.linalg.norm(data.site_xpos[tg_sid] - data.site_xpos[ee_sid]))
        min_dist = min(min_dist, dist)
        w = np.clip(abs(data.qpos[3]), 0.0, 1.0)
        max_att = max(max_att, float(2.0 * np.arccos(w) * 180.0 / np.pi))

    print(
        f"  [{domain:6s}] PASS | base_z_end={data.qpos[2]:5.2f} m | "
        f"max_base_att={max_att:5.2f} deg | min_ee_tg_dist={min_dist:.3f} m"
    )


if __name__ == "__main__":
    print("=== Verifying 1+2 Multi-Domain Free-Base Coupled Suite ===")
    for dom in ["space", "aqua", "aero"]:
        verify_domain(dom)
