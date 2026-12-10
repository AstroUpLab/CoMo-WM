"""ICML Strong-Accept Open-Loop & Ablation Suite:
  1. Exact model parameter counts (for Appendix B reproducibility).
  2. Exp A: 3-seed Deep Lagrangian Network baseline (DeLaN-SE3) on SpaceCapture -> updates multiseed_benchmark.json.
  3. Exp B: 3-seed Stage-1-Only ablation (unsupervised momentum ID without Stage-2 hybrid WM rollout)
            measuring open-loop accuracy and OOD 2.5x-lighter cos(C_bm_hat, C_bm*).
  4. Exp D: 3-seed AquaGrasp & AeroGrasp with BlackBox-MLP, SoftPhysics-MLP, and CoMo-WM (d_ext)
            -> updates multidomain_benchmark.json with 3-seed mean +/- std.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import serialization

from como_wm.models.como_wm import CoMoWorldModel, StructuredState, extract_se3_invariant_features
from como_wm.models.delan_baseline import DeLaNWorldModel
from scripts.run_extra_multiseed import recompute_summary
from scripts.train_openloop_wm import load_npz_split, train_variant


def count_model_params(model) -> int:
    dummy_s = StructuredState(
        p_b=jnp.zeros((2, 3)),
        R_b=jnp.broadcast_to(jnp.eye(3), (2, 3, 3)),
        v_b_body=jnp.zeros((2, 3)),
        w_b_body=jnp.zeros((2, 3)),
        q=jnp.zeros((2, 9)),
        qd=jnp.zeros((2, 9)),
        p_o=jnp.broadcast_to(jnp.array([1.2, 0.0, 0.0]), (2, 3)),
        R_o=jnp.broadcast_to(jnp.eye(3), (2, 3, 3)),
        v_o_body=jnp.zeros((2, 3)),
        w_o_body=jnp.zeros((2, 3)),
    )
    ih = jnp.zeros((2, 16, 42))
    ah = jnp.zeros((2, 16, 8))

    def init_fn(m, ih_, ah_, s_, a_):
        c = m.encode_context(ih_, ah_)
        return m.step(s_, a_, c)

    p = model.init(jax.random.PRNGKey(0), ih, ah, dummy_s, jnp.zeros((2, 8)), method=init_fn)
    return int(sum(x.size for x in jax.tree_util.tree_leaves(p)))


def eval_space_coupling_cos_sim(wm: CoMoWorldModel, params, bm_scale: float = 0.40) -> float:
    mj_m = mujoco.MjModel.from_xml_path("como_wm/assets/space_capture.xml")
    sat_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
    tg_id = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, "target")
    mj_m.body_mass[sat_id] *= bm_scale
    mj_m.body_inertia[sat_id] *= bm_scale

    def _mj_to_s(data):
        p_b = data.qpos[0:3].astype(np.float32)
        R_b = data.xmat[sat_id].reshape(3, 3).astype(np.float32)
        v_b_b = (R_b.T @ data.qvel[0:3]).astype(np.float32)
        w_b_b = data.qvel[3:6].astype(np.float32)
        q = data.qpos[7:16].astype(np.float32)
        qd = data.qvel[6:15].astype(np.float32)
        p_o = data.qpos[16:19].astype(np.float32)
        R_o = data.xmat[tg_id].reshape(3, 3).astype(np.float32)
        v_o_o = (R_o.T @ data.qvel[15:18]).astype(np.float32)
        w_o_o = data.qvel[18:21].astype(np.float32)
        return StructuredState(
            p_b=jnp.asarray(p_b), R_b=jnp.asarray(R_b), v_b_body=jnp.asarray(v_b_b), w_b_body=jnp.asarray(w_b_b),
            q=jnp.asarray(q), qd=jnp.asarray(qd),
            p_o=jnp.asarray(p_o), R_o=jnp.asarray(R_o), v_o_body=jnp.asarray(v_o_o), w_o_body=jnp.asarray(w_o_o),
        )

    data = mujoco.MjData(mj_m)
    data.qpos[0:7] = [0, 0, 0, 1, 0, 0, 0]
    data.qpos[7:14] = [0.0, 0.35, 0.0, -1.05, 0.0, 0.70, 0.0]
    data.qpos[14:16] = [0.055, 0.055]
    data.qpos[16:23] = [1.45, 0.0, 0.0, 1, 0, 0, 0]
    mujoco.mj_forward(mj_m, data)

    inv_buf, act_buf = [], []
    for k in range(16):
        s_k = _mj_to_s(data)
        inv_buf.append(np.asarray(extract_se3_invariant_features(s_k)))
        act = np.concatenate([0.45 * np.sin(0.35 * k + np.arange(7) * 0.7), [0.8]]).astype(np.float32)
        act_buf.append(act)
        data.ctrl[:7] = act[:7]
        data.ctrl[7:9] = 0.058
        for _ in range(8):
            mujoco.mj_step(mj_m, data)
        mujoco.mj_fwdPosition(mj_m, data)
        mujoco.mj_fwdVelocity(mj_m, data)

    ctx = wm.apply(params, jnp.asarray(np.stack(inv_buf))[None], jnp.asarray(np.stack(act_buf))[None], method=wm.encode_context)
    ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)

    rng = np.random.default_rng(2027)
    sims = []
    M_full = np.zeros((mj_m.nv, mj_m.nv), dtype=np.float64)
    for _ in range(30):
        data.qpos[7:14] = np.array([0.0, 0.35, 0.0, -1.05, 0.0, 0.70, 0.0]) + rng.uniform(-0.4, 0.4, size=7)
        mujoco.mj_forward(mj_m, data)
        mujoco.mj_fullM(mj_m, data, M_full)
        R_b = data.xmat[sat_id].reshape(3, 3)
        T = np.eye(6)
        T[:3, :3] = R_b
        H_b = T.T @ M_full[:6, :6] @ T
        H_bm = T.T @ M_full[:6, 6:13]
        C_true = -np.linalg.solve(H_b, H_bm)
        s = _mj_to_s(data)
        C_hat, _ = wm.apply(params, s, jnp.zeros(8), ctx, method=wm.learned_coupling_and_qdd)
        C_hat = np.asarray(C_hat)
        cos = float(np.dot(C_hat.ravel(), C_true.ravel()) / (np.linalg.norm(C_hat) * np.linalg.norm(C_true) + 1e-12))
        sims.append(cos)
    return float(np.mean(sims))


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    runs_dir = root / "runs"

    print(f"=== ICML Strong-Accept Open-Loop Suite on {jax.devices()} ===")

    # 1. Parameter counts
    param_counts = {
        "CoMo-WM (Full)": count_model_params(CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True)),
        "CoMo-WM (Smooth)": count_model_params(CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=False, use_context=True, use_ic_cls=True)),
        "BlackBox-MLP (SE3)": count_model_params(CoMoWorldModel(use_momentum_structure=False, use_impulse_gate=False, use_context=True, use_ic_cls=False)),
        "DeLaN (SE3)": count_model_params(DeLaNWorldModel()),
    }
    print("Parameter counts:", param_counts)

    # 2. Exp A: 3-seed DeLaN (SE3) on SpaceCapture
    print("\n=== Exp A: 3-Seed Deep Lagrangian Network (DeLaN-SE3) on SpaceCapture ===")
    tr_sp = load_npz_split(data_dir / "space_capture_train.npz")
    vi_sp = load_npz_split(data_dir / "space_capture_val_id.npz")
    vo_sp = load_npz_split(data_dir / "space_capture_val_ood.npz")

    delan_runs = []
    for seed in [0, 1, 2]:
        m_delan = DeLaNWorldModel()
        res = train_variant(
            f"DeLaN_SE3_s{seed}",
            m_delan,
            tr_sp,
            vi_sp,
            vo_sp,
            n_steps=3000,
            lr=1e-3,
            seed=seed,
        )
        delan_runs.append(res)

    ms_path = runs_dir / "multiseed_benchmark.json"
    ms_data = json.loads(ms_path.read_text())
    ms_data["per_seed"]["DeLaN (SE3)"] = delan_runs
    ms_data["summary"] = recompute_summary(ms_data["per_seed"])
    ms_path.write_text(json.dumps(ms_data, indent=2))
    d_ood = ms_data["summary"]["DeLaN (SE3)"]["ood"]
    print(
        f"  >>> DeLaN (SE3) 3-seed OOD: TgPos={d_ood['H25_tg_pos_cm']['mean']:.2f}±{d_ood['H25_tg_pos_cm']['std']:.2f} cm | "
        f"TgRot={d_ood['H25_tg_rot_deg']['mean']:.2f}±{d_ood['H25_tg_rot_deg']['std']:.2f} deg | "
        f"ContactPos={d_ood['contact_H25_tg_pos_cm']['mean']:.2f}±{d_ood['contact_H25_tg_pos_cm']['std']:.2f} cm"
    )

    # 3. Exp B: 3-seed Stage-1-Only Ablation (unsupervised momentum ID without Stage-2 hybrid WM)
    print("\n=== Exp B: 3-Seed Stage-1-Only Ablation on SpaceCapture ===")
    stage1_runs = []
    stage1_cos = []
    dummy_s = StructuredState(
        p_b=jnp.zeros(3), R_b=jnp.eye(3), v_b_body=jnp.zeros(3), w_b_body=jnp.zeros(3),
        q=jnp.zeros(9), qd=jnp.zeros(9), p_o=jnp.array([1.2, 0.0, 0.0]), R_o=jnp.eye(3),
        v_o_body=jnp.zeros(3), w_o_body=jnp.zeros(3),
    )
    wm_s1 = CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True)
    def init_step(m, ih, ah, s, a):
        c = m.encode_context(ih, ah)
        m.step(s, a, c)
    base_p = wm_s1.init(jax.random.PRNGKey(0), jnp.zeros((16, 42)), jnp.zeros((16, 8)), dummy_s, jnp.zeros(8), method=init_step)

    for seed in [0, 1, 2]:
        res = train_variant(
            f"CoMo-WM_Stage1Only_s{seed}",
            wm_s1,
            tr_sp,
            vi_sp,
            vo_sp,
            n_steps=0,
            seed=seed,
        )
        p_bytes = Path(res["ckpt"]).read_bytes()
        params = serialization.from_bytes(base_p, p_bytes)
        csim = eval_space_coupling_cos_sim(wm_s1, params)
        res["ood_coupling_cos_sim"] = csim
        stage1_runs.append(res)
        stage1_cos.append(csim)
        print(f"  [Stage-1 Only s{seed}] OOD TgPos={res['ood']['H25_tg_pos_cm']:.2f}cm | BaseAtt={res['ood']['H25_base_att_deg']:.2f}deg | cos(C_bm)={csim:.4f}")

    # 4. Exp D: 3-Seed AquaGrasp & AeroGrasp with BlackBox-MLP, SoftPhysics-MLP, CoMo-WM (d_ext)
    print("\n=== Exp D: 3-Seed Multi-Domain Benchmark (AquaGrasp & AeroGrasp) ===")
    md_path = runs_dir / "multidomain_benchmark.json"
    md_out: Dict = {"seeds": [0, 1, 2]}
    for domain in ["aqua", "aero"]:
        print(f"\n--- Domain: {domain.upper()} (3 seeds x 3 models) ---")
        tr_d = load_npz_split(data_dir / f"{domain}_train.npz")
        vi_d = load_npz_split(data_dir / f"{domain}_val_id.npz")
        vo_d = load_npz_split(data_dir / f"{domain}_val_ood.npz")

        per_seed_d: Dict[str, List] = {
            f"{domain}_BlackBox-MLP": [],
            f"{domain}_SoftPhysics-MLP": [],
            f"{domain}_CoMo-WM (d_ext)": [],
        }
        for seed in [0, 1, 2]:
            m_bb = CoMoWorldModel(use_momentum_structure=False, use_impulse_gate=False, use_context=True, use_ic_cls=False)
            per_seed_d[f"{domain}_BlackBox-MLP"].append(
                train_variant(f"{domain}_bb_s{seed}", m_bb, tr_d, vi_d, vo_d, n_steps=3000, seed=seed)
            )
            m_sp = CoMoWorldModel(use_momentum_structure=False, use_impulse_gate=False, use_context=True, use_ic_cls=False)
            per_seed_d[f"{domain}_SoftPhysics-MLP"].append(
                train_variant(f"{domain}_softphys_s{seed}", m_sp, tr_d, vi_d, vo_d, n_steps=3000, seed=seed, soft_physics_weight=5.0)
            )
            m_cm = CoMoWorldModel(
                use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True, allow_external_dissipation=True
            )
            per_seed_d[f"{domain}_CoMo-WM (d_ext)"].append(
                train_variant(f"{domain}_como_s{seed}", m_cm, tr_d, vi_d, vo_d, n_steps=3000, seed=seed)
            )

        summary_d = recompute_summary(per_seed_d)
        md_out[domain] = {"per_seed": per_seed_d, "summary": summary_d}
        for mname, s in summary_d.items():
            o = s["ood"]
            print(
                f"  [{mname:22s}] OOD TgPos={o['H25_tg_pos_cm']['mean']:.2f}±{o['H25_tg_pos_cm']['std']:.2f} cm | "
                f"TgRot={o['H25_tg_rot_deg']['mean']:.2f}±{o['H25_tg_rot_deg']['std']:.2f} deg | "
                f"MassR={o['mass_id_corr']['mean']:.2f}±{o['mass_id_corr']['std']:.2f}"
            )

    md_path.write_text(json.dumps(md_out, indent=2))
    print(f"\nSaved 3-seed multi-domain benchmark -> {md_path}")

    diag = {
        "param_counts": param_counts,
        "stage1_only": {
            "per_seed": stage1_runs,
            "ood_coupling_cos_sim": {"mean": float(np.mean(stage1_cos)), "std": float(np.std(stage1_cos))},
        },
        "elapsed_min": (time.perf_counter() - t0) / 60.0,
    }
    diag_path = runs_dir / "strong_accept_diagnostics.json"
    diag_path.write_text(json.dumps(diag, indent=2))
    print(f"Saved diagnostics -> {diag_path} (total {diag['elapsed_min']:.2f} min)")


if __name__ == "__main__":
    main()
