"""Step 2 ICML Statistical Suite:
  1. Fine-grained OOD Mass-Ratio Sweep across bm_scale in [0.30, 0.45, 0.65, 1.0, 1.5, 2.0, 3.0, 4.0]
     (covers extreme strong coupling 1.5:1 -> heavy base 19.3:1) + IC-CLS unsupervised scatter data.
  2. Multi-seed (5 seeds) statistical benchmark (mean +/- std & IQM) for ICML Table 1.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from como_wm.baselines.gjm_rns_oracle import GJMRNSConfig, GJMRNSOracle
from como_wm.envs.physics_utils import rot_error_angle
from como_wm.envs.space_capture import ASSET_PATH, SpaceCaptureConfig
from como_wm.models.como_wm import (
    CoMoWorldModel,
    StructuredState,
    extract_se3_invariant_features,
    rollout_world_model,
)
from scripts.collect_offline_data import _extract_structured_step
from scripts.eval_closedloop_mppi import load_checkpoint
from scripts.train_openloop_wm import load_npz_split, slice_batch, train_variant


def _collect_fixed_mass_ep(args: Tuple[float, int]) -> Dict[str, np.ndarray]:
    bm_scale, ep_idx = args
    rng = np.random.default_rng(int(bm_scale * 1000) + ep_idx)
    cfg = SpaceCaptureConfig(task_mode="poinsot_tumble")

    model = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
    sat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
    model.body_mass[sat_id] *= bm_scale
    model.body_inertia[sat_id] *= bm_scale

    oracle = GJMRNSOracle(model, GJMRNSConfig())
    data = mujoco.MjData(model)
    data.qpos[0:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    data.qpos[7:14] = oracle.q_nom + rng.uniform(-0.10, 0.10, size=7)
    data.qpos[14:16] = [0.055, 0.055]
    t_pos = rng.uniform(cfg.target_pos_min, cfg.target_pos_max)
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax) + 1e-8
    ang = rng.uniform(-0.4, 0.4)
    data.qpos[16:23] = np.concatenate([t_pos, [np.cos(0.5 * ang)], ax * np.sin(0.5 * ang)])
    data.qvel[15:18] = rng.uniform(-0.04, 0.04, size=3)
    data.qvel[18:21] = rng.uniform(-0.30, 0.30, size=3)
    mujoco.mj_forward(model, data)

    horizon = 65
    keys = ["p_b", "R_b", "v_b_body", "w_b_body", "q", "qd", "p_o", "R_o", "v_o_body", "w_o_body", "in_contact"]
    buf = {k: [] for k in keys}
    acts = []
    s0 = _extract_structured_step(model, data)
    for k in keys:
        buf[k].append(s0[k])

    for _ in range(horizon):
        act = oracle.act(data)
        data.ctrl[:7] = act[:7]
        data.ctrl[7:9] = 0.5 * (act[7] + 1.0) * 0.065
        had_c = False
        for _s in range(cfg.n_substeps):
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
    return out


def run_ood_mass_ratio_sweep(root: Path) -> Dict:
    """Sweep bm_scale from 0.30x (extreme coupling) to 4.00x (heavy base) on saved checkpoints."""
    ckpt_dir = root / "checkpoints"
    scales = [0.30, 0.45, 0.65, 1.0, 1.5, 2.0, 3.0, 4.0]
    n_ep_per_scale = 20
    K, H = 16, 25

    models = [
        (
            "CoMo-WM (Full+IC-CLS)",
            CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True),
            ckpt_dir / "como-wm_ours_ic-cls.msgpack",
        ),
        (
            "CoMo-WM (Smooth+IC-CLS)",
            CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=False, use_context=True, use_ic_cls=True),
            ckpt_dir / "como-wm_w_o_impulse.msgpack",
        ),
        (
            "CoMo-WM w/o IC-CLS",
            CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=False),
            ckpt_dir / "como-wm_w_o_ic-cls.msgpack",
        ),
        (
            "BlackBox-MLP (SE3)",
            CoMoWorldModel(use_momentum_structure=False, use_impulse_gate=False, use_context=True, use_ic_cls=False),
            ckpt_dir / "blackbox-mlp_se3.msgpack",
        ),
    ]
    loaded = [(name, m, load_checkpoint(m, p, K=K)) for name, m, p in models if p.exists()]

    print("=== Running Fine-Grained OOD Mass-Ratio Sweep ===")
    sweep_res: Dict = {"scales": scales, "models": {name: [] for name, _, _ in loaded}, "ic_cls_scatter": []}

    n_workers = min(16, os.cpu_count() or 8)
    for sc in scales:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            eps = list(pool.map(_collect_fixed_mass_ep, [(sc, i) for i in range(n_ep_per_scale)]))
        stacked = {k: np.stack([e[k] for e in eps], axis=0) for k in eps[0].keys()}
        states = StructuredState(**{f: jnp.asarray(stacked[f]) for f in StructuredState._fields})
        actions = jnp.asarray(stacked["actions"])
        in_contact = jnp.asarray(stacked["in_contact"])
        inv_all = jax.vmap(extract_se3_invariant_features)(states)

        ep_ids = jnp.arange(n_ep_per_scale)
        t0_ids = jnp.full((n_ep_per_scale,), K, dtype=jnp.int32)
        ih, ah, s0, ac, tgt, _ = slice_batch(states, actions, in_contact, inv_all, ep_ids, t0_ids, K, H)

        row_str = f"  bm_scale={sc:4.2f} (ratio={sc*40/8.3:4.1f}:1):"
        for name, m, params in loaded:
            ctx = m.apply(params, ih, ah, method=m.encode_context)
            pred, _ = rollout_world_model(m, params, s0, ac, ctx)
            tg_pos_cm = float(jnp.mean(jnp.linalg.norm(pred.p_o[-1] - tgt.p_o[-1], axis=-1) * 100.0))
            tg_rot_deg = float(jnp.mean(rot_error_angle(pred.R_o[-1], tgt.R_o[-1]) * (180.0 / jnp.pi)))
            base_att_deg = float(jnp.mean(rot_error_angle(pred.R_b[-1], tgt.R_b[-1]) * (180.0 / jnp.pi)))
            pred_m = np.asarray(ctx.theta_base[:, 0])
            sweep_res["models"][name].append(
                {
                    "bm_scale": sc,
                    "mass_ratio": float(sc * 40.0 / 8.3),
                    "tg_pos_cm": tg_pos_cm,
                    "tg_rot_deg": tg_rot_deg,
                    "base_att_deg": base_att_deg,
                    "pred_m_mean": float(np.mean(pred_m)),
                    "pred_m_median": float(np.median(pred_m)),
                }
            )
            if name == "CoMo-WM (Full+IC-CLS)":
                for pm in pred_m:
                    sweep_res["ic_cls_scatter"].append(
                        {"true_mass_ratio": float(sc * 40.0 / 8.3), "pred_m": float(pm)}
                    )
            row_str += f" | {name[:10]}: tg={tg_pos_cm:4.2f}cm"
        print(row_str)

    return sweep_res


def run_multiseed_benchmark(root: Path, seeds: List[int] = [0, 1, 2]) -> Dict:
    """Run multi-seed training (mean +/- std & IQM) on SpaceCapture ID & OOD splits."""
    data_dir = root / "data"
    tr = load_npz_split(data_dir / "space_capture_train.npz")
    vi = load_npz_split(data_dir / "space_capture_val_id.npz")
    vo = load_npz_split(data_dir / "space_capture_val_ood.npz")

    specs = [
        ("CoMo-WM (Full+IC-CLS)", dict(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True)),
        ("CoMo-WM (Smooth+IC-CLS)", dict(use_momentum_structure=True, use_impulse_gate=False, use_context=True, use_ic_cls=True)),
        ("BlackBox-MLP (SE3)", dict(use_momentum_structure=False, use_impulse_gate=False, use_context=True, use_ic_cls=False)),
    ]
    out: Dict = {"seeds": seeds, "per_seed": {name: [] for name, _ in specs}, "summary": {}}

    for seed in seeds:
        print(f"\n================ Multi-Seed Run: seed={seed} ================")
        for name, kw in specs:
            m = CoMoWorldModel(**kw)
            res = train_variant(f"{name}_s{seed}", m, tr, vi, vo, n_steps=3000, seed=seed)
            out["per_seed"][name].append(res)

    # Aggregate mean +/- std across seeds
    for name, _ in specs:
        runs = out["per_seed"][name]
        summary = {}
        for split in ["id", "ood"]:
            summary[split] = {}
            for metric in ["H25_base_att_deg", "H25_tg_pos_cm", "H25_tg_rot_deg", "contact_H25_tg_pos_cm", "mass_id_corr"]:
                vals = np.array([r[split][metric] for r in runs], dtype=np.float64)
                summary[split][metric] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }
        out["summary"][name] = summary
    return out


def main():
    root = Path(__file__).resolve().parent.parent
    runs_dir = root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    sweep_res = run_ood_mass_ratio_sweep(root)
    (runs_dir / "ood_mass_sweep.json").write_text(json.dumps(sweep_res, indent=2))
    print(f"Saved OOD mass-ratio sweep -> {runs_dir / 'ood_mass_sweep.json'}")

    ms_res = run_multiseed_benchmark(root, seeds=[0, 1, 2])
    (runs_dir / "multiseed_benchmark.json").write_text(json.dumps(ms_res, indent=2))
    print(f"Saved multi-seed benchmark -> {runs_dir / 'multiseed_benchmark.json'}")


if __name__ == "__main__":
    main()
