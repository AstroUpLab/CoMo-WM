"""Re-run SpaceCapture benchmarks affected by the 4 ICML audit fixes:
  1. 3-seed SpaceCapture open-loop for Tight-Impulse CoMo-WM (Full+IC-CLS) -> updates multiseed_benchmark.json
  2. Fine-grained OOD mass-ratio sweep -> updates ood_mass_sweep.json
  3. Updated closed-loop MPPI & CoMo-GJM + Fair Privileged Oracle (ID & OOD-StrongCoupling)
  4. True non-degenerate test-time Weighted CoMo-GJM QP Pareto frontier (30 ep/point, ID & OOD-Strong)
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from como_wm.models.como_wm import CoMoWorldModel
from como_wm.planning.como_gjm import CoMoGJMConfig, como_gjm_action_single
from como_wm.planning.mppi import MPPIConfig, mppi_plan
from como_wm.planning.policy_prior import load_policy_prior
from scripts.eval_closedloop_mppi import evaluate_closedloop, load_checkpoint
from scripts.eval_ood_strong_coupling import eval_controller
from scripts.run_extra_multiseed import recompute_summary
from scripts.run_multiseed_and_ood_sweep import run_ood_mass_ratio_sweep
from scripts.train_openloop_wm import load_npz_split, train_variant


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    ckpt_dir = root / "checkpoints"
    runs_dir = root / "runs"

    # 1. 3-seed Tight-Impulse CoMo-WM (Full+IC-CLS) on SpaceCapture
    print("\n=== 1. Retraining 3-Seed SpaceCapture CoMo-WM (Full+IC-CLS, Tight Impulse Gate) ===")
    tr = load_npz_split(data_dir / "space_capture_train.npz")
    vi = load_npz_split(data_dir / "space_capture_val_id.npz")
    vo = load_npz_split(data_dir / "space_capture_val_ood.npz")

    full_runs = []
    for seed in [0, 1, 2]:
        m = CoMoWorldModel(
            use_momentum_structure=True,
            use_impulse_gate=True,
            use_context=True,
            use_ic_cls=True,
        )
        res = train_variant(f"CoMo-WM (Full+IC-CLS)_s{seed}", m, tr, vi, vo, n_steps=3000, seed=seed)
        full_runs.append(res)
        if seed == 0:
            shutil.copy2(res["ckpt"], ckpt_dir / "como-wm_ours_ic-cls.msgpack")
            print(f"  Synced seed=0 checkpoint -> {ckpt_dir / 'como-wm_ours_ic-cls.msgpack'}")

    ms_path = runs_dir / "multiseed_benchmark.json"
    ms_data = json.loads(ms_path.read_text())
    ms_data["per_seed"]["CoMo-WM (Full+IC-CLS)"] = full_runs
    ms_data["summary"] = recompute_summary(ms_data["per_seed"])
    ms_path.write_text(json.dumps(ms_data, indent=2))
    s_ood = ms_data["summary"]["CoMo-WM (Full+IC-CLS)"]["ood"]
    print(
        f"  >>> Updated 3-seed OOD: TgPos={s_ood['H25_tg_pos_cm']['mean']:.2f}±{s_ood['H25_tg_pos_cm']['std']:.2f}cm | "
        f"TgRot={s_ood['H25_tg_rot_deg']['mean']:.2f}±{s_ood['H25_tg_rot_deg']['std']:.2f}deg | "
        f"ContactPos={s_ood['contact_H25_tg_pos_cm']['mean']:.2f}cm | "
        f"MassR={s_ood['mass_id_corr']['mean']:.3f}±{s_ood['mass_id_corr']['std']:.3f}"
    )

    # 2. Re-run OOD mass-ratio sweep with updated Full checkpoint
    print("\n=== 2. Re-running Fine-Grained OOD Mass-Ratio Sweep ===")
    sweep_res = run_ood_mass_ratio_sweep(root)
    (runs_dir / "ood_mass_sweep.json").write_text(json.dumps(sweep_res, indent=2))

    # 3. Re-evaluate Updated Full+MPPI, Full+CoMo-GJM, Full+CoMo-GJM-MPPI, and Fair Privileged Oracle
    print("\n=== 3. Re-evaluating Closed-Loop SpaceCapture (Updated Full + Fair Oracle) ===")
    wm_full = CoMoWorldModel(
        use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True
    )
    params_full = load_checkpoint(wm_full, ckpt_dir / "como-wm_ours_ic-cls.msgpack")
    policy_net, policy_params = load_policy_prior(ckpt_dir / "policy_prior.msgpack")

    cl_path = runs_dir / "closedloop_mppi_benchmark.json"
    cl_data = json.loads(cl_path.read_text())
    base_mppi_cfg = MPPIConfig(lambda_att=3.0)
    cl_data["closed_loop"]["CoMo-WM (Ours+IC-CLS)"] = {}
    for label, mode, is_ood in [
        ("static_float (ID)", "static_float", False),
        ("drift_spin (ID)", "drift_spin", False),
        ("poinsot_tumble (ID)", "poinsot_tumble", False),
        ("OOD-StrongCoupling", "poinsot_tumble", True),
    ]:
        m = evaluate_closedloop(
            wm_full,
            params_full,
            task_mode=mode,
            mppi_cfg=base_mppi_cfg,
            n_episodes=15,
            is_ood_strong=is_ood,
            policy_net=policy_net,
            policy_params=policy_params,
        )
        cl_data["closed_loop"]["CoMo-WM (Ours+IC-CLS)"][label] = m
        print(f"  [Full+MPPI | {label:20s}] SR={m['sr_pct']:5.1f}% | NE={m['non_eject_pct']:5.1f}% | Att={m['max_base_att_deg']:5.1f}deg")

    # Updated CoMo-GJM, CoMo-GJM-MPPI, and Fair Privileged Oracle across all 4 SpaceCapture tasks
    ood_path = runs_dir / "ood_strong_coupling_benchmark.json"
    ood_data = json.loads(ood_path.read_text())
    gjm_cfg = CoMoGJMConfig()
    mppi_cfg_gjm = MPPIConfig(
        num_samples=160, num_policy_samples=24, num_iters=2, lambda_att=4.0, policy_noise_sigma=0.14
    )

    @jax.jit
    def plan_gjm_full(s0, ih, ah, st, R_ref, rng):
        ctx = wm_full.apply(params_full, ih[None], ah[None], method=wm_full.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        return como_gjm_action_single(wm_full, params_full, s0, ctx, gjm_cfg), st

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
    for cname, fn, mcfg in [
        ("CoMo-WM (Full) + CoMo-GJM", plan_gjm_full, None),
        ("CoMo-WM (Full) + CoMo-GJM-MPPI", plan_gjm_mppi_full, mppi_cfg_gjm),
        ("GJM-RNS Oracle (Privileged)", "oracle", None),
    ]:
        ood_data[cname] = {}
        for label, mode, is_ood in tasks:
            m = eval_controller(fn, task_mode=mode, n_episodes=15, is_ood_strong=is_ood, mppi_cfg=mcfg)
            ood_data[cname][label] = m
            print(f"  [{cname:28s} | {label:20s}] SR={m['sr_pct']:5.1f}% | NE={m['non_eject_pct']:5.1f}% | Att={m['max_base_att_deg']:5.1f}deg | {m['plan_ms']:.2f}ms")
    ood_path.write_text(json.dumps(ood_data, indent=2))

    # 4. True Non-Degenerate Test-Time Pareto Frontier (Weighted CoMo-GJM QP, 30 ep/point)
    print("\n=== 4. Zero-Shot Weighted CoMo-GJM QP Pareto Frontier (30 ep/point) ===")
    cl_data["pareto_gjm_id"] = {}
    cl_data["pareto_gjm_ood"] = {}
    for lam in [0.0, 0.02, 0.06, 0.15, 0.35, 0.80]:
        qcfg = CoMoGJMConfig(use_weighted_qp=True, lambda_att=lam)

        @jax.jit
        def plan_wqp(s0, ih, ah, st, R_ref, rng, _c=qcfg):
            ctx = wm_full.apply(params_full, ih[None], ah[None], method=wm_full.encode_context)
            ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
            return como_gjm_action_single(wm_full, params_full, s0, ctx, _c), st

        m_id = eval_controller(plan_wqp, task_mode="poinsot_tumble", n_episodes=30, is_ood_strong=False)
        m_ood = eval_controller(plan_wqp, task_mode="poinsot_tumble", n_episodes=30, is_ood_strong=True)
        cl_data["pareto_gjm_id"][str(lam)] = m_id
        cl_data["pareto_gjm_ood"][str(lam)] = m_ood
        print(
            f"  lam={lam:4.2f} | ID: SR={m_id['sr_pct']:5.1f}% Att={m_id['max_base_att_deg']:5.2f}deg | "
            f"OOD: SR={m_ood['sr_pct']:5.1f}% NE={m_ood['non_eject_pct']:5.1f}% Att={m_ood['max_base_att_deg']:5.2f}deg"
        )

    cl_path.write_text(json.dumps(cl_data, indent=2))
    print(f"\nALL SPACECAPTURE AUDIT FIXES COMPLETED in {(time.perf_counter()-t0)/60.0:.2f} min!")


if __name__ == "__main__":
    main()
