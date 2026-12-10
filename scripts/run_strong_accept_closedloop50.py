"""ICML Strong-Accept High-Power Closed-Loop Benchmark (50 ep/task = 200 ep/method on SpaceCapture).

Upgrades SpaceCapture closed-loop evaluation from 15 ep/task (6.7% resolution) to 50 ep/task (2.0% resolution)
across all four regimes (StaticFloat, DriftSpin, Poinsot, OOD-StrongCoupling), including:
  - PolicyPrior Only (BC)
  - BlackBox-MLP + MPPI
  - CoMo-WM (Full) + Prior-MPPI
  - CoMo-WM (Full) + MassCond-MPPI
  - CoMo-WM (Online-MBRL) + MPPI
  - CoMo-WM (Smooth) + Prior-MPPI
  - CoMo-WM (Stage-1 Only) + CoMo-GJM  [New causal ablation: Stage-1 ID without Stage-2 WM!]
  - CoMo-WM (Full) + CoMo-GJM-MPPI
  - CoMo-WM (Smooth) + CoMo-GJM
  - CoMo-WM (Full) + CoMo-GJM (Ours)
  - Fair Privileged GJM-RNS CAD Oracle
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import numpy as np

from como_wm.models.como_wm import CoMoWorldModel
from como_wm.planning.como_gjm import CoMoGJMConfig, como_gjm_action_single
from como_wm.planning.mppi import MPPIConfig, mppi_plan
from como_wm.planning.policy_prior import load_mass_conditioned_policy_prior, load_policy_prior
from scripts.eval_closedloop_mppi import evaluate_closedloop, load_checkpoint
from scripts.eval_ood_strong_coupling import eval_controller


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    ckpt_dir = root / "checkpoints"
    runs_dir = root / "runs"
    n_ep = 50

    tasks = [
        ("static_float (ID)", "static_float", False),
        ("drift_spin (ID)", "drift_spin", False),
        ("poinsot_tumble (ID)", "poinsot_tumble", False),
        ("OOD-StrongCoupling", "poinsot_tumble", True),
    ]

    wm_full = CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True)
    wm_smooth = CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=False, use_context=True, use_ic_cls=True)
    wm_bb = CoMoWorldModel(use_momentum_structure=False, use_impulse_gate=False, use_context=True, use_ic_cls=False)

    p_full = load_checkpoint(wm_full, ckpt_dir / "como-wm_ours_ic-cls.msgpack")
    p_smooth = load_checkpoint(wm_smooth, ckpt_dir / "como-wm_w_o_impulse.msgpack")
    p_bb = load_checkpoint(wm_bb, ckpt_dir / "blackbox-mlp_se3.msgpack")
    p_online = load_checkpoint(wm_full, ckpt_dir / "como-wm_online_mbrl.msgpack")
    p_stage1 = load_checkpoint(wm_full, ckpt_dir / "como-wm_stage1only_s0.msgpack")

    policy_net, policy_params = load_policy_prior(ckpt_dir / "policy_prior.msgpack")
    mcond_net, mcond_params = load_mass_conditioned_policy_prior(ckpt_dir / "policy_prior_masscond.msgpack")

    gjm_cfg = CoMoGJMConfig()
    base_mppi_cfg = MPPIConfig(lambda_att=3.0)
    mppi_cfg_gjm = MPPIConfig(
        num_samples=160, num_policy_samples=24, num_iters=2, lambda_att=4.0, policy_noise_sigma=0.14
    )

    out = {"n_episodes_per_task": n_ep, "methods": {}}

    # --- Part 1: Fast analytic controllers (CoMo-GJM variants + Fair Oracle) ---
    def make_gjm_fn(wm, params):
        @jax.jit
        def fn(s0, ih, ah, st, R_ref, rng):
            ctx = wm.apply(params, ih[None], ah[None], method=wm.encode_context)
            ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
            return como_gjm_action_single(wm, params, s0, ctx, gjm_cfg), st
        return fn

    @jax.jit
    def plan_gjm_mppi_full(s0, ih, ah, st, R_ref, rng):
        ctx = wm_full.apply(p_full, ih[None], ah[None], method=wm_full.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        a, nst, _ = mppi_plan(
            wm_full, p_full, s0, ctx, st, R_ref, rng, mppi_cfg_gjm,
            use_como_gjm_prior=True, gjm_cfg=gjm_cfg,
        )
        return a, nst

    @jax.jit
    def plan_mcond_mppi(s0, ih, ah, st, R_ref, rng):
        ctx = wm_full.apply(p_full, ih[None], ah[None], method=wm_full.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        a, nst, _ = mppi_plan(
            wm_full, p_full, s0, ctx, st, R_ref, rng, base_mppi_cfg,
            policy_net=mcond_net, policy_params=mcond_params, mass_conditioned_policy=True,
        )
        return a, nst

    print(f"=== Part 1: Analytic Controllers & GJM-MPPI ({n_ep} ep/task = {4*n_ep} ep/method) ===")
    for cname, fn, mcfg in [
        ("CoMo-WM (Full) + CoMo-GJM", make_gjm_fn(wm_full, p_full), None),
        ("CoMo-WM (Smooth) + CoMo-GJM", make_gjm_fn(wm_smooth, p_smooth), None),
        ("CoMo-WM (Stage-1 Only) + CoMo-GJM", make_gjm_fn(wm_full, p_stage1), None),
        ("GJM-RNS Oracle (Privileged)", "oracle", None),
        ("CoMo-WM (Full) + CoMo-GJM-MPPI", plan_gjm_mppi_full, mppi_cfg_gjm),
        ("CoMo-WM (Full) + MassCond-Prior-MPPI", plan_mcond_mppi, base_mppi_cfg),
    ]:
        out["methods"][cname] = {}
        for label, mode, is_ood in tasks:
            m = eval_controller(fn, task_mode=mode, n_episodes=n_ep, is_ood_strong=is_ood, mppi_cfg=mcfg)
            out["methods"][cname][label] = m
            print(
                f"  [{cname:36s} | {label:18s}] SR={m['sr_pct']:5.1f}% | NE={m['non_eject_pct']:5.1f}% "
                f"| Att={m['max_base_att_deg']:5.1f}deg | {m['plan_ms']:.2f}ms"
            )

    # --- Part 2: PolicyPrior Only & Shared-Prior MPPI baselines ---
    print(f"\n=== Part 2: PolicyPrior & Shared-Prior MPPI Baselines ({n_ep} ep/task) ===")
    for cname, wm, params in [
        ("PolicyPrior Only (No WM)", None, None),
        ("BlackBox-MLP (SE3)", wm_bb, p_bb),
        ("CoMo-WM (Ours+IC-CLS)", wm_full, p_full),
        ("CoMo-WM (Online-MBRL)", wm_full, p_online),
        ("CoMo-WM w/o Impulse", wm_smooth, p_smooth),
    ]:
        out["methods"][cname] = {}
        for label, mode, is_ood in tasks:
            m = evaluate_closedloop(
                wm,
                params,
                task_mode=mode,
                mppi_cfg=base_mppi_cfg,
                n_episodes=n_ep,
                is_ood_strong=is_ood,
                policy_net=policy_net,
                policy_params=policy_params,
            )
            out["methods"][cname][label] = m
            print(
                f"  [{cname:36s} | {label:18s}] SR={m['sr_pct']:5.1f}% | NE={m['non_eject_pct']:5.1f}% "
                f"| Att={m['max_base_att_deg']:5.1f}deg | {m['plan_ms']:.2f}ms"
            )

    out["elapsed_min"] = (time.perf_counter() - t0) / 60.0
    out_path = runs_dir / "closedloop_50ep_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved 50-ep/task closed-loop benchmark -> {out_path} ({out['elapsed_min']:.2f} min)")


if __name__ == "__main__":
    main()
