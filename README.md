# CoMo-WM: Conservation-Structured Hybrid World Models for Free-Floating Coupled Manipulation

[![arXiv](https://img.shields.io/badge/arXiv-2612.14830-b31b1b.svg)](https://arxiv.org/abs/2612.14830)
[![Website](https://img.shields.io/badge/Lab-Astroup%20Lab-0F4C81.svg)](https://astroup.com)
[![Framework](https://img.shields.io/badge/Framework-JAX%20%7C%20MuJoCo--MJX-2563EB.svg)](https://mujoco.readthedocs.io/en/stable/mjx.html)

**Zizhe Wang**<sup>1</sup>, **Jia Deng**<sup>1</sup>, **Yunjian Zhang**<sup>2</sup>, **Mengyi Yan**<sup>3</sup>

<sup>1</sup>Astroup Lab (向上跃升（北京）科技有限公司) &nbsp;&nbsp; <sup>2</sup>University of Chinese Academy of Sciences &nbsp;&nbsp; <sup>3</sup>Shandong University  
`{wangzizhe, dengjia}@astroup.com`, `zhangyunjian@iie.ac.cn`, `yanmy@sdu.edu.cn`

---

<p align="center">
  <img src="figures/fig_teaser.png" alt="CoMo-WM Free-Floating Capture Teaser" width="48%" />
  <img src="figures/fig_method_overview.png" alt="CoMo-WM Architecture Overview" width="48%" />
</p>

## Overview

**CoMo-WM** is a conservation-structured hybrid world model on $SE(3) \times \mathfrak{se}(3)^*$ for **free-floating coupled manipulation**, where arm motion drives non-holonomic base recoil via linear and angular momentum conservation and small off-center bumps can eject floating targets.

Evaluated across three MuJoCo/MJX coupled-manipulation domains and a full-CAD aerospace benchmark:
1. **`SpaceCapture-MJX`** — 6-DoF unactuated spacecraft bus + 7-DoF redundant manipulator + parallel-jaw gripper capturing an asymmetric Poinsot-tumbling target.
2. **`AquaGrasp`** — Neutrally buoyant underwater ROV + 7-DoF manipulator under quadratic hydrodynamic drag.
3. **`AeroGrasp`** — Underactuated gravity-coupled aerial manipulator ($9.81\,\text{m/s}^2$) + hovering target.
4. **Full-CAD NASA `CALIPSO` + Kinova Gen3 + Robotiq 2F-85** — Zero-shot bilateral capture across four unseen NASA 3D CAD and JPL radar targets (*CubeSat*, *Asteroid Toutatis*, *ISS Wrench*, *ISEE-3 Thruster*) under $2.0\text{--}2.9\times$-lighter OOD base coupling.

### Key Components
- **Coadjoint Strang-Split Integrator** (`como_wm/models/como_wm.py`): Exact $\operatorname{Ad}^*$ momentum transport on $\mathfrak{se}(3)^*$ guaranteeing exact $SE(3)$ equivariance and free-flight momentum conservation to machine precision ($5.99 \times 10^{-15}$ in `float64`).
- **Compact-Support Newton's Third Law Impulse Gate**: Proximity-gated contact impulse head enforcing symmetric action–reaction momentum exchange across arbitrary collisions.
- **Unconditionally SPD Schur-Complement Manipulator Inertia**: Parallel-axis manipulator inertia anchored to unit arm mass ($m_{\text{arm}} \equiv 1$), guaranteeing $M_g(q;\theta_b) \succeq S_{\text{arm}}(q) \succ 0$ for all positive base inertias.
- **Differentiable In-Context Conservation Least-Squares (IC-CLS)**: Closed-form, label-free base inertia identification (including full 6-DoF SPD off-diagonal base inertia and noise-robust multi-lag inverse-mass identification) tracking unseen mass ratios monotonically ($\rho = 1.00$).
- **`>1 kHz` Learned Generalized Jacobian Control (`CoMo-GJM`) & Latent MPPI** (`como_wm/planning/como_gjm.py`, `como_wm/planning/mppi.py`): Zero-CAD-label recoil-compensated capture matching a fair CAD oracle on `SpaceCapture` and doubling OOD NASA capture SR over uncoupled GJM, plus zero-shot test-time base-attitude Pareto control ($\lambda_{\text{att}}$).

## Repository Layout

```text
.
├── como_wm/
│   ├── assets/          # MuJoCo MJCF scenes + NASA CALIPSO, Kinova Gen3, Robotiq 2F-85 & target CAD meshes
│   ├── envs/            # Pure-JAX Lie-group/FK utilities, SpaceCapture-MJX, multi-domain envs, target library
│   ├── models/          # CoMoWorldModel, IC-CLS solver, Strang-split coadjoint rollout, SE(3) DeLaN baseline
│   ├── planning/        # CoMo-GJM (>1 kHz controller), GPU-parallel Latent MPPI, SE(3)-invariant policy prior
│   └── baselines/       # Fair/privileged analytic GJM-RNS oracle & pure-JAX GPU PPO-MJX baseline
├── scripts/             # Verification, data collection, training, OOD sweeps, full-CAD NASA eval & plotting
├── runs/                # Saved JSON experiment logs backing all tables and figures in the paper
├── figures/             # Publication vector PDF and PNG figures
├── media/               # Showcase videos and multi-object capture filmstrips
├── paper/               # arXiv LaTeX manuscript (main.tex, references.bib, icml2027.sty, main.pdf, proofs)
└── pyproject.toml
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

> Tested with Python 3.10+, JAX (CUDA 12), and MuJoCo / MJX `>= 3.2.0` on an NVIDIA RTX 4090.

## Quick Reproduction

```bash
# 1. Verify conservation laws, SE(3) equivariance (float64), and multi-domain environments
PYTHONPATH=. python scripts/verify_momentum.py
PYTHONPATH=. python scripts/verify_multi_domain.py
PYTHONPATH=. python scripts/verify_como_wm_props.py

# 2. Evaluate analytic GJM-RNS oracle & collect offline SpaceCapture dataset
PYTHONPATH=. python scripts/eval_oracle.py
PYTHONPATH=. python scripts/collect_offline_data.py

# 3. Open-loop OOD generalization, 8-scale mass sweep, and 3-seed statistics
PYTHONPATH=. python scripts/train_openloop_wm.py
PYTHONPATH=. python scripts/run_multiseed_and_ood_sweep.py
PYTHONPATH=. python scripts/run_extra_multiseed.py
PYTHONPATH=. python scripts/run_strong_accept_openloop.py

# 4. Multi-domain generalization (AquaGrasp & AeroGrasp)
PYTHONPATH=. python scripts/run_multidomain_benchmark.py

# 5. Closed-loop CoMo-GJM, Latent MPPI, Online MBRL, Pareto sweep, and PPO-MJX
PYTHONPATH=. python scripts/train_online_mbrl.py
PYTHONPATH=. python scripts/eval_closedloop_mppi.py
PYTHONPATH=. python scripts/eval_ood_strong_coupling.py
PYTHONPATH=. python scripts/run_strong_accept_closedloop50.py
PYTHONPATH=. python scripts/train_ppo_mjx.py

# 6. Full-CAD NASA CALIPSO + Kinova Gen3 + Robotiq 2F-85 4-target benchmark & 6-DoF / Noise-Robust IC-CLS
PYTHONPATH=. python scripts/run_fullcad_nasa_benchmark.py
PYTHONPATH=. python scripts/run_icml_plus_experiments.py

# 7. Regenerate all paper figures from runs/ JSON logs
PYTHONPATH=. python scripts/generate_unified_icml_figures.py
```

## Citation

If you find this work useful in your research, please cite:

```bibtex
@article{wang2026comowm,
  title={CoMo-WM: Conservation-Structured Hybrid World Models for Free-Floating Coupled Manipulation},
  author={Wang, Zizhe and Deng, Jia and Zhang, Yunjian and Yan, Mengyi},
  journal={arXiv preprint arXiv:2612.14830},
  year={2026}
}
```
