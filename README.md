<div align="center">

# 🛰️ CoMo-WM
### Conservation-Structured Hybrid World Models for Free-Floating Coupled Manipulation

[![arXiv](https://img.shields.io/badge/arXiv-2612.14830-b31b1b.svg?style=flat-square)](https://arxiv.org/abs/2612.14830)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-0F4C81.svg?style=flat-square)](paper/main.pdf)
[![Lab](https://img.shields.io/badge/Astroup%20Lab-astroup.com-1D4ED8.svg?style=flat-square)](https://astroup.com)
[![JAX + MJX](https://img.shields.io/badge/JAX-MuJoCo%20%2F%20MJX-16A34A.svg?style=flat-square)](https://mujoco.readthedocs.io/en/stable/mjx.html)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=flat-square)](https://www.python.org/)
[![GitHub Stars](https://img.shields.io/github/stars/AstroUpLab/CoMo-WM?style=flat-square&logo=github)](https://github.com/AstroUpLab/CoMo-WM/stargazers)

**Zizhe Wang**<sup>1</sup> · **Jia Deng**<sup>1</sup> · **Yunjian Zhang**<sup>2</sup> · **Mengyi Yan**<sup>3</sup>

<sup>1</sup>[Astroup Lab](https://astroup.com) (向上跃升（北京）科技有限公司) &nbsp;|&nbsp; <sup>2</sup>University of Chinese Academy of Sciences &nbsp;|&nbsp; <sup>3</sup>Shandong University  
`{wangzizhe, dengjia}@astroup.com` · `zhangyunjian@iie.ac.cn` · `yanmy@sdu.edu.cn`

[🎬 Demos](#-zero-shot-nasa-cad-capture) · [💡 Method](#-method-overview) · [📊 Benchmarks](#-benchmark-highlights) · [🚀 Quick Start](#-quick-start) · [🧪 Reproducibility](#-full-paper-reproduction) · [📝 Citation](#-citation)

</div>

---

<div align="center">
  <img src="media/demo_ood_comparison.gif" width="96%" alt="OOD 2.5x Lighter NASA CALIPSO Bus Capture: BlackBox+MPPI vs CoMo-WM+CoMo-GJM" />
  <p>
    <strong>Free-floating capture under 2.5×-lighter OOD base coupling (NASA CALIPSO + Kinova Gen3 + Robotiq 2F-85).</strong><br/>
    <em>Left:</em> <code>BlackBox-MLP + MPPI</code> mispredicts base recoil and ejects the tumbling CubeSat. &nbsp;
    <em>Right:</em> <code>CoMo-WM + CoMo-GJM</code> identifies base inertia without labels via IC-CLS and completes compliant capture at <b>&gt;1 kHz</b>.
  </p>
</div>

## 📣 News

- **[2026.12]** 🚀 Paper is live on arXiv: [**arXiv:2612.14830**](https://arxiv.org/abs/2612.14830)! Full pure-JAX codebase, NASA CAD + Kinova Gen3 + Robotiq 2F-85 MuJoCo assets, paper LaTeX/PDF, and all experiment JSON logs (`runs/`) are now open-sourced.

---

## 🔍 Why CoMo-WM?

Most learned world models assume a **fixed robot base** and **frictional tabletops**. In orbital servicing, underwater ROV intervention, and aerial manipulation, both assumptions break down:
- Every joint torque drives **non-holonomic base recoil** via linear and angular momentum conservation.
- Floating targets undergo frictionless **Poinsot tumbling**, so a single uncompensated bump ejects the target permanently out of reach.
- Unstructured neural networks and soft physics-informed penalties accumulate horizon drift and fail on **out-of-distribution (OOD) mass ratios**, while smooth Lagrangian networks struggle with impulsive contact.

**CoMo-WM** embeds exact momentum conservation directly into a hybrid $SE(3) \times \mathfrak{se}(3)^*$ world model:

| Structural Guarantee | Module | Key Result |
| :--- | :--- | :--- |
| **Exact $SE(3)$ Equivariance & Momentum Conservation** | Coadjoint Strang-split integrator on $\mathfrak{se}(3)^*$ | **$5.99 \times 10^{-15}$** free-flight drift in `float64` |
| **Newton's Third Law Contact Impulses** | Compact-support proximity-gated symmetric impulse head | **$1.58\times$** lower Full-CAD contact error than BlackBox |
| **Unconditionally SPD Coupling Inertia** | Parallel-axis Schur-complement arm inertia ($m_{\text{arm}} \equiv 1$) | $M_g(q;\theta_b) \succeq S_{\text{arm}}(q) \succ 0$ for all $\theta_b > 0$ |
| **Label-Free OOD Inertia Identification** | Differentiable In-Context Conservation Least-Squares (**IC-CLS**) | Monotonic across $13.3\times$ mass ratios (**$\rho = 1.00$**); supports 6-DoF SPD & noise-robust multi-lag ID |
| **Real-Time Recoil-Compensated Control** | Learned Generalized Jacobian controller (**CoMo-GJM**) | **$>1\,\text{kHz}$** ($0.9\,\text{ms/step}$), matching a fair CAD oracle on `SpaceCapture` and **2× OOD SR** on NASA CAD |

---

## 💡 Method Overview

<div align="center">
  <img src="figures/fig_method_overview.png" width="96%" alt="CoMo-WM Architecture Overview" />
</div>

1. **In-Context Conservation Least-Squares (IC-CLS)** estimates unknown base mass and inertia directly from a short free-flight observation window ($K=16$ steps) in closed form — no mass labels, no privileged CAD parameters, and differentiable end-to-end.
2. **Coadjoint Strang Splitting** advances base pose, joint configuration, and target pose via exact $\operatorname{Ad}^*$ momentum transport coupled with an SPD Schur-complement manipulator inertia $S_{\text{arm}}(q)$ and coupling block $C_{bm}(q)$.
3. **Symmetric Impulse Gate** exchanges equal-and-opposite linear/angular impulses across robot–target contact while cleanly separating free-flight conservation from collision dynamics.
4. **CoMo-GJM (`>1 kHz`)** extracts the learned coupling matrix $\hat{C}_{bm}$ directly from CoMo-WM to solve a weighted recoil-compensated Jacobian QP with zero-shot test-time base-attitude Pareto control ($\lambda_{\text{att}}$).

---

## 🎬 Zero-Shot NASA CAD Capture

We validate zero-shot transfer on a **full-CAD NASA `CALIPSO` spacecraft bus** ($101\text{k}$ triangles) mounted with a **Kinova Gen3 7-DoF arm** and **Robotiq 2F-85 gripper**, capturing **four unseen NASA 3D CAD & JPL radar targets** (*1U CubeSat*, *Asteroid 4179 Toutatis*, *ISS Wrench*, *ISEE-3 Thruster*) alongside three coupled MuJoCo/MJX domains (`SpaceCapture`, `AquaGrasp`, `AeroGrasp`):

<div align="center">
  <img src="media/demo_4targets_showcase.gif" width="88%" alt="Zero-shot CoMo-WM Capture Across 4 Unseen NASA CAD & JPL Radar Targets" />
  <p><em>Zero-shot compliant bilateral capture across 4 unseen NASA targets with a single learned CoMo-WM model.</em></p>
</div>

<details>
<summary><b>📸 View Three Coupled Manipulation Domains (SpaceCapture · AquaGrasp · AeroGrasp)</b></summary>
<br/>
<div align="center">
  <img src="media/three_domains_gallery.png" width="90%" alt="SpaceCapture, AquaGrasp, and AeroGrasp Domains" />
</div>
</details>

---

## 📊 Benchmark Highlights

All numbers below are backed directly by saved JSON logs in [`runs/`](runs/) and match **Tables 1–3** of [arXiv:2612.14830](https://arxiv.org/abs/2612.14830).

### 1. Multi-Domain Open-Loop OOD Rollouts ($H=25$, 3 Seeds)

| Domain | Model | Target Pos (cm) ↓ | Target Rot (°) ↓ | Mass ID $r$ ↑ |
| :--- | :--- | :---: | :---: | :---: |
| **SpaceCapture** | BlackBox-MLP | $6.76 \pm 0.43$ | $5.90 \pm 0.18$ | $0.00 \pm 0.00$ |
| **SpaceCapture** | SoftPhysics-MLP (PINN) | $6.47 \pm 0.43$ | $5.86 \pm 0.18$ | $0.00 \pm 0.00$ |
| **SpaceCapture** | DeLaN ($SE(3)$) | $3.20 \pm 0.30$ | $5.26 \pm 0.12$ | $0.00 \pm 0.00$ |
| **SpaceCapture** | CoMo w/o IC-CLS | $20.66 \pm 22.8$ | $32.99 \pm 34.3$ | $-0.02 \pm 0.03$ |
| **SpaceCapture** | **CoMo-WM (Full)** | $2.14 \pm 0.10$ | $3.83 \pm 0.09$ | **$0.63 \pm 0.02$** |
| **SpaceCapture** | **CoMo-WM (Smooth)** | **$1.10 \pm 0.00$** | **$3.39 \pm 0.17$** | **$0.63 \pm 0.02$** |
| **AquaGrasp** | BlackBox-MLP / SoftPhysics | **$2.89$**–$3.03$ | $2.33$–$2.36$ | $0.00 \pm 0.00$ |
| **AquaGrasp** | **CoMo-WM ($\hat{d}_{\text{ext}}$)** | $3.16 \pm 0.41$ | **$2.30 \pm 0.05$** | **$0.72 \pm 0.02$** |
| **AeroGrasp** | BlackBox-MLP / SoftPhysics | $77.02$–$78.58$ | $83.72$–$83.92$ | $0.00 \pm 0.00$ |
| **AeroGrasp** | **CoMo-WM ($\hat{d}_{\text{ext}}$)** | **$23.49 \pm 0.90$** | **$34.69 \pm 1.16$** | — |

### 2. Closed-Loop Soft Capture on `SpaceCapture` (True MuJoCo, 200 ep/method for Analytic)

| Method | Static (SR/NE %) | Drift-Spin (SR/NE %) | Poinsot Tumble (SR/NE %) | OOD-Strong 2–3× Lighter (SR/NE %) |
| :--- | :---: | :---: | :---: | :---: |
| PPO-MJX (1M online) | 0.0 / 4.1 | — | 0.0 / 5.7 | — |
| BlackBox + MPPI | 53.3 / 93.3 | 20.0 / 100 | 40.0 / 60.0 | 6.7 / 60.0 |
| CoMo-WM + GJM-MPPI | 80.0 / 100 | 93.3 / 93.3 | 93.3 / 100 | 53.3 / 86.7 |
| Stage-1 Only + GJM | 0.0 / 86.0 | 0.0 / 84.0 | 0.0 / 80.0 | 0.0 / 78.0 |
| **CoMo-WM (Full) + CoMo-GJM** | **100 / 100** | **98.0 / 100** | **96.0 / 100** | **72.0 / 96.0** |
| *Fair CAD Oracle (Privileged)* | *100 / 100* | *98.0 / 100* | *96.0 / 100* | *74.0 / 100* |

### 3. Full-CAD NASA `CALIPSO` + Kinova Gen3 + Robotiq 2F-85 (4 Unseen Targets)

| Model / Controller | Open-Loop Pos (cm) ↓ | Open-Loop Rot (°) ↓ | $\cos(\hat{C}_{bm}, C_{bm}^*)$ ↑ | ID Capture SR/NE (%) | OOD 2–2.9× Capture SR/NE (%) | Control Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BlackBox-MLP (+ MPPI) | $10.81 \pm 0.70$ | $6.87 \pm 0.31$ | — | 0.0 / 43.0 | 0.0 / 41.7 | 4.3 ms |
| SoftPhysics-MLP | $10.35 \pm 0.71$ | $6.77 \pm 0.32$ | — | — | — | — |
| DeLaN ($SE(3)$) | $6.69 \pm 0.44$ | $5.04 \pm 0.13$ | — | — | — | — |
| CoMo-GJM w/o IC-CLS | — | — | — | 2.0 / 81.0 | 1.7 / 80.0 | **0.8 ms** |
| CoMo-GJM ($C_{bm}=0$) | — | — | — | 23.0 / 74.0 | 11.7 / 68.3 | 0.9 ms |
| **CoMo-WM (Full) + CoMo-GJM** | **$2.49 \pm 0.17$** | **$4.28 \pm 0.22$** | **$0.89 \pm 0.02$** | **30.0 / 73.0** | **23.3 / 56.7** | **0.9 ms (>1.1 kHz)** |
| *Fair CAD Oracle (Privileged)* | — | — | *1.00* | *56.0 / 98.0* | *48.3 / 91.7* | *0.1 ms* |

<details>
<summary><b>🛡️ Additional Stress Tests: Full 6-DoF Off-Diagonal Inertia & Velocity Noise Robustness</b></summary>

- **Full 6-DoF SPD Base Inertia IC-CLS**: On arbitrarily rotated asymmetric buses with non-zero products of inertia, 6-DoF IC-CLS cuts oracle-arm Frobenius error from **56.86% → 0.0001%** and transfers zero-shot at **66%–70% SR** (vs. 76% privileged oracle).
- **Zero-Retraining Noise-Robust Multi-Lag Inverse-Mass IC-CLS**: Under $\sigma_v = 1.5\,\text{cm/s}$ velocity noise, classical accel-FD RLS and 1-step IC-CLS collapse due to errors-in-variables attenuation ($r = -0.21$, 20% / 14% SR), whereas Multi-Lag Inverse-Mass IC-CLS maintains **$r = 0.59$** and **60% SR (100% NE)** — and still achieves **36% SR (98% NE)** at $\sigma_v = 3.0\,\text{cm/s}$ where both baselines drop to **0% SR**.

</details>

---

## 🚀 Quick Start

### 1. Environment Setup

> Tested on **Ubuntu 22.04**, **Python 3.10+**, **CUDA 12**, **NVIDIA RTX 4090**, **JAX ≥ 0.4.35**, and **MuJoCo / MJX ≥ 3.2.0**.

```bash
git clone git@github.com:AstroUpLab/CoMo-WM.git
cd CoMo-WM

python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. Verify Physics Conservation & Model Invariants (1-Minute Sanity Check)

```bash
# Verify simulator momentum conservation, multi-domain envs, and float64 SE(3) equivariance (5.99e-15)
PYTHONPATH=. python scripts/verify_momentum.py
PYTHONPATH=. python scripts/verify_multi_domain.py
PYTHONPATH=. python scripts/verify_como_wm_props.py
```

### 3. Regenerate All Paper Figures Directly from Included `runs/` Logs

```bash
PYTHONPATH=. python scripts/generate_unified_icml_figures.py
```

---

## 🧪 Full Paper Reproduction

<details>
<summary><b>Click to expand end-to-end training & evaluation commands for every table and figure</b></summary>

```bash
# 1. Analytic GJM-RNS oracle evaluation & offline SpaceCapture dataset collection
PYTHONPATH=. python scripts/eval_oracle.py
PYTHONPATH=. python scripts/collect_offline_data.py

# 2. Open-loop OOD generalization, 8-scale mass-ratio sweep, and 3-seed statistics (Table 1, Figs. 3 & 4)
PYTHONPATH=. python scripts/train_openloop_wm.py
PYTHONPATH=. python scripts/run_multiseed_and_ood_sweep.py
PYTHONPATH=. python scripts/run_extra_multiseed.py
PYTHONPATH=. python scripts/run_strong_accept_openloop.py

# 3. Multi-domain generalization on AquaGrasp & AeroGrasp (Table 1)
PYTHONPATH=. python scripts/run_multidomain_benchmark.py

# 4. Closed-loop CoMo-GJM, Latent MPPI, Online MBRL, Attitude Pareto & PPO-MJX (Table 2, Fig. 5)
PYTHONPATH=. python scripts/train_online_mbrl.py
PYTHONPATH=. python scripts/eval_closedloop_mppi.py
PYTHONPATH=. python scripts/eval_ood_strong_coupling.py
PYTHONPATH=. python scripts/run_strong_accept_closedloop50.py
PYTHONPATH=. python scripts/train_ppo_mjx.py

# 5. Full-CAD NASA CALIPSO + Kinova Gen3 + Robotiq 2F-85 4-target benchmark (Table 3, Fig. 6)
PYTHONPATH=. python scripts/run_fullcad_nasa_benchmark.py

# 6. Full 6-DoF SPD IC-CLS, Noise-Robust Multi-Lag IC-CLS vs. Accel-FD RLS, & Full-CAD DeLaN (Appendix B & D)
PYTHONPATH=. python scripts/run_icml_plus_experiments.py

# 7. Render showcase videos & filmstrips
PYTHONPATH=. python scripts/render_showcase_videos.py
PYTHONPATH=. python scripts/render_multi_object_showcase.py
```

</details>

---

## 📦 Repository Structure

```text
CoMo-WM/
├── como_wm/
│   ├── assets/          # MuJoCo MJCF scenes + NASA CALIPSO, Kinova Gen3, Robotiq 2F-85 & 4 NASA target meshes
│   ├── envs/            # Pure-JAX Lie-group/FK utilities, SpaceCapture-MJX, AquaGrasp/AeroGrasp, target library
│   ├── models/          # CoMoWorldModel, IC-CLS (3-DoF / 6-DoF / Multi-Lag), Strang splitting, SE(3) DeLaN
│   ├── planning/        # CoMo-GJM (>1 kHz recoil-compensated QP), GPU Latent MPPI, SE(3)-invariant PolicyPrior
│   └── baselines/       # Fair/privileged analytic GJM-RNS oracle & pure-JAX GPU PPO-MJX baseline
├── scripts/             # Verification, data collection, training, OOD sweeps, full-CAD NASA eval, plotting & rendering
├── runs/                # Saved JSON logs backing every table and figure in the paper
├── figures/             # Publication vector PDF and PNG figures
├── media/               # Autoplay demo GIFs, showcase MP4s, and multi-object capture filmstrips
├── paper/               # Complete arXiv LaTeX source (main.tex, references.bib, icml2027.sty), proofs & main.pdf
└── pyproject.toml
```

---

## 🌐 Astroup Lab Open-Source Ecosystem

Explore our full suite of open-source projects for **space embodied AI, orbital manipulation, and AI-for-Spacecraft design** ([astroup.com](https://astroup.com)):

| Project | Domain | Highlights & Paper | Stars |
| :--- | :--- | :--- | :---: |
| **[CoMo-WM](https://github.com/AstroUpLab/CoMo-WM)** *(this repo)* | Orbital Manipulation & World Models | Conservation-structured $SE(3)\times\mathfrak{se}(3)^*$ hybrid world model, label-free IC-CLS & $>1\,\text{kHz}$ `CoMo-GJM` ([arXiv:2612.14830](https://arxiv.org/abs/2612.14830)) | [![Stars](https://img.shields.io/github/stars/AstroUpLab/CoMo-WM?style=flat-square)](https://github.com/AstroUpLab/CoMo-WM) |
| **[AstroBench](https://github.com/AstroUpLab/AstroBench)** | Space Manipulation Benchmark | Free-floating capture & ISS cabin manipulation benchmark (8,414 objects, 5 cabins, MELFI & RRM workcells; [arXiv:2610.31064](https://arxiv.org/abs/2610.31064)) | [![Stars](https://img.shields.io/github/stars/AstroUpLab/AstroBench?style=flat-square)](https://github.com/AstroUpLab/AstroBench) |
| **[SatDesign Studio](https://github.com/AstroUpLab/dsh-satdesign-studio)** | Spacecraft Conceptual Design | Zero-dependency Python + 60 FPS WebGL Phase 0/A smallsat workbench & `dsh` plugin (MDO, 16×16 thermal CAE, 8K Earth, STEP/STL) | [![Stars](https://img.shields.io/github/stars/AstroUpLab/dsh-satdesign-studio?style=flat-square)](https://github.com/AstroUpLab/dsh-satdesign-studio) |
| **[SatDesign-Bench](https://github.com/AstroUpLab/satdesign-bench)** | AI4S Spacecraft Benchmark | Open 4-tier (`L1–L4`) benchmark for spacecraft MDO & AI4S co-design agents across 77 real orbiting satellites | [![Stars](https://img.shields.io/github/stars/AstroUpLab/satdesign-bench?style=flat-square)](https://github.com/AstroUpLab/satdesign-bench) |

Related papers: [Contact Is Not Capture (arXiv:2611.37278)](https://arxiv.org/abs/2611.37278) · [Foundation Models for Autonomous Space Robotics (arXiv:2610.23068)](https://arxiv.org/abs/2610.23068) · 🌐 [astroup.com](https://astroup.com)

---

## ⭐ Star History

<a href="https://star-history.com/#AstroUpLab/CoMo-WM&Date">
  <img src="https://api.star-history.com/svg?repos=AstroUpLab/CoMo-WM&type=Date" alt="Star History Chart" width="680" />
</a>

---

## 📝 Citation

If you find **CoMo-WM** useful in your research, please consider giving this repository a ⭐ and citing our paper:

```bibtex
@article{wang2026comowm,
  title   = {CoMo-WM: Conservation-Structured Hybrid World Models for Free-Floating Coupled Manipulation},
  author  = {Wang, Zizhe and Deng, Jia and Zhang, Yunjian and Yan, Mengyi},
  journal = {arXiv preprint arXiv:2612.14830},
  year    = {2026}
}
```
