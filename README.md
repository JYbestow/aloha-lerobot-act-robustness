<div align="center">

# ALOHA LeRobot Manipulation Robustness Benchmark

**English** | [简体中文](README_zh.md)

**Visuomotor Imitation Learning (ACT vs. Diffusion Policy) · Flow-Matching VLA Fine-Tuning (π0.5 LoRA & SmolVLA) · 4-Condition OOD Stress-Testing & ODE Step Acceleration · Closed-Loop DR Pipeline (`LeRobotDataset v3.0`) & PPO Baseline**

[![Python 3.12](https://img.shields.io/badge/Python-3.12.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11+cu128](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu128-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LeRobot 0.7.1](https://img.shields.io/badge/HuggingFace-LeRobot%200.7.1-FFD21E?logo=huggingface&logoColor=black)](https://github.com/huggingface/lerobot)
[![MuJoCo / gym_aloha](https://img.shields.io/badge/Sim-MuJoCo%20%2F%20gym__aloha-0072B2)](https://github.com/huggingface/gym-aloha)
[![GPU RTX 5060 8GB / 4090D 24GB](https://img.shields.io/badge/GPU-RTX%205060%208GB%20%2F%204090D%2024GB-76B900?logo=nvidia&logoColor=white)](#-hardware--environment)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Visual Demos](#-visual-demos-side-by-side) ·
[Key Takeaways](#-tldr-key-empirical-findings) ·
[Engineering Architecture](#-repository-structure--engineering-modules) ·
[Benchmark Tables](#-quantitative-benchmark-results) ·
[π0.5, SmolVLA & PPO Extensions](#-extension-flow-matching-vla-π05--smolvla--on-policy-rl-ppo) ·
[Failure & Pitfall Post-Mortem](#-engineering-post-mortem--pitfall-log) ·
[Quick Start](#-quick-start--reproduction)

</div>

---

## Overview

Most entry-level robotic manipulation demos stop at running an official checkpoint on an in-distribution (ID) scene. This repository builds a **complete, reproducible visuomotor imitation-learning & VLA engineering benchmark** on dual-arm MuJoCo ALOHA (`AlohaTransferCube-v0` and contact-rich `AlohaInsertion-v0`), executed primarily on native Windows with a single **8 GB RTX 5060 Laptop GPU** (`sm_120`), with the **4.14B π0.5** extension benchmarked on a single **24 GB RTX 4090 D GPU**:

1. **Controllable 4-Condition OOD Evaluator** ([eval_perturbed.py](scripts/eval_perturbed.py)): Orthogonally injects **spatial OOD**, **visual perturbations** (photometric shift + Gaussian noise + `±8 px` translation jitter), and **physics perturbations** (`0.35` low friction + `2×–3×` heavier payload + `0.85×` actuator gain decay) while logging stage rewards (`R0/R1/R2/R4`), second-order action smoothness (`d2`), GPU-synchronized effective policy throughput (`step/s`), and `p99` chunk-replanning latency.
2. **Closed-Loop Domain Randomization (DR) Data Pipeline** ([collect_dr_data.py](scripts/collect_dr_data.py) & [merge_lerobot_datasets.py](scripts/merge_lerobot_datasets.py)): Generates 14-DoF bimanual trajectories with a real-time Mocap scripted expert, converts gripper commands into real clamping forces (`normalize_puppet_gripper_position`), verifies closed-loop joint-space execution (`max_reward == 4`), filters **50 verified DR episodes** from 523 attempts, and streams a unified **100-episode H.264 `LeRobotDataset v3.0`** (`Mix-100`).
3. **Systematic Mechanism Ablation & Head-to-Head Policy Benchmark**: Quantifies ACT (`chunk_size`, `Open-Loop` vs. `RHC-20` vs. `Temporal Ensembling`, data scaling $N \in \{10, 25, 50\}$, photometric-only vs. affine augmentation, `Mix-100`) against **Diffusion Policy** (`DDPM-100` vs. `DDIM-16`) across both handover and millimeter-scale peg-in-hole assembly.
4. **Native Windows + Blackwell (`sm_120`) Compatibility Patch** ([patches/lerobot_windows_compat.patch](patches/lerobot_windows_compat.patch)): Minimal 4-file patch (`+21 / -10` LOC) resolving Hub `WindowsPath` backslash bugs, symlink `WinError 1314`, OpenBLAS multiprocessing crashes, and PyAV `libdav1d` multi-threaded native OOM.
5. **Flow-Matching VLA Fine-Tuning (π0.5 & `SmolVLA`) & On-Policy RL (`PPO`) Extensions** ([eval_pi05_ood_and_steps.py](scripts/eval_pi05_ood_and_steps.py), [run_pi05_lora_and_ablations.sh](scripts/run_pi05_lora_and_ablations.sh), [run_smolvla_comparison.ps1](scripts/run_smolvla_comparison.ps1), [train_reacher_ppo.py](scripts/train_reacher_ppo.py)): Controlled adaptation of 4.14B π0.5 (`pi05_base`, `QUANTILES` normalization) on a single 24 GB RTX 4090 D comparing **Zero-Shot (`0%`) vs. Frozen-VLM Expert-Only (`5%`) vs. LoRA `all-linear` (`75% / 70%`)**, plus 4-condition OOD stress-testing and **5× ODE step reduction (`10 → 2` steps: `p99 505.5 ms → 191.0 ms`, `90%` ID)**; complemented by 450M `SmolVLA` action-expert fine-tuning on 8 GB VRAM (`1.95 GiB`, `0/20 → 9/20 & 6/20`) and a dual-seed `PPO` `Reacher-v5` baseline.

---

## ⚡ At-a-Glance: 4-Generation Policy Benchmark (`AlohaTransferCube-v0`, 50 Demos)

| Policy Family | Params (Trainable) | Hardware & VRAM | Standard ID (20 eps) | Visual OOD | `p99` Chunk Latency | Key Engineering Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ACT** *(CVAE + Transformer)* | `52M` (`52M`) | RTX 5060 8 GB (`2.10 GB`) | **`100.0%`** *(Photo RHC-20)* | **`55.0%`** *(OL)* / `0%` *(RHC)* | **`11.6 ms`** | Fastest convergence (10K), well within 50 Hz; `TE` cuts jitter `26×` |
| **Diffusion Policy** *(1D UNet)* | `76.4M` (`76.4M`) | RTX 5060 8 GB (`4.91 GB`) | `95.0%` *(DDPM)* / `70%` *(DDIM)* | `5.0%` *(DDIM-16)* | `921.6 ms` / `129.1 ms` | Sharp accuracy-latency cliff: `DDIM-16` speeds up `7.1×` but loses `-25%` ID & `10.7×` jitter |
| **SmolVLA** *(Flow-Matching VLA)* | `450M` *(Expert)* | RTX 5060 8 GB (`1.95 GiB`) | `45.0%` / `30.0%` *(dual seed)* | — | — | Consumer 8 GB VRAM VLA loop (`0/20 → 9/20 & 6/20` in 5K `bs=1`) |
| **π0.5 LoRA** *(Flow-Matching VLA)* | `4.14B` (`46.1M` LoRA) | RTX 4090 D 24 GB (`13.18 GB`) | **`75.0%` / `70.0%`** *(10-step)*<br/>**`90.0%`** *(2-step ODE)* | **`30.0%`** *(no aug)* | `505.5 ms` → **`191.0 ms`** *(2-step)* | LoRA `all-linear` unlocks Frozen-VLM bottleneck (`5% → 75%`); **5× ODE cut speeds up `2.65×` with zero collapse** |

---

## 🎬 Visual Demos (Side-by-Side)

All clips are synchronized side-by-side (`2×` playback, 15 fps, two-pass FFmpeg palette optimization) generated directly from evaluation rollouts via [make_comparison_gifs.py](scripts/make_comparison_gifs.py).

<table>
  <tr>
    <th width="50%">1. Physics OOD: Baseline vs. DR-Enhanced ACT</th>
    <th width="50%">2. TransferCube: ACT Photo RHC-20 vs. Diffusion DDPM-100</th>
  </tr>
  <tr>
    <td align="center">
      <img src="figures/gif1_ood_physics_baseline_vs_dr.gif" width="100%" alt="Physics OOD: Baseline FAIL vs DR-Enhanced SUCCESS"/>
      <sub><b>Physics OOD</b> (<code>fric=0.35</code>, <code>3×</code> mass, <code>0.85×</code> gain): Baseline ACT fails to lift (<code>0/20</code>), while DR-trained ACT lifts against slip/weight and completes handover.</sub>
    </td>
    <td align="center">
      <img src="figures/gif2_act_vs_diffusion_transfer.gif" width="100%" alt="ACT Photo RHC-20 vs Diffusion DDPM-100"/>
      <sub><b>Head-to-Head</b>: ACT Photo RHC-20 hits <b>100% ID</b> at <b>906 Hz</b> (<code>p99=11.6 ms</code>); Diffusion 20K DDPM-100 reaches <b>95% ID</b> at <b>33.9 Hz</b> (<code>p99=921.6 ms</code> stall per 32 steps).</sub>
    </td>
  </tr>
  <tr>
    <th colspan="2">3. Contact-Rich Precision Assembly (<code>AlohaInsertion-v0</code>, 400 steps): Open-Loop vs. RHC-20</th>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="figures/gif3_insertion_act_ol_vs_rhc20.gif" width="76%" alt="AlohaInsertion ACT Open-Loop vs RHC-20"/>
      <br/>
      <sub><b>Mode Inversion in Precision Contact</b>: Although RHC-20 boosts <code>TransferCube</code> ID from <code>70% → 95%</code>, on millimeter-tolerance <code>AlohaInsertion-v0</code> replanning every 20 steps spikes action jitter by <b>7.3×</b> (<code>d2: 0.001035 → 0.007525</code>), crashing ID from <b>35% → 5%</b>.</sub>
    </td>
  </tr>
</table>

---

## 🔑 TL;DR Key Empirical Findings

- **Photometric-Only ACT + RHC-20 reaches `100.0%` ID (20/20) & `25.0%` Spatial OOD in 10K steps**, whereas LeRobot's default `RandomAffine` breaks pixel-to-joint alignment and inflates action jitter by **4.9×** (`d2: 0.007703 → 0.003337` after removing affine).
- **RHC-20 is a double-edged sword**: Receding-horizon replanning (`n_action_steps=20`) eliminates missed grasps on `TransferCube` ID (`70% → 95%`, `R0=0`), yet collapses to `0%` under `±8 px` visual translation jitter and causes a **7.3× jitter blow-up** (`35% → 5%`) on contact-rich `AlohaInsertion-v0`.
- **Temporal Ensembling (`m=0.01`) cuts action jitter by `26×`** (`d2: 0.001571 → 0.000060` on `TransferCube`; `0.001035 → 0.000040` on `Insertion`) while lifting `TransferCube` ID from `70% → 80%`, at the cost of reducing effective frequency from `1036 Hz → 86.4 Hz`.
- **ACT vs. Diffusion Policy on 8 GB VRAM**: ACT (`52M`, `2.10 GB` VRAM) converges **2× faster** (`10K` vs. `20K`), stays well above the **50 Hz real-time budget** (`p99 = 10.4–17.5 ms`), and outperforms Diffusion on 50-demo `AlohaInsertion-v0` (`35%` vs. `20%` ID). Diffusion (`76.4M`, `4.91 GB` VRAM) exhibits a sharp accuracy-latency cliff: `DDPM-100` reaches `95%` ID with smooth trajectories (`d2=0.000405`) but stalls **`921.6 ms` (`33.9 Hz` < 50 Hz)**, while `DDIM-16` speeds up `7.1×` (`217.9 Hz`) at the cost of `-25%` ID and `10.7×` higher jitter (and `0%` on `Insertion`).
- **Closing Experiment (`Mix-100 20K`: 50 Scripted + 50 DR)**: Merging 50 fast scripted demos (~220 steps) with 50 slow high-grip DR demos (~320 steps) rescues pure-DR ID from `15–20% → 85.0%` (Open-Loop), while exposing deterministic `z=0` ACT's boundary on heterogeneous dual-expert data—`RHC-20` oscillates between fast/slow modes on ID (`15%`), yet breaks the `0%` visual ceiling (`25.0%`) and achieves `10.0%` physics OOD (`8/20` heavy-object lifts).
- **π0.5 (4.14B) LoRA `all-linear` vs. Frozen-VLM & Flow-Matching ODE Acceleration (RTX 4090 D 24 GB)**: On `AlohaTransferCube-v0` (50 demos, `QUANTILES` normalization), freezing PaliGemma (`train_expert_only=true`, `693M` trainable, `lr=2.5e-5`, 3K steps) stalls at `5.0%` (`1/20`) on both seed sets despite `loss → 0.007`, whereas **LoRA `all-linear` (`r=16`, `46.1M` trainable, `lr=2e-4`, 2K steps, `13.18 GB` VRAM)** unfreezes SigLIP + PaliGemma + Action Expert and jumps handover success to **`75.0%` (`15/20`, seeds 1000–1019)** and **`70.0%` (`14/20`, seeds 2000–2019)**—surpassing SmolVLA-5K (`45% / 30%`). Cutting Flow-Matching ODE steps **5× (`10 → 2`, zero retraining)** speeds up `p99` chunk latency **2.65× (`505.5 ms → 191.0 ms`)** and improves smoothness (`d2: 0.001479 → 0.001040`) with zero accuracy collapse (`18/20 = 90.0%` ID), directly contrasting Diffusion Policy's `DDPM-100 → DDIM-16` cliff.
- **Flow-Matching VLA Short-Budget Fine-Tuning (`SmolVLA`, 450M, `1.95 GiB` VRAM)**: Freezing the VLM backbone and updating only the Flow-Matching Action Expert + State Projection (`bs=1`) lifts `AlohaTransferCube-v0` handover success from `0/20` (pretrained baseline and `1K` steps) to **`9/20` (`45.0%`, seeds 1000–1019)** and **`6/20` (`30.0%`, seeds 2000–2019)** at `5K` steps (logged Flow-Matching MSE loss `2.192 → 0.034`), clearly separating offline loss convergence from closed-loop task completion.
- **Note on Throughput Metric**: Effective frequency (`step/s` / `Hz` in Table 3) measures offline policy-call throughput (`chunk_size / chunk_inference_time`) on RTX 5060 Laptop rather than real-robot hardware control loop rate; `p99` single-chunk latency directly reflects real-time blocking risk against a 50 Hz (`20 ms`) budget.

---

## 🧩 Repository Structure & Engineering Modules

```text
aloha-vla-manipulation-benchmark/
├── figures/                                   # 11 publication-grade PNGs + 3 side-by-side GIFs
│   ├── gif1_ood_physics_baseline_vs_dr.gif
│   ├── gif2_act_vs_diffusion_transfer.gif
│   ├── gif3_insertion_act_ol_vs_rhc20.gif
│   ├── fig1_act_mechanism_ablations.png
│   ├── fig2_ood_robustness_matrix.png
│   ├── fig3_failure_stage_breakdown.png
│   ├── fig4_smoothness_vs_success_pareto.png
│   ├── fig5_act_vs_diffusion_head2head.png
│   ├── fig6_smolvla_training_curves.png       # SmolVLA 1K vs 5K Flow-Matching loss & LR schedule
│   ├── fig7_smolvla_eval_comparison.png       # SmolVLA Base / 1K / 5K dual-seed evaluation
│   ├── fig8_ppo_reacher_seed42.png            # PPO Reacher-v5 learning curve (seed 42)
│   ├── fig9_ppo_reacher_seed43.png            # PPO Reacher-v5 learning curve (seed 43)
│   ├── fig10_pi05_adaptation_and_ood.png      # π0.5 Frozen-VLM vs LoRA all-linear + 4-condition OOD
│   └── fig11_pi05_ode_step_ablation.png       # π0.5 Flow-Matching ODE steps (10/5/2) vs Diffusion cliff
├── patches/
│   └── lerobot_windows_compat.patch           # 4-file (+21/-10 LOC) Windows + libdav1d patch for LeRobot 0.7.1
├── results/                                   # Consolidated CSV/JSON benchmark records (ACT, Diffusion, π0.5, SmolVLA, PPO)
│   ├── README.md
│   ├── act_diffusion_summary.csv              # 70-row summary across all 26 ACT / Diffusion / Mix-100 / Insertion runs
│   ├── smolvla_summary.csv                    # SmolVLA Base / 1K / 5K dual-seed evaluations
│   ├── ppo_reacher_summary.csv                # PPO Reacher-v5 dual-seed before/after records
│   ├── pi05_stage1/
│   └── pi05_lora_2k/
├── scripts/
│   ├── eval_perturbed.py                      # 4-condition OOD evaluator (ACT & Diffusion, TransferCube & Insertion)
│   ├── eval_pi05_ood_and_steps.py             # π0.5 PEFT-merged 4-condition OOD & ODE step ablation evaluator
│   ├── run_pi05_frozen_vlm_3k.sh              # Cloud 4090 D π0.5 zero-shot & frozen-VLM 3K runner
│   ├── run_pi05_lora_and_ablations.sh         # Cloud 4090 D π0.5 LoRA all-linear 2K + OOD + ODE step runner
│   ├── plot_pi05_results.py                   # Auto-generates Figs 10–11 from logs & CSVs
│   ├── collect_dr_data.py                     # Closed-loop Mocap expert + joint-space verification + H.264 DR writer
│   ├── merge_lerobot_datasets.py              # Single-thread PyArrow+PyAV dataset merger -> Mix-100 LeRobotDataset v3.0
│   ├── plot_ablations.py                      # Auto-generates Figs 1–5 directly from results.json
│   ├── make_comparison_gifs.py                # Two-pass FFmpeg synchronized side-by-side GIF generator
│   ├── run_smolvla_comparison.ps1             # Controlled SmolVLA Base / 1K / 5K dual-seed evaluation runner
│   ├── summarize_smolvla_budget.py            # Parses SmolVLA training logs & eval JSONs into Figs 6–7 + summary CSV/JSON
│   ├── train_reacher_ppo.py                   # Reproducible Stable-Baselines3 PPO baseline on MuJoCo Reacher-v5
│   └── run_*_queue.ps1                        # Unattended 5K-resume queues for ACT, Diffusion, Insertion & Mix-100
├── .gitignore
├── LICENSE
├── README.md                                  # English README
└── README_zh.md                               # 简体中文 README
```

### Core Engineering Design Highlights

| Module | Design Details |
| :--- | :--- |
| **4-Condition OOD Evaluator** ([eval_perturbed.py](scripts/eval_perturbed.py)) | Resets exact MuJoCo physics before every episode (`geom_friction`, `body_mass`, `actuator_gainprm`); supports `--task gym_aloha/AlohaTransferCube-v0` & `AlohaInsertion-v0`; overrides `max_episode_steps=400` to prevent `gym_aloha`'s silent 300-step truncation; logs per-episode stage rewards, `d2` smoothness $\frac{1}{T-2}\sum \|a_{t+2} - 2a_{t+1} + a_t\|_2^2$, and CUDA-synced `p99` chunk latency. |
| **Closed-Loop DR Data Pipeline** ([collect_dr_data.py](scripts/collect_dr_data.py)) | Samples wide initial box pose (`x∈[-0.03, 0.23]`, `y∈[0.37, 0.63]`), friction (`[0.40, 1.0]`), mass (`[0.05, 0.13] kg`), and actuator gain (`[0.85, 1.05]×`). Tracks live grasped box XYZ at `t=240` for dynamic left-arm handover, replaces gripper targets via `normalize_puppet_gripper_position(gripper_ctrl)` for real clamping force, replays in joint space, and writes only verified `max_reward >= 4.0` rollouts in H.264 `LeRobotDataset v3.0`. |
| **Zero-Leak Dataset Merger** ([merge_lerobot_datasets.py](scripts/merge_lerobot_datasets.py)) | Streams Parquet via PyArrow + single-threaded sequential PyAV decode (`vstream.thread_count = 1`) with strict 1-to-1 frame/row assertions (40,000 frames / 100 episodes), re-encoding unified H.264 video and recomputing global `meta/stats.json`. |

---

## 📊 Quantitative Benchmark Results

All metrics are aggregated directly from deterministic 20-episode evaluation runs (`seed=1000..1019`, `max_steps=400`).

### Table 1: ACT Mechanism & Data-Scale Ablations (`AlohaTransferCube-v0`, ID, 10K steps)

> Stage reward taxonomy: `R0` = missed grasp / no contact, `R1` = touched only, `R2` = lifted by right arm but dropped during handover, `R4` = bimanual handover success (`R3=0` across all runs).

| Experiment | `chunk_size` | Inference Mode (`n_action_steps`) | Demos ($N$) | ID Success (%) | Smoothness `d2` (↓ better) | Stage Breakdown (`R0 / R1 / R2 / R4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline-10** | 10 | Open-Loop (`k=10`) | 50 | **5.0%** (1/20) | `0.005588` | `9 / 5 / 5 / 1` — severe compounding error & jitter |
| **Baseline-50** | 50 | Open-Loop (`k=50`) | 50 | **40.0%** (8/20) | `0.001054` | `2 / 3 / 7 / 8` — lifts reliably, fails at handover (`R2=7`) |
| **Baseline-100 (Default)** | 100 | Open-Loop (`k=100`) | 50 | **70.0%** (14/20) | `0.001571` | `2 / 1 / 3 / 14` — long horizon suppresses early drift |
| **Baseline-100 + RHC-20** | 100 | RHC (`k=20`) | 50 | **95.0%** (19/20) | `0.001407` | `0 / 0 / 1 / 19` — closed-loop correction eliminates `R0` |
| **Baseline-100 + TE** | 100 | TE (`k=1, m=0.01`) | 50 | **80.0%** (16/20) | **`0.000060`** | `2 / 1 / 1 / 16` — **26× smoother**, `+10%` ID |
| **Data-Scale-10** | 100 | Open-Loop (`k=100`) | 10 | **40.0%** (8/20) | `0.001612` | `5 / 5 / 2 / 8` — insufficient workspace coverage |
| **Data-Scale-25** | 100 | Open-Loop (`k=100`) | 25 | **80.0%** (16/20) | `0.001675` | `3 / 0 / 1 / 16` — 2× per-demo epochs under 10K cap (ID saturated) |

<p align="center">
  <img src="figures/fig1_act_mechanism_ablations.png" width="96%" alt="Figure 1: ACT Core Mechanism and Data-Scale Ablations"/>
  <br/>
  <em>Figure 1: ACT mechanism ablations — chunk size, inference mode (Open-Loop / RHC-20 / TE), and fixed-budget data scaling.</em>
</p>

<p align="center">
  <img src="figures/fig4_smoothness_vs_success_pareto.png" width="84%" alt="Figure 4: Action Smoothness vs Success Rate Pareto Frontier"/>
  <br/>
  <em>Figure 4: Action smoothness (log-scale <code>d2</code>) vs. ID success rate Pareto frontier across all ACT configurations.</em>
</p>

---

### Table 2: 4-Condition OOD Generalization Matrix (`AlohaTransferCube-v0`, 20 seeds/condition)

> First 6 columns use a uniform `10K`-step budget; the closing `Mix-100` experiment (`50 Scripted + 50 DR`) uses `20K` steps with photometric-only augmentation.

| Evaluation Condition | Baseline OL (`k=100`) | Baseline RHC-20 | Photo-Only OL (`k=100`) | Photo-Only RHC-20 | Enhanced v1 (DR50+Affine) | Enhanced v2 (DR50+Photo) | **Mix-100 20K (`OL / RHC-20`)** | Diagnostic Summary |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Standard ID** | 70.0% (14/20) | 95.0% (19/20) | 85.0% (17/20) | **100.0%** (20/20) | 20.0% (4/20) | 15.0% (3/20) | **`85.0%` / `15.0%`** *(TE `70%`)* | Photo-Only pushes RHC-20 to **20/20**; `Mix-100 OL` rescues pure DR (`15–20% → 85%`), while `Mix-100 RHC-20` suffers dual-expert mode switching |
| **2. Spatial OOD** *(outer ring)* | 20.0% (4/20) | 15.0% (3/20) | 15.0% (3/20) | **25.0%** (5/20) | 10.0% (2/20) | 10.0% (2/20) | `5.0%` / `5.0%` | Photo-Only RHC-20 achieves best spatial extrapolation (`25%`); failures concentrate in initial approach (`R0`) |
| **3. Visual Perturb** *(color + noise + `±8px`)* | 50.0% (10/20) | 0.0% (0/20) | **55.0%** (11/20) | 0.0% (0/20) | 15.0% (3/20) | 10.0% (2/20) | `35.0%` / **`25.0%`** | Pure-scripted RHC-20 collapses to `0%` (`±8px` shift + noise); `Mix-100 RHC-20` breaks the ceiling (`0% → 25%`) |
| **4. Physics Perturb** *(`0.35` fric + `3×` mass + `0.85×` gain)* | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | **10.0%** (2/20) | 0.0% (0/20) | `0.0%` / **`10.0%`** *(`R≥2`: `8/20`)* | All pure-scripted models fail to lift (`R0=20/20`); DR & `Mix-100 RHC-20` lift heavy/slippery cubes (`6/20–12/20` lifts, `10%` handover) |

<p align="center">
  <img src="figures/fig2_ood_robustness_matrix.png" width="94%" alt="Figure 2: 4-Condition OOD Robustness Matrix"/>
  <br/>
  <em>Figure 2: 4-condition OOD robustness heatmap highlighting RHC-20 visual inversion and DR heavy-cube lifting recovery.</em>
</p>

<p align="center">
  <img src="figures/fig3_failure_stage_breakdown.png" width="94%" alt="Figure 3: Failure Stage Breakdown"/>
  <br/>
  <em>Figure 3: Quantitative task-stage breakdown (<code>R0</code> Missed / <code>R1</code> Touched / <code>R2</code> Dropped / <code>R4</code> Success) across experiments.</em>
</p>

---

### Table 3: Head-to-Head Dual-Algorithm Benchmark (ACT vs. Diffusion Policy) & `AlohaInsertion-v0`

| Metric | ACT OL / Photo RHC-20 / TE (`10K`) | Diffusion DDIM-16 (`10K → 20K`) | Diffusion DDPM-100 (`20K`) | Precision Assembly: `AlohaInsertion-v0` *(400 steps)* |
| :--- | :---: | :---: | :---: | :---: |
| **Standard ID Success (%)** | `70.0%` / **`100.0%`** / `80.0%` | `0.0%` → **`70.0%`** | **`95.0%`** (19/20) | **ACT OL `35.0%`** *(built-in 400-step `50%`)* / TE `25%` / RHC-20 `5%` vs. **Diff DDPM `20.0%`** / DDIM `0.0%` |
| **OOD 3-Cond Mean (%)** | **`23.3%`** (`OL`) / `8.3%` (`RHC-20`) | `0.0%` → `1.7%` (`0/5/0%`) | — *(ID benchmark)* | **ACT OL `31.7%`** (`50% / 45% / 0%`) vs. ACT RHC-20 `1.7%` / Diff DDIM-16 `0.0%` |
| **Effective Policy Throughput (step/s)** | **`1036`** / **`906`** / `86.4` | `217.9` | `33.9` *(below 50 Hz)* | **ACT OL `1254`** / TE `73.6` vs. Diff DDPM `38.7` / DDIM `213.8` |
| **Peak Chunk Latency (`p99`)** | **`10.4 ms`** / **`11.6 ms`** / `17.5 ms` | `129.1 ms` | **`921.6 ms`** *(~0.9 s stall / 32 steps)* | **ACT OL `10.3 ms`** / TE `23.5 ms` vs. Diff DDPM `797.3 ms` / DDIM `145.3 ms` |
| **Peak Training VRAM (GB)** | **`2.10 GB`** (`52M`, `bs=8`) | `4.91 GB` (`76.4M`, `240×320`, `256-512-1024`) | `4.91 GB` | **ACT `2.10 GB`** vs. **Diffusion `4.91 GB`** |
| **Action Smoothness `d2` (↓)** | `0.001571` / `0.001526` / **`0.000060`** | `0.046945` → `0.004342` | **`0.000405`** *(10.7× smoother than DDIM)* | **ACT TE `0.000040`** / OL `0.001035` / RHC-20 `0.007525` vs. Diff DDPM `0.002067` / DDIM `0.007029` |
| **Training Steps to Converge** | **`10,000`** | `20,000` *(0% at 10K)* | `20,000` | **ACT `10K`** *(avg max reward `3.35`)* outperforms **Diff `20K`** *(`1.65`)* |

<p align="center">
  <img src="figures/fig5_act_vs_diffusion_head2head.png" width="96%" alt="Figure 5: ACT vs Diffusion Policy Head-to-Head Comparison"/>
  <br/>
  <em>Figure 5: Head-to-head comparison of ACT vs. Diffusion Policy across convergence efficiency, 50 Hz real-time latency budget, and 4D engineering radar.</em>
</p>

---

## 🤖 Extension: Flow-Matching VLA (π0.5 & `SmolVLA`) & On-Policy RL (`PPO`)

To complement the ACT vs. Diffusion Policy benchmark, we evaluate **4.14B π0.5** on a single 24 GB cloud RTX 4090 D (comparing Frozen-VLM vs. LoRA `all-linear`, 4-condition OOD generalization, and 5× ODE step acceleration), alongside **450M `SmolVLA`** on the local 8 GB RTX 5060 Laptop and a dual-seed **PPO** continuous-control baseline.

### 1. π0.5 (4.14B) LoRA Adaptation, 4-Condition OOD & ODE Step Acceleration (`AlohaTransferCube-v0`, RTX 4090 D 24 GB)

- **Setup** ([run_pi05_lora_and_ablations.sh](scripts/run_pi05_lora_and_ablations.sh), [eval_pi05_ood_and_steps.py](scripts/eval_pi05_ood_and_steps.py)): Starts from pretrained `lerobot/pi05_base` (PaliGemma 3B + Gemma 300M Action Expert, `bf16` + gradient checkpointing, `chunk_size=50`, `empty_cameras=2`, `observation.images.top → observation.images.base_0_rgb`), with exact `q01/q99` quantiles computed from the 20,000-frame ALOHA dataset to preserve native π0.5 **`QUANTILES` normalization** and 256-bin state-in-prompt tokenization.

| π0.5 Variant | Trainable Params | Peak VRAM | Steps / Batch | Seeds `1000..1019` | Seeds `2000..2019` | Diagnostic Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`pi05_base` Zero-Shot** | `0` | — | `0` | `0/20` (`0.0%`) | `0/20` (`0.0%`) | Unadapted 3-camera VLA cannot transfer zero-shot to single-cam MuJoCo ALOHA |
| **Frozen-VLM Expert-Only** (`lr=2.5e-5`) | `693M` | `12.85 GB` | `3,000` (`bs=4`) | `1/20` (`5.0%`) | `1/20` (`5.0%`) | Loss drops `0.159 → 0.007` (`5/20` lifts), but frozen SigLIP/PaliGemma + low LR starves visual-spatial adaptation (RHC-20 also `0%`) |
| **LoRA `all-linear`** (`r=16, α=32, lr=2e-4`) | **`46.1M`** | **`13.18 GB`** | **`2,000`** (`bs=8`) | **`15/20` (`75.0%`)** | **`14/20` (`70.0%`)** | Adapting SigLIP + PaliGemma + Action Expert jointly (`loss 0.127 → 0.003`) jumps handover **`5% → 75% / 70%`** |

- **4-Condition OOD Stress-Test (`pi05` LoRA `all-linear` 2K, merged weights, 10-step ODE, 20 eps/cond, seeds `1000..1019`)**:
  - **Standard ID**: **`75.0%`** (`15/20`, `avg_max_r=3.30`, `d2=0.001479`, `p99=505.5 ms`)
  - **Spatial OOD** *(outer ring)*: **`5.0%`** (`1/20`, `avg_max_r=0.45`) — confirms 4B VLM pretraining does not substitute for workspace data coverage on 50 single-camera demos.
  - **Visual Perturb** *(color + noise + `±8 px`)*: **`30.0%`** (`6/20`, `avg_max_r=1.80`) — outperforms ACT RHC-20 (`0%`) and Diffusion DDIM-16 (`5%`) without any photometric data augmentation during training.
  - **Physics Perturb** *(`0.35` fric + `3×` mass + `0.85×` gain)*: **`0.0%`** (`0/20`) — confirms physical Domain Randomization remains indispensable for contact/dynamics shifts.
- **Flow-Matching ODE Inference-Step Ablation (Zero Retraining, same 2K merged checkpoint, `seed=1000..1019`)**:

| `num_inference_steps` | ID Success (%) | `avg_max_reward` | Smoothness `d2` (↓) | `p99` Chunk Latency (↓) | Speedup vs. 10-step | Effective Throughput (`step/s`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`10` (default)** | `75.0%` (`15/20`) | `3.30` | `0.001479` | `505.5 ms` | `1.00×` | `40.3` |
| **`5` steps** | `65.0%` (`13/20`) | `3.15` | `0.001266` | `282.9 ms` | **`1.79×`** | `46.3` |
| **`2` steps** | **`90.0%` (`18/20`)** | **`3.75`** | **`0.001040`** | **`191.0 ms`** | **`2.65×`** | **`49.2`** |

> *Statistical note*: On 20-episode samples, `15/20`, `13/20`, and `18/20` lie within binomial sampling variance; the key verified takeaway is that **Rectified Flow Matching's straight ODE path sustains non-degrading task completion and smoother actions (`d2: 0.001479 → 0.001040`) at `2` steps with a `2.65×` latency cut**, contrasting sharply with Diffusion Policy's `DDPM-100 → DDIM-16` cliff (`-25%` ID, `10.7×` worse jitter).

<p align="center">
  <img src="figures/fig10_pi05_adaptation_and_ood.png" width="98%" alt="Figure 10: π0.5 LoRA Adaptation and 4-Condition OOD"/>
  <br/>
  <em>Figure 10: π0.5 Flow-Matching loss, Frozen-VLM vs. LoRA all-linear dual-seed comparison, and 4-condition OOD stress-test against ACT.</em>
</p>

<p align="center">
  <img src="figures/fig11_pi05_ode_step_ablation.png" width="96%" alt="Figure 11: π0.5 Flow-Matching ODE Step Ablation vs Diffusion Cliff"/>
  <br/>
  <em>Figure 11: π0.5 zero-retrain ODE step reduction (10 → 5 → 2 steps) achieving 2.65× lower p99 latency without accuracy/smoothness collapse.</em>
</p>

### 2. SmolVLA Short-Budget Action-Expert Fine-Tuning (`AlohaTransferCube-v0`, Local 8 GB GPU)

- **Architecture & Adaptation**: Starts from pretrained `smolvla_base` (~450M params, SmolVLM2 Prefix + Flow-Matching Action Expert, 10-step Euler ODE, `chunk_size=50`). Maps ALOHA's single top camera (`observation.images.top → observation.images.camera1`) with 2 masked empty camera slots (`empty_cameras=2`) and 14-DoF state/action padded to `max_dim=32`. Freezes the vision encoder and VLM backbone (`freeze_vision_encoder=true`, `train_expert_only=true`, `train_state_proj=true`), training on 50 scripted demos (`20,000` frames) at `batch_size=1` (`1.95 GiB` peak PyTorch allocated VRAM; ~24m 25s for 5K steps).
- **Controlled Budget Comparison** (all evaluations use identical feature mapping, tokenizer, and dataset statistics via [run_smolvla_comparison.ps1](scripts/run_smolvla_comparison.ps1)):

| Model Checkpoint | Optimizer Steps | Eval Seed Range | Handover Success (`R4`) | Reached Contact (`R≥1`) | Reached Lift (`R≥2`) | Mean Episode Return |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pretrained Baseline** | `0` | `1000..1019` | `0/20` (`0.0%`) | `0/20` | `0/20` | `0.00` |
| **SmolVLA-1K** | `1,000` | `1000..1019` | `0/20` (`0.0%`) | `2/20` | `1/20` | `0.30` |
| **SmolVLA-5K** | `5,000` | `1000..1019` | **`9/20` (`45.0%`)** | `16/20` | `14/20` | `76.55` |
| **Pretrained Baseline** | `0` | `2000..2019` | `0/20` (`0.0%`) | `0/20` | `0/20` | `0.00` |
| **SmolVLA-5K** | `5,000` | `2000..2019` | **`6/20` (`30.0%`)** | `16/20` | `11/20` | `57.90` |

<table>
  <tr>
    <td width="52%" align="center">
      <img src="figures/fig6_smolvla_training_curves.png" width="100%" alt="SmolVLA 1K vs 5K Flow-Matching loss and LR curves"/>
      <sub><b>Figure 6</b>: Logged Flow-Matching MSE loss (<code>2.192 → 0.034</code> on 5K) and auto-scaled cosine LR schedules.</sub>
    </td>
    <td width="48%" align="center">
      <img src="figures/fig7_smolvla_eval_comparison.png" width="100%" alt="SmolVLA Base vs 1K vs 5K dual-seed evaluation"/>
      <sub><b>Figure 7</b>: Closed-loop handover successes (/20) and mean return across two 20-episode seed sets.</sub>
    </td>
  </tr>
</table>

- **Explicit Scope & Limitations**:
  - Single training seed (`seed=1000`), single scripted task, and one fixed language instruction; all 50 demos are used for training (no held-out validation split, no OOD or novel-instruction evaluation).
  - `1K` and `5K` runs auto-scale cosine warmup/decay proportionally to total steps, so step-count and schedule effects are coupled.
  - The second seed set (`2000..2019`) was added after inspecting the first set (`1000..1019`), so results are reported separately (`9/20` and `6/20`) rather than claimed as generalizable multi-task or language-generalization gains.

### 3. On-Policy RL Verification Baseline (`PPO` on MuJoCo `Reacher-v5`)

- **Setup** ([train_reacher_ppo.py](scripts/train_reacher_ppo.py)): `Stable-Baselines3` PPO (`MlpPolicy`, `n_steps=1024`, `batch_size=64`, `lr=3e-4`, `gamma=0.99`, `gae_lambda=0.95`) trained for `100,352` environment steps across two independent seeds (`42`, `43`) on `Reacher-v5` (10-D state, 2-D continuous torque, 50 steps/episode), with saved-checkpoint reload verification.

| Training Seed | Environment Steps | Eval Before Training (10 eps) | Eval After Training (10 eps) | Reload Verified |
| :---: | :---: | :---: | :---: | :---: |
| `42` | `100,352` | `-13.83 ± 5.43` | **`-9.07 ± 2.93`** | Yes |
| `43` | `100,352` | `-11.87 ± 5.54` | **`-8.37 ± 3.70`** | Yes |

<table>
  <tr>
    <td width="50%" align="center">
      <img src="figures/fig8_ppo_reacher_seed42.png" width="100%" alt="PPO Reacher-v5 learning curve seed 42"/>
      <sub><b>Figure 8</b>: PPO <code>Reacher-v5</code> evaluation curve (seed 42).</sub>
    </td>
    <td width="50%" align="center">
      <img src="figures/fig9_ppo_reacher_seed43.png" width="100%" alt="PPO Reacher-v5 learning curve seed 43"/>
      <sub><b>Figure 9</b>: PPO <code>Reacher-v5</code> evaluation curve (seed 43).</sub>
    </td>
  </tr>
</table>

- **Scope Boundary**: This baseline validates an end-to-end on-policy RL training, deterministic evaluation, and checkpoint-reload pipeline on low-dimensional continuous control; it is **not** a robotic manipulation RL benchmark.

---

## 🔧 Engineering Post-Mortem & Pitfall Log

### A. Policy & Sim2Real Diagnostic Findings

1. **`RandomAffine` Breaks Pixel-to-Joint Alignment**: LeRobot's default `ImageTransformsConfig` includes `affine` (`±5°` rotation + `±5%` translation) without applying the corresponding coordinate transform to joint action labels, causing a **4.9× jitter explosion** (`d2 = 0.007703`). Switching to photometric-only transforms (`ColorJitter` + `SharpnessJitter`) immediately cut jitter by **57%** (`0.003337`) and drove scripted ACT RHC-20 to **100% ID (20/20)**.
2. **Isolating the True Killer Behind RHC-20 Visual Collapse**: Even with full photometric augmentation (`100%` ID, `55%` Open-Loop visual OOD), `RHC-20` still dropped to `0%` under `visual_perturb`. This controlled ablation isolates **`±8 px` pixel shift + Gaussian noise**—not brightness/contrast—as the culprit amplified by frequent closed-loop replanning.
3. **`gym_aloha` Silent `TimeLimit=300` Truncation Bug on `AlohaInsertion-v0`**: Initial evaluation yielded `0%` for both ACT and Diffusion. Diagnosis revealed `gym_aloha` registers `max_episode_steps=300` by default, whereas all successful peg insertions occur between **steps 328 and 358**. Explicitly passing `max_episode_steps=400` in [eval_perturbed.py](scripts/eval_perturbed.py) immediately restored ACT Open-Loop to `35.0%` (built-in 400-step eval `50.0%`) and Diffusion DDPM-100 to `20.0%`.
4. **Contact-Rich Mode Inversion & Mechanical Dither**: On millimeter-clearance peg-in-hole, `RHC-20` replanning introduces a **7.3× jitter spike** (`d2: 0.001035 → 0.007525`) that knocks the peg off the chamfer (`35% → 5%`), and coarse `DDIM-16` denoising noise (`d2=0.007029`) likewise collapses alignment to `0%`. Conversely, tiny visual/positional perturbations act like mechanical **dither**, slightly helping Open-Loop ACT slip into the chamfer (`50% / 45%`).
5. **Heterogeneous Dual-Expert Boundary of Deterministic `z=0` ACT (`Mix-100 20K`)**: Merging fast scripted demos (~220 steps) and slow high-grip DR demos (~320 steps) confirms pure-DR sparse underfitting (`OL ID: 15–20% → 85%`), while demonstrating why deterministic `z=0` ACT oscillates under frequent `RHC-20` replanning (`ID: 15%`)—yet automatically triggers the slow high-grip DR branch when heavy/slippery physics lag the arm (`Physics OOD: 0% → 10%`, `8/20` lifts; `Visual OOD: 0% → 25%`).

### B. Native Windows + RTX 5060 (`sm_120`) Fixes

- **Blackwell `sm_120` Kernel Support**: Installed **`torch 2.11.0+cu128`** inside an isolated `uv` Python 3.12.14 environment (`requires-python >= 3.12` for LeRobot 0.7.1).
- **8 GB VRAM Diffusion Policy Adaptation**: Default `down_dims=[512, 1024, 2048]` OOMs immediately on 8 GB VRAM; adapting to `resize_shape=[240, 320]` + `down_dims=[256, 512, 1024]` (`76.4M` params) stabilizes peak VRAM at **`4.91 GB`**.
- **LeRobot 0.7.1 Windows Patch ([patches/lerobot_windows_compat.patch](patches/lerobot_windows_compat.patch))**:
  - `pretrained.py` & `pipeline.py`: Force `.as_posix()` on `repo_id` to eliminate `HFValidationError` caused by Windows backslashes.
  - `train_utils.py`: Graceful `shutil.copytree` fallback in `update_last_checkpoint()` when Windows lacks symlink privileges (`WinError 1314`).
  - `video_utils.py`: Pin `stream.thread_count = 1` in `decode_video_frames_pyav()` to eliminate `libdav1d` multi-threaded native OOM around ~5,500 training steps (paired with `--eval.use_async_envs=false` for OpenBLAS stability and `vcodec="h264"` for custom datasets).

---

## 🚀 Quick Start & Reproduction

### 1. Environment Setup (Windows + CUDA 12.8 via `uv`)

```powershell
# Create isolated Python 3.12 environment and install CUDA 12.8 PyTorch (required for RTX 50-series sm_120)
uv venv lerobot-py312-cu128 --python 3.12
.\lerobot-py312-cu128\Scripts\Activate.ps1
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Clone LeRobot at the verified 0.7.1 commit, apply Windows compatibility patch, and install with ALOHA support
git clone https://github.com/huggingface/lerobot.git
cd lerobot
git checkout 56d1c5b
git apply ..\aloha-vla-manipulation-benchmark\patches\lerobot_windows_compat.patch
uv pip install -e ".[aloha]"
```

### 2. Collect Closed-Loop DR Dataset & Build `Mix-100`

```powershell
# Generate 50 closed-loop verified DR episodes in H.264 LeRobotDataset v3.0
python scripts/collect_dr_data.py `
  --repo_id local/aloha_sim_transfer_cube_dr `
  --output_dir D:\embodied_proj\datasets\aloha_sim_transfer_cube_dr `
  --n_episodes 50 --max_attempts 600 --seed 2026

# Merge 50 Scripted + 50 DR into unified H.264 Mix-100 dataset (40,000 frames)
python scripts/merge_lerobot_datasets.py `
  --output_dir D:\embodied_proj\datasets\aloha_sim_transfer_cube_mix100
```

### 3. Train ACT / Diffusion Policy

```powershell
# ACT (Photometric-Only, 10K steps, ~2.1 GB VRAM, ~45 min on RTX 5060 Laptop)
$PhotoTfs = '{"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.8,1.2]}},"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.8,1.2]}},"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.5,1.5]}},"hue":{"weight":1.0,"type":"ColorJitter","kwargs":{"hue":[-0.05,0.05]}},"sharpness":{"weight":1.0,"type":"SharpnessJitter","kwargs":{"sharpness":[0.5,1.5]}}}'
lerobot-train `
  --policy.type=act --env.type=aloha --env.task=AlohaTransferCube-v0 `
  --dataset.repo_id=lerobot/aloha_sim_transfer_cube_scripted `
  --dataset.video_backend=pyav --dataset.image_transforms.enable=true `
  --dataset.image_transforms.tfs=$PhotoTfs `
  --batch_size=8 --num_workers=0 --steps=10000 --save_freq=5000 `
  --eval.use_async_envs=false --policy.push_to_hub=false `
  --output_dir=outputs/act_scripted_photo_10k

# Diffusion Policy (8 GB VRAM adapted, 20K steps, 4.91 GB peak VRAM)
lerobot-train `
  --policy.type=diffusion --policy.resize_shape=[240,320] --policy.down_dims=[256,512,1024] `
  --env.type=aloha --env.task=AlohaTransferCube-v0 `
  --dataset.repo_id=lerobot/aloha_sim_transfer_cube_scripted --dataset.video_backend=pyav `
  --batch_size=8 --num_workers=0 --steps=20000 --save_freq=5000 `
  --eval.use_async_envs=false --policy.push_to_hub=false `
  --output_dir=outputs/diffusion_scripted_20k
```

### 4. Run 4-Condition OOD Evaluation & Regenerate Figures/GIFs

```powershell
# ACT with RHC-20 across all 4 conditions (TransferCube)
python scripts/eval_perturbed.py `
  --task gym_aloha/AlohaTransferCube-v0 `
  --policy_path outputs/act_scripted_photo_10k/checkpoints/010000/pretrained_model `
  --conditions id,ood_pos,visual_perturb,physics_perturb `
  --n_episodes 20 --max_steps 400 --n_action_steps 20 --save_videos 3 `
  --output_dir outputs/eval_act_photo_rhc20

# Diffusion Policy with DDIM-16 on Precision Peg-in-Hole (AlohaInsertion-v0)
python scripts/eval_perturbed.py `
  --task gym_aloha/AlohaInsertion-v0 `
  --policy_path outputs/diffusion_insertion_20k/checkpoints/020000/pretrained_model `
  --conditions id,ood_pos,visual_perturb,physics_perturb `
  --n_episodes 20 --max_steps 400 --noise_scheduler_type DDIM --num_inference_steps 16 `
  --output_dir outputs/eval_insertion_diff_ddim16

# Regenerate all 300-DPI charts and side-by-side comparison GIFs
# (Note: plotting & queue scripts default to the author's local outputs/ paths;
#  update the top-level path constants in each script before running on your own outputs.)
python scripts/plot_ablations.py
python scripts/plot_pi05_results.py
python scripts/make_comparison_gifs.py
```

Or run the full unattended experiment queues with automatic 5K checkpoint resume:
- `scripts/run_ablation_queue.ps1` (ACT Chunk / TE / Data-Scale / DR Photo)
- `scripts/run_day4_queue.ps1` (ACT Photo-Only + Diffusion 20K + throughput benchmarks)
- `scripts/run_day5_queue.ps1` (`AlohaInsertion-v0` ACT 10K + Diffusion 20K)
- `scripts/run_mix100_queue.ps1` (`Mix-100` dataset merge + 20K training & OOD eval)
- `scripts/run_smolvla_comparison.ps1` & `scripts/summarize_smolvla_budget.py` (SmolVLA Base / 1K / 5K evaluation & plotting)
- `python scripts/train_reacher_ppo.py --steps 100000 --seed 42` (PPO `Reacher-v5` continuous-control baseline)

---

## 💻 Hardware & Environment

| Component | Verified Spec |
| :--- | :--- |
| **GPU (Local / Cloud)** | Local: NVIDIA GeForce RTX 5060 Laptop (8 GB VRAM, Blackwell `sm_120`, Driver 591.91 / CUDA 13.1)<br/>Cloud (π0.5): NVIDIA GeForce RTX 4090 D (24 GB VRAM, Ubuntu 22.04, `torch 2.15.0+cu132`, `lerobot 0.7.1`, PEFT LoRA) |
| **CPU / RAM** | Intel Core i7-13650HX (14C/20T) / 16 GB RAM |
| **OS & Tooling** | Windows 11 · `uv 0.12.15` · Python 3.12.14 · `torch 2.11.0+cu128` · `lerobot 0.7.1` · `gym-aloha` / MuJoCo |

---

## License

Released under the [MIT License](LICENSE).
