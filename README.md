<div align="center">

# ALOHA VLA & Visuomotor Manipulation Benchmark

**English** | [简体中文](README_zh.md)

<p align="center">
  Side-by-side experiments comparing <b>ACT</b>, <b>Diffusion Policy</b>, <b>SmolVLA</b>, and <b>π0.5 (LoRA)</b> on MuJoCo ALOHA under the same data and evaluation protocol, with OOD stress tests, Flow-Matching ODE step sweeps, and a closed-loop DR data pipeline.
</p>

[![Python 3.12](https://img.shields.io/badge/Python-3.12.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11+cu128](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu128-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LeRobot 0.7.1](https://img.shields.io/badge/LeRobot-0.7.1-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://github.com/huggingface/lerobot)
[![MuJoCo / gym_aloha](https://img.shields.io/badge/Sim-MuJoCo%20%2F%20gym__aloha-0072B2?style=flat-square)](https://github.com/huggingface/gym-aloha)
[![GPU RTX 5060 8GB / 4090D 24GB](https://img.shields.io/badge/GPU-RTX%205060%208GB%20%2F%204090D%2024GB-76B900?style=flat-square&logo=nvidia&logoColor=white)](#reproducing-results)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](LICENSE)

<p align="center">
  <a href="#summary">Summary</a> ·
  <a href="#demos">Demos</a> ·
  <a href="#setup--structure">Structure</a> ·
  <a href="#π05-lora--ode-steps">π0.5 & ODE Steps</a> ·
  <a href="#act-vs-diffusion-policy">ACT vs. Diffusion</a> ·
  <a href="#notes--fixes">Notes & Fixes</a> ·
  <a href="#reproducing-results">Reproduce</a>
</p>

</div>

---

## Summary

Every policy below was trained on the same `50` scripted demos (`20,000` frames) of `AlohaTransferCube-v0` and evaluated on deterministic 20-episode rollouts (`max_steps=400`). Raw JSON logs and CSV summaries are stored under [`results/`](results/README.md).

| Policy | Params *(Trainable)* | Hardware & Peak VRAM | Standard ID *(20 eps)* | Visual OOD | `p99` Chunk Latency | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ACT** *(CVAE + Transformer)* | `52M` *(`52M`)* | RTX 5060 8 GB *(`2.10 GB`)* | **`100.0%`** *(Photo RHC-20)* | **`55.0%`** *(OL)* / `0%` *(RHC)* | **`11.6 ms`** | Converges in `10K` steps, fits inside 50 Hz; `TE` cuts `d2` by `26×` |
| **Diffusion Policy** *(1D UNet)* | `76.4M` *(`76.4M`)* | RTX 5060 8 GB *(`4.91 GB`)* | `95.0%` *(DDPM)* / `70%` *(DDIM)* | `5.0%` *(DDIM-16)* | `921.6 ms` / `129.1 ms` | `DDIM-16` is `7.1×` faster than `DDPM-100`, but drops `25%` ID and adds `10.7×` jitter |
| **SmolVLA** *(Flow-Matching VLA)* | `450M` *(Expert)* | RTX 5060 8 GB *(`1.95 GiB`)* | `45.0%` / `30.0%` *(2 seeds)* | — | — | Fits on an 8 GB laptop GPU (`bs=1`, `5K` steps: `0/20 → 9/20 & 6/20`) |
| **π0.5 LoRA** *(Flow-Matching VLA)* | `4.14B` *(`46.1M` LoRA)* | RTX 4090 D 24 GB *(`13.18 GB`)* | **`75.0%` / `70.0%`** *(10-step)*<br/>**`90.0%`** *(2-step ODE)* | **`30.0%`** *(no aug)* | `505.5 ms` → **`191.0 ms`** *(2-step)* | Adapting all linear layers beats freezing VLM (`5% → 75%`); 2-step ODE runs `2.65×` faster without degrading |

Main observations from running these comparisons:

- On 4.14B π0.5, freezing PaliGemma and training only the `693M` action expert (`3K` steps) got stuck at `1/20` (`5%`) even though training loss dropped to `0.007`. Switching to rank-16 LoRA on `all-linear` (`46.1M` trainable, `2K` steps, `13.18 GB` VRAM) brought dual-seed success up to `15/20` (`75%`) and `14/20` (`70%`).
- Reducing π0.5's Euler ODE steps from `10` to `2` without retraining cut `p99` latency from `505.5 ms` to `191.0 ms` (`2.65×` speedup) and lowered action jitter (`d2: 0.001479 → 0.001040`, `18/20` ID). Diffusion Policy behaved quite differently: moving from `DDPM-100` to `DDIM-16` cost `25%` ID success and increased jitter by `10.7×`.
- Frequent replanning (`RHC-20`) helped `TransferCube` ID (`70% → 95%`, or `100%` with photometric augmentation), but failed completely (`0%`) under `±8 px` image shifts and hurt contact-rich `AlohaInsertion-v0` (`35% → 5%`, `7.3×` higher jitter).
- VLM pretraining did not cover unseen dynamics or workspace boundaries: 4.14B π0.5 still scored `0%` under low-friction/heavy-cube physics perturbations and `5%` in the outer spatial ring. Recovering heavy-object lifts required explicit Domain Randomization data (`Mix-100`: `8/20` lifts, `10%` handover).

> [!NOTE]
> Effective throughput (`step/s`) in the tables below is offline chunk throughput (`chunk_size / chunk_inference_time`) measured on GPU, not a real-robot hardware control rate. `p99` single-chunk latency reflects worst-case blocking time against a 50 Hz (`20 ms`) control cycle.

---

## Demos

Side-by-side rollouts rendered at `2×` speed (`15 fps`) directly from evaluation videos via [`scripts/make_comparison_gifs.py`](scripts/make_comparison_gifs.py).

<table>
  <tr>
    <th width="50%">1. Physics OOD: Baseline vs. DR-Enhanced ACT</th>
    <th width="50%">2. TransferCube: ACT Photo RHC-20 vs. Diffusion DDPM-100</th>
  </tr>
  <tr>
    <td align="center">
      <img src="figures/gif1_ood_physics_baseline_vs_dr.gif" width="100%" alt="Physics OOD: Baseline FAIL vs DR-Enhanced SUCCESS"/>
      <sub><b>Physics OOD</b> (<code>fric=0.35</code>, <code>3×</code> mass, <code>0.85×</code> gain): baseline ACT cannot lift the cube (<code>0/20</code>), while DR-trained ACT lifts and hands it over.</sub>
    </td>
    <td align="center">
      <img src="figures/gif2_act_vs_diffusion_transfer.gif" width="100%" alt="ACT Photo RHC-20 vs Diffusion DDPM-100"/>
      <sub><b>ID comparison</b>: ACT Photo RHC-20 gets <b>100% ID</b> at <b>906 step/s</b> (<code>p99=11.6 ms</code>); Diffusion 20K DDPM-100 gets <b>95% ID</b> at <b>33.9 step/s</b> (<code>p99=921.6 ms</code> every 32 steps).</sub>
    </td>
  </tr>
  <tr>
    <th colspan="2">3. Precision Assembly (<code>AlohaInsertion-v0</code>, 400 steps): Open-Loop vs. RHC-20</th>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="figures/gif3_insertion_act_ol_vs_rhc20.gif" width="76%" alt="AlohaInsertion ACT Open-Loop vs RHC-20"/>
      <br/>
      <sub><b>Contact-rich reversal</b>: replanning every 20 steps raises action jitter by <b>7.3×</b> on <code>AlohaInsertion-v0</code> (<code>d2: 0.001035 → 0.007525</code>), dropping ID success from <b>35% to 5%</b>.</sub>
    </td>
  </tr>
</table>

---

## Setup & Structure

```mermaid
flowchart LR
    subgraph D["Tasks & Datasets"]
        D1["AlohaTransferCube-v0<br/>50 scripted demos"]
        D2["AlohaInsertion-v0<br/>50 scripted demos"]
        D3["DR data pipeline<br/>50 verified DR + Mix-100"]
    end

    subgraph P["Policies"]
        P1["ACT (52M)<br/>OL / RHC-20 / TE"]
        P2["Diffusion (76.4M)<br/>DDPM-100 / DDIM-16"]
        P3["SmolVLA (450M)<br/>8 GB expert fine-tune"]
        P4["pi0.5 (4.14B)<br/>LoRA all-linear + QUANTILES"]
    end

    subgraph E["Evaluation"]
        E1["4-condition OOD<br/>ID / Spatial / Visual / Physics"]
        E2["ODE step sweep<br/>10 / 5 / 2 Euler steps"]
        E3["Logs & summaries<br/>R0-R4, d2, p99, results/*.csv"]
    end

    D1 & D2 & D3 --> P1 & P2
    D1 --> P3 & P4
    P1 & P2 & P3 & P4 --> E1
    P4 --> E2
    E1 & E2 --> E3
```

| Module | What it does |
| :--- | :--- |
| **OOD & ODE Evaluator**<br/>[`eval_perturbed.py`](scripts/eval_perturbed.py) · [`eval_pi05_ood_and_steps.py`](scripts/eval_pi05_ood_and_steps.py) | Resets MuJoCo physics before each episode (`geom_friction`, `body_mass`, `actuator_gainprm`); overrides `max_episode_steps=400` to avoid `gym_aloha`'s 300-step cap; logs `R0/R1/R2/R4`, second-order smoothness $d_2 = \frac{1}{T-2}\sum \|a_{t+2} - 2a_{t+1} + a_t\|_2^2$, CUDA-synced `p99` chunk latency, and PEFT-merged π0.5 ODE step sweeps. |
| **DR Data Collection & Merge**<br/>[`collect_dr_data.py`](scripts/collect_dr_data.py) · [`merge_lerobot_datasets.py`](scripts/merge_lerobot_datasets.py) | Samples wide initial cube poses (`x∈[-0.03, 0.23]`, `y∈[0.37, 0.63]`), friction (`[0.40, 1.0]`), mass (`[0.05, 0.13] kg`), and actuator gain (`[0.85, 1.05]×`); maps gripper commands via `normalize_puppet_gripper_position` for actual clamping force; keeps only joint-space verified episodes (`max_reward == 4`, 50/523 pass rate); merges via PyArrow + single-thread PyAV (`thread_count=1`) into H.264 `Mix-100` (`40,000` frames). |
| **Windows + `sm_120` Patch**<br/>[`patches/lerobot_windows_compat.patch`](patches/lerobot_windows_compat.patch) | 4-file patch (`+21 / -10` LOC) for LeRobot `0.7.1` fixing Windows backslash `repo_id` errors, symlink `WinError 1314`, OpenBLAS multiprocessing crashes, and PyAV `libdav1d` multi-threaded OOM. |

<details>
<summary><b>Repository directory tree</b> (11 figures, 3 GIFs, CSV/JSON results, 17 scripts)</summary>

```text
aloha-vla-manipulation-benchmark/
├── figures/                                   # 11 PNG plots + 3 side-by-side GIFs
│   ├── gif1_ood_physics_baseline_vs_dr.gif
│   ├── gif2_act_vs_diffusion_transfer.gif
│   ├── gif3_insertion_act_ol_vs_rhc20.gif
│   ├── fig1_act_mechanism_ablations.png       # ACT chunk_size, OL/RHC-20/TE, data scaling
│   ├── fig2_ood_robustness_matrix.png         # 4-condition OOD heatmap
│   ├── fig3_failure_stage_breakdown.png       # R0 / R1 / R2 / R4 failure breakdown
│   ├── fig4_smoothness_vs_success_pareto.png  # Smoothness d2 vs. ID success
│   ├── fig5_act_vs_diffusion_head2head.png    # ACT vs. Diffusion latency & convergence
│   ├── fig6_smolvla_training_curves.png       # SmolVLA 1K vs. 5K loss & LR
│   ├── fig7_smolvla_eval_comparison.png       # SmolVLA Base / 1K / 5K dual-seed eval
│   ├── fig8_ppo_reacher_seed42.png            # PPO Reacher-v5 eval curve (seed 42)
│   ├── fig9_ppo_reacher_seed43.png            # PPO Reacher-v5 eval curve (seed 43)
│   ├── fig10_pi05_adaptation_and_ood.png      # π0.5 Frozen-VLM vs. LoRA + 4-cond OOD
│   └── fig11_pi05_ode_step_ablation.png       # π0.5 ODE steps (10/5/2) vs. Diffusion
├── patches/
│   └── lerobot_windows_compat.patch           # 4-file (+21/-10 LOC) Windows patch for LeRobot 0.7.1
├── results/                                   # Raw JSON logs and summary CSVs
│   ├── README.md
│   ├── act_diffusion_summary.csv              # 70 rows across 26 ACT / Diffusion / Mix-100 / Insertion runs
│   ├── smolvla_summary.csv                    # SmolVLA Base / 1K / 5K dual-seed evals
│   ├── ppo_reacher_summary.csv                # PPO Reacher-v5 dual-seed records
│   ├── pi05_stage1/                           # π0.5 zero-shot & Frozen-VLM 3K logs/JSONs
│   └── pi05_lora_2k/                          # π0.5 LoRA 2K, 4-cond OOD & ODE step JSONs/CSVs
├── scripts/
│   ├── eval_perturbed.py                      # 4-condition OOD evaluator (ACT & Diffusion)
│   ├── eval_pi05_ood_and_steps.py             # π0.5 PEFT-merged OOD & ODE step evaluator
│   ├── run_pi05_frozen_vlm_3k.sh              # Cloud 4090 D π0.5 zero-shot & frozen-VLM runner
│   ├── run_pi05_lora_and_ablations.sh         # Cloud 4090 D π0.5 LoRA 2K + OOD + ODE runner
│   ├── plot_pi05_results.py                   # Generates Figs 10–11
│   ├── collect_dr_data.py                     # Scripted Mocap expert + joint-space DR collector
│   ├── merge_lerobot_datasets.py              # Single-thread PyArrow+PyAV merger -> Mix-100
│   ├── plot_ablations.py                      # Generates Figs 1–5
│   ├── make_comparison_gifs.py                # Two-pass FFmpeg side-by-side GIF generator
│   ├── run_smolvla_comparison.ps1             # SmolVLA Base / 1K / 5K dual-seed eval script
│   ├── summarize_smolvla_budget.py            # Generates Figs 6–7 + summary CSV/JSON
│   ├── train_reacher_ppo.py                   # Stable-Baselines3 PPO baseline on Reacher-v5
│   └── run_*_queue.ps1                        # Unattended 5K-resume queues for local experiments
├── LICENSE
├── README.md
└── README_zh.md
```

</details>

---

## π0.5 LoRA & ODE Steps

These runs used a single **24 GB RTX 4090 D** starting from `lerobot/pi05_base` (PaliGemma 3B + Gemma 300M Action Expert, `bf16` + gradient checkpointing, `chunk_size=50`, `empty_cameras=2`, mapping `observation.images.top → observation.images.base_0_rgb`). Exact `q01/q99` quantiles were computed over all 20,000 ALOHA frames so that π0.5's native `QUANTILES` normalization and 256-bin state-in-prompt tokenization stayed intact ([`run_pi05_lora_and_ablations.sh`](scripts/run_pi05_lora_and_ablations.sh), [`eval_pi05_ood_and_steps.py`](scripts/eval_pi05_ood_and_steps.py)).

### 1. Fine-Tuning Comparison & 4-Condition OOD (`AlohaTransferCube-v0`)

| Variant | Trainable Params | Peak VRAM | Steps *(Batch)* | Seeds `1000..1019` | Seeds `2000..2019` | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`pi05_base` Zero-Shot** | `0` | — | `0` | `0/20` (`0.0%`) | `0/20` (`0.0%`) | Pretrained 3-camera checkpoint does not transfer zero-shot to single-cam ALOHA |
| **Frozen-VLM Expert-Only** (`lr=2.5e-5`) | `693M` | `12.85 GB` | `3,000` *(`bs=4`)* | `1/20` (`5.0%`) | `1/20` (`5.0%`) | Loss drops `0.159 → 0.007` (`5/20` lifts), but frozen SigLIP/PaliGemma + low LR stall handover (RHC-20 is also `0%`) |
| **LoRA `all-linear`** (`r=16, α=32, lr=2e-4`) | **`46.1M`** | **`13.18 GB`** | **`2,000`** *(`bs=8`)* | **`15/20` (`75.0%`)** | **`14/20` (`70.0%`)** | Adapts SigLIP, PaliGemma, and Action Expert together (`loss 0.127 → 0.003`) |

4-condition OOD results for the merged `LoRA 2K` checkpoint (10-step ODE, `seeds 1000..1019`):

- **Standard ID**: **`75.0%`** (`15/20`, `avg_max_r=3.30`, `d2=0.001479`, `p99=505.5 ms`)
- **Spatial OOD** *(outer ring)*: **`5.0%`** (`1/20`, `avg_max_r=0.45`). Pretraining did not compensate for narrow workspace coverage in 50 single-camera demos.
- **Visual Perturb** *(color + noise + `±8 px`)*: **`30.0%`** (`6/20`, `avg_max_r=1.80`). Better than ACT RHC-20 (`0%`) and Diffusion DDIM-16 (`5%`) despite no photometric augmentation during fine-tuning.
- **Physics Perturb** *(`0.35` fric + `3×` mass + `0.85×` gain)*: **`0.0%`** (`0/20`). Contact/dynamics shifts still require DR data.

<p align="center">
  <img src="figures/fig10_pi05_adaptation_and_ood.png" width="98%" alt="Figure 10: π0.5 LoRA Adaptation and 4-Condition OOD"/>
  <br/>
  <em>Figure 10: π0.5 Flow-Matching loss, Frozen-VLM vs. LoRA <code>all-linear</code> dual-seed evaluation, and 4-condition OOD compared with ACT.</em>
</p>

### 2. Flow-Matching ODE Step Sweep (No Retraining, Same Merged 2K Weights)

| `num_inference_steps` | ID Success (%) | `avg_max_reward` | Smoothness `d2` (↓) | `p99` Chunk Latency (↓) | Speedup vs. 10-Step | Effective Throughput (`step/s`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`10` (default)** | `75.0%` (`15/20`) | `3.30` | `0.001479` | `505.5 ms` | `1.00×` | `40.3` |
| **`5` steps** | `65.0%` (`13/20`) | `3.15` | `0.001266` | `282.9 ms` | **`1.79×`** | `46.3` |
| **`2` steps** | **`90.0%` (`18/20`)** | **`3.75`** | **`0.001040`** | **`191.0 ms`** | **`2.65×`** | **`49.2`** |

> [!NOTE]
> With 20 episodes per setting, `15/20`, `13/20`, and `18/20` fall within normal binomial sampling variance. The practical takeaway is that Rectified Flow Matching holds up at `2` Euler steps with lower latency (`2.65×`) and smoother actions (`d2: 0.001479 → 0.001040`), rather than collapsing like `DDPM-100 → DDIM-16`.

<p align="center">
  <img src="figures/fig11_pi05_ode_step_ablation.png" width="96%" alt="Figure 11: π0.5 Flow-Matching ODE Step Ablation vs Diffusion"/>
  <br/>
  <em>Figure 11: Zero-retrain ODE step sweep (10 → 5 → 2 steps) for π0.5 vs. Diffusion Policy's DDPM-100 → DDIM-16 tradeoff.</em>
</p>

---

## ACT vs. Diffusion Policy

Local comparisons on `AlohaTransferCube-v0` and `AlohaInsertion-v0` (`seed=1000..1019`, `max_steps=400`, RTX 5060 Laptop 8 GB). Full CSV: [`results/act_diffusion_summary.csv`](results/act_diffusion_summary.csv).

| Metric | ACT OL / Photo RHC-20 / TE (`10K`) | Diffusion DDIM-16 (`10K → 20K`) | Diffusion DDPM-100 (`20K`) | `AlohaInsertion-v0` *(400 steps)* |
| :--- | :---: | :---: | :---: | :---: |
| **Standard ID Success (%)** | `70.0%` / **`100.0%`** / `80.0%` | `0.0%` → **`70.0%`** | **`95.0%`** (19/20) | **ACT OL `35.0%`** *(built-in 400-step `50%`)* / TE `25%` / RHC-20 `5%` vs. **Diff DDPM `20.0%`** / DDIM `0.0%` |
| **OOD 3-Cond Mean (%)** | **`23.3%`** (`OL`) / `8.3%` (`RHC-20`) | `0.0%` → `1.7%` (`0/5/0%`) | — *(ID only)* | **ACT OL `31.7%`** (`50% / 45% / 0%`) vs. ACT RHC-20 `1.7%` / Diff DDIM-16 `0.0%` |
| **Effective Policy Throughput (`step/s`)** | **`1036`** / **`906`** / `86.4` | `217.9` | `33.9` *(below 50 Hz)* | **ACT OL `1254`** / TE `73.6` vs. Diff DDPM `38.7` / DDIM `213.8` |
| **Peak Chunk Latency (`p99`)** | **`10.4 ms`** / **`11.6 ms`** / `17.5 ms` | `129.1 ms` | **`921.6 ms`** *(~0.9 s stall / 32 steps)* | **ACT OL `10.3 ms`** / TE `23.5 ms` vs. Diff DDPM `797.3 ms` / DDIM `145.3 ms` |
| **Peak Training VRAM (GB)** | **`2.10 GB`** (`52M`, `bs=8`) | `4.91 GB` (`76.4M`, `240×320`, `256-512-1024`) | `4.91 GB` | **ACT `2.10 GB`** vs. **Diffusion `4.91 GB`** |
| **Action Smoothness `d2` (↓)** | `0.001571` / `0.001526` / **`0.000060`** | `0.046945` → `0.004342` | **`0.000405`** *(10.7× smoother than DDIM)* | **ACT TE `0.000040`** / OL `0.001035` / RHC-20 `0.007525` vs. Diff DDPM `0.002067` / DDIM `0.007029` |
| **Training Steps to Converge** | **`10,000`** | `20,000` *(0% at 10K)* | `20,000` | **ACT `10K`** *(avg max reward `3.35`)* vs. **Diff `20K`** *(`1.65`)* |

<p align="center">
  <img src="figures/fig5_act_vs_diffusion_head2head.png" width="96%" alt="Figure 5: ACT vs Diffusion Policy Comparison"/>
  <br/>
  <em>Figure 5: ACT vs. Diffusion Policy across training budget, 50 Hz latency budget, and task metrics.</em>
</p>

<details>
<summary><b>Table A1 & Figs 1, 4</b> — ACT chunk size, inference modes (OL / RHC-20 / TE), and data scaling</summary>

> Stage rewards: `R0` = no contact, `R1` = touched only, `R2` = lifted by right arm then dropped, `R4` = handover success (`R3=0` in all runs).

| Experiment | `chunk_size` | Inference Mode (`n_action_steps`) | Demos ($N$) | ID Success (%) | Smoothness `d2` (↓) | Stage Counts (`R0 / R1 / R2 / R4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline-10** | 10 | Open-Loop (`k=10`) | 50 | **5.0%** (1/20) | `0.005588` | `9 / 5 / 5 / 1` — heavy drift and jitter |
| **Baseline-50** | 50 | Open-Loop (`k=50`) | 50 | **40.0%** (8/20) | `0.001054` | `2 / 3 / 7 / 8` — lifts fine, drops during handover (`R2=7`) |
| **Baseline-100 (Default)** | 100 | Open-Loop (`k=100`) | 50 | **70.0%** (14/20) | `0.001571` | `2 / 1 / 3 / 14` — longer horizon reduces early drift |
| **Baseline-100 + RHC-20** | 100 | RHC (`k=20`) | 50 | **95.0%** (19/20) | `0.001407` | `0 / 0 / 1 / 19` — closed-loop replanning removes `R0` |
| **Baseline-100 + TE** | 100 | TE (`k=1, m=0.01`) | 50 | **80.0%** (16/20) | **`0.000060`** | `2 / 1 / 1 / 16` — `26×` smoother, `+10%` ID |
| **Data-Scale-10** | 100 | Open-Loop (`k=100`) | 10 | **40.0%** (8/20) | `0.001612` | `5 / 5 / 2 / 8` — sparse workspace coverage |
| **Data-Scale-25** | 100 | Open-Loop (`k=100`) | 25 | **80.0%** (16/20) | `0.001675` | `3 / 0 / 1 / 16` — 2× more epochs per demo under fixed 10K cap |

<p align="center">
  <img src="figures/fig1_act_mechanism_ablations.png" width="96%" alt="Figure 1: ACT Mechanism and Data-Scale Ablations"/>
  <br/>
  <em>Figure 1: ACT ablations over chunk size, inference mode (Open-Loop / RHC-20 / TE), and dataset size.</em>
</p>

<p align="center">
  <img src="figures/fig4_smoothness_vs_success_pareto.png" width="84%" alt="Figure 4: Action Smoothness vs Success Rate"/>
  <br/>
  <em>Figure 4: Action smoothness (log-scale <code>d2</code>) vs. ID success rate across ACT configurations.</em>
</p>

</details>

<details>
<summary><b>Table A2 & Figs 2, 3</b> — 4-condition OOD matrix and Mix-100 (50 Scripted + 50 DR)</summary>

> First 6 columns use `10K` steps; `Mix-100` (`50 Scripted + 50 DR`) uses `20K` steps with photometric-only augmentation.

| Condition | Baseline OL (`k=100`) | Baseline RHC-20 | Photo-Only OL (`k=100`) | Photo-Only RHC-20 | Enhanced v1 (DR50+Affine) | Enhanced v2 (DR50+Photo) | **Mix-100 20K (`OL / RHC-20`)** | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Standard ID** | 70.0% (14/20) | 95.0% (19/20) | 85.0% (17/20) | **100.0%** (20/20) | 20.0% (4/20) | 15.0% (3/20) | **`85.0%` / `15.0%`** *(TE `70%`)* | Photo-Only + RHC-20 hits `20/20`; `Mix-100 OL` recovers ID (`85%`), while `RHC-20` oscillates between fast/slow modes |
| **2. Spatial OOD** *(outer ring)* | 20.0% (4/20) | 15.0% (3/20) | 15.0% (3/20) | **25.0%** (5/20) | 10.0% (2/20) | 10.0% (2/20) | `5.0%` / `5.0%` | Failures cluster at initial reach (`R0`) |
| **3. Visual Perturb** *(color + noise + `±8px`)* | 50.0% (10/20) | 0.0% (0/20) | **55.0%** (11/20) | 0.0% (0/20) | 15.0% (3/20) | 10.0% (2/20) | `35.0%` / **`25.0%`** | Pure-scripted RHC-20 drops to `0%` under `±8px` shift; `Mix-100 RHC-20` reaches `25%` |
| **4. Physics Perturb** *(`0.35` fric + `3×` mass + `0.85×` gain)* | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | **10.0%** (2/20) | 0.0% (0/20) | `0.0%` / **`10.0%`** *(`R≥2`: `8/20`)* | Pure-scripted models fail to lift (`R0=20/20`); DR and `Mix-100 RHC-20` lift heavy cubes (`6/20–12/20`, `10%` handover) |

<p align="center">
  <img src="figures/fig2_ood_robustness_matrix.png" width="94%" alt="Figure 2: 4-Condition OOD Matrix"/>
  <br/>
  <em>Figure 2: 4-condition OOD heatmap showing RHC-20 visual collapse and DR heavy-cube lift recovery.</em>
</p>

<p align="center">
  <img src="figures/fig3_failure_stage_breakdown.png" width="94%" alt="Figure 3: Failure Stage Breakdown"/>
  <br/>
  <em>Figure 3: Stage distribution (<code>R0</code> Missed / <code>R1</code> Touched / <code>R2</code> Dropped / <code>R4</code> Success) across runs.</em>
</p>

</details>

<details>
<summary><b>Additional baselines (Figs 6–9)</b> — Local 8 GB SmolVLA (450M) and PPO (<code>Reacher-v5</code>)</summary>

#### 1. SmolVLA Action-Expert Fine-Tuning (`AlohaTransferCube-v0`, Local 8 GB GPU)

Started from `smolvla_base` (~450M params, SmolVLM2 prefix + Flow-Matching Action Expert, 10-step Euler ODE, `chunk_size=50`). Mapped ALOHA's top camera to `camera1` (`empty_cameras=2`) and padded 14-DoF state/action to `max_dim=32`. Vision encoder and VLM were frozen (`freeze_vision_encoder=true`, `train_expert_only=true`, `train_state_proj=true`), training on 50 scripted demos at `batch_size=1` (`1.95 GiB` peak VRAM, ~24m 25s for 5K steps). Scripts and CSV: [`run_smolvla_comparison.ps1`](scripts/run_smolvla_comparison.ps1), [`results/smolvla_summary.csv`](results/smolvla_summary.csv).

| Checkpoint | Steps | Eval Seeds | Handover (`R4`) | Contact (`R≥1`) | Lift (`R≥2`) | Mean Return |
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
      <sub><b>Figure 6</b>: Flow-Matching MSE loss (<code>2.192 → 0.034</code> on 5K) and cosine LR schedules.</sub>
    </td>
    <td width="48%" align="center">
      <img src="figures/fig7_smolvla_eval_comparison.png" width="100%" alt="SmolVLA Base vs 1K vs 5K dual-seed evaluation"/>
      <sub><b>Figure 7</b>: Handover counts (/20) and mean return across two 20-episode seed sets.</sub>
    </td>
  </tr>
</table>

*Limitations*: Single training seed (`seed=1000`), single scripted task, and one fixed instruction; all 50 demos were used for training (no held-out split, OOD, or new-instruction test). Cosine warmup/decay scales with total steps, and the second seed set (`2000..2019`) was added after checking `1000..1019`, so both are reported separately.

#### 2. On-Policy RL Check (`PPO` on MuJoCo `Reacher-v5`)

`Stable-Baselines3` PPO (`MlpPolicy`, `n_steps=1024`, `batch_size=64`, `lr=3e-4`, `gamma=0.99`, `gae_lambda=0.95`) trained for `100,352` steps on seeds `42` and `43` via [`train_reacher_ppo.py`](scripts/train_reacher_ppo.py) ([`results/ppo_reacher_summary.csv`](results/ppo_reacher_summary.csv)).

| Seed | Env Steps | Before Training (10 eps) | After Training (10 eps) | Reload Verified |
| :---: | :---: | :---: | :---: | :---: |
| `42` | `100,352` | `-13.83 ± 5.43` | **`-9.07 ± 2.93`** | Yes |
| `43` | `100,352` | `-11.87 ± 5.54` | **`-8.37 ± 3.70`** | Yes |

<table>
  <tr>
    <td width="50%" align="center">
      <img src="figures/fig8_ppo_reacher_seed42.png" width="100%" alt="PPO Reacher-v5 learning curve seed 42"/>
      <sub><b>Figure 8</b>: PPO <code>Reacher-v5</code> eval curve (seed 42).</sub>
    </td>
    <td width="50%" align="center">
      <img src="figures/fig9_ppo_reacher_seed43.png" width="100%" alt="PPO Reacher-v5 learning curve seed 43"/>
      <sub><b>Figure 9</b>: PPO <code>Reacher-v5</code> eval curve (seed 43).</sub>
    </td>
  </tr>
</table>

*Scope*: Low-dimensional continuous-control sanity check for on-policy RL training and checkpoint reloading; not a manipulation RL benchmark.

</details>

---

## Notes & Fixes

<details>
<summary><b>Policy & simulation bugs encountered</b> (5 items)</summary>

1. **`RandomAffine` misaligns pixels and joints**: LeRobot's default `ImageTransformsConfig` rotates (`±5°`) and shifts (`±5%`) images without transforming joint targets, pushing action jitter up `4.9×` (`d2 = 0.007703`). Keeping only `ColorJitter` + `SharpnessJitter` cut jitter by `57%` (`0.003337`) and got scripted ACT RHC-20 to `100%` ID (`20/20`).
2. **Why `RHC-20` collapsed under visual perturbations**: Even with full photometric augmentation (`100%` ID, `55%` Open-Loop visual OOD), `RHC-20` still dropped to `0%` on `visual_perturb`. That points to `±8 px` translation jitter and Gaussian noise—not color shift—being amplified by frequent replanning.
3. **`gym_aloha` silent 300-step cap on `AlohaInsertion-v0`**: Both ACT and Diffusion initially scored `0%` because `gym_aloha` registers `max_episode_steps=300` by default, while successful insertions happen between steps `328` and `358`. Passing `max_episode_steps=400` in [`eval_perturbed.py`](scripts/eval_perturbed.py) brought ACT OL to `35.0%` (built-in 400-step eval `50.0%`) and Diffusion DDPM-100 to `20.0%`.
4. **Jitter vs. dither in peg-in-hole**: On `AlohaInsertion-v0`, `RHC-20` (`7.3×` jitter spike, `d2: 0.001035 → 0.007525`) and `DDIM-16` (`d2=0.007029`) knock the peg off the chamfer (`5%` and `0%`). Small spatial/visual perturbations in Open-Loop ACT acted more like mechanical dither, slightly helping alignment (`50% / 45%`).
5. **Dual-expert data in `Mix-100` & π0.5 LoRA merging**: Mixing fast scripted demos (~220 steps) with slow high-grip DR demos (~320 steps) restored Open-Loop ID (`15–20% → 85%`), but deterministic `z=0` ACT oscillated between the two speeds under `RHC-20` (`15%` ID). Under heavy/slippery physics, that same `RHC-20` policy fell back onto the high-grip DR behavior (`8/20` lifts, `10%` handover; `25%` visual OOD). For π0.5, calling `merge_and_unload()` before evaluation removed LoRA adapter latency overhead.

</details>

<details>
<summary><b>Native Windows + RTX 5060 (<code>sm_120</code>) workarounds</b></summary>

- **Blackwell `sm_120`**: Installed `torch 2.11.0+cu128` in an isolated `uv` Python `3.12.14` environment (`LeRobot 0.7.1` requires Python `>= 3.12`).
- **Diffusion Policy on 8 GB VRAM**: Default `down_dims=[512, 1024, 2048]` OOMed immediately. Using `resize_shape=[240, 320]` and `down_dims=[256, 512, 1024]` (`76.4M` params) kept peak VRAM at `4.91 GB`.
- **LeRobot 0.7.1 patch ([`patches/lerobot_windows_compat.patch`](patches/lerobot_windows_compat.patch))**:
  - `pretrained.py` & `pipeline.py`: `.as_posix()` on `repo_id` to stop `HFValidationError` from Windows backslashes.
  - `train_utils.py`: `shutil.copytree` fallback in `update_last_checkpoint()` when symlink privileges are missing (`WinError 1314`).
  - `video_utils.py`: `stream.thread_count = 1` in `decode_video_frames_pyav()` to stop `libdav1d` multi-threaded native OOM around ~5,500 steps (used alongside `--eval.use_async_envs=false` and `vcodec="h264"`).

</details>

---

## Reproducing Results

### 1. Environment Setup (Windows + CUDA 12.8 via `uv`)

```powershell
# Python 3.12 env + CUDA 12.8 PyTorch (needed for RTX 50-series sm_120)
uv venv lerobot-py312-cu128 --python 3.12
.\lerobot-py312-cu128\Scripts\Activate.ps1
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Clone LeRobot at the tested 0.7.1 commit, apply the Windows patch, and install ALOHA extras
git clone https://github.com/huggingface/lerobot.git
cd lerobot
git checkout 56d1c5b
git apply ..\aloha-vla-manipulation-benchmark\patches\lerobot_windows_compat.patch
uv pip install -e ".[aloha]"
```

### 2. Main Commands

```powershell
# ACT / Diffusion 4-condition OOD evaluation (TransferCube or AlohaInsertion-v0)
python scripts/eval_perturbed.py `
  --task gym_aloha/AlohaTransferCube-v0 `
  --policy_path outputs/act_scripted_photo_10k/checkpoints/010000/pretrained_model `
  --conditions id,ood_pos,visual_perturb,physics_perturb `
  --n_episodes 20 --max_steps 400 --n_action_steps 20 --save_videos 3 `
  --output_dir outputs/eval_act_photo_rhc20

# π0.5 cloud 4090 D LoRA 2K + 4-cond OOD + ODE step sweep (set HF_TOKEN first)
bash scripts/run_pi05_lora_and_ablations.sh

# SmolVLA dual-seed evaluation & PPO Reacher-v5 baseline
powershell -File scripts/run_smolvla_comparison.ps1
python scripts/train_reacher_ppo.py --steps 100000 --seed 42
```

<details>
<summary><b>Full training, DR collection, queue, and plotting commands</b></summary>

```powershell
# 1. Collect 50 closed-loop verified DR episodes and build H.264 Mix-100 (40,000 frames)
python scripts/collect_dr_data.py `
  --repo_id local/aloha_sim_transfer_cube_dr `
  --output_dir D:\embodied_proj\datasets\aloha_sim_transfer_cube_dr `
  --n_episodes 50 --max_attempts 600 --seed 2026

python scripts/merge_lerobot_datasets.py `
  --output_dir D:\embodied_proj\datasets\aloha_sim_transfer_cube_mix100

# 2. Train ACT (Photometric-Only, 10K steps, ~2.10 GB VRAM, ~45 min on RTX 5060 Laptop)
$PhotoTfs = '{"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.8,1.2]}},"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.8,1.2]}},"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.5,1.5]}},"hue":{"weight":1.0,"type":"ColorJitter","kwargs":{"hue":[-0.05,0.05]}},"sharpness":{"weight":1.0,"type":"SharpnessJitter","kwargs":{"sharpness":[0.5,1.5]}}}'
lerobot-train `
  --policy.type=act --env.type=aloha --env.task=AlohaTransferCube-v0 `
  --dataset.repo_id=lerobot/aloha_sim_transfer_cube_scripted `
  --dataset.video_backend=pyav --dataset.image_transforms.enable=true `
  --dataset.image_transforms.tfs=$PhotoTfs `
  --batch_size=8 --num_workers=0 --steps=10000 --save_freq=5000 `
  --eval.use_async_envs=false --policy.push_to_hub=false `
  --output_dir=outputs/act_scripted_photo_10k

# 3. Train Diffusion Policy (8 GB VRAM config, 20K steps, 4.91 GB peak VRAM)
lerobot-train `
  --policy.type=diffusion --policy.resize_shape=[240,320] --policy.down_dims=[256,512,1024] `
  --env.type=aloha --env.task=AlohaTransferCube-v0 `
  --dataset.repo_id=lerobot/aloha_sim_transfer_cube_scripted --dataset.video_backend=pyav `
  --batch_size=8 --num_workers=0 --steps=20000 --save_freq=5000 `
  --eval.use_async_envs=false --policy.push_to_hub=false `
  --output_dir=outputs/diffusion_scripted_20k

# 4. Regenerate figures and GIFs
# (Plotting and queue scripts default to the author's local outputs/ paths;
#  adjust the path constants at the top of each script if running on your own outputs.)
python scripts/plot_ablations.py
python scripts/plot_pi05_results.py
python scripts/make_comparison_gifs.py
```

Unattended queue scripts (5K checkpoint resume):
- `scripts/run_ablation_queue.ps1` (ACT Chunk / TE / Data-Scale / DR Photo)
- `scripts/run_day4_queue.ps1` (ACT Photo-Only + Diffusion 20K + throughput)
- `scripts/run_day5_queue.ps1` (`AlohaInsertion-v0` ACT 10K + Diffusion 20K)
- `scripts/run_mix100_queue.ps1` (`Mix-100` merge + 20K training & OOD eval)

</details>

### 3. Hardware & Software Tested

| Item | Spec |
| :--- | :--- |
| **Local GPU** | NVIDIA GeForce RTX 5060 Laptop (`8 GB` VRAM, Blackwell `sm_120`, Driver `591.91` / CUDA `13.1`) |
| **Cloud GPU (π0.5)** | NVIDIA GeForce RTX 4090 D (`24 GB` VRAM, Ubuntu 22.04, `torch 2.15.0+cu132`, `lerobot 0.7.1`, PEFT LoRA) |
| **CPU / RAM** | Intel Core i7-13650HX (14C/20T) / `16 GB` RAM |
| **OS & Packages** | Windows 11 · `uv 0.12.15` · Python `3.12.14` · `torch 2.11.0+cu128` · `lerobot 0.7.1` · `gym-aloha` / MuJoCo |

---

## Acknowledgements & License

Built with [Hugging Face LeRobot](https://github.com/huggingface/lerobot), [gym-aloha](https://github.com/huggingface/gym-aloha) / ALOHA, [π0.5](https://huggingface.co/lerobot/pi05_base), [SmolVLA](https://huggingface.co/lerobot/smolvla_base), and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3). Licensed under [MIT](LICENSE).
