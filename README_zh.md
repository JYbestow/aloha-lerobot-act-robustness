<div align="center">

# ALOHA 双臂操作策略与 VLA 对比实验

[English](README.md) | **简体中文**

<p align="center">
  在双臂 MuJoCo ALOHA 仿真环境中，用同一套数据和评测协议对比 <b>ACT</b>、<b>Diffusion Policy</b>、<b>SmolVLA</b> 与 <b>π0.5（LoRA）</b>，附带 4 工况 OOD 扰动测试、Flow-Matching ODE 步数实验以及域随机化数采脚本。
</p>

[![Python 3.12](https://img.shields.io/badge/Python-3.12.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11+cu128](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu128-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LeRobot 0.7.1](https://img.shields.io/badge/LeRobot-0.7.1-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://github.com/huggingface/lerobot)
[![MuJoCo / gym_aloha](https://img.shields.io/badge/Sim-MuJoCo%20%2F%20gym__aloha-0072B2?style=flat-square)](https://github.com/huggingface/gym-aloha)
[![GPU RTX 5060 8GB / 4090D 24GB](https://img.shields.io/badge/GPU-RTX%205060%208GB%20%2F%204090D%2024GB-76B900?style=flat-square&logo=nvidia&logoColor=white)](#环境与复现)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](LICENSE)

<p align="center">
  <a href="#实验结果总览">实验总览</a> ·
  <a href="#演示回放">演示回放</a> ·
  <a href="#代码与评测流程">评测流程</a> ·
  <a href="#π05-微调与推理步数实验">π0.5 与 ODE 步数</a> ·
  <a href="#act-与-diffusion-对比">ACT vs. Diffusion</a> ·
  <a href="#踩坑记录">踩坑记录</a> ·
  <a href="#环境与复现">环境与复现</a>
</p>

</div>

---

## 实验结果总览

以下模型均在 `AlohaTransferCube-v0` 的同一套 `50` 条脚本演示（`20,000` 帧）上训练或微调，并用确定性 `20` 回合（`max_steps=400`）评测。原始日志与汇总 CSV 见 [`results/`](results/README.md)。

| 策略 | 参数量 *（可训练）* | 硬件与峰值显存 | 标准 ID *（20 回合）* | 视觉扰动 OOD | `p99` 单块延迟 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ACT** *(CVAE + Transformer)* | `52M` *(`52M`)* | RTX 5060 8 GB *(`2.10 GB`)* | **`100.0%`** *(纯光度 RHC-20)* | **`55.0%`** *(OL)* / `0%` *(RHC)* | **`11.6 ms`** | `10K` 步收敛，延迟在 50 Hz 预算内；加 `TE` 后 `d2` 降 `26×` |
| **Diffusion Policy** *(1D UNet)* | `76.4M` *(`76.4M`)* | RTX 5060 8 GB *(`4.91 GB`)* | `95.0%` *(DDPM)* / `70%` *(DDIM)* | `5.0%` *(DDIM-16)* | `921.6 ms` / `129.1 ms` | `DDIM-16` 比 `DDPM-100` 快 `7.1×`，但掉 `25%` ID、抖动涨 `10.7×` |
| **SmolVLA** *(Flow-Matching VLA)* | `450M` *(动作专家)* | RTX 5060 8 GB *(`1.95 GiB`)* | `45.0%` / `30.0%` *(双 seed)* | — | — | 8 GB 笔记本显存可跑（`bs=1`，`5K` 步从 `0/20` 到 `9/20 & 6/20`） |
| **π0.5 LoRA** *(Flow-Matching VLA)* | `4.14B` *(`46.1M` LoRA)* | RTX 4090 D 24 GB *(`13.18 GB`)* | **`75.0%` / `70.0%`** *(10 步)*<br/>**`90.0%`** *(2 步 ODE)* | **`30.0%`** *(无增强)* | `505.5 ms` → **`191.0 ms`** *(2 步)* | 全线性层 LoRA 明显好于冻结 VLM（`5% → 75%`）；2 步 ODE 提速 `2.65×` 且未掉点 |

几组实测中比较关键的现象：

- 4.14B π0.5 如果冻结 PaliGemma、只训 `693M` 动作专家（`3K` 步），训练 loss 降到 `0.007`，双 seed 成功率还是卡在 `1/20`（`5%`）。换成 `r=16` 的 `all-linear` LoRA（可训练参数 `46.1M`，`2K` 步，峰值显存 `13.18 GB`）后，双 seed 升到 `15/20`（`75%`）和 `14/20`（`70%`）。
- 不重训权重，直接把 π0.5 的欧拉 ODE 步数从 `10` 降到 `2`，`p99` 单块延迟从 `505.5 ms` 降到 `191.0 ms`（`2.65×` 提速），动作平滑度 `d2` 也从 `0.001479` 降到 `0.001040`（ID `18/20`）。Diffusion Policy 缩步数的代价要大得多，从 `DDPM-100` 切到 `DDIM-16` 会掉 `25%` ID 且抖动增至 `10.7×`。
- 高频重规划（`RHC-20`）对任务和噪声很敏感。它在 `TransferCube` 标准 ID 上能把成功率从 `70%` 推到 `95%`（配纯光度增强达 `100%`），但在 `±8 px` 图像平移下会掉到 `0%`，在轴孔装配 `AlohaInsertion-v0` 上还会让抖动涨 `7.3×`（ID `35% → 5%`）。
- 大模型预训练解决不了物理动力学和空间外推。4.14B π0.5 在低摩擦加增重的物理 OOD 下仍是 `0%`，空间外环也只有 `5%`。想把重物抬起来，还是得补域随机化数据（`Mix-100` 能抬起 `8/20`、完成 `10%` 交接）。

> [!NOTE]
> 后文表格里的有效策略吞吐（`step/s`）是 GPU 离线按 `chunk_size / chunk_inference_time` 算出来的，不是真机硬件控制频率；`p99` 单块延迟对应 50 Hz（`20 ms`）控制周期下的阻塞时间。

---

## 演示回放

下面三组对比动图均由真实评测视频经 [`scripts/make_comparison_gifs.py`](scripts/make_comparison_gifs.py) 以 `2×` 倍速（`15 fps`）同步合成。

<table>
  <tr>
    <th width="50%">1. 物理扰动 OOD：基线 ACT vs. DR 增强 ACT</th>
    <th width="50%">2. TransferCube：ACT 纯光度 RHC-20 vs. Diffusion DDPM-100</th>
  </tr>
  <tr>
    <td align="center">
      <img src="figures/gif1_ood_physics_baseline_vs_dr.gif" width="100%" alt="Physics OOD: Baseline FAIL vs DR-Enhanced SUCCESS"/>
      <sub><b>物理 OOD</b>（<code>fric=0.35</code>、<code>3×</code> 增重、<code>0.85×</code> 增益）：纯脚本基线 ACT 抬不起方块（<code>0/20</code>），DR 数据训出的 ACT 可以抬起并交接。</sub>
    </td>
    <td align="center">
      <img src="figures/gif2_act_vs_diffusion_transfer.gif" width="100%" alt="ACT Photo RHC-20 vs Diffusion DDPM-100"/>
      <sub><b>ID 对比</b>：ACT 纯光度 RHC-20 为 <b>100% ID</b>、<b>906 step/s</b>（<code>p99=11.6 ms</code>）；Diffusion 20K DDPM-100 为 <b>95% ID</b>，但每 32 步阻塞 <code>p99=921.6 ms</code>（<b>33.9 step/s</b>）。</sub>
    </td>
  </tr>
  <tr>
    <th colspan="2">3. 轴孔装配（<code>AlohaInsertion-v0</code>，400 步）：开环 Open-Loop vs. RHC-20</th>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="figures/gif3_insertion_act_ol_vs_rhc20.gif" width="76%" alt="AlohaInsertion ACT Open-Loop vs RHC-20"/>
      <br/>
      <sub><b>接触装配中的反转</b>：在 <code>AlohaInsertion-v0</code> 上，每 20 步重规划会让动作抖动涨到 <b>7.3×</b>（<code>d2: 0.001035 → 0.007525</code>），ID 成功率从 <b>35% 掉到 5%</b>。</sub>
    </td>
  </tr>
</table>

---

## 代码与评测流程

```mermaid
flowchart LR
    subgraph D["任务与数据"]
        D1["AlohaTransferCube-v0<br/>50 条脚本演示"]
        D2["AlohaInsertion-v0<br/>50 条脚本演示"]
        D3["DR 数采脚本<br/>50 条校验 DR + Mix-100"]
    end

    subgraph P["策略模型"]
        P1["ACT (52M)<br/>OL / RHC-20 / TE"]
        P2["Diffusion (76.4M)<br/>DDPM-100 / DDIM-16"]
        P3["SmolVLA (450M)<br/>8 GB 动作专家微调"]
        P4["pi0.5 (4.14B)<br/>LoRA all-linear + QUANTILES"]
    end

    subgraph E["统一评测"]
        E1["4 工况 OOD<br/>ID / 空间 / 视觉 / 物理"]
        E2["ODE 步数测试<br/>10 / 5 / 2 步欧拉积分"]
        E3["原始日志与汇总<br/>R0-R4, d2, p99, results/*.csv"]
    end

    D1 & D2 & D3 --> P1 & P2
    D1 --> P3 & P4
    P1 & P2 & P3 & P4 --> E1
    P4 --> E2
    E1 & E2 --> E3
```

| 模块 | 主要实现 |
| :--- | :--- |
| **OOD 与 ODE 评测脚本**<br/>[`eval_perturbed.py`](scripts/eval_perturbed.py) · [`eval_pi05_ood_and_steps.py`](scripts/eval_pi05_ood_and_steps.py) | 每回合开始前重置 MuJoCo 物理参数（`geom_friction`、`body_mass`、`actuator_gainprm`）；显式传入 `max_episode_steps=400` 避开 `gym_aloha` 默认 300 步截断；记录 `R0/R1/R2/R4`、二阶平滑度 $d_2 = \frac{1}{T-2}\sum \|a_{t+2} - 2a_{t+1} + a_t\|_2^2$、CUDA 同步 `p99` 单块延迟以及合并权重后的 π0.5 ODE 步数测试。 |
| **DR 数采与数据合并**<br/>[`collect_dr_data.py`](scripts/collect_dr_data.py) · [`merge_lerobot_datasets.py`](scripts/merge_lerobot_datasets.py) | 随机采样方块初始位置（`x∈[-0.03, 0.23]`、`y∈[0.37, 0.63]`）、摩擦（`[0.40, 1.0]`）、质量（`[0.05, 0.13] kg`）与增益（`[0.85, 1.05]×`）；通过 `normalize_puppet_gripper_position` 换算真实夹持力，再做关节空间闭环回放校验（523 次筛出 50 条满分轨迹）；最后用 PyArrow + 单线程 PyAV（`thread_count=1`）合成为 H.264 编码的 `Mix-100`（`40,000` 帧）。 |
| **Windows + `sm_120` 补丁**<br/>[`patches/lerobot_windows_compat.patch`](patches/lerobot_windows_compat.patch) | 改了 LeRobot `0.7.1` 的 4 个文件（`+21 / -10` 行），解决 Windows 路径反斜杠报错、无符号链接权限 `WinError 1314`、OpenBLAS 多进程崩溃和 PyAV `libdav1d` 多线程内存溢出。 |

<details>
<summary><b>查看完整目录结构</b>（11 张图、3 个 GIF、原始 CSV/JSON、17 个脚本）</summary>

```text
aloha-vla-manipulation-benchmark/
├── figures/                                   # 11 张统计图 + 3 个对比 GIF
│   ├── gif1_ood_physics_baseline_vs_dr.gif
│   ├── gif2_act_vs_diffusion_transfer.gif
│   ├── gif3_insertion_act_ol_vs_rhc20.gif
│   ├── fig1_act_mechanism_ablations.png       # ACT chunk_size、OL/RHC-20/TE 与数据规模消融
│   ├── fig2_ood_robustness_matrix.png         # 4 工况 OOD 热力图
│   ├── fig3_failure_stage_breakdown.png       # R0 / R1 / R2 / R4 阶段分布
│   ├── fig4_smoothness_vs_success_pareto.png  # 平滑度 d2 vs. ID 成功率
│   ├── fig5_act_vs_diffusion_head2head.png    # ACT vs. Diffusion 收敛与延迟对比
│   ├── fig6_smolvla_training_curves.png       # SmolVLA 1K vs. 5K loss 与学习率
│   ├── fig7_smolvla_eval_comparison.png       # SmolVLA Base / 1K / 5K 双 seed 评测
│   ├── fig8_ppo_reacher_seed42.png            # PPO Reacher-v5 评估曲线（seed 42）
│   ├── fig9_ppo_reacher_seed43.png            # PPO Reacher-v5 评估曲线（seed 43）
│   ├── fig10_pi05_adaptation_and_ood.png      # π0.5 冻结 VLM vs. LoRA + 4 工况 OOD
│   └── fig11_pi05_ode_step_ablation.png       # π0.5 ODE 步数（10/5/2）vs. Diffusion
├── patches/
│   └── lerobot_windows_compat.patch           # LeRobot 0.7.1 Windows 兼容补丁
├── results/                                   # 原始 JSON 日志与汇总 CSV
│   ├── README.md
│   ├── act_diffusion_summary.csv              # 26 组 ACT / Diffusion / Mix-100 / Insertion 实验汇总（70 行）
│   ├── smolvla_summary.csv                    # SmolVLA Base / 1K / 5K 双 seed 汇总
│   ├── ppo_reacher_summary.csv                # PPO Reacher-v5 双 seed 训练前后记录
│   ├── pi05_stage1/                           # π0.5 零样本与冻结 VLM 3K 原始日志和 JSON
│   └── pi05_lora_2k/                          # π0.5 LoRA 2K、4 工况 OOD 与 ODE 步数 JSON/CSV
├── scripts/
│   ├── eval_perturbed.py                      # 4 工况 OOD 评测脚本（ACT & Diffusion）
│   ├── eval_pi05_ood_and_steps.py             # π0.5 PEFT 合并加载 + OOD + ODE 步数评测
│   ├── run_pi05_frozen_vlm_3k.sh              # 云端 4090 D π0.5 零样本 + 冻结 VLM 脚本
│   ├── run_pi05_lora_and_ablations.sh         # 云端 4090 D π0.5 LoRA 2K + OOD + ODE 脚本
│   ├── plot_pi05_results.py                   # 生成 Fig 10–11
│   ├── collect_dr_data.py                     # Mocap 脚本专家 + 关节空间校验 DR 数采
│   ├── merge_lerobot_datasets.py              # 单线程 PyArrow+PyAV 合并 Mix-100
│   ├── plot_ablations.py                      # 生成 Fig 1–5
│   ├── make_comparison_gifs.py                # 两遍 FFmpeg 对比 GIF 生成脚本
│   ├── run_smolvla_comparison.ps1             # SmolVLA Base / 1K / 5K 双 seed 评测脚本
│   ├── summarize_smolvla_budget.py            # 生成 Fig 6–7 与汇总 CSV/JSON
│   ├── train_reacher_ppo.py                   # Stable-Baselines3 PPO Reacher-v5 脚本
│   └── run_*_queue.ps1                        # 本地 5K 断点续训队列脚本
├── LICENSE
├── README.md
└── README_zh.md
```

</details>

---

## π0.5 微调与推理步数实验

在单卡 **24 GB RTX 4090 D** 上基于 `lerobot/pi05_base`（PaliGemma 3B + Gemma 300M 动作专家，`bf16` + 梯度检查点，`chunk_size=50`，`empty_cameras=2`，`observation.images.top → observation.images.base_0_rgb`）进行实验。为保留 π0.5 原生 `QUANTILES` 归一化与 256-bin 状态文本编码，训练前先对 20,000 帧 ALOHA 数据重新统计了 `q01/q99` 分位数（[`run_pi05_lora_and_ablations.sh`](scripts/run_pi05_lora_and_ablations.sh)、[`eval_pi05_ood_and_steps.py`](scripts/eval_pi05_ood_and_steps.py)）。

### 1. 微调方式对比与 4 工况 OOD（`AlohaTransferCube-v0`）

| 实验组 | 可训练参数 | 峰值显存 | 步数 *（Batch）* | `seed 1000..1019` | `seed 2000..2019` | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`pi05_base` 零样本** | `0` | — | `0` | `0/20` (`0.0%`) | `0/20` (`0.0%`) | 3 视角预训练权重无法零样本迁移到单视角 ALOHA |
| **冻结 VLM 仅训动作专家** (`lr=2.5e-5`) | `693M` | `12.85 GB` | `3,000` *(`bs=4`)* | `1/20` (`5.0%`) | `1/20` (`5.0%`) | loss 降到 `0.007`（`5/20` 抬起），但冻结 SigLIP/PaliGemma + 低学习率卡在交接（RHC-20 也是 `0%`） |
| **LoRA `all-linear`** (`r=16, α=32, lr=2e-4`) | **`46.1M`** | **`13.18 GB`** | **`2,000`** *(`bs=8`)* | **`15/20` (`75.0%`)** | **`14/20` (`70.0%`)** | 同时微调 SigLIP、PaliGemma 与动作专家（`loss 0.127 → 0.003`） |

合并 `LoRA 2K` 权重后跑 4 工况 OOD（10 步 ODE，`seed=1000..1019`）：

- **标准 ID**：**`75.0%`**（`15/20`，`avg_max_r=3.30`，`d2=0.001479`，`p99=505.5 ms`）
- **空间外环 OOD**：**`5.0%`**（`1/20`，`avg_max_r=0.45`）。只有 50 条单视角演示时，预训练补不上工作空间覆盖。
- **视觉扰动** *(光度+噪声+`±8 px`)*：**`30.0%`**（`6/20`，`avg_max_r=1.80`）。微调没加光度增强，仍高于 ACT RHC-20（`0%`）和 Diffusion DDIM-16（`5%`）。
- **物理扰动** *(`0.35` 摩擦+`3×` 重+`0.85×` 增益)*：**`0.0%`**（`0/20`）。动力学偏移还是要靠 DR 数据。

<p align="center">
  <img src="figures/fig10_pi05_adaptation_and_ood.png" width="98%" alt="图 10：π0.5 LoRA 微调与 4 工况 OOD"/>
  <br/>
  <em>图 10：π0.5 训练 loss、冻结 VLM 与 LoRA <code>all-linear</code> 双 seed 对比，以及 4 工况 OOD 相对 ACT 的表现。</em>
</p>

### 2. Flow-Matching ODE 推理步数实验（免重训，同一 2K 合并权重）

| `num_inference_steps` | ID 成功率 (%) | `avg_max_reward` | 平滑度 `d2` (↓) | `p99` 单块延迟 (↓) | 相对 10 步加速 | 有效吞吐 (`step/s`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`10`（默认）** | `75.0%` (`15/20`) | `3.30` | `0.001479` | `505.5 ms` | `1.00×` | `40.3` |
| **`5` 步** | `65.0%` (`13/20`) | `3.15` | `0.001266` | `282.9 ms` | **`1.79×`** | `46.3` |
| **`2` 步** | **`90.0%` (`18/20`)** | **`3.75`** | **`0.001040`** | **`191.0 ms`** | **`2.65×`** | **`49.2`** |

> [!NOTE]
> 每组只有 20 个回合，`15/20`、`13/20`、`18/20` 的波动落在二项抽样方差范围内。这里真正可靠的现象是：Rectified Flow Matching 缩到 `2` 步欧拉积分时延迟降了 `2.65×`、动作更平（`d2: 0.001479 → 0.001040`），没有像 Diffusion `DDPM-100 → DDIM-16` 那样掉点崩掉。

<p align="center">
  <img src="figures/fig11_pi05_ode_step_ablation.png" width="96%" alt="图 11：π0.5 ODE 推理步数对比"/>
  <br/>
  <em>图 11：π0.5 免重训 ODE 步数缩减（10 → 5 → 2 步）与 Diffusion Policy DDPM-100 → DDIM-16 对比。</em>
</p>

---

## ACT 与 Diffusion 对比

本地 RTX 5060 Laptop（8 GB）上对 `AlohaTransferCube-v0` 与 `AlohaInsertion-v0` 的评测结果（`seed=1000..1019`，`max_steps=400`），完整数据见 [`results/act_diffusion_summary.csv`](results/act_diffusion_summary.csv)。

| 指标 | ACT OL / Photo RHC-20 / TE (`10K`) | Diffusion DDIM-16 (`10K → 20K`) | Diffusion DDPM-100 (`20K`) | `AlohaInsertion-v0` *(400 步)* |
| :--- | :---: | :---: | :---: | :---: |
| **标准 ID 成功率 (%)** | `70.0%` / **`100.0%`** / `80.0%` | `0.0%` → **`70.0%`** | **`95.0%`** (19/20) | **ACT OL `35.0%`** *(内置 400 步 `50%`)* / TE `25%` / RHC-20 `5%` vs. **Diff DDPM `20.0%`** / DDIM `0.0%` |
| **三项 OOD 均值 (%)** | **`23.3%`** (`OL`) / `8.3%` (`RHC-20`) | `0.0%` → `1.7%` (`0/5/0%`) | — *(仅测 ID)* | **ACT OL `31.7%`** (`50% / 45% / 0%`) vs. ACT RHC-20 `1.7%` / Diff DDIM-16 `0.0%` |
| **离线有效策略吞吐 (`step/s`)** | **`1036`** / **`906`** / `86.4` | `217.9` | `33.9` *(低于 50 Hz)* | **ACT OL `1254`** / TE `73.6` vs. Diff DDPM `38.7` / DDIM `213.8` |
| **单块峰值延迟 (`p99`)** | **`10.4 ms`** / **`11.6 ms`** / `17.5 ms` | `129.1 ms` | **`921.6 ms`** *(每 32 步阻塞 ~0.9s)* | **ACT OL `10.3 ms`** / TE `23.5 ms` vs. Diff DDPM `797.3 ms` / DDIM `145.3 ms` |
| **训练峰值显存 (GB)** | **`2.10 GB`** (`52M`, `bs=8`) | `4.91 GB` (`76.4M`, `240×320`, `256-512-1024`) | `4.91 GB` | **ACT `2.10 GB`** vs. **Diffusion `4.91 GB`** |
| **动作平滑度 `d2` (↓)** | `0.001571` / `0.001526` / **`0.000060`** | `0.046945` → `0.004342` | **`0.000405`** *(比 DDIM 平滑 10.7×)* | **ACT TE `0.000040`** / OL `0.001035` / RHC-20 `0.007525` vs. Diff DDPM `0.002067` / DDIM `0.007029` |
| **收敛步数** | **`10,000`** | `20,000` *(10K 时为 0%)* | `20,000` | **ACT `10K`** *(平均最大奖励 `3.35`)* vs. **Diff `20K`** *(`1.65`)* |

<p align="center">
  <img src="figures/fig5_act_vs_diffusion_head2head.png" width="96%" alt="图 5：ACT vs Diffusion Policy 对比"/>
  <br/>
  <em>图 5：ACT 与 Diffusion Policy 在训练步数、50 Hz 延迟预算与各项指标上的对比。</em>
</p>

<details>
<summary><b>附表 A1 与图 1、图 4</b> — ACT 的 chunk 长度、推理模式（OL / RHC-20 / TE）与数据量消融</summary>

> 阶段奖励：`R0` = 抓空未接触，`R1` = 仅触碰，`R2` = 右臂抬起但交接掉落，`R4` = 双臂交接成功（全程无 `R3`）。

| 实验配置 | `chunk_size` | 推理模式（`n_action_steps`） | 演示数 ($N$) | ID 成功率 (%) | 平滑度 `d2` (↓) | 阶段分布（`R0 / R1 / R2 / R4`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline-10** | 10 | 开环（`k=10`） | 50 | **5.0%** (1/20) | `0.005588` | `9 / 5 / 5 / 1`，累积误差和抖动都很重 |
| **Baseline-50** | 50 | 开环（`k=50`） | 50 | **40.0%** (8/20) | `0.001054` | `2 / 3 / 7 / 8`，能抬起，主要掉在交接（`R2=7`） |
| **Baseline-100（默认）** | 100 | 开环（`k=100`） | 50 | **70.0%** (14/20) | `0.001571` | `2 / 1 / 3 / 14`，长 chunk 减少了早期漂移 |
| **Baseline-100 + RHC-20** | 100 | RHC（`k=20`） | 50 | **95.0%** (19/20) | `0.001407` | `0 / 0 / 1 / 19`，闭环重规划消除了抓空 `R0` |
| **Baseline-100 + TE** | 100 | TE（`k=1, m=0.01`） | 50 | **80.0%** (16/20) | **`0.000060`** | `2 / 1 / 1 / 16`，抖动降 `26×`，ID +10% |
| **Data-Scale-10** | 100 | 开环（`k=100`） | 10 | **40.0%** (8/20) | `0.001612` | `5 / 5 / 2 / 8`，工作空间覆盖太稀 |
| **Data-Scale-25** | 100 | 开环（`k=100`） | 25 | **80.0%** (16/20) | `0.001675` | `3 / 0 / 1 / 16`，10K 步上限下单条轨迹多练了一倍 |

<p align="center">
  <img src="figures/fig1_act_mechanism_ablations.png" width="96%" alt="图 1：ACT 机制与数据量消融"/>
  <br/>
  <em>图 1：ACT 在 chunk 长度、推理模式（Open-Loop / RHC-20 / TE）与演示条数上的消融结果。</em>
</p>

<p align="center">
  <img src="figures/fig4_smoothness_vs_success_pareto.png" width="84%" alt="图 4：动作平滑度与成功率"/>
  <br/>
  <em>图 4：不同 ACT 配置在动作平滑度（对数尺度 <code>d2</code>）与 ID 成功率之间的权衡。</em>
</p>

</details>

<details>
<summary><b>附表 A2 与图 2、图 3</b> — 4 工况 OOD 矩阵与 Mix-100（50 脚本 + 50 DR）</summary>

> 前 6 列均为 `10K` 步；`Mix-100`（50 条脚本 + 50 条 DR）训 `20K` 步并配纯光度增强。

| 评测工况 | Baseline OL (`k=100`) | Baseline RHC-20 | Photo-Only OL (`k=100`) | Photo-Only RHC-20 | Enhanced v1 (DR50+Affine) | Enhanced v2 (DR50+Photo) | **Mix-100 20K (`OL / RHC-20`)** | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. 标准 ID** | 70.0% (14/20) | 95.0% (19/20) | 85.0% (17/20) | **100.0%** (20/20) | 20.0% (4/20) | 15.0% (3/20) | **`85.0%` / `15.0%`** *(TE `70%`)* | 纯光度 + RHC-20 跑满 `20/20`；`Mix-100 OL` 拉回 ID（`85%`），但 `RHC-20` 出现快/慢模式来回切 |
| **2. 空间外环 OOD** | 20.0% (4/20) | 15.0% (3/20) | 15.0% (3/20) | **25.0%** (5/20) | 10.0% (2/20) | 10.0% (2/20) | `5.0%` / `5.0%` | 失败主要集中在初次抓取阶段 `R0` |
| **3. 视觉扰动** *(光度+噪声+`±8px`)* | 50.0% (10/20) | 0.0% (0/20) | **55.0%** (11/20) | 0.0% (0/20) | 15.0% (3/20) | 10.0% (2/20) | `35.0%` / **`25.0%`** | 纯脚本 RHC-20 遇 `±8px` 平移归零；`Mix-100 RHC-20` 保留了 `25%` |
| **4. 物理扰动** *(`0.35` 摩擦+`3×` 重+`0.85×` 增益)* | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | **10.0%** (2/20) | 0.0% (0/20) | `0.0%` / **`10.0%`** *(`R≥2`: `8/20`)* | 纯脚本模型全员抬不起来（`R0=20/20`）；DR 与 `Mix-100 RHC-20` 可抬起重物（`6–12/20` 抬起、`10%` 交接） |

<p align="center">
  <img src="figures/fig2_ood_robustness_matrix.png" width="94%" alt="图 2：4 工况 OOD 热力图"/>
  <br/>
  <em>图 2：4 工况 OOD 成功率热力图。</em>
</p>

<p align="center">
  <img src="figures/fig3_failure_stage_breakdown.png" width="94%" alt="图 3：失败阶段分解"/>
  <br/>
  <em>图 3：各实验组的 <code>R0</code> 抓空 / <code>R1</code> 触碰 / <code>R2</code> 掉落 / <code>R4</code> 成功分布。</em>
</p>

</details>

<details>
<summary><b>补充基线（图 6–9）</b> — 本地 8 GB SmolVLA（450M）与 PPO（<code>Reacher-v5</code>）</summary>

#### 1. SmolVLA 动作专家微调（`AlohaTransferCube-v0`，本地 8 GB 显卡）

基于 `smolvla_base`（~450M 参数，SmolVLM2 前缀 + Flow-Matching 动作专家，10 步欧拉 ODE，`chunk_size=50`），把 ALOHA 顶视相机映射到 `camera1`（2 路空相机掩码），14 维状态/动作补零到 `max_dim=32`。冻结视觉编码器与 VLM，只微调 Action Expert 与 State Projection（`bs=1`，峰值显存 `1.95 GiB`，5K 步约 24 分 25 秒）。脚本与数据见 [`run_smolvla_comparison.ps1`](scripts/run_smolvla_comparison.ps1)、[`results/smolvla_summary.csv`](results/smolvla_summary.csv)。

| 权重 | 步数 | 评测 Seed | 交接成功 (`R4`) | 触碰 (`R≥1`) | 抬起 (`R≥2`) | 平均回报 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **预训练基线** | `0` | `1000..1019` | `0/20` (`0.0%`) | `0/20` | `0/20` | `0.00` |
| **SmolVLA-1K** | `1,000` | `1000..1019` | `0/20` (`0.0%`) | `2/20` | `1/20` | `0.30` |
| **SmolVLA-5K** | `5,000` | `1000..1019` | **`9/20` (`45.0%`)** | `16/20` | `14/20` | `76.55` |
| **预训练基线** | `0` | `2000..2019` | `0/20` (`0.0%`) | `0/20` | `0/20` | `0.00` |
| **SmolVLA-5K** | `5,000` | `2000..2019` | **`6/20` (`30.0%`)** | `16/20` | `11/20` | `57.90` |

<table>
  <tr>
    <td width="52%" align="center">
      <img src="figures/fig6_smolvla_training_curves.png" width="100%" alt="SmolVLA 1K vs 5K 训练曲线"/>
      <sub><b>图 6</b>：Flow-Matching MSE loss（5K 步 <code>2.192 → 0.034</code>）与余弦学习率曲线。</sub>
    </td>
    <td width="48%" align="center">
      <img src="figures/fig7_smolvla_eval_comparison.png" width="100%" alt="SmolVLA 双 seed 评测对比"/>
      <sub><b>图 7</b>：两组 20 回合 seed 区间上的交接次数与平均回报。</sub>
    </td>
  </tr>
</table>

*实验范围说明*：单训练 seed（`seed=1000`）、单任务单条固定语言指令，50 条演示全用于训练（无验证集、未测 OOD 或新指令）；第二组 seed 区间是看完第一组后补测的，所以分开列出 `9/20` 与 `6/20`。

#### 2. On-Policy RL 链路验证（`PPO` on MuJoCo `Reacher-v5`）

用 `Stable-Baselines3` PPO（`MlpPolicy`, `n_steps=1024`, `batch_size=64`, `lr=3e-4`, `gamma=0.99`, `gae_lambda=0.95`）在 `Reacher-v5` 上跑了两个 seed（`42`、`43`），各 `100,352` 步并做了保存后重载验证（[`train_reacher_ppo.py`](scripts/train_reacher_ppo.py)、[`results/ppo_reacher_summary.csv`](results/ppo_reacher_summary.csv)）。

| Seed | 环境步数 | 训练前（10 回合） | 训练后（10 回合） | 重载验证 |
| :---: | :---: | :---: | :---: | :---: |
| `42` | `100,352` | `-13.83 ± 5.43` | **`-9.07 ± 2.93`** | 通过 |
| `43` | `100,352` | `-11.87 ± 5.54` | **`-8.37 ± 3.70`** | 通过 |

<table>
  <tr>
    <td width="50%" align="center">
      <img src="figures/fig8_ppo_reacher_seed42.png" width="100%" alt="PPO Reacher-v5 seed 42"/>
      <sub><b>图 8</b>：PPO <code>Reacher-v5</code> 评估曲线（seed 42）。</sub>
    </td>
    <td width="50%" align="center">
      <img src="figures/fig9_ppo_reacher_seed43.png" width="100%" alt="PPO Reacher-v5 seed 43"/>
      <sub><b>图 9</b>：PPO <code>Reacher-v5</code> 评估曲线（seed 43）。</sub>
    </td>
  </tr>
</table>

*说明*：这组只是低维连续控制下的 On-Policy RL 训练与重载检查，不算机械臂操作 RL 基准。

</details>

---

## 踩坑记录

<details>
<summary><b>策略与仿真相关的问题</b>（5 条）</summary>

1. **`RandomAffine` 会打乱像素和关节的对应关系**：LeRobot 默认的 `ImageTransformsConfig` 带了 `±5°` 旋转和 `±5%` 平移，但没有同步改关节动作标签，动作抖动直接涨了 `4.9×`（`d2 = 0.007703`）。只保留 `ColorJitter` 和 `SharpnessJitter` 后抖动降了 `57%`（`0.003337`），ACT RHC-20 在标准 ID 上跑到了 `100%`（`20/20`）。
2. **定位 `RHC-20` 视觉扰动归零的原因**：加上纯光度增强后，开环视觉 OOD 升到 `55%`，但 `RHC-20` 还是 `0%`。对照来看，高频重规划主要放大的是 `±8 px` 图像平移和噪声，而不是亮度或对比度变化。
3. **`gym_aloha` 在 `AlohaInsertion-v0` 上默认 300 步截断**：一开始 ACT 和 Diffusion 测出来全是 `0%`，后来查到 `gym_aloha` 注册的默认上限是 `max_episode_steps=300`，而插孔动作大多完成在 `328–358` 步。在 [`eval_perturbed.py`](scripts/eval_perturbed.py) 里显式改成 `400` 步后，ACT 开环恢复到 `35.0%`（内置 400 步评测 `50.0%`），Diffusion DDPM-100 恢复到 `20.0%`。
4. **轴孔装配里的抖动与“微振”**：毫米级对准时，`RHC-20` 的 `7.3×` 抖动（`d2: 0.001035 → 0.007525`）和 `DDIM-16` 的粗粒度噪声（`d2=0.007029`）都会把销轴弹离倒角（`5%` 和 `0%`）；反倒是开环 ACT 下带一点位置或图像小扰动时，更容易滑进倒角（`50% / 45%`）。
5. **异构双专家数据与 π0.5 权重合并**：把 ~220 步的脚本轨迹和 ~320 步的 DR 轨迹混进 `Mix-100` 后，开环 ID 从纯 DR 的 `15–20%` 回到 `85.0%`，但确定性 `z=0` 的 ACT 在 `RHC-20` 下会在快慢两种节奏间来回跳（ID 降到 `15%`）；不过遇到重物打滑时它反而会落进强夹持分支（`8/20` 抬起、`10%` 交接；视觉 OOD `25%`）。π0.5 评测前用 `merge_and_unload()` 把 LoRA 合并回主权重，能省掉适配器推理开销。

</details>

<details>
<summary><b>原生 Windows + RTX 5060（<code>sm_120</code>）适配</b></summary>

- **Blackwell `sm_120`**：用 `uv` 建了独立 Python `3.12.14` 环境，装 `torch 2.11.0+cu128`。
- **8 GB 显存跑 Diffusion**：默认 `down_dims=[512, 1024, 2048]` 启动就 OOM；改成 `resize_shape=[240, 320]` + `down_dims=[256, 512, 1024]`（`76.4M` 参数）后，峰值显存稳在 `4.91 GB`。
- **LeRobot 0.7.1 补丁（[`patches/lerobot_windows_compat.patch`](patches/lerobot_windows_compat.patch)）**：在 `pretrained.py` / `pipeline.py` 里对 `repo_id` 调用 `.as_posix()` 避免反斜杠报错；`train_utils.py` 无符号链接权限时回退到 `shutil.copytree`；`video_utils.py` 锁定 `stream.thread_count = 1` 解决 `libdav1d` 在约 5,500 步时的多线程内存溢出。

</details>

---

## 环境与复现

### 1. 环境安装与常用入口

```powershell
# 1. 创建 Python 3.12 环境并安装 CUDA 12.8 PyTorch（RTX 50 系 sm_120 需要）
uv venv lerobot-py312-cu128 --python 3.12
.\lerobot-py312-cu128\Scripts\Activate.ps1
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. 检出已测试的 LeRobot 0.7.1 commit 并应用 Windows 补丁
git clone https://github.com/huggingface/lerobot.git
cd lerobot
git checkout 56d1c5b
git apply ..\aloha-vla-manipulation-benchmark\patches\lerobot_windows_compat.patch
uv pip install -e ".[aloha]"
```

- **ACT / Diffusion 4 工况评测**：`python scripts/eval_perturbed.py --task gym_aloha/AlohaTransferCube-v0 --policy_path <ckpt> --conditions id,ood_pos,visual_perturb,physics_perturb --n_episodes 20 --max_steps 400 --output_dir <out>`
- **π0.5 云端 LoRA 微调 + OOD + ODE 步数测试**：`bash scripts/run_pi05_lora_and_ablations.sh`（先配置 `HF_TOKEN`）
- **SmolVLA 双 seed 对比**：`powershell -File scripts/run_smolvla_comparison.ps1`
- **PPO `Reacher-v5`**：`python scripts/train_reacher_ppo.py --steps 100000 --seed 42`
- **重新出图与合成动图**：`python scripts/plot_ablations.py`、`python scripts/plot_pi05_results.py`、`python scripts/make_comparison_gifs.py`（队列和画图脚本默认指向作者本地 `outputs/`，复现前按需改脚本顶部路径；完整训练和数采命令见英文版 [Reproducing Results](README.md#reproducing-results)）

### 2. 实验机器配置

| 项目 | 配置 |
| :--- | :--- |
| **本地 GPU** | NVIDIA GeForce RTX 5060 Laptop（`8 GB` 显存，Blackwell `sm_120`，Driver `591.91` / CUDA `13.1`） |
| **云端 GPU（π0.5）** | NVIDIA GeForce RTX 4090 D（`24 GB` 显存，Ubuntu 22.04，`torch 2.15.0+cu132`，`lerobot 0.7.1`，PEFT LoRA） |
| **本地 CPU / 内存** | Intel Core i7-13650HX（14C/20T）/ `16 GB` RAM |
| **系统与依赖** | Windows 11 · `uv 0.12.15` · Python `3.12.14` · `torch 2.11.0+cu128` · `lerobot 0.7.1` · `gym-aloha` / MuJoCo |

---

## 致谢与协议

本仓库基于 [Hugging Face LeRobot](https://github.com/huggingface/lerobot)、[gym-aloha](https://github.com/huggingface/gym-aloha) / ALOHA、[π0.5](https://huggingface.co/lerobot/pi05_base)、[SmolVLA](https://huggingface.co/lerobot/smolvla_base) 与 [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) 搭建，采用 [MIT](LICENSE) 协议开源。
