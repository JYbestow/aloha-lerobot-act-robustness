<div align="center">

# ALOHA 双臂操作 VLA 与模仿学习评测基准

[English](README.md) | **简体中文**

<p align="center">
  在双臂 MuJoCo ALOHA 上对 <b>ACT</b>、<b>Diffusion Policy</b>、<b>SmolVLA</b> 与 <b>4.14B π0.5 LoRA</b> 进行同数据同协议横向评测——涵盖 4 工况 OOD 压力测试、Flow-Matching ODE 步数加速与闭环域随机化数采管线。
</p>

[![Python 3.12](https://img.shields.io/badge/Python-3.12.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11+cu128](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu128-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LeRobot 0.7.1](https://img.shields.io/badge/LeRobot-0.7.1-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://github.com/huggingface/lerobot)
[![MuJoCo / gym_aloha](https://img.shields.io/badge/Sim-MuJoCo%20%2F%20gym__aloha-0072B2?style=flat-square)](https://github.com/huggingface/gym-aloha)
[![GPU RTX 5060 8GB / 4090D 24GB](https://img.shields.io/badge/GPU-RTX%205060%208GB%20%2F%204090D%2024GB-76B900?style=flat-square&logo=nvidia&logoColor=white)](#-快速复现与硬件环境)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](LICENSE)

<p align="center">
  <a href="#-四代策略-5-秒速览总表">总览成绩单</a> ·
  <a href="#-可视化对比动图">对比动图</a> ·
  <a href="#-系统架构与工程模块">系统架构</a> ·
  <a href="#-旗舰实验π05-lora-与-ode-步数加速">π0.5 与 ODE 加速</a> ·
  <a href="#-act-vs-diffusion-与-ood-评测">ACT vs. Diffusion</a> ·
  <a href="#-工程排障与失败归因">排障复盘</a> ·
  <a href="#-快速复现与硬件环境">快速复现</a>
</p>

</div>

---

## ⚡ 四代策略 5 秒速览总表

所有策略均在完全相同的 **`AlohaTransferCube-v0`** 任务（`50` 条脚本演示、`20,000` 帧、确定性 `20` 回合、`max_steps=400`）下评测，全部可审计原始日志与汇总 CSV 已归档至 [`results/`](results/README.md)。

| 策略范式 | 总参数 *（可训练）* | 显卡与峰值显存 | 标准 ID *（20 回合）* | 视觉扰动 OOD | `p99` 单块延迟 | 核心工程结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ACT** *(CVAE + Transformer)* | `52M` *(`52M`)* | RTX 5060 8 GB *(`2.10 GB`)* | **`100.0%`** *(纯光度 RHC-20)* | **`55.0%`** *(OL)* / `0%` *(RHC)* | **`11.6 ms`** | 收敛最快（`10K`），稳守 50 Hz；`TE` 降抖动 **`26×`** |
| **Diffusion Policy** *(1D UNet)* | `76.4M` *(`76.4M`)* | RTX 5060 8 GB *(`4.91 GB`)* | `95.0%` *(DDPM)* / `70%` *(DDIM)* | `5.0%` *(DDIM-16)* | `921.6 ms` / `129.1 ms` | 精度-延迟断崖：`DDIM-16` 提速 `7.1×` 但掉 `-25%` ID、抖动增 `10.7×` |
| **SmolVLA** *(Flow-Matching VLA)* | `450M` *(动作专家)* | RTX 5060 8 GB *(`1.95 GiB`)* | `45.0%` / `30.0%` *(双 seed)* | — | — | 消费级 8 GB 显存跑通 VLA 闭环（`5K` `bs=1`：`0/20 → 9/20 & 6/20`） |
| **π0.5 LoRA** *(Flow-Matching VLA)* | `4.14B` *(`46.1M` LoRA)* | RTX 4090 D 24 GB *(`13.18 GB`)* | **`75.0%` / `70.0%`** *(10 步)*<br/>**`90.0%`** *(2 步 ODE)* | **`30.0%`** *(无增强)* | `505.5 ms` → **`191.0 ms`** *(2 步)* | LoRA `all-linear` 打破冻结 VLM 瓶颈（`5% → 75%`）；**5× 减步提速 `2.65×` 且无精度崩塌** |

> [!IMPORTANT]
> **4 条核心实证发现**
> 1. **LoRA `all-linear` 打破 4.14B π0.5 冻结 VLM 瓶颈（`5% → 75% / 70%`）**：冻结 PaliGemma 仅训 `693M` 动作专家（`3K` 步）虽把 loss 压到 `0.007`，双 seed 仍卡在 `1/20`；改用 `r=16` LoRA（仅 `46.1M` 可训练参数，`2K` 步，`13.18 GB` 显存）联合适配 SigLIP + PaliGemma + Action Expert 后成功率跃升 15 倍。
> 2. **Flow Matching vs. Diffusion 推理断崖**：免重训将 π0.5 欧拉 ODE 步数缩减 **5×（`10 → 2` 步）**，单块 `p99` 延迟降低 **2.65×（`505.5 → 191.0 ms`）** 且动作更平滑（`d2: 0.001479 → 0.001040`，`18/20` ID）、无精度崩塌——与 Diffusion `DDPM-100 → DDIM-16` 断崖（`-25%` ID、`10.7×` 抖动恶化）形成鲜明对照。
> 3. **RHC-20 高度依赖任务接触特性与视觉稳定性**：滚动时域重规划把 `TransferCube` ID 从 `70% → 95%`（加纯光度达 `100%`），却在 `±8 px` 视觉平移抖动下归零，并在高接触精度 `AlohaInsertion-v0` 上引发 **7.3× 抖动暴涨**（`35% → 5%`）。
> 4. **大模型预训练 ≠ 物理动力学泛化**：即便 4.14B π0.5 在低摩擦/增重物理 OOD 上仍为 `0%`、空间外环 OOD 仅 `5%`——证实闭环域随机化数采（`Mix-100`：`8/20` 成功抬起重物、`10%` 交接）依然不可或缺。

> [!NOTE]
> **吞吐口径说明**：表 3 中的有效策略吞吐（`step/s`）为 GPU 离线单块推理换算（`chunk_size / chunk_inference_time`），**非真机硬件控制频率**；`p99` 单块延迟直接反映相对 50 Hz（`20 ms`）实时预算的阻塞风险。

---

## 🎬 可视化对比动图

所有动图均由真实评测回放经 [`scripts/make_comparison_gifs.py`](scripts/make_comparison_gifs.py) 同步合成（`2×` 倍速、15 fps、两遍 FFmpeg 调色板优化）。

<table>
  <tr>
    <th width="50%">1. 物理扰动 OOD：基线 ACT vs. 域随机化增强 ACT</th>
    <th width="50%">2. TransferCube：ACT 纯光度 RHC-20 vs. Diffusion DDPM-100</th>
  </tr>
  <tr>
    <td align="center">
      <img src="figures/gif1_ood_physics_baseline_vs_dr.gif" width="100%" alt="Physics OOD: Baseline FAIL vs DR-Enhanced SUCCESS"/>
      <sub><b>物理 OOD</b>（<code>fric=0.35</code>、<code>3×</code> 增重、<code>0.85×</code> 增益）：纯脚本基线 ACT 无法抬起（<code>0/20</code>），而 DR 增强 ACT 可在低摩擦/重物下稳健抬起并完成双臂交接。</sub>
    </td>
    <td align="center">
      <img src="figures/gif2_act_vs_diffusion_transfer.gif" width="100%" alt="ACT Photo RHC-20 vs Diffusion DDPM-100"/>
      <sub><b>同台对比</b>：ACT 纯光度 RHC-20 达 <b>100% ID</b>、<b>906 step/s</b>（<code>p99=11.6 ms</code>）；Diffusion 20K DDPM-100 达 <b>95% ID</b>，但每 32 步阻塞 <code>p99=921.6 ms</code>（<b>33.9 step/s</b>）。</sub>
    </td>
  </tr>
  <tr>
    <th colspan="2">3. 高接触精度轴孔装配（<code>AlohaInsertion-v0</code>，400 步）：开环 Open-Loop vs. RHC-20</th>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="figures/gif3_insertion_act_ol_vs_rhc20.gif" width="76%" alt="AlohaInsertion ACT Open-Loop vs RHC-20"/>
      <br/>
      <sub><b>精密接触任务中的模式反转</b>：RHC-20 虽能把 <code>TransferCube</code> ID 从 <code>70% → 95%</code>，但在毫米级间隙 <code>AlohaInsertion-v0</code> 上每 20 步重规划会引发 <b>7.3× 动作抖动</b>（<code>d2: 0.001035 → 0.007525</code>），导致 ID 从 <b>35% 骤降至 5%</b>。</sub>
    </td>
  </tr>
</table>

---

## 🧩 系统架构与工程模块

```mermaid
flowchart LR
    subgraph D["1. 任务与数据管线"]
        D1["AlohaTransferCube-v0<br/>50 条脚本演示"]
        D2["AlohaInsertion-v0<br/>50 条装配演示"]
        D3["闭环 DR 数采管线<br/>50 条校验 DR + Mix-100"]
    end

    subgraph P["2. 四代策略范式"]
        P1["ACT 52M<br/>OL / RHC-20 / TE"]
        P2["Diffusion 76.4M<br/>DDPM-100 / DDIM-16"]
        P3["SmolVLA 450M<br/>8 GB 动作专家微调"]
        P4["pi0.5 4.14B<br/>LoRA all-linear + QUANTILES"]
    end

    subgraph E["3. 可控变量评测闭环"]
        E1["4 工况 OOD 评测<br/>ID / 空间 / 视觉 / 物理"]
        E2["ODE 推理步数消融<br/>10 -> 5 -> 2 步欧拉积分"]
        E3["可审计指标归档<br/>R0-R4, d2, p99, results/*.csv"]
    end

    D1 & D2 & D3 --> P1 & P2
    D1 --> P3 & P4
    P1 & P2 & P3 & P4 --> E1
    P4 --> E2
    E1 & E2 --> E3
```

| 核心工程模块 | 关键实现细节 |
| :--- | :--- |
| **4 工况 OOD 与 ODE 评测器**<br/>[`eval_perturbed.py`](scripts/eval_perturbed.py) · [`eval_pi05_ood_and_steps.py`](scripts/eval_pi05_ood_and_steps.py) | 每回合前重置精确 MuJoCo 物理参数（`geom_friction`、`body_mass`、`actuator_gainprm`）；显式覆写 `max_episode_steps=400` 修复 `gym_aloha` 隐式 300 步截断 Bug；自动记录 `R0/R1/R2/R4`、二阶平滑度 $d_2 = \frac{1}{T-2}\sum \|a_{t+2} - 2a_{t+1} + a_t\|_2^2$、CUDA 同步 `p99` 单块延迟及 PEFT 合并后的 π0.5 ODE 步数扫描。 |
| **闭环 DR 数采与零泄漏合并**<br/>[`collect_dr_data.py`](scripts/collect_dr_data.py) · [`merge_lerobot_datasets.py`](scripts/merge_lerobot_datasets.py) | 宽范围采样初始位姿（`x∈[-0.03, 0.23]`、`y∈[0.37, 0.63]`）、摩擦（`[0.40, 1.0]`）、质量（`[0.05, 0.13] kg`）与增益（`[0.85, 1.05]×`）；通过 `normalize_puppet_gripper_position` 转换为真实夹持力并做关节空间闭环验证（523 筛 50 满分）；用 PyArrow + 单线程 PyAV（`thread_count=1`）流式合并为统一 H.264 `Mix-100`（`40,000` 帧）。 |
| **原生 Windows + Blackwell（`sm_120`）补丁**<br/>[`patches/lerobot_windows_compat.patch`](patches/lerobot_windows_compat.patch) | 面向 LeRobot `0.7.1` 的最小化 4 文件补丁（`+21 / -10` LOC），根治 Hub `WindowsPath` 反斜杠报错、无符号链接权限 `WinError 1314`、OpenBLAS 多进程崩溃与 PyAV `libdav1d` 多线程原生内存溢出。 |

<details>
<summary>📂 <b>展开完整仓库目录结构</b>（11 张 300-DPI 图表、3 个对比 GIF、原始 CSV/JSON、17 个脚本）</summary>

```text
aloha-vla-manipulation-benchmark/
├── figures/                                   # 11 张 300-DPI 论文级图表 + 3 个并排对比 GIF
│   ├── gif1_ood_physics_baseline_vs_dr.gif
│   ├── gif2_act_vs_diffusion_transfer.gif
│   ├── gif3_insertion_act_ol_vs_rhc20.gif
│   ├── fig1_act_mechanism_ablations.png       # ACT chunk_size、OL/RHC-20/TE 与数据规模消融
│   ├── fig2_ood_robustness_matrix.png         # 4 工况 OOD 鲁棒性热力图
│   ├── fig3_failure_stage_breakdown.png       # R0 / R1 / R2 / R4 失败阶段分解
│   ├── fig4_smoothness_vs_success_pareto.png  # 动作平滑度 d2 vs. ID 成功率帕累托前沿
│   ├── fig5_act_vs_diffusion_head2head.png    # ACT vs. Diffusion 收敛效率、延迟与工程雷达
│   ├── fig6_smolvla_training_curves.png       # SmolVLA 1K vs. 5K 训练 loss 与学习率曲线
│   ├── fig7_smolvla_eval_comparison.png       # SmolVLA Base / 1K / 5K 双 seed 评测对比
│   ├── fig8_ppo_reacher_seed42.png            # PPO Reacher-v5 学习曲线（seed 42）
│   ├── fig9_ppo_reacher_seed43.png            # PPO Reacher-v5 学习曲线（seed 43）
│   ├── fig10_pi05_adaptation_and_ood.png      # π0.5 冻结 VLM vs. LoRA all-linear + 4 工况 OOD
│   └── fig11_pi05_ode_step_ablation.png       # π0.5 Flow-Matching ODE 步数（10/5/2）vs. Diffusion 断崖
├── patches/
│   └── lerobot_windows_compat.patch           # LeRobot 0.7.1 原生 Windows + libdav1d 4 文件补丁
├── results/                                   # 全套实验可审计汇总与原始 CSV/JSON（ACT / Diffusion / π0.5 / SmolVLA / PPO）
│   ├── README.md
│   ├── act_diffusion_summary.csv              # 覆盖全部 26 组 ACT / Diffusion / Mix-100 / Insertion 实验（70 行）
│   ├── smolvla_summary.csv                    # SmolVLA Base / 1K / 5K 双 seed 评测汇总
│   ├── ppo_reacher_summary.csv                # PPO Reacher-v5 双 seed 训练前后评测记录
│   ├── pi05_stage1/                           # π0.5 零样本与冻结 VLM 3K 原始日志与 JSON
│   └── pi05_lora_2k/                          # π0.5 LoRA all-linear 2K、4 工况 OOD 与 ODE 步数 JSON/CSV
├── scripts/
│   ├── eval_perturbed.py                      # 4 工况 OOD 评测器（ACT & Diffusion，双任务）
│   ├── eval_pi05_ood_and_steps.py             # π0.5 PEFT 合并加载 + 4 工况 OOD + ODE 步数消融评测器
│   ├── run_pi05_frozen_vlm_3k.sh              # 云端 4090 D π0.5 零样本 + 冻结 VLM 3K 复现脚本
│   ├── run_pi05_lora_and_ablations.sh         # 云端 4090 D π0.5 LoRA all-linear 2K + OOD + ODE 步数脚本
│   ├── plot_pi05_results.py                   # 自动生成 Fig 10–11
│   ├── collect_dr_data.py                     # 闭环 Mocap 专家 + 关节空间校验 + H.264 DR 数采
│   ├── merge_lerobot_datasets.py              # 单线程 PyArrow+PyAV 合并 -> Mix-100 LeRobotDataset v3.0
│   ├── plot_ablations.py                      # 自动生成 Fig 1–5
│   ├── make_comparison_gifs.py                # 两遍 FFmpeg 同步并排 GIF 生成器
│   ├── run_smolvla_comparison.ps1             # SmolVLA Base / 1K / 5K 同协议双 seed 评测脚本
│   ├── summarize_smolvla_budget.py            # 解析 SmolVLA 日志与 JSON -> Fig 6–7
│   ├── train_reacher_ppo.py                   # Stable-Baselines3 PPO Reacher-v5 复现脚本
│   └── run_*_queue.ps1                        # 支持 5K 断点续训的无人值守实验队列脚本
├── LICENSE
├── README.md                                  # English README
└── README_zh.md                               # 简体中文 README
```

</details>

---

## 🚀 旗舰实验：π0.5 LoRA 与 ODE 步数加速

在单卡 **24 GB RTX 4090 D** 上基于预训练 `lerobot/pi05_base`（PaliGemma 3B + Gemma 300M 动作专家，`bf16` + 梯度检查点，`chunk_size=50`，`empty_cameras=2`，`observation.images.top → observation.images.base_0_rgb`）评测，并从 20,000 帧 ALOHA 数据集精确补算 `q01/q99` 分位数，完整保留 π0.5 原生 **`QUANTILES` 归一化**与 256-bin 状态文本 Prompt 编码（[`run_pi05_lora_and_ablations.sh`](scripts/run_pi05_lora_and_ablations.sh)、[`eval_pi05_ood_and_steps.py`](scripts/eval_pi05_ood_and_steps.py)）。

### 1. 微调范式消融与 4 工况 OOD（`AlohaTransferCube-v0`）

| π0.5 变体 | 可训练参数 | 峰值显存 | 步数 *（Batch）* | `seed 1000..1019` | `seed 2000..2019` | 诊断结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`pi05_base` 零样本** | `0` | — | `0` | `0/20` (`0.0%`) | `0/20` (`0.0%`) | 未微调的 3 视角预训练 VLA 无法零样本迁移至单视角 MuJoCo ALOHA |
| **冻结 VLM 仅训动作专家** (`lr=2.5e-5`) | `693M` | `12.85 GB` | `3,000` *(`bs=4`)* | `1/20` (`5.0%`) | `1/20` (`5.0%`) | loss 虽降至 `0.007`（`5/20` 抬起），但冻结 SigLIP/PaliGemma + 低学习率卡住视觉-状态适配（切 RHC-20 亦为 `0%`） |
| **LoRA `all-linear`** (`r=16, α=32, lr=2e-4`) | **`46.1M`** | **`13.18 GB`** | **`2,000`** *(`bs=8`)* | **`15/20` (`75.0%`)** | **`14/20` (`70.0%`)** | 联合微调 SigLIP + PaliGemma + Action Expert（`loss 0.127 → 0.003`），双 seed 交接跃升 **`5% → 75% / 70%`** |

- **4 工况 OOD 压力测试（π0.5 LoRA `all-linear` 2K 合并权重，10 步 ODE，`seed=1000..1019`）**：
  - **标准 ID**：**`75.0%`**（`15/20`，`avg_max_r=3.30`，`d2=0.001479`，`p99=505.5 ms`）
  - **空间外环 OOD**：**`5.0%`**（`1/20`，`avg_max_r=0.45`）— 4B VLM 预训练在单视角 50 条演示下无法替代工作空间数据覆盖。
  - **视觉扰动** *(光度+噪声+`±8 px`)*：**`30.0%`**（`6/20`，`avg_max_r=1.80`）— 训练未加任何光度增强仍优于 ACT RHC-20（`0%`）和 Diffusion DDIM-16（`5%`）。
  - **物理扰动** *(`0.35` 摩擦+`3×` 重+`0.85×` 增益)*：**`0.0%`**（`0/20`）— 证实仅靠 VLM 预训练无法解决未建模的接触/动力学偏移，物理域随机化依然不可或缺。

<p align="center">
  <img src="figures/fig10_pi05_adaptation_and_ood.png" width="98%" alt="图 10：π0.5 LoRA 微调消融与 4 工况 OOD"/>
  <br/>
  <em>图 10：π0.5 Flow-Matching 训练 loss、冻结 VLM vs. LoRA <code>all-linear</code> 双 seed 对比，以及 4 工况 OOD 对照 ACT。</em>
</p>

### 2. Flow-Matching ODE 推理步数加速（免重训，同一 2K 合并权重）

| `num_inference_steps` | ID 成功率 (%) | `avg_max_reward` | 平滑度 `d2` (↓) | `p99` 单块延迟 (↓) | 相对 10 步加速 | 有效吞吐 (`step/s`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`10`（默认）** | `75.0%` (`15/20`) | `3.30` | `0.001479` | `505.5 ms` | `1.00×` | `40.3` |
| **`5` 步** | `65.0%` (`13/20`) | `3.15` | `0.001266` | `282.9 ms` | **`1.79×`** | `46.3` |
| **`2` 步** | **`90.0%` (`18/20`)** | **`3.75`** | **`0.001040`** | **`191.0 ms`** | **`2.65×`** | **`49.2`** |

> [!TIP]
> **统计口径说明**：在 20 回合样本量下，`15/20`、`13/20` 与 `18/20` 位于二项抽样方差区间内；最核心、可复现的工程结论是 **Rectified Flow Matching 的近似直线速度场在仅 `2` 步欧拉积分时即实现 `2.65×` 延迟加速与更优平滑度（`d2: 0.001479 → 0.001040`）且无精度崩塌**，与 Diffusion `DDPM-100 → DDIM-16` 断崖形成鲜明对比。

<p align="center">
  <img src="figures/fig11_pi05_ode_step_ablation.png" width="96%" alt="图 11：π0.5 ODE 推理步数消融 vs Diffusion 断崖"/>
  <br/>
  <em>图 11：π0.5 免重训 ODE 步数缩减（10 → 5 → 2 步）实现 2.65× 延迟提速且无精度/平滑度退化。</em>
</p>

---

## 📊 ACT vs. Diffusion 与 OOD 评测

在 `AlohaTransferCube-v0` 与精密轴孔装配 `AlohaInsertion-v0` 上开展双算法同台对比（`seed=1000..1019`，`max_steps=400`，RTX 5060 Laptop 8 GB）。全部原始数据归档于 [`results/act_diffusion_summary.csv`](results/act_diffusion_summary.csv)。

| 指标 | ACT OL / Photo RHC-20 / TE (`10K`) | Diffusion DDIM-16 (`10K → 20K`) | Diffusion DDPM-100 (`20K`) | 精密装配：`AlohaInsertion-v0` *(400 步)* |
| :--- | :---: | :---: | :---: | :---: |
| **标准 ID 成功率 (%)** | `70.0%` / **`100.0%`** / `80.0%` | `0.0%` → **`70.0%`** | **`95.0%`** (19/20) | **ACT OL `35.0%`** *(内置 400 步 `50%`)* / TE `25%` / RHC-20 `5%` vs. **Diff DDPM `20.0%`** / DDIM `0.0%` |
| **三项 OOD 均值 (%)** | **`23.3%`** (`OL`) / `8.3%` (`RHC-20`) | `0.0%` → `1.7%` (`0/5/0%`) | — *(ID 基准)* | **ACT OL `31.7%`** (`50% / 45% / 0%`) vs. ACT RHC-20 `1.7%` / Diff DDIM-16 `0.0%` |
| **离线有效策略吞吐 (`step/s`)** | **`1036`** / **`906`** / `86.4` | `217.9` | `33.9` *(低于 50 Hz)* | **ACT OL `1254`** / TE `73.6` vs. Diff DDPM `38.7` / DDIM `213.8` |
| **单块峰值延迟 (`p99`)** | **`10.4 ms`** / **`11.6 ms`** / `17.5 ms` | `129.1 ms` | **`921.6 ms`** *(每 32 步阻塞 ~0.9s)* | **ACT OL `10.3 ms`** / TE `23.5 ms` vs. Diff DDPM `797.3 ms` / DDIM `145.3 ms` |
| **训练峰值显存 (GB)** | **`2.10 GB`** (`52M`, `bs=8`) | `4.91 GB` (`76.4M`, `240×320`, `256-512-1024`) | `4.91 GB` | **ACT `2.10 GB`** vs. **Diffusion `4.91 GB`** |
| **动作平滑度 `d2` (↓)** | `0.001571` / `0.001526` / **`0.000060`** | `0.046945` → `0.004342` | **`0.000405`** *(比 DDIM 平滑 10.7×)* | **ACT TE `0.000040`** / OL `0.001035` / RHC-20 `0.007525` vs. Diff DDPM `0.002067` / DDIM `0.007029` |
| **收敛所需步数** | **`10,000`** | `20,000` *(10K 时为 0%)* | `20,000` | **ACT `10K`** *(平均最大奖励 `3.35`)* 全面领先 **Diff `20K`** *(`1.65`)* |

<p align="center">
  <img src="figures/fig5_act_vs_diffusion_head2head.png" width="96%" alt="图 5：ACT vs Diffusion Policy 同台对比"/>
  <br/>
  <em>图 5：ACT 与 Diffusion Policy 在收敛效率、50 Hz 实时延迟预算与四维工程雷达上的综合对比。</em>
</p>

<details>
<summary>📈 <b>展开细项消融 A1（图 1、图 4）</b>—— ACT 核心机制（chunk_size / RHC-20 / TE）与数据规模缩放</summary>

> 阶段奖励定义：`R0` = 抓空未接触，`R1` = 仅触碰，`R2` = 右臂抬起但交接掉落，`R4` = 双臂交接成功（全程无 `R3`）。

| 实验配置 | `chunk_size` | 推理模式（`n_action_steps`） | 演示数 ($N$) | ID 成功率 (%) | 平滑度 `d2` (↓ 越优) | 阶段分布（`R0 / R1 / R2 / R4`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline-10** | 10 | 开环（`k=10`） | 50 | **5.0%** (1/20) | `0.005588` | `9 / 5 / 5 / 1` — 严重累积误差与抖动 |
| **Baseline-50** | 50 | 开环（`k=50`） | 50 | **40.0%** (8/20) | `0.001054` | `2 / 3 / 7 / 8` — 抬起稳定，主要败于交接（`R2=7`） |
| **Baseline-100（默认）** | 100 | 开环（`k=100`） | 50 | **70.0%** (14/20) | `0.001571` | `2 / 1 / 3 / 14` — 长视野显著抑制早期漂移 |
| **Baseline-100 + RHC-20** | 100 | RHC（`k=20`） | 50 | **95.0%** (19/20) | `0.001407` | `0 / 0 / 1 / 19` — 闭环重规划彻底消除抓空 `R0` |
| **Baseline-100 + TE** | 100 | TE（`k=1, m=0.01`） | 50 | **80.0%** (16/20) | **`0.000060`** | `2 / 1 / 1 / 16` — **平滑度提升 26×**，ID +10% |
| **Data-Scale-10** | 100 | 开环（`k=100`） | 10 | **40.0%** (8/20) | `0.001612` | `5 / 5 / 2 / 8` — 工作空间覆盖不足 |
| **Data-Scale-25** | 100 | 开环（`k=100`） | 25 | **80.0%** (16/20) | `0.001675` | `3 / 0 / 1 / 16` — 10K 步上限下单条轨迹翻倍过拟合至 ID 饱和 |

<p align="center">
  <img src="figures/fig1_act_mechanism_ablations.png" width="96%" alt="图 1：ACT 核心机制与数据规模消融"/>
  <br/>
  <em>图 1：ACT 核心机制消融——chunk 长度、推理模式（Open-Loop / RHC-20 / TE）与固定预算数据规模缩放。</em>
</p>

<p align="center">
  <img src="figures/fig4_smoothness_vs_success_pareto.png" width="84%" alt="图 4：动作平滑度与成功率帕累托前沿"/>
  <br/>
  <em>图 4：各 ACT 配置在动作平滑度（对数尺度 <code>d2</code>）与 ID 成功率上的帕累托前沿。</em>
</p>

</details>

<details>
<summary>🔥 <b>展开细项消融 A2（图 2、图 3）</b>—— 4 工况 OOD 泛化矩阵与收官 Mix-100 混合实验</summary>

> 前 6 列统一 `10K` 步预算；收官 `Mix-100` 实验（50 条脚本 + 50 条 DR）采用 `20K` 步 + 纯光度增强。

| 评测工况 | Baseline OL (`k=100`) | Baseline RHC-20 | Photo-Only OL (`k=100`) | Photo-Only RHC-20 | Enhanced v1 (DR50+Affine) | Enhanced v2 (DR50+Photo) | **Mix-100 20K (`OL / RHC-20`)** | 诊断结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. 标准 ID** | 70.0% (14/20) | 95.0% (19/20) | 85.0% (17/20) | **100.0%** (20/20) | 20.0% (4/20) | 15.0% (3/20) | **`85.0%` / `15.0%`** *(TE `70%`)* | 纯光度把 RHC-20 推至 **20/20**；`Mix-100 OL` 挽救纯 DR，但 `RHC-20` 暴露双专家模式切换 |
| **2. 空间外环 OOD** | 20.0% (4/20) | 15.0% (3/20) | 15.0% (3/20) | **25.0%** (5/20) | 10.0% (2/20) | 10.0% (2/20) | `5.0%` / `5.0%` | 纯光度 RHC-20 空间外推最优（`25%`），失败集中在初次接近 `R0` |
| **3. 视觉扰动** *(光度+噪声+`±8px`)* | 50.0% (10/20) | 0.0% (0/20) | **55.0%** (11/20) | 0.0% (0/20) | 15.0% (3/20) | 10.0% (2/20) | `35.0%` / **`25.0%`** | 纯脚本 RHC-20 在 `±8px` 平移下归零；`Mix-100 RHC-20` 打破零封（`0% → 25%`） |
| **4. 物理扰动** *(`0.35` 摩擦+`3×` 重+`0.85×` 增益)* | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | 0.0% (0/20) | **10.0%** (2/20) | 0.0% (0/20) | `0.0%` / **`10.0%`** *(`R≥2`: `8/20`)* | 所有纯脚本模型均无法抬起（`R0=20/20`）；DR 与 `Mix-100 RHC-20` 成功抬起重物（`6–12/20` 抬起、`10%` 交接） |

<p align="center">
  <img src="figures/fig2_ood_robustness_matrix.png" width="94%" alt="图 2：4 工况 OOD 鲁棒性热力图"/>
  <br/>
  <em>图 2：4 工况 OOD 鲁棒性热力图，直观展现 RHC-20 视觉反转与 DR 重物抬起恢复。</em>
</p>

<p align="center">
  <img src="figures/fig3_failure_stage_breakdown.png" width="94%" alt="图 3：失败阶段分解"/>
  <br/>
  <em>图 3：各实验在 <code>R0</code> 抓空 / <code>R1</code> 触碰 / <code>R2</code> 掉落 / <code>R4</code> 成功上的定量阶段分解。</em>
</p>

</details>

<details>
<summary>🤖 <b>展开扩展基线（图 6–9）</b>—— 本地 8 GB SmolVLA（450M）与 On-Policy PPO（<code>Reacher-v5</code>）</summary>

#### 1. SmolVLA 短预算动作专家微调（`AlohaTransferCube-v0`，本地 8 GB 显卡）

基于预训练 `smolvla_base`（~450M 参数，SmolVLM2 前缀 + Flow-Matching 动作专家，10 步欧拉 ODE，`chunk_size=50`），单顶视相机映射至 `camera1`（2 路空相机掩码），冻结视觉编码器与 VLM 主干、仅微调 Action Expert 与 State Projection（`bs=1`，峰值显存 `1.95 GiB`，5K 步耗时约 24 分 25 秒），评测脚本见 [`run_smolvla_comparison.ps1`](scripts/run_smolvla_comparison.ps1)（原始记录：[`results/smolvla_summary.csv`](results/smolvla_summary.csv)）。

| 模型权重 | 优化器步数 | 评测 Seed 区间 | 交接成功 (`R4`) | 触碰方块 (`R≥1`) | 抬起方块 (`R≥2`) | 平均回合回报 |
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
      <sub><b>图 6</b>：Flow-Matching MSE loss（5K 步 <code>2.192 → 0.034</code>）与按总步数自动缩放的余弦学习率曲线。</sub>
    </td>
    <td width="48%" align="center">
      <img src="figures/fig7_smolvla_eval_comparison.png" width="100%" alt="SmolVLA 双 seed 评测对比"/>
      <sub><b>图 7</b>：两组 20 回合固定 seed 区间上的闭环交接成功率与平均回合回报对比。</sub>
    </td>
  </tr>
</table>

*实验边界说明*：仅单训练 seed（`seed=1000`）、单任务单条固定语言指令，50 条演示全部用于训练（未留验证集，未测 OOD 或新语言指令）；第二组 seed 区间为事后补测，故分开报告 `9/20` 与 `6/20`，不宣称多任务或语言泛化收益。

#### 2. On-Policy 强化学习基线验证（`PPO` on MuJoCo `Reacher-v5`）

基于 `Stable-Baselines3` PPO（`MlpPolicy`, `n_steps=1024`, `batch_size=64`, `lr=3e-4`, `gamma=0.99`, `gae_lambda=0.95`）在 `Reacher-v5` 上完成双独立 seed（`42`、`43`）各 `100,352` 步训练与保存模型重载验证（[`train_reacher_ppo.py`](scripts/train_reacher_ppo.py)，原始记录：[`results/ppo_reacher_summary.csv`](results/ppo_reacher_summary.csv)）。

| 训练 Seed | 环境交互步数 | 训练前评估（10 回合） | 训练后评估（10 回合） | 重载校验 |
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

*边界声明*：该实验用于验证低维连续控制下的端到端 On-Policy RL 训练、确定性评估与权重重载链路，**不等价于机械臂操作强化学习基准**。

</details>

---

## 🔧 工程排障与失败归因

<details>
<summary>🧠 <b>A. 策略与 Sim-to-Real 根因诊断</b>（5 项关键定位）</summary>

1. **`RandomAffine` 破坏像素-关节对齐**：LeRobot 默认 `ImageTransformsConfig` 包含未同步变换关节标签的 `affine`（`±5°` 旋转 + `±5%` 平移），造成 **4.9× 抖动暴涨**（`d2 = 0.007703`）；切为纯光度增强后抖动立刻下降 **57%**（`0.003337`）并将 ACT RHC-20 推至 **100% ID（20/20）**。
2. **定位 RHC-20 视觉崩溃真凶**：即使加满光度增强（`100%` ID、`55%` 开环视觉 OOD），`RHC-20` 在 `visual_perturb` 下仍归零，通过控制变量锁定 **`±8 px` 像素平移 + 高斯噪声**（而非亮度/对比度）是被高频闭环重规划放大的核心诱因。
3. **`gym_aloha` 在 `AlohaInsertion-v0` 上的隐式 `TimeLimit=300` 截断 Bug**：初测 ACT 与 Diffusion 均为 `0%`，排查发现 `gym_aloha` 默认注册 `max_episode_steps=300`，而所有成功插孔均发生在 **328–358 步**；在 [`eval_perturbed.py`](scripts/eval_perturbed.py) 显式覆写 `max_episode_steps=400` 后，ACT 开环立刻恢复至 `35.0%`（内置 400 步评测 `50.0%`）、Diffusion DDPM-100 恢复至 `20.0%`。
4. **接触装配模式反转与机械抖动（Dither）**：在毫米级轴孔装配中，`RHC-20` 引发 **7.3× 抖动飙升** 将销轴弹离倒角（`35% → 5%`），粗粒度 `DDIM-16` 去噪噪声同样导致对准归零；相反，微小位置/视觉扰动在开环 ACT 下起到类似机械“微振”的顺应效果（`50% / 45%`）。
5. **异构双专家边界（`Mix-100`）与 π0.5 PEFT 无损合并**：将快节奏脚本轨迹（~220 步）与慢节奏强夹持 DR 轨迹（~320 步）混合后，开环 ID 从纯 DR 的 `15–20%` 恢复至 `85.0%`，同时暴露确定性 `z=0` ACT 在高频重规划下的双模式震荡（`RHC-20 ID: 15%`），但在物理/视觉扰动下自动切入强夹持分支（`物理 OOD: 0% → 10%`、`8/20` 抬起；`视觉 OOD: 0% → 25%`）。对于 π0.5，LoRA `all-linear` 推理前执行 `merge_and_unload()` 无损合并，既保持 `75% / 70%` 精度又消除适配器推理开销。

</details>

<details>
<summary>🪟 <b>B. 原生 Windows + RTX 5060 Blackwell（<code>sm_120</code>）适配修复</b></summary>

- **Blackwell `sm_120` 内核支持**：在独立 `uv` Python `3.12.14` 环境中安装 **`torch 2.11.0+cu128`**。
- **8 GB 显存 Diffusion 适配**：默认 `down_dims=[512, 1024, 2048]` 直接 OOM，调整为 `resize_shape=[240, 320]` + `down_dims=[256, 512, 1024]`（`76.4M` 参数）后峰值显存稳定在 **`4.91 GB`**。
- **LeRobot 0.7.1 Windows 补丁（[`patches/lerobot_windows_compat.patch`](patches/lerobot_windows_compat.patch)）**：修复 `pretrained.py`/`pipeline.py` 反斜杠 `HFValidationError`、`train_utils.py` 无符号链接权限 `WinError 1314` 回退 `shutil.copytree`、以及 `video_utils.py` 锁定 `stream.thread_count = 1` 根治 `libdav1d` 多线程原生内存溢出。

</details>

---

## 💻 快速复现与硬件环境

### 1. 一键环境安装与核心入口

```powershell
# 1. 创建独立 Python 3.12 环境并安装 CUDA 12.8 PyTorch（RTX 50 系 sm_120 必需）
uv venv lerobot-py312-cu128 --python 3.12
.\lerobot-py312-cu128\Scripts\Activate.ps1
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. 检出已验证的 LeRobot 0.7.1 commit 并打上 Windows 补丁
git clone https://github.com/huggingface/lerobot.git
cd lerobot
git checkout 56d1c5b
git apply ..\aloha-vla-manipulation-benchmark\patches\lerobot_windows_compat.patch
uv pip install -e ".[aloha]"
```

- **ACT / Diffusion 4 工况评测**：`python scripts/eval_perturbed.py --task gym_aloha/AlohaTransferCube-v0 --policy_path <ckpt> --conditions id,ood_pos,visual_perturb,physics_perturb --n_episodes 20 --max_steps 400 --output_dir <out>`
- **π0.5 云端 LoRA 微调 + OOD + ODE 步数消融**：`bash scripts/run_pi05_lora_and_ablations.sh`（需先设置 `HF_TOKEN`）
- **SmolVLA 双 seed 预算对比**：`powershell -File scripts/run_smolvla_comparison.ps1`
- **PPO `Reacher-v5` 基线**：`python scripts/train_reacher_ppo.py --steps 100000 --seed 42`
- **重绘全部图表与动图**：`python scripts/plot_ablations.py`、`python scripts/plot_pi05_results.py`、`python scripts/make_comparison_gifs.py`（*注：批量队列与画图脚本默认指向作者本地 `outputs/` 路径，复现前请按需修改脚本顶部路径常量；完整训练与数采命令详见英文版 [Quick Start](README.md#-quick-start--hardware)*）

### 2. 实测硬件与运行环境

| 项目 | 实测配置 |
| :--- | :--- |
| **本地 GPU** | NVIDIA GeForce RTX 5060 Laptop（`8 GB` 显存，Blackwell `sm_120`，Driver `591.91` / CUDA `13.1`） |
| **云端 GPU（π0.5）** | NVIDIA GeForce RTX 4090 D（`24 GB` 显存，Ubuntu 22.04，`torch 2.15.0+cu132`，`lerobot 0.7.1`，PEFT LoRA） |
| **本地 CPU / 内存** | Intel Core i7-13650HX（14C/20T）/ `16 GB` RAM |
| **系统与框架** | Windows 11 · `uv 0.12.15` · Python `3.12.14` · `torch 2.11.0+cu128` · `lerobot 0.7.1` · `gym-aloha` / MuJoCo |

---

## 致谢与开源协议

本项目基于 [Hugging Face LeRobot](https://github.com/huggingface/lerobot)、[gym-aloha](https://github.com/huggingface/gym-aloha) / ALOHA、[Physical Intelligence π0.5](https://huggingface.co/lerobot/pi05_base)、[SmolVLA](https://huggingface.co/lerobot/smolvla_base) 与 [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) 构建，遵循 [MIT License](LICENSE) 开源。
