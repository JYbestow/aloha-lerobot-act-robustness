# Verified $\pi_{0.5}$ Evaluation Records

Raw deterministic 20-episode evaluation outputs (`AlohaTransferCube-v0`, `max_steps=400`, RTX 4090 D 24 GB) backing Figs 10–11 and the README tables:

## `pi05_stage1/` (Zero-Shot Baseline vs. Frozen-VLM Expert-Only 3K)
| File | Setting | Seed Range | Success (`R4`) | `avg_max_reward` |
| :--- | :--- | :---: | :---: | :---: |
| [baseline_eval20_seed1000.json](pi05_stage1/baseline_eval20_seed1000.json) | `pi05_base` zero-shot (`0` steps) | `1000..1019` | `0/20` (`0.0%`) | `0.00` |
| [baseline_eval20_seed2000.json](pi05_stage1/baseline_eval20_seed2000.json) | `pi05_base` zero-shot (`0` steps) | `2000..2019` | `0/20` (`0.0%`) | `0.00` |
| [frozen_vlm_3k_eval20_seed1000.json](pi05_stage1/frozen_vlm_3k_eval20_seed1000.json) | Frozen-VLM Expert-Only (`3K`, `bs=4`, `lr=2.5e-5`) | `1000..1019` | `1/20` (`5.0%`) | `0.65` |
| [frozen_vlm_3k_eval20_seed2000.json](pi05_stage1/frozen_vlm_3k_eval20_seed2000.json) | Frozen-VLM Expert-Only (`3K`, `bs=4`, `lr=2.5e-5`) | `2000..2019` | `1/20` (`5.0%`) | `0.45` |

## `pi05_lora_2k/` (LoRA `all-linear` `r=16, α=32`, `2K`, `bs=8`, `lr=2e-4`)
| File | Evaluation Protocol | Key Result |
| :--- | :--- | :--- |
| [eval20_seed1000.json](pi05_lora_2k/eval20_seed1000.json) | Standard ID (`lerobot-eval`, seeds `1000..1019`) | **`15/20` (`75.0%`)**, `avg_max_reward = 3.25` |
| [eval20_seed2000.json](pi05_lora_2k/eval20_seed2000.json) | Standard ID (`lerobot-eval`, seeds `2000..2019`) | **`14/20` (`70.0%`)** |
| [ood4_steps10_summary.csv](pi05_lora_2k/ood4_steps10_summary.csv) / [results.json](pi05_lora_2k/ood4_steps10_results.json) | 4-Condition OOD (`steps=10`, merged weights) | ID `75%`, Spatial `5%`, Visual `30%`, Physics `0%`, `p99=505.5 ms` |
| [ode_steps5_summary.csv](pi05_lora_2k/ode_steps5_summary.csv) | Zero-retrain ODE ablation (`num_inference_steps=5`) | ID `65%` (`13/20`), `d2=0.001266`, `p99=282.9 ms` (`1.79×`) |
| [ode_steps2_summary.csv](pi05_lora_2k/ode_steps2_summary.csv) | Zero-retrain ODE ablation (`num_inference_steps=2`) | ID **`90%` (`18/20`)**, `d2=0.001040`, `p99=191.0 ms` (`2.65×`) |
