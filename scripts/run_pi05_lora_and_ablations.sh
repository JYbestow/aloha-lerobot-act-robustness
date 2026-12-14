#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
export WORK=/root/autodl-tmp/pi05_exp
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
export HF_TOKEN="${HF_TOKEN:?Please set HF_TOKEN}"
export MUJOCO_GL=egl

source "$WORK/venv/bin/activate"
DS_LOCAL="$WORK/aloha_quantiles_ds"

# Read exact task prompt from tasks.parquet
TASK_PROMPT=$(python -c "import pandas as pd; df=pd.read_parquet('$DS_LOCAL/meta/tasks.parquet'); print(df.index[0] if isinstance(df.index[0], str) else df.iloc[0, 0])")
echo ">>> Exact task prompt: [$TASK_PROMPT]"

TRAIN_DIR="$WORK/outputs/pi05_transfer_lora_2k"
rm -rf "$TRAIN_DIR"
echo "=== [1/4] Training pi05 LoRA (all-linear, r=16, alpha=32, lr=2e-4, bs=8, 2000 steps) ==="
lerobot-train \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.empty_cameras=2 \
  --policy.compile_model=false \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=2e-4 \
  --peft.method_type=LORA \
  --peft.r=16 \
  --peft.lora_alpha=32 \
  --peft.target_modules=all-linear \
  --dataset.repo_id=lerobot/aloha_sim_transfer_cube_scripted \
  --dataset.root="$DS_LOCAL" \
  --dataset.video_backend=pyav \
  --rename_map='{"observation.images.top":"observation.images.base_0_rgb"}' \
  --env.type=aloha \
  --env.task=AlohaTransferCube-v0 \
  --batch_size=8 \
  --num_workers=4 \
  --steps=2000 \
  --log_freq=50 \
  --save_freq=1000 \
  --trackio.enable=false \
  --seed=1000 \
  --output_dir="$TRAIN_DIR" 2>&1 | tee "$WORK/outputs/pi05_transfer_lora_2k_train.log"

CKPT_DIR="$TRAIN_DIR/checkpoints/002000/pretrained_model"
echo "=== [2/4] Dual-Seed Standard Eval (seed=1000 & seed=2000) ==="
for SEED in 1000 2000; do
    OUT_DIR="$WORK/outputs/pi05_lora_2k_eval20_seed${SEED}"
    rm -rf "$OUT_DIR"
    lerobot-eval \
      --policy.path="$CKPT_DIR" \
      --env.type=aloha \
      --env.task=AlohaTransferCube-v0 \
      --eval.n_episodes=20 \
      --eval.batch_size=4 \
      --eval.use_async_envs=false \
      --policy.device=cuda \
      --rename_map='{"observation.images.top":"observation.images.base_0_rgb"}' \
      --seed="$SEED" \
      --output_dir="$OUT_DIR"
    echo ">>> LoRA 2K seed=${SEED} summary:"
    python -c "import json; d=json.load(open('$OUT_DIR/eval_info.json')); print(json.dumps(d.get('overall', d), indent=2))"
done

echo "=== [3/4] 4-Condition OOD Stress-Test + p99/d2 Latency (steps=10, 20 eps/cond) ==="
python "$WORK/eval_pi05_ood_and_steps.py" \
  --policy_path "$CKPT_DIR" \
  --task gym_aloha/AlohaTransferCube-v0 \
  --task_prompt "$TASK_PROMPT" \
  --conditions id,ood_pos,visual_perturb,physics_perturb \
  --num_inference_steps 10 \
  --n_episodes 20 \
  --seed 1000 \
  --max_steps 400 \
  --save_videos 3 \
  --output_dir "$WORK/outputs/pi05_lora_2k_ood4_steps10"

echo "=== [4/4] Flow-Matching ODE Step Ablation (steps=5 and steps=2 on ID, 20 eps each) ==="
for NSTEPS in 5 2; do
    python "$WORK/eval_pi05_ood_and_steps.py" \
      --policy_path "$CKPT_DIR" \
      --task gym_aloha/AlohaTransferCube-v0 \
      --task_prompt "$TASK_PROMPT" \
      --conditions id \
      --num_inference_steps "$NSTEPS" \
      --n_episodes 20 \
      --seed 1000 \
      --max_steps 400 \
      --save_videos 2 \
      --output_dir "$WORK/outputs/pi05_lora_2k_ode_steps${NSTEPS}"
done

df -h /root/autodl-tmp
echo "=== ALL_LORA_AND_ABLATIONS_DONE ==="