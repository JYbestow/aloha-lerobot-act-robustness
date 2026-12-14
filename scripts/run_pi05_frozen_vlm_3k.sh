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
ADAPTER_DIR="$WORK/outputs/pi05_transfer_baseline_adapter"

echo "=== [1/4] Baseline Zero-Shot Eval (seed=1000 & seed=2000) ==="
for SEED in 1000 2000; do
    OUT_DIR="$WORK/outputs/pi05_transfer_baseline_eval20_seed${SEED}"
    if [ ! -f "$OUT_DIR/eval_info.json" ]; then
        rm -rf "$OUT_DIR"
        echo ">>> Running pi05_base zero-shot eval (20 eps, seed=${SEED})..."
        lerobot-eval \
          --policy.path="$ADAPTER_DIR" \
          --env.type=aloha \
          --env.task=AlohaTransferCube-v0 \
          --eval.n_episodes=20 \
          --eval.batch_size=4 \
          --eval.use_async_envs=false \
          --policy.device=cuda \
          --rename_map='{"observation.images.top":"observation.images.base_0_rgb"}' \
          --seed="$SEED" \
          --output_dir="$OUT_DIR"
    fi
    echo ">>> Baseline seed=${SEED} summary:"
    python -c "import json; d=json.load(open('$OUT_DIR/eval_info.json')); print(json.dumps(d.get('overall', d), indent=2))"
done

echo "=== [2/4] Formal pi05 Fine-Tuning (3000 steps, bs=4, bf16, train_expert_only=true) ==="
TRAIN_DIR="$WORK/outputs/pi05_transfer_3k"
rm -rf "$TRAIN_DIR"
lerobot-train \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=true \
  --policy.empty_cameras=2 \
  --policy.compile_model=false \
  --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/aloha_sim_transfer_cube_scripted \
  --dataset.root="$DS_LOCAL" \
  --dataset.video_backend=pyav \
  --rename_map='{"observation.images.top":"observation.images.base_0_rgb"}' \
  --env.type=aloha \
  --env.task=AlohaTransferCube-v0 \
  --batch_size=4 \
  --num_workers=4 \
  --steps=3000 \
  --log_freq=50 \
  --save_freq=3000 \
  --trackio.enable=false \
  --seed=1000 \
  --output_dir="$TRAIN_DIR" 2>&1 | tee "$WORK/outputs/pi05_transfer_3k_train.log"

CKPT_DIR="$TRAIN_DIR/checkpoints/003000/pretrained_model"
echo "=== [3/4] Post-Finetune Dual-Seed Eval (seed=1000 & seed=2000) ==="
for SEED in 1000 2000; do
    OUT_DIR="$WORK/outputs/pi05_transfer_3k_eval20_seed${SEED}"
    rm -rf "$OUT_DIR"
    echo ">>> Running pi05_transfer_3k eval (20 eps, seed=${SEED})..."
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
    echo ">>> Fine-tuned 3K seed=${SEED} summary:"
    python -c "import json; d=json.load(open('$OUT_DIR/eval_info.json')); print(json.dumps(d.get('overall', d), indent=2))"
done

echo "=== [4/4] Disk Status & Completion Marker ==="
df -h /root/autodl-tmp
echo "=== ALL_PI05_DONE ==="