"""
PI05 4-Condition OOD Stress-Tester + Flow-Matching ODE Inference-Step Ablation Evaluator.
Matches eval_perturbed.py (id / ood_pos / visual_perturb / physics_perturb) with exact same
MuJoCo perturbation protocol, smoothness d2, and CUDA-synced p99 chunk latency.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import gymnasium as gym
import gym_aloha  # noqa: F401
import imageio.v2 as imageio
import numpy as np
import torch

from lerobot.configs import PreTrainedConfig
import lerobot.policies.pi05.configuration_pi05  # noqa: F401
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

ALL_CONDITIONS = ("id", "ood_pos", "visual_perturb", "physics_perturb")


def sample_ood_box_pos(rng: np.random.RandomState) -> np.ndarray:
    while True:
        x = rng.uniform(-0.04, 0.24)
        y = rng.uniform(0.36, 0.64)
        if not ((0.0 <= x <= 0.2) and (0.4 <= y <= 0.6)):
            return np.array([x, y, 0.05], dtype=np.float64)


def apply_visual_perturbation(img: np.ndarray, alpha: float, beta: float, dx: int, dy: int, rng: np.random.RandomState) -> np.ndarray:
    out = img.astype(np.float32) * alpha + beta
    noise = rng.normal(0.0, 10.0, size=out.shape).astype(np.float32)
    out = np.clip(out + noise, 0.0, 255.0).astype(np.uint8)
    if dx != 0 or dy != 0:
        shifted = np.roll(out, shift=(dy, dx), axis=(0, 1))
        if dy > 0:
            shifted[:dy, :, :] = 0
        elif dy < 0:
            shifted[dy:, :, :] = 0
        if dx > 0:
            shifted[:, :dx, :] = 0
        elif dx < 0:
            shifted[:, dx:, :] = 0
        out = shifted
    return out


def compute_action_smoothness(actions: list[np.ndarray]) -> float:
    if len(actions) < 3:
        return 0.0
    arr = np.asarray(actions, dtype=np.float64)
    second_diff = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
    return float(np.mean(np.sum(second_diff ** 2, axis=-1)))


def run_condition(
    condition: str,
    task_env: str,
    task_prompt: str,
    policy,
    preprocessor,
    postprocessor,
    n_episodes: int,
    base_seed: int,
    max_steps: int,
    save_videos: int,
    out_dir: Path,
    device: str,
) -> dict:
    env = gym.make(task_env, obs_type="pixels_agent_pos", max_episode_steps=max_steps)
    physics = env.unwrapped._env.physics
    orig_obj_friction = physics.named.model.geom_friction["red_box", 0].copy()
    orig_obj_mass = physics.named.model.body_mass["box"].copy()
    orig_actuator_gain = physics.model.actuator_gainprm[:, 0].copy()

    video_dir = out_dir / "videos" / condition
    if save_videos > 0:
        video_dir.mkdir(parents=True, exist_ok=True)

    episode_records = []
    all_step_ms: list[float] = []
    use_cuda_sync = device.startswith("cuda") and torch.cuda.is_available()

    for ep in range(n_episodes):
        ep_seed = base_seed + ep
        rng = np.random.RandomState(ep_seed + 99991)

        physics.named.model.geom_friction["red_box", 0] = orig_obj_friction
        physics.named.model.body_mass["box"] = orig_obj_mass
        physics.model.actuator_gainprm[:, 0] = orig_actuator_gain

        obs, _ = env.reset(seed=ep_seed)

        if condition == "ood_pos":
            ood_xyz = sample_ood_box_pos(rng)
            physics.named.data.qpos["red_box_joint"][:3] = ood_xyz
            physics.forward()
            raw_obs = env.unwrapped._env.task.get_observation(physics)
            obs = env.unwrapped._format_raw_obs(raw_obs)
        elif condition == "physics_perturb":
            physics.named.model.geom_friction["red_box", 0] = 0.35
            physics.named.model.body_mass["box"] = 0.15
            physics.model.actuator_gainprm[:, 0] = orig_actuator_gain * 0.85
            physics.forward()

        alpha = float(rng.uniform(0.65, 1.35))
        beta = float(rng.uniform(-25.0, 25.0))
        dx = int(rng.randint(-8, 9))
        dy = int(rng.randint(-8, 9))

        policy.reset()
        preprocessor.reset()
        postprocessor.reset()

        frames = []
        actions_hist = []
        max_reward = 0.0
        sum_reward = 0.0
        is_success = False

        for _step in range(max_steps):
            img = obs["pixels"]["top"]
            img_for_policy = apply_visual_perturbation(img, alpha, beta, dx, dy, rng) if condition == "visual_perturb" else img
            if ep < save_videos:
                frames.append(img_for_policy)

            obs_dict = {
                "observation.images.base_0_rgb": torch.from_numpy(img_for_policy)
                .permute(2, 0, 1)
                .float()
                .unsqueeze(0)
                / 255.0,
                "observation.state": torch.from_numpy(obs["agent_pos"]).float().unsqueeze(0),
                "task": task_prompt,
            }
            batch = preprocessor(obs_dict)
            if use_cuda_sync:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                action = policy.select_action(batch)
            if use_cuda_sync:
                torch.cuda.synchronize()
            step_ms = (time.perf_counter() - t0) * 1000.0
            all_step_ms.append(step_ms)

            action = postprocessor(action)
            action_tensor = action["action"] if isinstance(action, dict) else action
            action_np = action_tensor.squeeze(0).detach().to("cpu").numpy()
            actions_hist.append(action_np)

            obs, reward, terminated, truncated, info = env.step(action_np)
            r = float(reward)
            sum_reward += r
            if r > max_reward:
                max_reward = r
            if info.get("is_success", False) or r >= 4.0:
                is_success = True
            if terminated or truncated:
                break

        smoothness = compute_action_smoothness(actions_hist)
        episode_records.append({
            "episode": ep,
            "seed": ep_seed,
            "success": is_success,
            "max_reward": max_reward,
            "sum_reward": sum_reward,
            "smoothness_d2": smoothness,
            "steps": len(actions_hist),
        })
        if ep < save_videos and frames:
            tag = "succ" if is_success else "fail"
            imageio.mimsave(str(video_dir / f"ep_{ep:02d}_{tag}.mp4"), frames, fps=50)

    env.close()

    n_succ = sum(1 for r in episode_records if r["success"])
    avg_step_ms = float(np.mean(all_step_ms)) if all_step_ms else 0.0
    effective_hz = round(1000.0 / avg_step_ms, 2) if avg_step_ms > 0 else 0.0
    p99_chunk_ms = float(np.percentile(all_step_ms, 99)) if all_step_ms else 0.0
    replan_calls = [t for t in all_step_ms if t > 5.0]
    mean_replan_ms = float(np.mean(replan_calls)) if replan_calls else p99_chunk_ms
    return {
        "condition": condition,
        "n_episodes": n_episodes,
        "n_success": n_succ,
        "success_rate": round(100.0 * n_succ / max(n_episodes, 1), 2),
        "avg_max_reward": round(float(np.mean([r["max_reward"] for r in episode_records])), 3),
        "avg_sum_reward": round(float(np.mean([r["sum_reward"] for r in episode_records])), 2),
        "avg_smoothness_d2": round(float(np.mean([r["smoothness_d2"] for r in episode_records])), 6),
        "avg_step_ms": round(avg_step_ms, 3),
        "effective_hz": effective_hz,
        "max_chunk_ms": round(p99_chunk_ms, 2),
        "mean_replan_ms": round(mean_replan_ms, 2),
        "episodes": episode_records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy_path", type=str, required=True)
    parser.add_argument("--task", type=str, default="gym_aloha/AlohaTransferCube-v0")
    parser.add_argument("--task_prompt", type=str, default="Transfer cube")
    parser.add_argument("--conditions", type=str, default="id,ood_pos,visual_perturb,physics_perturb")
    parser.add_argument("--num_inference_steps", type=int, default=10)
    parser.add_argument("--n_episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max_steps", type=int, default=400)
    parser.add_argument("--save_videos", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    cfg.device = args.device
    cfg.num_inference_steps = args.num_inference_steps

    policy_cls = get_policy_class(cfg.type)
    ckpt_dir = Path(args.policy_path)
    if (ckpt_dir / "adapter_config.json").exists():
        from peft import PeftConfig, PeftModel
        peft_cfg = PeftConfig.from_pretrained(str(ckpt_dir))
        base_path = peft_cfg.base_model_name_or_path or "lerobot/pi05_base"
        print(f">>> Loading PEFT LoRA base={base_path} + adapter={ckpt_dir}...", flush=True)
        base_policy = policy_cls.from_pretrained(base_path, config=cfg)
        policy = PeftModel.from_pretrained(base_policy, str(ckpt_dir))
        policy = policy.merge_and_unload()
        print(">>> Merged LoRA adapter into base PI05 weights!", flush=True)
    else:
        policy = policy_cls.from_pretrained(args.policy_path, config=cfg)
    policy.to(args.device)
    policy.eval()
    if hasattr(policy, "model") and hasattr(policy.model, "config"):
        policy.model.config.num_inference_steps = args.num_inference_steps

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=args.policy_path,
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    summaries = []
    for cond in conditions:
        print(f"\n>>> [steps={args.num_inference_steps}] Evaluating [{cond}] ({args.n_episodes} eps)...", flush=True)
        res = run_condition(
            condition=cond,
            task_env=args.task,
            task_prompt=args.task_prompt,
            policy=policy,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            n_episodes=args.n_episodes,
            base_seed=args.seed,
            max_steps=args.max_steps,
            save_videos=args.save_videos,
            out_dir=out_dir,
            device=args.device,
        )
        res["num_inference_steps"] = args.num_inference_steps
        summaries.append(res)
        print(
            f"    [{cond}] success={res['success_rate']}% ({res['n_success']}/{res['n_episodes']}) | "
            f"avg_max_r={res['avg_max_reward']} | d2={res['avg_smoothness_d2']} | "
            f"step/s={res['effective_hz']} | p99={res['max_chunk_ms']}ms | replan={res['mean_replan_ms']}ms",
            flush=True,
        )

    (out_dir / "results.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    fieldnames = [
        "condition", "num_inference_steps", "n_episodes", "n_success", "success_rate",
        "avg_max_reward", "avg_sum_reward", "avg_smoothness_d2",
        "avg_step_ms", "effective_hz", "max_chunk_ms", "mean_replan_ms",
    ]
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for s in summaries:
            w.writerow({k: s[k] for k in fieldnames})
    print(f"\nSaved summary to {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()