"""
可控 OOD 扰动评测器（支持 4 种工况：id / ood_pos / visual_perturb / physics_perturb）。
支持 LeRobot ACT / Diffusion Policy 等通用策略在标准分布与位置、视觉、物理扰动下的成功率、奖励、动作平滑度与推理频率（Hz）评测。
"""

import argparse
import csv
import json
import time
from pathlib import Path

import gymnasium as gym
import gym_aloha  # noqa: F401 - 注册 gym_aloha 环境
import imageio.v2 as imageio
import numpy as np
import torch

from lerobot.configs import PreTrainedConfig
import lerobot.policies.act.configuration_act  # noqa: F401 - 注册 act
import lerobot.policies.diffusion.configuration_diffusion  # noqa: F401 - 注册 diffusion
from lerobot.policies.factory import get_policy_class, make_pre_post_processors


ALL_CONDITIONS = ("id", "ood_pos", "visual_perturb", "physics_perturb")


def sample_ood_box_pos(rng: np.random.RandomState) -> np.ndarray:
    """在训练分布 [0.0, 0.2] x [0.4, 0.6] 外环采样 OOD 初始位置。"""
    while True:
        x = rng.uniform(-0.04, 0.24)
        y = rng.uniform(0.36, 0.64)
        in_id_box = (0.0 <= x <= 0.2) and (0.4 <= y <= 0.6)
        if not in_id_box:
            return np.array([x, y, 0.05], dtype=np.float64)


def apply_visual_perturbation(img: np.ndarray, alpha: float, beta: float, dx: int, dy: int, rng: np.random.RandomState) -> np.ndarray:
    """对 RGB 图像施加亮度/对比度、平移抖动与高斯噪声。"""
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
    """计算动作二阶差分均方范数（越小越平滑）。"""
    if len(actions) < 3:
        return 0.0
    arr = np.asarray(actions, dtype=np.float64)
    second_diff = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
    return float(np.mean(np.sum(second_diff ** 2, axis=-1)))


def sample_ood_peg_pos(orig_xyz: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """在 AlohaInsertion-v0 默认初始位置外环 [0.025, 0.04]m 采样轻微位置 OOD 偏移（保持在右侧避免与 socket 碰撞）。"""
    for _ in range(50):
        r = rng.uniform(0.025, 0.04)
        theta = rng.uniform(0.0, 2.0 * np.pi)
        nx = float(orig_xyz[0] + r * np.cos(theta))
        ny = float(orig_xyz[1] + r * np.sin(theta))
        if nx >= 0.05:
            return np.array([nx, ny, float(orig_xyz[2])], dtype=np.float64)
    return np.array([max(0.05, float(orig_xyz[0] + 0.03)), float(orig_xyz[1]), float(orig_xyz[2])], dtype=np.float64)


def run_condition(
    condition: str,
    task: str,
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
    env = gym.make(task, obs_type="pixels_agent_pos", max_episode_steps=max_steps)
    physics = env.unwrapped._env.physics
    is_insertion = "Insertion" in task

    # 保存原始物理参数，保证每次切换工况/回合前可干净恢复
    if is_insertion:
        orig_obj_friction = physics.named.model.geom_friction["red_peg", 0].copy()
        orig_obj_mass = physics.named.model.body_mass["peg"].copy()
    else:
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

        # 恢复默认物理参数
        if is_insertion:
            physics.named.model.geom_friction["red_peg", 0] = orig_obj_friction
            physics.named.model.body_mass["peg"] = orig_obj_mass
        else:
            physics.named.model.geom_friction["red_box", 0] = orig_obj_friction
            physics.named.model.body_mass["box"] = orig_obj_mass
        physics.model.actuator_gainprm[:, 0] = orig_actuator_gain

        obs, _ = env.reset(seed=ep_seed)

        if condition == "ood_pos":
            if is_insertion:
                orig_peg = physics.named.data.qpos["red_peg_joint"][:3].copy()
                ood_xyz = sample_ood_peg_pos(orig_peg, rng)
                physics.named.data.qpos["red_peg_joint"][:3] = ood_xyz
            else:
                ood_xyz = sample_ood_box_pos(rng)
                physics.named.data.qpos["red_box_joint"][:3] = ood_xyz
            physics.forward()
            raw_obs = env.unwrapped._env.task.get_observation(physics)
            obs = env.unwrapped._format_raw_obs(raw_obs)
        elif condition == "physics_perturb":
            if is_insertion:
                physics.named.model.geom_friction["red_peg", 0] = 0.35
                physics.named.model.body_mass["peg"] = orig_obj_mass * 2.0
            else:
                physics.named.model.geom_friction["red_box", 0] = 0.35
                physics.named.model.body_mass["box"] = 0.15
            physics.model.actuator_gainprm[:, 0] = orig_actuator_gain * 0.85
            physics.forward()

        # 视觉扰动参数在单回合内保持时间一致，模拟相机/光照变化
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
            if condition == "visual_perturb":
                img_for_policy = apply_visual_perturbation(img, alpha, beta, dx, dy, rng)
            else:
                img_for_policy = img

            if ep < save_videos:
                frames.append(img_for_policy)

            obs_dict = {
                "observation.images.top": torch.from_numpy(img_for_policy)
                .permute(2, 0, 1)
                .float()
                .unsqueeze(0)
                / 255.0,
                "observation.state": torch.from_numpy(obs["agent_pos"]).float().unsqueeze(0),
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
            if isinstance(action, dict):
                action_tensor = action["action"]
            else:
                action_tensor = action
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
        episode_records.append(
            {
                "episode": ep,
                "seed": ep_seed,
                "success": is_success,
                "max_reward": max_reward,
                "sum_reward": sum_reward,
                "smoothness_d2": smoothness,
                "steps": len(actions_hist),
            }
        )

        if ep < save_videos and frames:
            tag = "succ" if is_success else "fail"
            vid_path = video_dir / f"ep_{ep:02d}_{tag}.mp4"
            imageio.mimsave(str(vid_path), frames, fps=50)

    env.close()

    n_succ = sum(1 for r in episode_records if r["success"])
    avg_step_ms = float(np.mean(all_step_ms)) if all_step_ms else 0.0
    effective_hz = round(1000.0 / avg_step_ms, 2) if avg_step_ms > 0 else 0.0
    # Use 99th percentile to capture real chunk-replanning latency without single-step warmup outliers
    max_chunk_ms = float(np.percentile(all_step_ms, 99)) if all_step_ms else 0.0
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
        "max_chunk_ms": round(max_chunk_ms, 2),
        "episodes": episode_records,
    }


def main():
    parser = argparse.ArgumentParser(description="可控 OOD 扰动评测器 (AlohaTransferCube-v0 / AlohaInsertion-v0)")
    parser.add_argument("--policy_path", type=str, required=True, help="本地 checkpoint 目录路径")
    parser.add_argument(
        "--task",
        type=str,
        default="gym_aloha/AlohaTransferCube-v0",
        choices=["gym_aloha/AlohaTransferCube-v0", "gym_aloha/AlohaInsertion-v0"],
        help="评测仿真任务名称",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        default=",".join(ALL_CONDITIONS),
        help="逗号分隔的工况列表: id,ood_pos,visual_perturb,physics_perturb",
    )
    parser.add_argument("--n_episodes", type=int, default=20, help="每种工况评测回合数")
    parser.add_argument("--seed", type=int, default=1000, help="起始随机种子")
    parser.add_argument("--max_steps", type=int, default=400, help="单回合最大步数")
    parser.add_argument("--save_videos", type=int, default=3, help="每种工况保存前 K 个视频")
    parser.add_argument(
        "--temporal_ensemble_coeff",
        type=float,
        default=None,
        help="可选：覆盖 ACT temporal_ensemble_coeff（传入后自动设 n_action_steps=1）",
    )
    parser.add_argument(
        "--n_action_steps",
        type=int,
        default=None,
        help="可选：覆盖 n_action_steps（如设 20 做 Receding Horizon Control；若同时传入 temporal_ensemble_coeff 则以 TE=1 为准）",
    )
    parser.add_argument(
        "--noise_scheduler_type",
        type=str,
        default=None,
        choices=["DDPM", "DDIM"],
        help="可选：覆盖 Diffusion Policy 的噪声调度器类型（DDPM / DDIM）",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=None,
        help="可选：覆盖 Diffusion Policy 的去噪推理步数（如 DDIM 下设 16）",
    )
    parser.add_argument("--device", type=str, default="cuda", help="推理设备 cuda/cpu")
    parser.add_argument("--output_dir", type=str, required=True, help="结果输出目录")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    cfg.device = args.device
    if args.temporal_ensemble_coeff is not None and hasattr(cfg, "temporal_ensemble_coeff"):
        cfg.temporal_ensemble_coeff = args.temporal_ensemble_coeff
        cfg.n_action_steps = 1
    elif args.n_action_steps is not None and hasattr(cfg, "n_action_steps"):
        cfg.n_action_steps = args.n_action_steps
    if args.noise_scheduler_type is not None and hasattr(cfg, "noise_scheduler_type"):
        cfg.noise_scheduler_type = args.noise_scheduler_type
    if args.num_inference_steps is not None and hasattr(cfg, "num_inference_steps"):
        cfg.num_inference_steps = args.num_inference_steps

    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(args.policy_path, config=cfg)
    policy.to(args.device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=args.policy_path,
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    summaries = []
    for cond in conditions:
        if cond not in ALL_CONDITIONS:
            raise ValueError(f"未知工况: {cond}，可选: {ALL_CONDITIONS}")
        print(f"\n>>> 开始评测工况 [{cond}] ({args.n_episodes} episodes)...", flush=True)
        res = run_condition(
            condition=cond,
            task=args.task,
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
        summaries.append(res)
        print(
            f"    [{cond}] 成功率: {res['success_rate']}% ({res['n_success']}/{res['n_episodes']}) | "
            f"avg_max_reward: {res['avg_max_reward']} | smoothness_d2: {res['avg_smoothness_d2']} | "
            f"hz: {res['effective_hz']} (p99_chunk: {res['max_chunk_ms']}ms)",
            flush=True,
        )

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)

    csv_path = out_dir / "summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "condition",
                "n_episodes",
                "n_success",
                "success_rate",
                "avg_max_reward",
                "avg_sum_reward",
                "avg_smoothness_d2",
                "avg_step_ms",
                "effective_hz",
                "max_chunk_ms",
            ],
        )
        writer.writeheader()
        for s in summaries:
            writer.writerow({k: s[k] for k in writer.fieldnames})

    print(f"\n评测完成！汇总已保存至: {csv_path}")


if __name__ == "__main__":
    main()
