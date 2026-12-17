import argparse
import csv
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_root", type=str, default="outputs")
    args = parser.parse_args()

    output_dir = Path(args.output_root) / f"ppo_reacher_seed_{args.seed}_steps_{args.steps}"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_env = Monitor(gym.make("Reacher-v5"), filename=str(output_dir / "train"))
    eval_env = Monitor(gym.make("Reacher-v5"))
    model = PPO(
        "MlpPolicy",
        train_env,
        seed=args.seed,
        n_steps=1024,
        batch_size=64,
        learning_rate=3e-4,
        device="cpu",
        verbose=1,
    )

    eval_env.reset(seed=10_000 + args.seed)
    before_mean, before_std = evaluate_policy(
        model, eval_env, n_eval_episodes=10, deterministic=True
    )
    callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / "best"),
        log_path=str(output_dir),
        eval_freq=max(500, args.steps // 20),
        n_eval_episodes=10,
        deterministic=True,
        verbose=1,
    )

    model.learn(total_timesteps=args.steps, callback=callback)
    model.save(str(output_dir / "ppo_reacher"))

    eval_env.reset(seed=10_000 + args.seed)
    after_mean, after_std = evaluate_policy(
        model, eval_env, n_eval_episodes=10, deterministic=True
    )

    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["stage", "mean_return", "std_return", "episodes"])
        writer.writerow(["before", before_mean, before_std, 10])
        writer.writerow(["after", after_mean, after_std, 10])

    eval_log = np.load(output_dir / "evaluations.npz")
    plt.plot(eval_log["timesteps"], eval_log["results"].mean(axis=1))
    plt.xlabel("Environment steps")
    plt.ylabel("Mean return")
    plt.tight_layout()
    plt.savefig(output_dir / "learning_curve.png", dpi=160)

    train_env.close()
    eval_env.close()
    print(f"Trained steps: {model.num_timesteps}")
    print(f"Before training: {before_mean:.2f} +/- {before_std:.2f}")
    print(f"After training:  {after_mean:.2f} +/- {after_std:.2f}")
    print(f"Artifacts: {output_dir}")


if __name__ == "__main__":
    main()
