"""Summarize the three fixed-seed SmolVLA training-budget evaluations."""

import csv
import json
import re
from pathlib import Path

import av
import matplotlib
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(r"D:\embodied_proj\outputs")
OUTPUT = ROOT / "smolvla_transfer_5k"
RUNS = [
    (0, "smolvla_transfer_baseline_eval20"),
    (1000, "smolvla_transfer_1k_eval20"),
    (5000, "smolvla_transfer_5k_eval20"),
    (0, "smolvla_transfer_baseline_eval20_seed2000"),
    (5000, "smolvla_transfer_5k_eval20_seed2000"),
]


def read_training_log(path):
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.search(r"\bstep:([\d.]+)([KM]?) .*?\bloss:([\d.e+-]+)", line)
        if match is None:
            continue
        multiplier = {"": 1, "K": 1000, "M": 1000000}[match[2]]
        progress = re.search(r"(\d+)/\d+.*?\bINFO\b", line)
        step = int(progress[1]) if progress else int(float(match[1]) * multiplier)
        row = {"step": step, "loss": float(match[3])}
        for label, key in [("lr", "learning_rate"), ("step_s", "step_seconds"), ("mem_gb", "peak_allocated_gib")]:
            value = re.search(rf"\b{label}:([\d.e+-]+)", line)
            row[key] = float(value[1]) if value else None
        rows.append(row)
    if not rows:
        raise ValueError(f"No training metrics found in {path}")
    return rows


def main():
    OUTPUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    training = {}
    for steps in (1000, 5000):
        label = f"{steps // 1000}k"
        rows = read_training_log(ROOT / f"smolvla_transfer_{label}.log")
        training[label] = rows
        axes[0].plot([r["step"] for r in rows], [r["loss"] for r in rows], label=label)
        axes[1].plot([r["step"] for r in rows], [r["learning_rate"] for r in rows], label=label)
    axes[0].set(xlabel="Optimizer steps", ylabel="Logged training loss", yscale="log")
    axes[1].set(xlabel="Optimizer steps", ylabel="Learning rate")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(OUTPUT / "training_budget_curves.png", dpi=170)
    plt.close(fig)
    with (OUTPUT / "training_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["step", "loss", "learning_rate", "step_seconds", "peak_allocated_gib"])
        writer.writeheader()
        writer.writerows(training["5k"])

    summaries = []
    episode_rows = []
    for steps, directory in RUNS:
        path = ROOT / directory / "eval_info.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        overall = result["overall"]
        metrics = result["per_task"][0]["metrics"]
        summary = {"training_steps": steps, "evaluation_path": str(path)}
        summary["seed_start"] = metrics["per_episode"][0]["seed"]
        for key in ("n_success", "n_episodes", "pc_success", "pc_success_ci95", "avg_sum_reward", "avg_max_reward", "eval_s"):
            summary[key] = overall[key]
        summary["episodes_reaching_contact"] = sum(r >= 1 for r in metrics["max_rewards"])
        summary["episodes_reaching_lift"] = sum(r >= 2 for r in metrics["max_rewards"])
        summaries.append(summary)
        for episode in metrics["per_episode"]:
            episode_rows.append({"training_steps": steps, "seed": episode["seed"], "sum_reward": episode["sum_reward"], "max_reward": episode["max_reward"]})

    (OUTPUT / "evaluation_budget_comparison.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    with (OUTPUT / "evaluation_episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["training_steps", "seed", "sum_reward", "max_reward"])
        writer.writeheader()
        writer.writerows(episode_rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    labels = ["Base / 1000", "1k / 1000", "5k / 1000", "Base / 2000", "5k / 2000"]
    axes[0].bar(labels, [r["n_success"] for r in summaries])
    axes[0].set(ylabel="Successful episodes / 20", ylim=(0, 20))
    axes[1].bar(labels, [r["avg_sum_reward"] for r in summaries])
    axes[1].set(ylabel="Mean episode return")
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
        axis.tick_params(axis="x", labelrotation=35)
    fig.savefig(OUTPUT / "evaluation_budget_comparison.png", dpi=170)
    plt.close(fig)
    config_path = OUTPUT / "checkpoints/005000/pretrained_model/train_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    run_summary = {
        "training_steps": config["steps"],
        "batch_size": config["batch_size"],
        "training_seed": config["seed"],
        "initial_weights": config["policy"]["pretrained_path"],
        "dataset_episodes": 50,
        "dataset_frames": 20000,
        "validation_split": config["dataset"]["eval_split"],
        "approximate_anchor_exposures": 5000,
        "anchor_exposures_per_dataset_frame": 0.25,
        "scheduler_scaled_warmup_steps": 166,
        "scheduler_scaled_decay_steps": 5000,
        "first_logged_loss": training["5k"][0]["loss"],
        "last_logged_loss": training["5k"][-1]["loss"],
        "peak_torch_allocated_gib": max(r["peak_allocated_gib"] for r in training["5k"]),
        "training_config": str(config_path),
        "evaluations": summaries,
        "five_k_combined_successes": sum(r["n_success"] for r in summaries if r["training_steps"] == 5000),
        "five_k_combined_episodes": 40,
        "limitations": [
            "Single training seed and single scripted task with a fixed instruction.",
            "No held-out demonstration validation split and no new-task or OOD evaluation.",
            "Different budgets auto-scale the learning-rate schedule, including warmup.",
            "The second environment seed set was evaluated after observing the first set.",
        ],
    }
    (OUTPUT / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    sheet = Image.new("RGB", (4 * 320, 2 * 260), "white")
    draw = ImageDraw.Draw(sheet)
    for row, episode in enumerate((0, 2)):
        video = ROOT / "smolvla_transfer_5k_eval20/videos/AlohaTransferCube-v0_0" / f"eval_episode_{episode}.mp4"
        with av.open(str(video)) as container:
            frame_count = container.streams.video[0].frames
            if not frame_count:
                frame_count = sum(1 for _ in container.decode(video=0))
        target_frames = [round((frame_count - 1) * fraction) for fraction in (0.25, 0.5, 0.75, 1.0)]
        with av.open(str(video)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index not in target_frames:
                    continue
                column = target_frames.index(index)
                sheet.paste(frame.to_image().resize((320, 240)), (column * 320, row * 260 + 20))
                outcome = "success" if episode == 0 else "failure"
                draw.text((column * 320 + 5, row * 260 + 3), f"seed {1000 + episode}, {outcome}, frame {index}", fill="black")
    sheet.save(OUTPUT / "rollout_success_failure.jpg", quality=92)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
