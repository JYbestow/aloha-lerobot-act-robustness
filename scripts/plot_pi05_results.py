import re, json, csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
})

bak = Path(r"D:\embodied_proj\outputs\pi05_autodl_backup\pi05_exp\outputs")
pub_fig = Path(r"D:\embodied_proj\aloha-lerobot-act-robustness\figures")
pub_fig.mkdir(parents=True, exist_ok=True)

def parse_train_log(path: Path):
    txt = path.read_text(encoding="utf-8", errors="ignore").replace("\r", "\n")
    steps, losses = [], []
    # Match tqdm step count + INFO loss on same or adjacent line
    for m in re.finditer(r"(\d+)/\d+\s+\[[^\]]+\]INFO.*?loss:([0-9.]+)", txt):
        steps.append(int(m.group(1)))
        losses.append(float(m.group(2)))
    return steps, losses

s_frz, l_frz = parse_train_log(bak / "pi05_transfer_3k_train.log")
s_lora, l_lora = parse_train_log(bak / "pi05_transfer_lora_2k_train.log")
print(f"Parsed logs: frozen={len(s_frz)} pts, lora={len(s_lora)} pts")

# ---------------- Figure 10: PI0.5 Adaptation Ablation + 4-Condition OOD ----------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

# Panel A: Training loss curves (Frozen VLM 3K vs LoRA all-linear 2K)
ax = axes[0]
ax.plot(s_frz, l_frz, color="#E69F00", lw=2.2, label="Frozen-VLM Expert-Only (bs=4, lr=2.5e-5)")
ax.plot(s_lora, l_lora, color="#0072B2", lw=2.4, label="LoRA all-linear r=16 (bs=8, lr=2e-4)")
ax.set_title("A. π0.5 Flow-Matching Training Loss", fontsize=11, fontweight="bold")
ax.set_xlabel("Optimizer Steps")
ax.set_ylabel("Flow-Matching MSE Loss")
ax.set_yscale("log")
ax.legend(frameon=True, fontsize=8.5, loc="upper right")

# Panel B: Dual-seed success rate (Zero-Shot vs Frozen-VLM vs LoRA vs SmolVLA-5K)
ax = axes[1]
labels = ["π0.5\nZero-Shot", "π0.5 Frozen\nVLM (3K)", "SmolVLA\n5K (bs=1)", "π0.5 LoRA\nall-linear (2K)"]
s1000 = [0.0, 5.0, 45.0, 75.0]
s2000 = [0.0, 5.0, 30.0, 70.0]
x = np.arange(len(labels))
w = 0.35
b1 = ax.bar(x - w/2, s1000, w, color="#0072B2", label="Seeds 1000..1019 (20 eps)")
b2 = ax.bar(x + w/2, s2000, w, color="#56B4E9", label="Seeds 2000..2019 (20 eps)")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylim(0, 92)
ax.set_ylabel("Handover Success Rate (%)")
ax.set_title("B. VLA Adaptation & Dual-Seed Comparison", fontsize=11, fontweight="bold")
ax.legend(frameon=True, fontsize=8.5, loc="upper left")

# Panel C: 4-Condition OOD Comparison (π0.5 LoRA 2K vs ACT Photo OL vs ACT Photo RHC-20)
ax = axes[2]
conds = ["Standard\nID", "Spatial\nOOD", "Visual\nPerturb", "Physics\nPerturb"]
pi05_ood = [75.0, 5.0, 30.0, 0.0]
act_ol = [85.0, 15.0, 55.0, 0.0]
act_rhc = [100.0, 25.0, 0.0, 0.0]
x = np.arange(len(conds))
w = 0.26
c1 = ax.bar(x - w, pi05_ood, w, color="#0072B2", label="π0.5 LoRA 2K (10-step ODE)")
c2 = ax.bar(x, act_ol, w, color="#009E73", label="ACT Photo-Only OL (10K)")
c3 = ax.bar(x + w, act_rhc, w, color="#D55E00", label="ACT Photo-Only RHC-20 (10K)")
for bars in (c1, c2, c3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(x)
ax.set_xticklabels(conds, fontsize=8.5)
ax.set_ylim(0, 115)
ax.set_ylabel("Success Rate (%)")
ax.set_title("C. 4-Condition OOD Stress-Test (20 eps/cond)", fontsize=11, fontweight="bold")
ax.legend(frameon=True, fontsize=8.0, loc="upper right")

fig.tight_layout()
fig.savefig(pub_fig / "fig10_pi05_adaptation_and_ood.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 11: Flow-Matching ODE Steps (10 / 5 / 2) vs Diffusion DDPM-100 / DDIM-16 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

# Panel A: π0.5 ODE Steps Accuracy vs p99 Chunk Latency
ax = axes[0]
ode_steps = ["10 steps\n(default)", "5 steps\n(1.79× faster)", "2 steps\n(2.65× faster)"]
succ = [75.0, 65.0, 90.0]
p99 = [505.47, 282.87, 190.95]
x = np.arange(len(ode_steps))
bars = ax.bar(x, succ, width=0.45, color=["#0072B2", "#56B4E9", "#009E73"], alpha=0.9, label="ID Success Rate (%)")
for bar, val in zip(bars, succ):
    ax.text(bar.get_x() + bar.get_width()/2, val + 2.0, f"{val:.0f}%\n({int(val/5)}/20)", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(ode_steps, fontsize=9)
ax.set_ylim(0, 108)
ax.set_ylabel("ID Success Rate (%)", color="#0072B2", fontweight="bold")
ax.set_title("A. π0.5 Flow-Matching ODE Step Ablation (Zero Retrain)", fontsize=10.5, fontweight="bold")

ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.plot(x, p99, color="#D55E00", marker="o", lw=2.5, ms=8, label="p99 Chunk Latency (ms)")
for xi, val in zip(x, p99):
    ax2.text(xi, val + 18, f"{val:.0f} ms", ha="center", va="bottom", fontsize=8.5, color="#D55E00", fontweight="bold")
ax2.set_ylim(0, 560)
ax2.set_ylabel("p99 Chunk Latency (ms, ↓ better)", color="#D55E00", fontweight="bold")

# Panel B: Latency-Smoothness Tradeoff: Flow Matching (π0.5) vs Diffusion Policy
ax = axes[1]
pts = [
    ("Diff DDPM-100\n(95% ID)", 921.6, 0.000405, "#CC79A7", "s"),
    ("Diff DDIM-16\n(70% ID)", 129.1, 0.004342, "#D55E00", "s"),
    ("π0.5 ODE-10\n(75% ID)", 505.5, 0.001479, "#0072B2", "o"),
    ("π0.5 ODE-5\n(65% ID)", 282.9, 0.001266, "#56B4E9", "o"),
    ("π0.5 ODE-2\n(90% ID)", 191.0, 0.001040, "#009E73", "*"),
    ("ACT Photo RHC-20\n(100% ID)", 11.6, 0.001526, "#E69F00", "^"),
]
for name, lat, d2, col, mk in pts:
    sz = 200 if mk == "*" else 110
    ax.scatter(lat, d2, color=col, marker=mk, s=sz, zorder=5, edgecolors="black", linewidths=0.7)
    if "DDPM-100" in name:
        dx, dy = -250, -0.00022
    elif "DDIM-16" in name:
        dx, dy = 26, 0.00002
    elif "ODE-10" in name:
        dx, dy = -25, -0.00068
    elif "ODE-5" in name:
        dx, dy = 18, 0.00045
    elif "ODE-2" in name:
        dx, dy = -45, -0.00072
    else:  # ACT Photo RHC-20
        dx, dy = 12, 0.00042
    ax.annotate(name, (lat, d2), xytext=(lat + dx, d2 + dy), fontsize=8, fontweight="bold", color=col)
# Arrow showing Diffusion degradation vs Flow Matching stability
ax.annotate("", xy=(140, 0.0041), xytext=(900, 0.00055), arrowprops=dict(arrowstyle="->", color="#D55E00", ls="--", lw=1.4, alpha=0.7))
ax.annotate("", xy=(205, 0.00105), xytext=(490, 0.00145), arrowprops=dict(arrowstyle="->", color="#009E73", ls="-", lw=1.8, alpha=0.85))
ax.set_xlabel("p99 Chunk Replanning Latency (ms, ↓ better)")
ax.set_ylabel("Action Smoothness d2 (↓ smoother)")
ax.set_xlim(-30, 1020)
ax.set_ylim(0, 0.0052)
ax.set_title("B. Few-Step Acceleration: Flow Matching vs. Diffusion", fontsize=10.5, fontweight="bold")

fig.tight_layout()
fig.savefig(pub_fig / "fig11_pi05_ode_step_ablation.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Generated fig10 and fig11 successfully!")