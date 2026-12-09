"""Synthesize 3 side-by-side comparison GIFs for the portfolio README & study handbook."""

from pathlib import Path
import shutil
import subprocess
import tempfile

REPO_FIG_DIR = Path(r"D:\embodied_proj\aloha-lerobot-act-robustness\figures")
DOC_FIG_DIR = Path(r"d:\document\已用\2026冬\具身智能\figures")
FONT_PATH = "C\\:/Windows/Fonts/arial.ttf"

PAIRS = [
    {
        "name": "gif1_ood_physics_baseline_vs_dr.gif",
        "left_mp4": Path(r"D:\embodied_proj\outputs\day2_eval_baseline_10k\videos\physics_perturb\ep_03_fail.mp4"),
        "right_mp4": Path(r"D:\embodied_proj\outputs\day2_eval_enhanced_dr_10k\videos\physics_perturb\ep_03_succ.mp4"),
        "left_label": "Baseline ACT 10K (Physics OOD - FAIL)",
        "right_label": "DR-Enhanced ACT 10K (Physics OOD - SUCCESS)",
        "left_color": "#f87171",
        "right_color": "#4ade80",
    },
    {
        "name": "gif2_act_vs_diffusion_transfer.gif",
        "left_mp4": Path(r"D:\embodied_proj\outputs\day4_eval_act_photo_rhc20\videos\id\ep_01_succ.mp4"),
        "right_mp4": Path(r"D:\embodied_proj\outputs\day4_eval_diffusion_20k_ddpm100\videos\id\ep_01_succ.mp4"),
        "left_label": "ACT Photo RHC-20 (100% ID | 906 Hz)",
        "right_label": "Diffusion 20K DDPM-100 (95% ID | 33.9 Hz)",
        "left_color": "#60a5fa",
        "right_color": "#fbbf24",
    },
    {
        "name": "gif3_insertion_act_ol_vs_rhc20.gif",
        "left_mp4": Path(r"D:\embodied_proj\outputs\day5_eval_insertion_act_openloop\videos\id\ep_02_succ.mp4"),
        "right_mp4": Path(r"D:\embodied_proj\outputs\day5_eval_insertion_act_rhc20\videos\id\ep_02_fail.mp4"),
        "left_label": "Insertion ACT Open-Loop (35% ID - SUCCESS)",
        "right_label": "Insertion ACT RHC-20 (5% ID - 7.3x Jitter)",
        "left_color": "#4ade80",
        "right_color": "#f87171",
    },
]


def probe_duration(mp4_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(mp4_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def build_panel_filter(in_idx: int, label: str, fontcolor: str, pad_sec: float, out_tag: str) -> str:
    # 2x playback speed (setpts=0.5*PTS), 15 fps, scale width=360, 36px dark header bar
    tpad = f",tpad=stop_mode=clone:stop_duration={pad_sec:.3f}" if pad_sec > 0.02 else ""
    return (
        f"[{in_idx}:v]"
        f"setpts=0.5*PTS,fps=15,scale=360:-2:flags=lanczos{tpad},"
        f"pad=iw:ih+36:0:36:color=#0f172a,"
        f"drawtext=fontfile='{FONT_PATH}':expansion=none:text='{label}':"
        f"fontcolor={fontcolor}:fontsize=14:x=(w-text_w)/2:y=(36-text_h)/2"
        f"[{out_tag}]"
    )


def make_gif(spec: dict) -> Path:
    left_mp4: Path = spec["left_mp4"]
    right_mp4: Path = spec["right_mp4"]
    for p in (left_mp4, right_mp4):
        if not p.exists():
            raise FileNotFoundError(f"Missing source video: {p}")

    # Account for 2x speedup when computing freeze-frame pad for shorter clip
    d_left = probe_duration(left_mp4) * 0.5
    d_right = probe_duration(right_mp4) * 0.5
    pad_left = max(0.0, d_right - d_left)
    pad_right = max(0.0, d_left - d_right)

    f_left = build_panel_filter(0, spec["left_label"], spec["left_color"], pad_left, "v0")
    f_right = build_panel_filter(1, spec["right_label"], spec["right_color"], pad_right, "v1")
    stack_filter = f"{f_left};{f_right};[v0][v1]hstack=inputs=2:shortest=1[stacked]"

    out_path = REPO_FIG_DIR / spec["name"]
    REPO_FIG_DIR.mkdir(parents=True, exist_ok=True)
    DOC_FIG_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        palette = Path(tmpdir) / "palette.png"
        cmd_pass1 = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(left_mp4),
            "-i",
            str(right_mp4),
            "-filter_complex",
            f"{stack_filter};[stacked]palettegen=max_colors=128:stats_mode=diff",
            str(palette),
        ]
        subprocess.run(cmd_pass1, check=True)

        cmd_pass2 = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(left_mp4),
            "-i",
            str(right_mp4),
            "-i",
            str(palette),
            "-filter_complex",
            f"{stack_filter};[stacked][2:v]paletteuse=dither=bayer:bayer_scale=3",
            str(out_path),
        ]
        subprocess.run(cmd_pass2, check=True)

    shutil.copy2(out_path, DOC_FIG_DIR / spec["name"])
    return out_path


def main():
    for spec in PAIRS:
        out_path = make_gif(spec)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"Generated {out_path.name}: {size_mb:.2f} MB -> mirrored to {DOC_FIG_DIR / out_path.name}")


if __name__ == "__main__":
    main()
