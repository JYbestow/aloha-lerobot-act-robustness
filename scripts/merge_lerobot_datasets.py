"""
合并两份标准 LeRobotDataset v3.0 数据集（50 Scripted + 50 DR -> 100 eps Mix-100，统一 H.264 编码）。
通过 PyArrow 读取单文件 Parquet + PyAV 单线程顺序解码单文件 MP4，1-to-1 对齐校验后写入标准 LeRobotDataset v3.0，
避免随机 seek 开销与 AV1 libdav1d 多线程内存泄漏。
"""

import argparse
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from gym_aloha.constants import JOINTS

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset


DEFAULT_SOURCES = [
    Path(r"D:\embodied_proj\datasets\aloha_sim_transfer_cube_scripted"),
    Path(r"D:\embodied_proj\datasets\aloha_sim_transfer_cube_dr"),
]


def stream_dataset_into(src_root: Path, dst_dataset: LeRobotDataset, ep_counter_start: int) -> tuple[int, int]:
    parquet_path = src_root / "data" / "chunk-000" / "file-000.parquet"
    video_path = src_root / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing parquet: {parquet_path}")
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video: {video_path}")

    table = pq.read_table(parquet_path, columns=["episode_index", "observation.state", "action"])
    n_rows = table.num_rows
    ep_indices = table["episode_index"].to_numpy(zero_copy_only=False)
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    assert states.shape == (n_rows, 14), f"Unexpected state shape {states.shape}"
    assert actions.shape == (n_rows, 14), f"Unexpected action shape {actions.shape}"

    print(f"[Merge] Streaming {src_root.name}: {n_rows} rows from {parquet_path.name} + {video_path.name}", flush=True)

    container = av.open(str(video_path))
    vstream = container.streams.video[0]
    vstream.thread_count = 1  # Prevent libdav1d multi-threaded memory spikes on AV1

    frame_idx = 0
    saved_eps = 0
    current_ep = None

    try:
        for frame in container.decode(vstream):
            if frame_idx >= n_rows:
                raise RuntimeError(f"Video {video_path} has more frames than parquet rows ({n_rows})!")
            ep_id = int(ep_indices[frame_idx])
            if current_ep is not None and ep_id != current_ep:
                dst_dataset.save_episode(parallel_encoding=False)
                saved_eps += 1
                total_so_far = ep_counter_start + saved_eps
                if total_so_far % 10 == 0:
                    print(f"[Merge] Saved {total_so_far} episodes total...", flush=True)
            current_ep = ep_id

            img_rgb = frame.to_ndarray(format="rgb24")
            dst_dataset.add_frame(
                {
                    "observation.images.top": img_rgb,
                    "observation.state": states[frame_idx],
                    "action": actions[frame_idx],
                    "task": "Transfer cube",
                }
            )
            frame_idx += 1

        if current_ep is not None:
            dst_dataset.save_episode(parallel_encoding=False)
            saved_eps += 1
            total_so_far = ep_counter_start + saved_eps
            if total_so_far % 10 == 0:
                print(f"[Merge] Saved {total_so_far} episodes total...", flush=True)
    finally:
        container.close()

    if frame_idx != n_rows:
        raise RuntimeError(f"Frame/row mismatch in {src_root.name}: decoded {frame_idx} frames vs {n_rows} rows!")
    print(f"[Merge] Finished {src_root.name}: {saved_eps} episodes, {frame_idx} frames.", flush=True)
    return saved_eps, frame_idx


def main():
    parser = argparse.ArgumentParser(description="合并 Scripted + DR 数据集为标准 H.264 LeRobotDataset v3.0")
    parser.add_argument("--repo_id", type=str, default="local/aloha_sim_transfer_cube_mix100")
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    features = {
        "observation.images.top": {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (14,),
            "names": {"motors": list(JOINTS)},
        },
        "action": {
            "dtype": "float32",
            "shape": (14,),
            "names": {"motors": list(JOINTS)},
        },
    }

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=50,
        features=features,
        root=out_dir,
        robot_type="aloha_sim",
        use_videos=True,
        image_writer_threads=2,
        rgb_encoder=RGBEncoderConfig(vcodec="h264"),
    )

    total_eps = 0
    total_frames = 0
    try:
        for src in DEFAULT_SOURCES:
            eps, frs = stream_dataset_into(src, dataset, total_eps)
            total_eps += eps
            total_frames += frs
    finally:
        dataset.finalize()

    assert total_eps == 100, f"Expected 100 episodes, got {total_eps}"
    assert total_frames == 40000, f"Expected 40000 frames, got {total_frames}"

    summary = {
        "sources": [str(s) for s in DEFAULT_SOURCES],
        "total_episodes": total_eps,
        "total_frames": total_frames,
        "vcodec": "h264",
    }
    with open(out_dir / "merge_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[Merge] All done! {summary}", flush=True)


if __name__ == "__main__":
    main()
