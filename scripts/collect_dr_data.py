"""
自定义脚本专家数采管线（闭环实时交接 + 位置与物理域随机化 + 闭环校验 + LeRobotDataset v3.0 写入）。
流程：
1. 在末端 Mocap 控制环境（TransferCubeEndEffectorTask）中运行闭环实时交接脚本专家，
   为随机采样的方块初始位置与物理参数（摩擦/质量）生成 400 步 14 维关节目标轨迹；
2. 用 normalize_puppet_gripper_position(gripper_ctrl) 替换夹爪目标位置以提供真实夹紧力；
3. 在关节位置控制环境（AlohaTransferCube-v0）中注入相同物理 DR 参数与执行器增益扰动并闭环回放；
4. 仅保留闭环校验成功（max_reward == 4）的轨迹，写入标准 LeRobotDataset 格式（h264 编码）。
"""

import argparse
import json
from pathlib import Path

from dm_control import mujoco
from dm_control.rl import control
import gymnasium as gym
import gym_aloha  # noqa: F401
from gym_aloha.constants import ASSETS_DIR, DT, JOINTS, normalize_puppet_gripper_position
from gym_aloha.tasks.sim_end_effector import TransferCubeEndEffectorTask
import numpy as np

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def _interp(p0, q0, g0, p1, q1, g1, alpha: float) -> np.ndarray:
    a = float(np.clip(alpha, 0.0, 1.0))
    return np.concatenate([p0 + (p1 - p0) * a, q0 + (q1 - q0) * a, [g0 + (g1 - g0) * a]])


class ClosedLoopTransferExpert:
    """基于仿真特权坐标的闭环双臂抓取与交接脚本专家。"""

    def __init__(self, obs_init: dict):
        xyz = obs_init["env_state"][:3].copy()
        self.ilp = obs_init["mocap_pose_left"][:3].copy()
        self.ilq = obs_init["mocap_pose_left"][3:].copy()
        irp = obs_init["mocap_pose_right"][:3].copy()
        irq = obs_init["mocap_pose_right"][3:].copy()

        # 绕 Y 轴旋转 +60°（wxyz），使右臂夹爪朝下对准桌面方块
        self.gpq = np.array([0.8660254, 0.0, 0.5, 0.0])
        # 绕 X 轴旋转 +90°（wxyz），使左臂夹爪水平迎向交接点
        self.mlq = np.array([0.7071068, 0.7071068, 0.0, 0.0])
        self.meet = np.array([0.0, 0.5, 0.28])
        self.l_wait = self.meet + np.array([-0.14, 0.0, -0.02])

        # 右臂：靠近 -> 下探 -> 抓紧 -> 先垂直抬起 -> 平移至交接点 -> 保持到左臂夹紧 -> 松开撤离
        self.r_traj = [
            (0, irp, irq, 0.0),
            (90, xyz + np.array([0.0, 0.0, 0.10]), self.gpq, 1.0),
            (135, xyz + np.array([0.0, 0.0, -0.02]), self.gpq, 1.0),
            (175, xyz + np.array([0.0, 0.0, -0.02]), self.gpq, 0.0),
            (200, xyz + np.array([0.0, 0.0, 0.15]), self.gpq, 0.0),
            (235, self.meet, self.gpq, 0.0),
            (325, self.meet, self.gpq, 0.0),
            (345, self.meet, self.gpq, 1.0),
            (380, self.meet + np.array([0.10, 0.0, 0.0]), self.gpq, 1.0),
            (400, self.meet + np.array([0.10, 0.0, 0.0]), self.gpq, 1.0),
        ]
        self.held_box: np.ndarray | None = None

    def _query_right(self, t: int) -> np.ndarray:
        for i in range(len(self.r_traj) - 1):
            t0, p0, q0, g0 = self.r_traj[i]
            t1, p1, q1, g1 = self.r_traj[i + 1]
            if t0 <= t <= t1:
                return _interp(p0, q0, g0, p1, q1, g1, (t - t0) / max(1, t1 - t0))
        _, p1, q1, g1 = self.r_traj[-1]
        return np.concatenate([p1, q1, [g1]])

    def __call__(self, obs: dict, t: int) -> np.ndarray:
        r_act = self._query_right(t)
        if t < 120:
            l_act = _interp(self.ilp, self.ilq, 0.0, self.l_wait, self.mlq, 1.0, t / 120.0)
        elif t < 240:
            l_act = np.concatenate([self.l_wait, self.mlq, [1.0]])
        else:
            if self.held_box is None:
                # 在 t=240 实时读取右臂抓起后的方块三维坐标，动态引导左臂交接
                self.held_box = obs["env_state"][:3].copy()
            l_target = self.held_box
            l_pre = self.held_box + np.array([-0.10, 0.0, 0.0])
            if t < 260:
                l_act = _interp(self.l_wait, self.mlq, 1.0, l_pre, self.mlq, 1.0, (t - 240) / 20.0)
            elif t < 290:
                l_act = _interp(l_pre, self.mlq, 1.0, l_target, self.mlq, 1.0, (t - 260) / 30.0)
            elif t < 325:
                l_act = _interp(l_target, self.mlq, 1.0, l_target, self.mlq, 0.0, (t - 290) / 35.0)
            elif t < 350:
                l_act = np.concatenate([l_target, self.mlq, [0.0]])
            else:
                l_act = _interp(
                    l_target,
                    self.mlq,
                    0.0,
                    l_pre,
                    np.array([1.0, 0.0, 0.0, 0.0]),
                    0.0,
                    (t - 350) / 40.0,
                )
        return np.concatenate([l_act, r_act])


def make_ee_env():
    xml_path = ASSETS_DIR / "bimanual_viperx_end_effector_transfer_cube.xml"
    physics = mujoco.Physics.from_xml_path(str(xml_path))
    task = TransferCubeEndEffectorTask()
    return control.Environment(physics, task, time_limit=float("inf"), control_timestep=DT, flat_observation=False)


def sample_dr_box_pose(rng: np.random.RandomState) -> np.ndarray:
    x = rng.uniform(-0.03, 0.23)
    y = rng.uniform(0.37, 0.63)
    return np.array([x, y, 0.05, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description="带 DR 与闭环校验的 ALOHA 脚本专家数采管线")
    parser.add_argument("--repo_id", type=str, default="local/aloha_sim_transfer_cube_dr")
    parser.add_argument("--output_dir", type=str, required=True, help="LeRobotDataset 输出目录")
    parser.add_argument("--n_episodes", type=int, default=50, help="目标成功采集回合数")
    parser.add_argument("--max_attempts", type=int, default=300, help="最大尝试回合数")
    parser.add_argument("--episode_len", type=int, default=400, help="单回合步数")
    parser.add_argument("--seed", type=int, default=2026)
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

    ee_env = make_ee_env()
    ee_orig_friction = ee_env.physics.named.model.geom_friction["red_box", 0].copy()
    ee_orig_mass = ee_env.physics.named.model.body_mass["box"].copy()

    joint_env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
    j_physics = joint_env.unwrapped._env.physics
    j_orig_friction = j_physics.named.model.geom_friction["red_box", 0].copy()
    j_orig_mass = j_physics.named.model.body_mass["box"].copy()
    j_orig_gain = j_physics.model.actuator_gainprm[:, 0].copy()

    rng = np.random.RandomState(args.seed)
    saved = 0
    attempts = 0

    try:
        while saved < args.n_episodes and attempts < args.max_attempts:
            attempts += 1
            box_pose = sample_dr_box_pose(rng)
            friction = float(rng.uniform(0.40, 1.0))
            mass = float(rng.uniform(0.05, 0.13))
            gain_scale = float(rng.uniform(0.85, 1.05))

            # 1) 在末端 Mocap 环境注入相同方块位置/物理参数并生成 400 步关节目标轨迹
            ee_env.physics.named.model.geom_friction["red_box", 0] = ee_orig_friction
            ee_env.physics.named.model.body_mass["box"] = ee_orig_mass
            ee_env.reset()
            ee_env.physics.named.data.qpos["red_box_joint"][:7] = box_pose
            ee_env.physics.named.model.geom_friction["red_box", 0] = friction
            ee_env.physics.named.model.body_mass["box"] = mass
            ee_env.physics.forward()
            ts = ee_env.task.get_observation(ee_env.physics)

            expert = ClosedLoopTransferExpert(ts)
            joint_actions = []
            ee_max_r = 0.0
            for t in range(args.episode_len):
                ee_act = expert(ts, t)
                step_ts = ee_env.step(ee_act)
                ts = step_ts.observation
                if step_ts.reward > ee_max_r:
                    ee_max_r = float(step_ts.reward)
                ja = ts["qpos"].copy()
                # 使用控制指令而非当前关节角作为夹爪动作，保证提供真实夹紧力
                ja[6] = normalize_puppet_gripper_position(ts["gripper_ctrl"][0])
                ja[13] = normalize_puppet_gripper_position(ts["gripper_ctrl"][2])
                joint_actions.append(ja.astype(np.float32))

            if ee_max_r < 4.0:
                print(
                    f"[Drop-EE] attempt={attempts} ee_max_r={ee_max_r:.1f} | "
                    f"box=({box_pose[0]:.3f}, {box_pose[1]:.3f})",
                    flush=True,
                )
                continue

            # 2) 在关节控制环境注入物理 DR + 执行器增益扰动并闭环回放校验
            j_physics.named.model.geom_friction["red_box", 0] = j_orig_friction
            j_physics.named.model.body_mass["box"] = j_orig_mass
            j_physics.model.actuator_gainprm[:, 0] = j_orig_gain

            joint_env.reset(seed=args.seed + attempts)
            j_physics.named.data.qpos["red_box_joint"][:7] = box_pose
            j_physics.named.model.geom_friction["red_box", 0] = friction
            j_physics.named.model.body_mass["box"] = mass
            j_physics.model.actuator_gainprm[:, 0] = j_orig_gain * gain_scale
            j_physics.forward()
            obs = joint_env.unwrapped._format_raw_obs(joint_env.unwrapped._env.task.get_observation(j_physics))

            max_reward = 0.0
            ep_frames = []
            for t in range(args.episode_len):
                act = joint_actions[t]
                ep_frames.append(
                    {
                        "observation.images.top": obs["pixels"]["top"].copy(),
                        "observation.state": obs["agent_pos"].astype(np.float32),
                        "action": act,
                        "task": "Transfer cube",
                    }
                )
                obs, reward, _, _, _ = joint_env.step(act)
                if float(reward) > max_reward:
                    max_reward = float(reward)

            if max_reward >= 4.0:
                for fr in ep_frames:
                    dataset.add_frame(fr)
                dataset.save_episode(parallel_encoding=False)
                saved += 1
                print(
                    f"[Saved {saved}/{args.n_episodes}] attempt={attempts} | "
                    f"box=({box_pose[0]:.3f}, {box_pose[1]:.3f}) | "
                    f"fric={friction:.2f}, mass={mass:.3f}, gain={gain_scale:.2f}",
                    flush=True,
                )
            else:
                print(
                    f"[Drop-Joint] attempt={attempts} max_reward={max_reward:.1f} | "
                    f"box=({box_pose[0]:.3f}, {box_pose[1]:.3f})",
                    flush=True,
                )
    finally:
        dataset.finalize()
        joint_env.close()

    stats = {
        "saved_episodes": saved,
        "total_attempts": attempts,
        "expert_success_rate": round(100.0 * saved / max(1, attempts), 2),
        "x_range": [-0.03, 0.23],
        "y_range": [0.37, 0.63],
        "friction_range": [0.40, 1.0],
        "mass_range": [0.05, 0.13],
        "gain_scale_range": [0.85, 1.05],
    }
    with open(out_dir / "collection_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"\n数采完成！统计: {stats}")


if __name__ == "__main__":
    main()
