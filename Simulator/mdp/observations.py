from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject, Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from isaaclab.utils.math import quat_apply_inverse

def ee_position(
        env: ManagerBasedRLEnv,
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["panda_hand"]),
) -> torch.Tensor:
    """End-effector position in the robot's base frame."""
    
    robot: Articulation = env.scene[robot_cfg.name]
    ee_pos_w = robot.data.body_pos_w[:, robot_cfg.body_ids[0]]
    return ee_pos_w - robot.data.root_pos_w

def force_val_bool(
        env: ManagerBasedRLEnv,
        left_sensor: str = "left_finger_force_sensor",
        right_sensor: str = "right_finger_force_sensor",
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["panda_finger_joint.*"]),
        force_threshold: float = 1.0,
        grasping_width_threhold: float = 0.005,        
) -> torch.Tensor:
    """Funtion returns a bool value if it grasps an object"""
    
    def measure_force(sensor_name: str) -> torch.Tensor:

        sensor = env.scene[sensor_name]
        f_w = sensor.data.net_forces_w[:, 0]
        f_local = quat_apply_inverse(sensor.data.quat_w[:, 0], f_w)
        return f_local[:, 1].abs()

    left = measure_force(left_sensor)
    right = measure_force(right_sensor)

    robot: Articulation = env.scene[robot_cfg.name]
    finger_joint_ids, _ = robot.find_joints(robot_cfg.joint_names)
    gripper_width = robot.data.joint_pos[:, finger_joint_ids].sum(dim=-1)

    grasping_bool = (left > force_threshold) & (right > force_threshold) & (gripper_width > grasping_width_threhold)
    return grasping_bool.float().unsqueeze(-1)