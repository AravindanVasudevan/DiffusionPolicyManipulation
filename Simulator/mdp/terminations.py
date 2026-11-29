from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from .observations import force_val_bool

def _commanded_object_pos_w(env: ManagerBasedRLEnv, object_names: list[str], command_name: str) -> torch.Tensor:

    """World position of whichever object the per-episode command selects."""
    positions = torch.stack(
        [env.scene[name].data.root_pos_w for name in object_names], dim=1
    )
    object_idx = env.command_manager.get_term(command_name).object_idx

    return positions[torch.arange(env.num_envs, device=positions.device), object_idx]

def object_placed_and_released(
        env: ManagerBasedRLEnv,
        object_names: list[str],
        command_name: str = "pick_place_command",
        bin_pos: tuple[float, float, float] = (0.6, 0.3, 0.0),
        xy_threshold: float = 0.08,
        z_threshold: float = 0.05,
        hand_name: str = "panda_hand",
        min_hand_clearance: float = 0.17,
        require_home: bool = False,
        home_tol: float = 0.05,
) -> torch.Tensor:
    """True when the commanded object is in the target bin, released, and the hand has moved up away from it."""

    def object_in_target_bin() -> torch.Tensor:
        
        pos = _commanded_object_pos_w(env, object_names, command_name) - env.scene.env_origins
        bin_pos_t = torch.tensor(bin_pos, device=pos.device)
        xy_dist = torch.norm(pos[:, :2] - bin_pos_t[:2], dim=-1)
        z_dist = torch.abs(pos[:, 2] - bin_pos_t[2])
        return (xy_dist < xy_threshold) & (z_dist < z_threshold)

    in_bin = object_in_target_bin()
    grasping = force_val_bool(env).squeeze(-1).bool()

    robot = env.scene["robot"]
    hand_id = robot.find_bodies(hand_name)[0][0]
    hand_z = robot.data.body_pos_w[:, hand_id, 2]
    object_z = _commanded_object_pos_w(env, object_names, command_name)[:, 2]
    retreated = (hand_z - object_z) > min_hand_clearance

    done = in_bin & ~grasping & retreated
    if require_home:
        q = robot.data.joint_pos[:, :7]
        q_home = robot.data.default_joint_pos[:, :7]
        done &= torch.norm(q - q_home, dim=-1) < home_tol
    return done

def object_dropped(
    env: ManagerBasedRLEnv,
    object_names: list[str],
    command_name: str = "pick_place_command",
    minimum_height: float = -0.05,
) -> torch.Tensor:
    """True when the commanded object has fallen below the minimum height"""

    pos = _commanded_object_pos_w(env, object_names, command_name)
    return pos[:, 2] < minimum_height