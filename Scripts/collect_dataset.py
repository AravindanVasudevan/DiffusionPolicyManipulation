import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect scripted pick-and-place demonstrations.")
parser.add_argument("--num_envs", type=int, default=16, help="Number of parallel envs to collect with.")
parser.add_argument("--num_demos", type=int, default=50, help="Number of successful demos to collect.")
parser.add_argument("--dataset_dir", type=str, default="Dataset", help="Output directory for the HDF5 dataset.")
parser.add_argument("--dataset_filename", type=str, default="pick_place_demos", help="Output pickle file name.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True 

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch

from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode, SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms

from Simulator.env import OBJECT_NAMES
from Simulator.env import PickPlaceEnvCfg


HAND_ABOVE_TCP = 0.107
BIN_POS_B = (0.6, 0.3, 0.0)
DOWN_QUAT = (0.0, 1.0, 0.0, 0.0)

WAIT, APPROACH, DESCEND, CLOSE, LIFT, MOVE, LOWER, OPEN, RETREAT, HOME = range(10)
PHASE_NAMES = ["WAIT", "APPROACH", "DESCEND", "CLOSE", "LIFT", "MOVE", "LOWER", "OPEN", "RETREAT", "HOME"]
GRIPPER_PER_PHASE = [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0]

APPROACH_HEIGHT = 0.15
LIFT_HEIGHT = 0.20
RELEASE_HEIGHT = 0.05
GRIPPER_WAIT = 15
POS_TOL = 0.01
CONTROL_HZ = 30
WAIT_STEPS = int(2.5 * CONTROL_HZ)
HOME_STEPS = int(1.5 * CONTROL_HZ)


if __name__ == "__main__":
    
    try:
        cfg = PickPlaceEnvCfg()
        cfg.scene.num_envs = args_cli.num_envs
        cfg.recorders = ActionStateRecorderManagerCfg()
        cfg.recorders.dataset_export_dir_path = os.path.join(ROOT, args_cli.dataset_dir)
        cfg.recorders.dataset_filename = args_cli.dataset_filename
        cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY

        env = ManagerBasedRLEnv(cfg=cfg)
        envs = torch.arange(env.num_envs, device=env.device)

        robot = env.scene["robot"]
        arm_cfg = SceneEntityCfg("robot", joint_names=["panda_joint.*"], body_names=["panda_hand"])
        arm_cfg.resolve(env.scene)
        hand_id = arm_cfg.body_ids[0]
        jacobi_idx = hand_id - 1 if robot.is_fixed_base else hand_id

        ik = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=False,
                ik_method="dls",
            ),
            num_envs = env.num_envs,
            device = env.device
        )

        joint_limits = robot.data.joint_pos_limits[:, arm_cfg.joint_ids]

        command = env.command_manager.get_term("pick_place_command")

        bin_pos = torch.tensor(BIN_POS_B, device=env.device).expand(env.num_envs, 3)
        down_quat = torch.tensor(DOWN_QUAT, device=env.device).expand(env.num_envs, 4)
        gripper_table = torch.tensor(GRIPPER_PER_PHASE, device=env.device)


        def up(z: float) -> torch.Tensor:
            return torch.tensor([0.0, 0.0, z], device=env.device)

        def object_pos_b() -> torch.Tensor:
            """Position of each env's commanded object. (N, 3)"""

            pos_w = torch.stack([env.scene[n].data.root_pos_w for n in OBJECT_NAMES], dim=1)  # (N, 9, 3)
            return pos_w[envs, command.object_idx] - robot.data.root_pos_w

        def hand_pose_b() -> tuple[torch.Tensor, torch.Tensor]:
            """Current panda_hand pose. ((N, 3), (N, 4))"""

            root = robot.data.root_pose_w
            hand = robot.data.body_pose_w[:, hand_id]
            return subtract_frame_transforms(root[:, :3], root[:, 3:7], hand[:, :3], hand[:, 3:7])

        def solve_ik(hand_taget: torch.Tensor) -> torch.Tensor:
            """Inv. kinematics solver function"""

            ik.set_command(torch.cat([hand_taget, down_quat], dim=-1))
            hand_pos, hand_quat = hand_pose_b()
            jacobian = robot.root_physx_view.get_jacobians()[:, jacobi_idx, :, arm_cfg.joint_ids]
            joint_pos = robot.data.joint_pos[:, arm_cfg.joint_ids]
            joint_des = ik.compute(hand_pos, hand_quat, jacobian, joint_pos)
            return joint_des.clamp(joint_limits[..., 0], joint_limits[..., 1])

        phase = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        phase_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        grasp_pos = torch.zeros(env.num_envs, 3, device=env.device)
        home_joints = robot.data.default_joint_pos[:, arm_cfg.joint_ids].clone()
        home_start = torch.zeros_like(home_joints)

        env.reset()
        step, last_reported = 0, 0

        while simulation_app.is_running():
            obj = object_pos_b()

            entering_close = (phase == CLOSE) & (phase_steps == 0)
            grasp_pos[entering_close] = obj[entering_close]
            entering_home = (phase == HOME) & (phase_steps == 0)
            home_start[entering_home] = robot.data.joint_pos[entering_home][:, arm_cfg.joint_ids]

            targets = torch.stack([
                obj + up(APPROACH_HEIGHT),
                obj,
                grasp_pos,
                grasp_pos + up(LIFT_HEIGHT),
                bin_pos + up(LIFT_HEIGHT),
                bin_pos + up(RELEASE_HEIGHT),
                bin_pos + up(RELEASE_HEIGHT),
                bin_pos + up(LIFT_HEIGHT),
            ], dim=1)
            ik_phase = (phase.clamp(APPROACH, RETREAT) - APPROACH)
            tcp_target = targets[envs, ik_phase]
            hand_target = tcp_target + up(HAND_ABOVE_TCP)

            joint_des = solve_ik(hand_target)
            waiting = phase == WAIT
            joint_des[waiting] = home_joints[waiting]
            homing = phase == HOME
            alpha = (phase_steps.float() / HOME_STEPS).clamp(max=1.0).unsqueeze(-1)
            joint_des[homing] = (home_start + alpha * (home_joints - home_start))[homing]

            gripper = gripper_table[phase].unsqueeze(-1)
            action = torch.cat([joint_des, gripper], dim=-1)

            _, _, terminated, truncated, _ = env.step(action)
            step += 1

            phase_steps += 1
            hand_pos, _ = hand_pose_b()
            reached = torch.norm(hand_pos - hand_target, dim=-1) < POS_TOL
            gripper_phase = (phase == CLOSE) | (phase == OPEN)
            phase_done = torch.where(gripper_phase, phase_steps >= GRIPPER_WAIT, reached)
            phase_done = torch.where(phase == WAIT, phase_steps >= WAIT_STEPS, phase_done)
            advance = phase_done & (phase < HOME)
            phase = torch.where(advance, phase + 1, phase)
            phase_steps = torch.where(advance, torch.zeros_like(phase_steps), phase_steps)

            reset_ids = (terminated | truncated).nonzero(as_tuple=False).squeeze(-1)
            phase[reset_ids] = WAIT
            phase_steps[reset_ids] = 0

            n_ok = env.recorder_manager.exported_successful_episode_count
            if n_ok != last_reported:
                n_fail = env.recorder_manager.exported_failed_episode_count
                print(f"[collect] {n_ok}/{args_cli.num_demos} demos  (step {step}, {n_fail} failed)", flush=True)
                last_reported = n_ok
            if n_ok >= args_cli.num_demos:
                break

        
        path = os.path.join(cfg.recorders.dataset_export_dir_path, cfg.recorders.dataset_filename) + ".hdf5"
        print(f"Done. {last_reported} demos saved to {path}", flush=True)
        env.close()
    finally:
        simulation_app.close()