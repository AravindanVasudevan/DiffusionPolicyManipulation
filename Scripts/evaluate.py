import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate a trained diffusion policy in Isaac Lab.")
parser.add_argument("--checkpoint", type=str, default="checkpoints/latest.pt", help="Checkpoint to evaluate.")
parser.add_argument("--num_envs", type=int, default=4, help="Number of parallel envs.")
parser.add_argument("--num_episodes", type=int, default=50, help="Total episodes to evaluate.")
parser.add_argument("--exec_horizon", type=int, default=8, help="Actions executed from each predicted chunk before replanning.")
parser.add_argument("--command", type=str, default=None, help="What to pick, e.g. 'red cube'. Default: random object per episode.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
import sys
import traceback
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch

from isaaclab.envs import ManagerBasedRLEnv

from Model.policy import DiffusionPolicy
from Simulator.env import OBJECT_NAMES, PickPlaceEnvCfg
from Simulator.mdp.commands import TEXT_TEMPLATES
from Utils.normalization import (
    NORM_PROPRIO_KEYS,
    normalize_image,
    normalize_proprio,
    unnormalize_action,
    normalize_cmd,
)

OBS_KEYS = ["image", "joint_pos", "ee_pos", "grasping"]
TEXT_TO_OBJECT = {text: name for name, text in TEXT_TEMPLATES.items()}


def load_policy(path: str, device: str):
    """EMA weights + the training normalization stats."""

    ckpt = torch.load(path, map_location=device)
    policy = DiffusionPolicy().to(device)
    policy.load_state_dict(ckpt["ema"])
    policy.eval()
    stats = {k: v.cpu().numpy() for k, v in ckpt["stats"].items()}
    return policy, stats, ckpt["iteration"]


def preprocess(hist: dict, command: torch.Tensor, stats: dict, device: str) -> dict:
    """Raw obs history -> normalized batch, exactly like PickPlaceDataset.__getitem__."""
    
    batch = {
        "image": normalize_image(hist["image"].cpu().numpy()),
        "grasping": hist["grasping"].cpu().numpy().astype(np.float32),
    }
    for k in NORM_PROPRIO_KEYS:
        batch[k] = normalize_proprio(hist[k].cpu().numpy().astype(np.float32), stats, k)
    batch = {k: torch.from_numpy(np.ascontiguousarray(v)).float().to(device) for k, v in batch.items()}
    batch["command"] = torch.from_numpy(normalize_cmd(command.cpu().numpy(), stats)).float().to(device)
    return batch


if __name__ == "__main__":

    try:
        if args_cli.command is not None and args_cli.command not in TEXT_TO_OBJECT:
            raise SystemExit(f"Unknown --command '{args_cli.command}'. Choose from: {list(TEXT_TO_OBJECT)}")

        cfg = PickPlaceEnvCfg()
        cfg.scene.num_envs = args_cli.num_envs
        env = ManagerBasedRLEnv(cfg=cfg)
        device = env.device

        policy, stats, it = load_policy(os.path.join(ROOT, args_cli.checkpoint), device)
        command_term = env.command_manager.get_term("pick_place_command")
        print(f"[eval] checkpoint iteration {it}, {env.num_envs} envs, "
              f"command: {args_cli.command or 'random'}", flush=True)

        def set_command(env_ids: torch.Tensor, obs: dict):
            """Override the random command with --command (after a reset)."""

            if args_cli.command is None or len(env_ids) == 0:
                return
            obj = TEXT_TO_OBJECT[args_cli.command]
            command_term.set_object_by_language(args_cli.command, obj, env_ids)
            obs["command"][env_ids] = command_term.command[env_ids]

        def fill_history(hist: dict, obs: dict, env_ids: torch.Tensor):
            """New episode: both history frames = current frame (same as dataset padding at t=0)."""

            for k in OBS_KEYS:
                hist[k][env_ids] = obs[k][env_ids].unsqueeze(1).repeat_interleave(policy.obs_horizon, dim=1)

        with torch.inference_mode():
            obs, _ = env.reset()
            obs = obs["policy"]
            all_ids = torch.arange(env.num_envs, device=device)
            set_command(all_ids, obs)
            hist = {k: torch.zeros(env.num_envs, policy.obs_horizon, *obs[k].shape[1:],
                                   dtype=obs[k].dtype, device=device) for k in OBS_KEYS}
            fill_history(hist, obs, all_ids)

            chunk, chunk_step = None, args_cli.exec_horizon
            results = defaultdict(lambda: [0, 0])
            n_done = 0

            while simulation_app.is_running() and n_done < args_cli.num_episodes:

                if chunk_step >= args_cli.exec_horizon:
                    batch = preprocess(hist, obs["command"], stats, device)
                    pred = policy.sample_actions(batch)
                    chunk = torch.from_numpy(unnormalize_action(pred.cpu().numpy(), stats)).to(device)
                    chunk_step = 0

                action = chunk[:, chunk_step]
                chunk_step += 1

                target_idx = command_term.object_idx.clone()
                obs, _, terminated, truncated, _ = env.step(action)
                obs = obs["policy"]

                for k in OBS_KEYS:
                    hist[k] = torch.cat([hist[k][:, 1:], obs[k].unsqueeze(1)], dim=1)

                reset_ids = (terminated | truncated).nonzero(as_tuple=False).squeeze(-1)
                if len(reset_ids) > 0:
                    success = env.termination_manager.get_term("success")
                    for i in reset_ids.tolist():
                        if n_done >= args_cli.num_episodes:
                            break
                        name = OBJECT_NAMES[target_idx[i]]
                        results[name][0] += int(success[i])
                        results[name][1] += 1
                        n_done += 1
                        print(f"[eval] episode {n_done}/{args_cli.num_episodes}  {name:24s} "
                              f"{'SUCCESS' if success[i] else 'fail'}", flush=True)
                    set_command(reset_ids, obs)
                    fill_history(hist, obs, reset_ids)
                    chunk_step = args_cli.exec_horizon

        total_ok = sum(r[0] for r in results.values())
        print("\n[eval] success rate per object")
        for name in OBJECT_NAMES:
            if name in results:
                ok, n = results[name]
                print(f"  {name:24s} {ok:3d}/{n:<3d}  {100 * ok / n:5.1f}%")
        print(f"  {'TOTAL':24s} {total_ok:3d}/{n_done:<3d}  {100 * total_ok / max(1, n_done):5.1f}%", flush=True)
        env.close()

    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()