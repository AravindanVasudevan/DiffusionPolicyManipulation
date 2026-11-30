import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate the fine-tuned SmolVLA policy in Isaac Lab.")
parser.add_argument("--checkpoint", type=str, default="checkpoints/latest", help="Checkpoint directory.")
parser.add_argument("--num_envs", type=int, default=4, help="Number of parallel envs.")
parser.add_argument("--num_episodes", type=int, default=50, help="Total episodes to evaluate.")
parser.add_argument("--exec_horizon", type=int, default=10, help="Actions executed from each 50-step chunk before replanning.")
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

import torch

from isaaclab.envs import ManagerBasedRLEnv

from Model.policy import Policy
from Simulator.env import OBJECT_NAMES, PickPlaceEnvCfg
from Utils.tasks import TEXT_TEMPLATES, task_text

TEXT_TO_OBJECT = {text: name for name, text in TEXT_TEMPLATES.items()}


if __name__ == "__main__":

    try:
        if args_cli.command is not None and args_cli.command not in TEXT_TO_OBJECT:
            raise SystemExit(f"Unknown --command '{args_cli.command}'. Choose from: {list(TEXT_TO_OBJECT)}")

        cfg = PickPlaceEnvCfg()
        cfg.scene.num_envs = args_cli.num_envs
        env = ManagerBasedRLEnv(cfg=cfg)
        device = env.device

        policy = Policy(os.path.join(ROOT, args_cli.checkpoint), device=device).eval()
        command_term = env.command_manager.get_term("pick_place_command")
        print(f"[eval] {args_cli.checkpoint}, {env.num_envs} envs, command: {args_cli.command or 'random'}", flush=True)

        def set_command(env_ids: torch.Tensor):
            """Override the random command with --command (after a reset)."""

            if args_cli.command is not None and len(env_ids) > 0:
                command_term.set_object(TEXT_TO_OBJECT[args_cli.command], env_ids)

        with torch.inference_mode():
            obs, _ = env.reset()
            obs = obs["policy"]
            set_command(torch.arange(env.num_envs, device=device))

            chunk, chunk_step = None, args_cli.exec_horizon
            results = defaultdict(lambda: [0, 0])
            n_done = 0

            while simulation_app.is_running() and n_done < args_cli.num_episodes:

                if chunk_step >= args_cli.exec_horizon:
                    tasks = [task_text(OBJECT_NAMES[i]) for i in command_term.object_idx.tolist()]
                    chunk = policy.sample_actions(obs, tasks)
                    chunk_step = 0

                action = chunk[:, chunk_step]
                chunk_step += 1

                target_idx = command_term.object_idx.clone()
                obs, _, terminated, truncated, _ = env.step(action)
                obs = obs["policy"]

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
                    set_command(reset_ids)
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