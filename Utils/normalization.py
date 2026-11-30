import h5py
import numpy as np
import torch


def compute_stats(data_path: str, demo_keys: list[str]) -> dict:
    """Mean/std of state (13) and action (8), in LeRobot's {feature: {"mean", "std"}} format."""
    
    states, actions = [], []
    with h5py.File(data_path, "r") as f:
        for key in demo_keys:
            g = f[f"data/{key}"]
            states.append(np.concatenate([g["obs/joint_pos"][:], g["obs/ee_pos"][:], g["obs/grasping"][:]], 1))
            actions.append(g["actions"][:])
    stats = {}
    for name, x in [("observation.state", np.concatenate(states)), ("action", np.concatenate(actions))]:
        x = x.astype(np.float32)
        stats[name] = {"mean": torch.from_numpy(x.mean(0)), "std": torch.from_numpy(x.std(0))}
    return stats