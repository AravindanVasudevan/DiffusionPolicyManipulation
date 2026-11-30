from __future__ import annotations

import numpy as np
import h5py
import torch
from torch.utils.data import Dataset

from .normalization import (
    NORM_PROPRIO_KEYS,
    normalize_action,
    normalize_image,
    normalize_proprio,
    normalize_cmd
)

class PickPlaceDataset(Dataset):

    def __init__(self, 
                 data_path: str, 
                 demo_keys: list[str], 
                 stats: dict,
                 obs_horizon: int = 1,
                 action_horizon: int = 16,
                 keep_idle: int = 12,
    ):
        
        self.obs_horizon = obs_horizon
        self.action_horizon = action_horizon
        self.stats = stats

        self.demos = []
        with h5py.File(data_path, "r") as f:
            for key in demo_keys:
                g = f[f"data/{key}"]
                raw_action = g["actions"][:].astype(np.float32)
                t0 = max(0, self._first_motion(raw_action) - keep_idle)
                demo = {
                    "image": g["obs/image"][t0:],
                    "grasping": g["obs/grasping"][t0:].astype(np.float32),
                    "command": normalize_cmd(g["obs/command"][0].astype(np.float32), stats),
                    "action": normalize_action(raw_action[t0:], stats),
                }
                for k in NORM_PROPRIO_KEYS:
                    x = g[f"obs/{k}"][t0:].astype(np.float32)
                    demo[k] = normalize_proprio(x, stats, k)
                
                self.demos.append(demo)

        self.index = [(d, t) for d, demo in enumerate(self.demos) for t in range(len(demo["action"]))]

    @staticmethod
    def _first_motion(action: np.ndarray, tol: float = 1e-3) -> int:
        """First step whose arm command differs from the initial (home-hold) command."""

        moved = np.abs(action[:, :7] - action[:1, :7]).max(axis=1) > tol
        return int(np.argmax(moved)) if moved.any() else 0

    def __len__(self):
        
        return len(self.index)

    def __getitem__(self, idx):
        
        d, t = self.index[idx]
        demo = self.demos[d]
        T = len(demo["action"])

        obs_idxs = [max(0, t - self.obs_horizon + 1 + i) for i in range(self.obs_horizon)]

        act_idxs = [min(T - 1, t + i) for i in range(self.action_horizon)]

        image = demo["image"][obs_idxs]
        image = normalize_image(image)

        return {
            "image":     torch.from_numpy(image),
            "joint_pos": torch.from_numpy(demo["joint_pos"][obs_idxs]),
            "ee_pos":    torch.from_numpy(demo["ee_pos"][obs_idxs]),
            "grasping":  torch.from_numpy(demo["grasping"][obs_idxs]),
            "command":   torch.from_numpy(demo["command"]),
            "action":    torch.from_numpy(demo["action"][act_idxs]),
        }