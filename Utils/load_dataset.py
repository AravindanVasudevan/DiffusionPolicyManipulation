from __future__ import annotations

import numpy as np
import h5py
import torch
from torch.utils.data import Dataset

from .normalization import (
    NORM_PROPRIO_KEYS,
    normalize_action,
    normalize_image,
    normalize_proprio
)

class PickPlaceDataset(Dataset):

    def __init__(self, 
                 data_path: str, 
                 demo_keys: list[str], 
                 stats: dict,
                 obs_horizon: int = 2, 
                 action_horizon: int = 8
    ):
        
        self.obs_horizon = obs_horizon
        self.action_horizon = action_horizon
        self.stats = stats

        self.demos = []
        with h5py.File(data_path, "r") as f:
            for key in demo_keys:
                g = f[f"data/{key}"]
                demo = {
                    "image": g["obs/image"][:],
                    "grasping": g["obs/grasping"][:].astype(np.float32),
                    "command": g["obs/command"][0].astype(np.float32),
                    "action": normalize_action(g["actions"][:].astype(np.float32), stats),
                }
                for k in NORM_PROPRIO_KEYS:
                    x = g[f"obs/{k}"][:].astype(np.float32)
                    demo[k] = normalize_proprio(x, stats, k)
                
                self.demos.append(demo)

        self.index = [(d, t) for d, demo in enumerate(self.demos) for t in range(len(demo["action"]))]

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
            "joint_vel": torch.from_numpy(demo["joint_vel"][obs_idxs]),
            "ee_pos":    torch.from_numpy(demo["ee_pos"][obs_idxs]),
            "grasping":  torch.from_numpy(demo["grasping"][obs_idxs]),
            "command":   torch.from_numpy(demo["command"]),
            "action":    torch.from_numpy(demo["action"][act_idxs]),
        }