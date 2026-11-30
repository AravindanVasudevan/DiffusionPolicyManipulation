from __future__ import annotations

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .tasks import OBJECT_NAMES, task_text


class PickPlaceDataset(Dataset):

    def __init__(self, data_path: str, demo_keys: list[str], chunk_size: int = 50, keep_idle: int = 12):
        self.chunk_size = chunk_size
        self.demos = []
        with h5py.File(data_path, "r") as f:
            for key in demo_keys:
                g = f[f"data/{key}"]
                act = g["actions"][:].astype(np.float32)
                t0 = max(0, self._first_motion(act) - keep_idle)
                state = np.concatenate([g["obs/joint_pos"][t0:], g["obs/ee_pos"][t0:], g["obs/grasping"][t0:]], 1)
                self.demos.append({"image": g["obs/image"][t0:], "state": state.astype(np.float32),
                                   "action": act[t0:], "task": task_text(OBJECT_NAMES[int(g["obs/command"][0, 0])])})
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
        idxs = np.arange(t, t + self.chunk_size)
        return {
            "observation.images.camera1": torch.from_numpy(demo["image"][t]).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.from_numpy(demo["state"][t]),
            "action": torch.from_numpy(demo["action"][np.minimum(idxs, T - 1)]),
            "action_is_pad": torch.from_numpy(idxs >= T),
            "task": demo["task"],
        }