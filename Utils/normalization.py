import numpy as np
import h5py


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

NORM_PROPRIO_KEYS = ["joint_pos", "ee_pos"]


def compute_stats(data_path: str, demo_keys: list[str]) -> dict:
    """Normalizations values for the obs from data collected"""

    actions, proprio = [], {k: [] for k in NORM_PROPRIO_KEYS}
    cmds = []

    with h5py.File(data_path, "r") as f:
        for key in demo_keys:
            g = f[f"data/{key}"]
            actions.append(g["actions"][:])
            cmds.append(g["obs/command"][0])
            for k in NORM_PROPRIO_KEYS:
                proprio[k].append(g[f"obs/{k}"][:])

    actions = np.concatenate(actions).astype(np.float32)
    stats = {"action_min" : actions.min(0), "action_max" : actions.max(0)}
    cmds = np.stack(cmds).astype(np.float32)
    stats["cmd_mean"] = cmds.mean(0)
    stats["cmd_std"] = np.array((cmds - stats["cmd_mean"]).std(), dtype=np.float32)
    for k in NORM_PROPRIO_KEYS:
        x = np.concatenate(proprio[k]).astype(np.float32)
        stats[f"{k}_mean"] = x.mean(0)
        stats[f"{k}_std"] = x.std(0)
    return stats

def normalize_action(action: np.ndarray, stats: dict) -> np.ndarray:
    """Converts action to normalzied action"""

    r = np.maximum(stats["action_max"] - stats["action_min"], 1e-6)
    return 2.0 * (action - stats["action_min"]) / r - 1.0

def unnormalize_action(action_norm: np.ndarray, stats: dict) -> np.ndarray:
    """Converts normalized action to action"""

    r = np.maximum(stats["action_max"] - stats["action_min"], 1e-6)
    return (action_norm + 1.0) / 2.0 * r + stats["action_min"]

def normalize_proprio(obs: np.ndarray, stats: dict, key: str):
    """Converts obs to normalzied obs"""

    return (obs - stats[f"{key}_mean"]) / (stats[f"{key}_std"] + 1e-6)

def normalize_image(img_uint8):
    """(..., H, W, 3) uint8 -> (..., 3, H, W) ImageNet-normalized"""

    img = img_uint8.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return np.moveaxis(img, -1, -3)

def normalize_cmd(cmd: np.ndarray, stats:dict) -> np.ndarray:
    """Normalizing the command vector"""

    return (cmd - stats["cmd_mean"]) / (stats["cmd_std"] + 1e-6)