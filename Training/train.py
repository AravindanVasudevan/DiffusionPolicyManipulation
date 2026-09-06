import argparse
import copy
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler as DS

from Dataset.dataset import PickPlaceDataset
from Model.policy import DiffusionPolicy

EMA_DECAY = 0.995

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
# repo-root checkpoints/ -- the same directory evaluate.py loads from
CKPT_DIR = os.path.join(REPO_DIR, "checkpoints")


def find_latest_checkpoint(ckpt_dir):
    """Highest-numbered checkpoint_<epoch>.pt in ckpt_dir, as (path, epoch); (None, -1) if none."""
    best_epoch, best_path = -1, None
    for path in glob.glob(os.path.join(ckpt_dir, "checkpoint_*.pt")):
        m = re.fullmatch(r"checkpoint_(\d+)\.pt", os.path.basename(path))
        if m and int(m.group(1)) > best_epoch:
            best_epoch, best_path = int(m.group(1)), path
    return best_path, best_epoch


def load_checkpoint(path, device):
    """torch.load a training checkpoint, tolerating numpy>=2 pickles on a numpy 1.x runtime."""
    if not hasattr(np, "_core"):
        sys.modules.setdefault("numpy._core", np.core)
        sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    return torch.load(path, map_location=device, weights_only=False)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--num_epochs", type=int, default=500, help="Epochs to run")
    parser.add_argument("--no_resume", action="store_true", help="Ignore existing checkpoints/ and start from epoch 0.")
    args = parser.parse_args()

    ddp = "LOCAL_RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = dist.get_rank()
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        local_rank, rank = 0, 0
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if rank == 0:
        os.makedirs(CKPT_DIR, exist_ok=True)

    dataset_path = os.path.join(os.path.dirname(SCRIPT_DIR), "Dataset", "pick_place_demos.hdf5")
    dataset = PickPlaceDataset(dataset_path, obs_horizon=2, action_horizon=8)
    sampler = DS(dataset, shuffle=True) if ddp else None
    loader = DataLoader(
        dataset,
        batch_size=32,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=2,
        pin_memory=(device != "cpu"),
        persistent_workers=True,
    )

    model = DiffusionPolicy(action_dim=8, obs_horizon=2, action_horizon=8).to(device)
    ema_model = copy.deepcopy(model)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    action_min, action_max = dataset.action_min, dataset.action_max

    start_epoch = 0
    resume_ckpt = None
    if not args.no_resume:
        ckpt_path, ckpt_epoch = find_latest_checkpoint(CKPT_DIR)
        if ckpt_path is not None:
            resume_ckpt = load_checkpoint(ckpt_path, device)

            model.load_state_dict(resume_ckpt.get("core", resume_ckpt["model"]))
            ema_model.load_state_dict(resume_ckpt["model"])
            start_epoch = int(resume_ckpt.get("epoch", ckpt_epoch)) + 1

            if "action_min" in resume_ckpt:
                action_min, action_max = resume_ckpt["action_min"], resume_ckpt["action_max"]
                if not (np.allclose(action_min, dataset.action_min)
                        and np.allclose(action_max, dataset.action_max)) and rank == 0:
                    print("[warn] the current dataset's action range differs from the resumed "
                          "checkpoint's; keeping the checkpoint's range so the model stays calibrated.")
            if rank == 0:
                print(f"[resume] {os.path.basename(ckpt_path)} -- trained through epoch "
                      f"{start_epoch - 1}; now running epochs {start_epoch}-{start_epoch + args.num_epochs - 1}")

    if rank == 0 and resume_ckpt is None:
        print(f"[fresh] running epochs 0-{args.num_epochs - 1}")

    end_epoch = start_epoch + args.num_epochs

    if ddp:
        model = DDP(model, device_ids=[local_rank])
    core = model.module if ddp else model

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-6)
    if resume_ckpt is not None and "optimizer" in resume_ckpt:
        optimizer.load_state_dict(resume_ckpt["optimizer"])

    def save(epoch):
        torch.save({
            "epoch": epoch,
            "model": ema_model.state_dict(),
            "core": core.state_dict(),
            "optimizer": optimizer.state_dict(),
            "action_min": action_min,
            "action_max": action_max,
        }, os.path.join(CKPT_DIR, f"checkpoint_{epoch}.pt"))

    for epoch in range(start_epoch, end_epoch):
        if ddp:
            sampler.set_epoch(epoch)
        epoch_loss = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                for ema_p, p in zip(ema_model.parameters(), core.parameters()):
                    ema_p.mul_(EMA_DECAY).add_(p, alpha=1 - EMA_DECAY)

            epoch_loss += loss.item()

        if rank == 0:
            print(f"epoch {epoch}: loss={epoch_loss / len(loader):.5f}")

            if epoch % 50 == 0 or epoch == end_epoch - 1:
                save(epoch)

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":

    main()