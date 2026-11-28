import argparse

parser = argparse.ArgumentParser(description="Train the language-conditioned diffusion policy.")
parser.add_argument("--dataset", type=str, default="Dataset/pick_place_demos.hdf5", help="Path to the HDF5 dataset.")
parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Where checkpoints are saved.")
parser.add_argument("--max_iterations", type=int, default=30000, help="Number of gradient steps.")
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--val_fraction", type=float, default=0.1, help="Fraction of demos held out for validation.")
parser.add_argument("--save_every", type=int, default=1000)
parser.add_argument("--resume", action="store_true", help="Continue from checkpoints/latest.pt.")
args_cli = parser.parse_args()

import copy
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from Model.policy import DiffusionPolicy
from Utils.load_dataset import PickPlaceDataset
from Utils.normalization import compute_stats


def split_demos(path: str, val_fraction: float) -> tuple[list[str], list[str]]:
    """Split whole demos (not timesteps) into train / val."""

    with h5py.File(path, "r") as f:
        keys = sorted(f["data"].keys())
    np.random.default_rng().shuffle(keys)
    n_val = max(1, int(len(keys) * val_fraction)) if len(keys) > 1 else 0
    return keys[n_val:], keys[:n_val]


def infinite(loader):
    """Yield batches forever, so training counts iterations, not epochs."""

    while True:
        for batch in loader:
            yield batch


def lr_lambda(it: int, warmup: int = 500) -> float:
    """Linear warm-up, then cosine decay to 0."""

    if it < warmup:
        return (it + 1) / warmup
    progress = (it - warmup) / max(1, args_cli.max_iterations - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float = 0.999):

    for p_ema, p in zip(ema.parameters(), model.parameters()):
        p_ema.lerp_(p, 1.0 - decay)


@torch.no_grad()
def validate(model, loader, device) -> float:
    
    model.eval()
    losses = [model({k: v.to(device) for k, v in b.items()}).item() for b in loader]
    model.train()
    return float(np.mean(losses))


def save_checkpoint(path, it, model, ema, optimizer, scheduler, stats, train_keys, val_keys):
    torch.save({
        "iteration": it,
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": scheduler.state_dict(),
        "stats": {k: torch.from_numpy(v) for k, v in stats.items()},   # tensors → loads with weights_only=True
        "train_keys": train_keys,
        "val_keys": val_keys,
    }, path)


if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_path = os.path.join(ROOT, args_cli.dataset)
    ckpt_dir = os.path.join(ROOT, args_cli.checkpoint_dir)
    os.makedirs(ckpt_dir, exist_ok=True)
    latest_path = os.path.join(ckpt_dir, "latest.pt")

    ckpt = torch.load(latest_path, map_location=device) if args_cli.resume else None
    if ckpt is not None:
        train_keys, val_keys = ckpt["train_keys"], ckpt["val_keys"]
        stats = {k: v.numpy() for k, v in ckpt["stats"].items()}
        print(f"[train] resuming from iteration {ckpt['iteration']}")
    else:
        train_keys, val_keys = split_demos(data_path, args_cli.val_fraction)
        stats = compute_stats(data_path, train_keys)
    print(f"[train] {len(train_keys)} train demos, {len(val_keys)} val demos")

    train_ds = PickPlaceDataset(data_path, train_keys, stats)
    train_loader = DataLoader(train_ds, batch_size=args_cli.batch_size, shuffle=True, drop_last=True,
                              num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = None
    if val_keys:
        val_ds = PickPlaceDataset(data_path, val_keys, stats)
        val_loader = DataLoader(val_ds, batch_size=args_cli.batch_size, shuffle=False, num_workers=2)

    model = DiffusionPolicy().to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args_cli.lr, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_it = 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["lr_scheduler"])
        start_it = ckpt["iteration"]

    model.train()
    batches = infinite(train_loader)
    running = 0.0
    for it in range(start_it, args_cli.max_iterations):
        batch = {k: v.to(device, non_blocking=True) for k, v in next(batches).items()}

        loss = model(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        update_ema(ema, model)

        running += loss.item()
        if (it + 1) % 100 == 0:
            print(f"[train] it {it + 1}/{args_cli.max_iterations}  loss {running / 100:.4f}  "
                  f"lr {scheduler.get_last_lr()[0]:.2e}", flush=True)
            running = 0.0

        if (it + 1) % args_cli.save_every == 0 or it + 1 == args_cli.max_iterations:
            msg = f"[train] saved it {it + 1}"
            if val_loader is not None:
                msg += f"  val loss (ema) {validate(ema, val_loader, device):.4f}"
            save_checkpoint(os.path.join(ckpt_dir, f"step_{it + 1:06d}.pt"), it + 1,
                            model, ema, optimizer, scheduler, stats, train_keys, val_keys)
            save_checkpoint(latest_path, it + 1, model, ema, optimizer, scheduler, stats, train_keys, val_keys)
            print(msg, flush=True)