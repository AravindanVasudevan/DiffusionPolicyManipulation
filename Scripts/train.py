import argparse

parser = argparse.ArgumentParser(description="Fine-tune SmolVLA on the pick-and-place demos.")
parser.add_argument("--dataset", type=str, default="Dataset/pick_place_demos.hdf5", help="Path to the HDF5 dataset.")
parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Where checkpoints are saved.")
parser.add_argument("--max_iterations", type=int, default=20000, help="Number of gradient steps.")
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--val_fraction", type=float, default=0.1, help="Fraction of demos held out for validation.")
parser.add_argument("--val_every", type=int, default=1000, help="Validate (and update best/latest checkpoints) every N iterations.")
parser.add_argument("--resume", action="store_true", help="Continue from <checkpoint_dir>/latest.")
args_cli = parser.parse_args()

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from Model.policy import Policy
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
        yield from loader


def lr_lambda(it: int, warmup: int = 1000) -> float:
    """Linear warm-up, then cosine decay to 0."""

    if it < warmup:
        return (it + 1) / warmup
    progress = (it - warmup) / max(1, args_cli.max_iterations - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def validate(model, loader) -> float:

    model.eval()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = [model(b).item() for b in loader]
    model.train()
    return float(np.mean(losses))


def save_checkpoint(path, it, model, optimizer, scheduler, train_keys, val_keys, best_val):
    """Policy weights + processors (stats, tokenizer) via save_pretrained, training state alongside."""

    model.save(path)
    torch.save({"iteration": it, "optimizer": optimizer.state_dict(), "lr_scheduler": scheduler.state_dict(),
                "train_keys": train_keys, "val_keys": val_keys, "best_val": best_val},
               os.path.join(path, "train_state.pt"))


if __name__ == "__main__":

    device = "cuda"
    data_path = os.path.join(ROOT, args_cli.dataset)
    ckpt_dir = os.path.join(ROOT, args_cli.checkpoint_dir)
    latest = os.path.join(ckpt_dir, "latest")

    state = None
    if args_cli.resume:
        state = torch.load(os.path.join(latest, "train_state.pt"), weights_only=False)
        train_keys, val_keys = state["train_keys"], state["val_keys"]
        model = Policy(latest, device=device)
        print(f"[train] resuming from iteration {state['iteration']}")
    else:
        train_keys, val_keys = split_demos(data_path, args_cli.val_fraction)
        model = Policy(stats=compute_stats(data_path, train_keys), device=device)
    print(f"[train] {len(train_keys)} train demos, {len(val_keys)} val demos")

    train_loader = DataLoader(PickPlaceDataset(data_path, train_keys, model.chunk_size),
                              batch_size=args_cli.batch_size, shuffle=True, drop_last=True,
                              num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = None
    if val_keys:
        val_loader = DataLoader(PickPlaceDataset(data_path, val_keys, model.chunk_size),
                                batch_size=args_cli.batch_size, shuffle=False, num_workers=2)

    groups = model.param_groups(args_cli.lr)
    params = [p for g in groups for p in g["params"]]
    print(f"[train] trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M "
          f"(vision encoder {sum(p.numel() for p in groups[1]['params']) / 1e6:.1f}M at lr {groups[1]['lr']:.1e})")
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=1e-10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_it, best_val = 0, float("inf")
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["lr_scheduler"])
        start_it = state["iteration"]
        best_val = state.get("best_val", float("inf"))

    model.train()
    batches, running = infinite(train_loader), 0.0
    for it in range(start_it, args_cli.max_iterations):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(next(batches))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        optimizer.step()
        scheduler.step()

        running += loss.item()
        if (it + 1) % 100 == 0:
            print(f"[train] it {it + 1}/{args_cli.max_iterations}  loss {running / 100:.4f}  "
                  f"lr {scheduler.get_last_lr()[0]:.2e}", flush=True)
            running = 0.0

        if (it + 1) % args_cli.val_every == 0 or it + 1 == args_cli.max_iterations:
            msg = f"[train] it {it + 1}"
            save = lambda name: save_checkpoint(os.path.join(ckpt_dir, name), it + 1, model, optimizer, scheduler,
                                                train_keys, val_keys, best_val)
            if val_loader is not None:
                val = validate(model, val_loader)
                msg += f"  val loss {val:.4f}"
                if val < best_val:
                    best_val = val
                    save("best")
                    msg += "  -> new best, saved checkpoints/best"
            save("latest")
            print(msg, flush=True)