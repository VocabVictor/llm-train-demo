from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import SGD

from train_demo.config import AppCfg, load_cfg
from train_demo.data import make_loaders
from train_demo.model import TinyNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal DDP-friendly trainer")
    parser.add_argument("--cfg", required=True, help="Path to yaml config")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dist_info() -> tuple[bool, int, int]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    is_dist = world > 1
    if is_dist and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    return is_dist, rank, world


def setup_log(out_dir: Path, rank: int) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"train_demo.rank{rank}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    if rank == 0:
        file_handler = logging.FileHandler(out_dir / "train.log", encoding="utf-8")
        file_handler.setFormatter(fmt)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
    else:
        logger.addHandler(logging.NullHandler())
    return logger


def run_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    opt: SGD,
    train: bool,
    device: torch.device,
) -> dict[str, float]:
    total_loss = 0.0
    total_acc = 0.0
    total_n = 0
    loss_fn = torch.nn.CrossEntropyLoss()

    model.train(train)
    for feats, target in loader:
        feats = feats.to(device)
        target = target.to(device)
        if train:
            opt.zero_grad(set_to_none=True)
        logits = model(feats)
        loss = loss_fn(logits, target)
        if train:
            loss.backward()
            opt.step()

        pred = logits.argmax(dim=1)
        batch_n = target.numel()
        total_n += batch_n
        total_loss += loss.item() * batch_n
        total_acc += (pred == target).float().sum().item()

    return {
        "loss": total_loss / max(total_n, 1),
        "acc": total_acc / max(total_n, 1),
    }


def save_out(cfg: AppCfg, out_dir: Path, model: torch.nn.Module, rows: list[dict[str, Any]]) -> None:
    model_ref = model.module if isinstance(model, DDP) else model
    torch.save(model_ref.state_dict(), out_dir / cfg.train.ckpt)
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)


def main() -> None:
    args = parse_args()
    cfg = load_cfg(args.cfg)
    set_seed(cfg.run.seed)
    is_dist, rank, world = dist_info()

    out_dir = Path(cfg.run.out_dir)
    logger = setup_log(out_dir, rank)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if torch.cuda.is_available() and "LOCAL_RANK" in os.environ else torch.device("cpu")

    model = TinyNet(cfg).to(device)
    if is_dist:
        if device.type == "cuda":
            model = DDP(model, device_ids=[device.index])
        else:
            model = DDP(model)

    loads = make_loaders(cfg, is_dist=is_dist, rank=rank, world=world)
    opt = SGD(model.parameters(), lr=cfg.train.lr)

    rows: list[dict[str, Any]] = []
    if rank == 0:
        logger.info("run=%s world=%s out=%s", cfg.run.name, world, out_dir)

    for epoch in range(1, cfg.train.epochs + 1):
        train_metrics = run_epoch(model, loads.train, opt, train=True, device=device)
        val_metrics = run_epoch(model, loads.val, opt, train=False, device=device)
        row = {
            "epoch": epoch,
            "train_loss": round(train_metrics["loss"], 4),
            "train_acc": round(train_metrics["acc"], 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_acc": round(val_metrics["acc"], 4),
        }
        rows.append(row)
        if rank == 0:
            logger.info("epoch=%s train_acc=%.3f val_acc=%.3f", epoch, row["train_acc"], row["val_acc"])

    if rank == 0:
        save_out(cfg, out_dir, model, rows)
        logger.info("saved metrics and checkpoint")

    if is_dist:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
