from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler

from train_demo.config import AppCfg


@dataclass(frozen=True)
class Batchers:
    train: DataLoader
    val: DataLoader


def _make_split(size: int, in_dim: int, cls_n: int, seed: int) -> TensorDataset:
    gen = torch.Generator().manual_seed(seed)
    feats = torch.randn(size, in_dim, generator=gen)
    weights = torch.randn(in_dim, cls_n, generator=gen)
    logits = feats @ weights
    target = logits.argmax(dim=1)
    return TensorDataset(feats, target)


def make_loaders(cfg: AppCfg, is_dist: bool, rank: int, world: int) -> Batchers:
    train_set = _make_split(
        size=cfg.data.train_n,
        in_dim=cfg.data.in_dim,
        cls_n=cfg.data.cls_n,
        seed=cfg.run.seed,
    )
    val_set = _make_split(
        size=cfg.data.val_n,
        in_dim=cfg.data.in_dim,
        cls_n=cfg.data.cls_n,
        seed=cfg.run.seed + 1,
    )

    train_sampler = None
    val_sampler = None
    if is_dist:
        train_sampler = DistributedSampler(
            train_set,
            num_replicas=world,
            rank=rank,
            shuffle=True,
        )
        val_sampler = DistributedSampler(
            val_set,
            num_replicas=world,
            rank=rank,
            shuffle=False,
        )

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.train.batch,
        shuffle=train_sampler is None,
        sampler=train_sampler,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.train.batch,
        shuffle=False,
        sampler=val_sampler,
    )
    return Batchers(train=train_loader, val=val_loader)
