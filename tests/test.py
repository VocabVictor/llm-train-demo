from __future__ import annotations

from pathlib import Path

import torch

from train_demo.config import load_cfg
from train_demo.model import TinyNet


def test_cfg_load() -> None:
    cfg = load_cfg(str(Path("configs/base.yaml")))
    assert cfg.train.epochs == 4
    assert cfg.data.cls_n == 2


def test_model_shape() -> None:
    cfg = load_cfg(str(Path("configs/base.yaml")))
    model = TinyNet(cfg)
    x = torch.randn(5, cfg.data.in_dim)
    y = model(x)
    assert y.shape == (5, cfg.data.cls_n)
