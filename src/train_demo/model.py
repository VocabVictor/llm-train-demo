from __future__ import annotations

import torch
from torch import nn

from train_demo.config import AppCfg


class TinyNet(nn.Module):
    def __init__(self, cfg: AppCfg) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.data.in_dim, cfg.model.hid_dim),
            nn.ReLU(),
            nn.Linear(cfg.model.hid_dim, cfg.data.cls_n),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
