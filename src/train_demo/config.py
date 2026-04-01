from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class RunCfg:
    name: str
    seed: int
    out_dir: str


@dataclass(frozen=True)
class DataCfg:
    train_n: int
    val_n: int
    in_dim: int
    cls_n: int


@dataclass(frozen=True)
class ModelCfg:
    hid_dim: int


@dataclass(frozen=True)
class TrainCfg:
    epochs: int
    batch: int
    lr: float
    ckpt: str


@dataclass(frozen=True)
class AppCfg:
    run: RunCfg
    data: DataCfg
    model: ModelCfg
    train: TrainCfg


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_cfg(path: str) -> AppCfg:
    raw = _read_yaml(Path(path))
    return AppCfg(
        run=RunCfg(**raw["run"]),
        data=DataCfg(**raw["data"]),
        model=ModelCfg(**raw["model"]),
        train=TrainCfg(**raw["train"]),
    )
