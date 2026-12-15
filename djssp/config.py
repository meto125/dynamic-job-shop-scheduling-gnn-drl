"""Configuration dataclasses. Every open choice of the paper is a field here (see DECISIONS.md)."""
from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EnvConfig:
    n_jobs: int = 6
    n_machines: int = 6
    low: int = 1
    high: int = 10
    ect_from_now: bool = False          # F4
    expected_repair: float | None = None  # F3: E[R]; None -> (1 + high) / 2


@dataclass
class DynamicConfig:
    arrivals: bool = True
    breakdowns: bool = True
    breakdown_prob: float = 0.01        # B1
    repair_low: int = 1
    repair_high: int | None = None      # None -> env.high
    arrival_mean_gap: float | None = None  # A1: None -> (|M| * high) / (|J| * 2)
    horizon_factor: float = 20.0        # breakdown trace length = factor * sum of processing times


@dataclass
class ModelConfig:
    num_layers: int = 2                 # k
    hidden: int = 16
    embed: int = 16
    actor_hidden: int = 32
    critic_hidden: int = 64
    use_solved_disjunctive: bool = True  # X1 (a)
    use_mlp_a: bool = True               # X1 (b)
    single_node: str = "skip"            # N1: "skip" | "layernorm"
    d_include_self: bool = False         # G2


@dataclass
class PPOConfig:
    iterations: int = 5000
    episodes: int = 10                  # N
    epochs: int = 2                     # K
    lr: float = 2e-4
    gamma: float = 1.0
    clip: float = 0.2
    c_p: float = 1.0
    c_v: float = 0.5
    c_e: float = 0.01
    return_norm: str = "none"           # T4: "none" (literal Algorithm 1, default) | "episode" (Fig. 5 fit)
    loss_reduction: str = "sum"         # T4: "sum" (default) | "episode_mean" (Fig. 5 fit) | "mean"
    adv_norm: bool = False              # T1
    gae: bool = False                   # T1
    gae_lambda: float = 1.0


@dataclass
class TrainConfig:
    name: str = "train_6x6"
    seed: int = 0
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    val_every: int = 100                # T3
    val_size: int = 100
    val_seed: int = 9001
    device: str = "auto"                # "auto" | "cpu" | "cuda"
    rollout_threads: int = 1            # torch CPU threads per training process (1 is fastest)
    log_tensorboard: bool = True
    out_dir: str = "runs"


def _from_dict(cls, data: dict[str, Any] | None):
    data = dict(data or {})
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value = data.pop(f.name)
        ftype = hints[f.name]
        if dataclasses.is_dataclass(ftype) and isinstance(value, dict):
            value = _from_dict(ftype, value)
        kwargs[f.name] = value
    if data:
        raise KeyError(f"unknown config keys for {cls.__name__}: {sorted(data)}")
    return cls(**kwargs)


def load_train_config(path: str | Path, overrides: list[str] | None = None) -> TrainConfig:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = data
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return _from_dict(TrainConfig, data)


def to_dict(cfg) -> dict[str, Any]:
    return dataclasses.asdict(cfg)
