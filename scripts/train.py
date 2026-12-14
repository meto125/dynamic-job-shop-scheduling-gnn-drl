"""Train a model: python scripts/train.py --config configs/train_6x6.yaml [--iterations N] [--set key=value ...]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from djssp.config import load_train_config, to_dict  # noqa: E402
from djssp.ppo import Trainer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="overrides such as ppo.return_norm=none")
    args = ap.parse_args()
    overrides = list(args.set)
    if args.name:
        overrides.append(f"name={args.name}")
    if args.iterations is not None:
        overrides.append(f"ppo.iterations={args.iterations}")
    cfg = load_train_config(args.config, overrides)
    trainer = Trainer(cfg)
    (trainer.run_dir / "config.yaml").write_text(yaml.safe_dump(to_dict(cfg), sort_keys=False), encoding="utf-8")
    print(f"run dir: {trainer.run_dir}  device: {trainer.device}", flush=True)
    trainer.train()
    print(f"done. best validation makespan {trainer.best_val:.2f}", flush=True)


if __name__ == "__main__":
    main()
