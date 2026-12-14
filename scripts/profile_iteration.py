"""Time training iterations (rollout vs update) for a size, device and thread count.

Usage: python scripts/profile_iteration.py --size 10 --device cuda --threads 2 --iters 5 [--cprofile]
"""
from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from djssp.config import EnvConfig, PPOConfig, TrainConfig  # noqa: E402
from djssp.ppo import Trainer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--cprofile", action="store_true")
    a = ap.parse_args()
    cfg = TrainConfig(name="profile", env=EnvConfig(n_jobs=a.size, n_machines=a.size), ppo=PPOConfig(),
                      device=a.device, rollout_threads=a.threads, log_tensorboard=False)
    tr = Trainer(cfg, run_dir=tempfile.mkdtemp())
    tr.update(tr.collect())  # warm-up (CUDA init, allocator)
    prof = cProfile.Profile() if a.cprofile else None
    t_roll = t_upd = 0.0
    if prof:
        prof.enable()
    for _ in range(a.iters):
        t0 = time.perf_counter()
        eps = tr.collect()
        t1 = time.perf_counter()
        tr.update(eps)
        t2 = time.perf_counter()
        t_roll += t1 - t0
        t_upd += t2 - t1
    if prof:
        prof.disable()
    n_steps = sum(len(e.obs) for e in eps)
    t0 = time.perf_counter()
    tr.validate()
    t_val = time.perf_counter() - t0
    print(f"{a.size}x{a.size} device={a.device} threads={a.threads}: rollout {t_roll / a.iters:.3f}s  "
          f"update {t_upd / a.iters:.3f}s  per iteration {(t_roll + t_upd) / a.iters:.3f}s  "
          f"({n_steps} transitions)  validation(100) {t_val:.2f}s")
    if prof:
        pstats.Stats(prof).sort_stats("cumulative").print_stats(25)


if __name__ == "__main__":
    main()
