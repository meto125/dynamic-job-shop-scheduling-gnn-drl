"""PPO training, Algorithm 1 of the paper (SPEC §5), with lockstep batched rollouts (decision S1).

Each iteration runs one episode per pool instance with the behaviour policy
(sampling), computes undiscounted returns and advantages A = G - V_old, then
takes K full-batch Adam steps on L_T and replaces the oldest pool instance.
Return normalization and loss reduction follow decision T4 (switchable).
"""
from __future__ import annotations

import copy
import csv
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch_geometric.utils import scatter

from .config import TrainConfig, to_dict
from .features import Env, JSSPGraph, collate
from .instances import Case, Instance, generate_instance, make_dataset, make_rng
from .model import ActorCritic


@dataclass
class Episode:
    obs: list[JSSPGraph] = field(default_factory=list)
    act_pos: list[int] = field(default_factory=list)
    logp: list[float] = field(default_factory=list)
    value: list[float] = field(default_factory=list)
    reward: list[float] = field(default_factory=list)
    makespan: int = -1
    lb0: float = 0.0
    start: np.ndarray | None = None
    end: np.ndarray | None = None

    @property
    def total_reward(self) -> float:
        return float(sum(self.reward))


@torch.no_grad()
def run_episodes(model: ActorCritic, envs: Sequence[Env], *, greedy: bool,
                 rngs: Sequence[np.random.Generator] | None = None, record: bool = False,
                 device: torch.device | str = "cpu") -> list[Episode]:
    """Run all ``envs`` to the end in lockstep, one batched forward pass per step."""
    model.eval()
    eps = [Episode() for _ in envs]
    obs = [env.reset() for env in envs]
    for e, env in zip(eps, envs):
        e.lb0 = env.lb0
    active = [i for i, o in enumerate(obs) if o is not None]
    while active:
        batch = collate([obs[i] for i in active]).to(device)
        out = model(batch)
        counts = torch.bincount(out.action_batch, minlength=len(active)).tolist()
        logps = out.log_probs.cpu().split(counts)
        values = out.value.cpu().tolist()
        still = []
        for k, i in enumerate(active):
            lp = logps[k]
            if greedy:
                pos = int(torch.argmax(lp))
            else:
                p = lp.double().exp().numpy()
                c = np.cumsum(p)
                pos = min(int(np.searchsorted(c, rngs[i].random() * c[-1], side="right")), len(p) - 1)
            op = int(obs[i].action_op[pos])
            if record:
                eps[i].obs.append(obs[i])
                eps[i].act_pos.append(pos)
                eps[i].logp.append(float(lp[pos]))
                eps[i].value.append(values[k])
            nxt, r, done = envs[i].step(op)
            eps[i].reward.append(r)
            obs[i] = nxt
            if not done:
                still.append(i)
        active = still
    for e, env in zip(eps, envs):
        e.makespan = env.sim.makespan
        e.start, e.end = env.sim.schedule()
    return eps


def evaluate_greedy(model: ActorCritic, cases: Sequence[Case], *, env_kw: dict | None = None,
                    batch_size: int = 100, device="cpu") -> list[Episode]:
    out: list[Episode] = []
    for k in range(0, len(cases), batch_size):
        chunk = cases[k:k + batch_size]
        envs = [Env(c.instance, c.trace, **(env_kw or {})) for c in chunk]
        out.extend(run_episodes(model, envs, greedy=True, device=device))
    return out


def episode_returns(rewards: Sequence[float], gamma: float) -> np.ndarray:
    G = np.zeros(len(rewards))
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        G[t] = acc
    return G


class Trainer:
    def __init__(self, cfg: TrainConfig, run_dir: str | Path | None = None):
        self.cfg = cfg
        p = cfg.ppo
        if p.gae and p.return_norm != "none":
            raise ValueError("GAE is only supported with ppo.return_norm = none")
        torch.manual_seed(cfg.seed)
        torch.set_num_threads(cfg.rollout_threads)
        if cfg.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(cfg.device)
        self.model = ActorCritic(cfg.model).to(self.device)
        self.rollout_model = self.model if self.device.type == "cpu" else copy.deepcopy(self.model).cpu()
        self.opt = torch.optim.Adam(self.model.parameters(), lr=p.lr)
        e = cfg.env
        self.env_kw = dict(high=e.high, ect_from_now=e.ect_from_now, expected_repair=e.expected_repair)
        self._pool_counter = 0
        self.pool: deque[Instance] = deque(self._new_instance() for _ in range(p.episodes))
        self.val_cases = make_dataset(cfg.val_seed, e.n_jobs, e.n_machines, cfg.val_size, low=e.low, high=e.high)
        self.iteration = 0
        self.best_val = float("inf")
        self.run_dir = Path(run_dir) if run_dir is not None else Path(cfg.out_dir) / cfg.name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._csv_path = self.run_dir / "metrics.csv"
        self._tb = None
        if cfg.log_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._tb = SummaryWriter(str(self.run_dir / "tb"))
            except Exception:  # tensorboard is optional (decision L1)
                self._tb = None

    # ------------------------------------------------------------- pieces

    def _new_instance(self) -> Instance:
        e = self.cfg.env
        inst = generate_instance(e.n_jobs, e.n_machines, make_rng(self.cfg.seed, 1, self._pool_counter),
                                 e.low, e.high, name=f"pool{self._pool_counter}")
        self._pool_counter += 1
        return inst

    def collect(self) -> list[Episode]:
        envs = [Env(inst, None, **self.env_kw) for inst in self.pool]
        rngs = [make_rng(self.cfg.seed, 2, self.iteration, n) for n in range(len(envs))]
        return run_episodes(self.rollout_model, envs, greedy=False, rngs=rngs, record=True)

    def _targets(self, episodes: list[Episode]) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.cfg.ppo
        rets, advs = [], []
        for ep in episodes:
            G = episode_returns(ep.reward, p.gamma)
            V = np.asarray(ep.value)
            if p.return_norm == "episode":
                std = G.std(ddof=1) if len(G) > 1 else 0.0
                G = (G - G.mean()) / (std + 1e-5)
            elif p.return_norm != "none":
                raise ValueError(f"unknown return_norm {p.return_norm}")
            if p.gae:
                r = np.asarray(ep.reward)
                v_next = np.append(V[1:], 0.0)
                delta = r + p.gamma * v_next - V
                A = episode_returns(delta, p.gamma * p.gae_lambda)
                G = A + V
            else:
                A = G - V
            rets.append(G)
            advs.append(A)
        G = torch.tensor(np.concatenate(rets), dtype=torch.float32)
        A = torch.tensor(np.concatenate(advs), dtype=torch.float32)
        if p.adv_norm:
            A = (A - A.mean()) / (A.std() + 1e-8)
        return G, A

    def update(self, episodes: list[Episode]) -> dict[str, float]:
        p = self.cfg.ppo
        dev = self.device
        self.model.train()
        obs = [o for ep in episodes for o in ep.obs]
        ep_id = torch.tensor([n for n, ep in enumerate(episodes) for _ in ep.obs], device=dev)
        n_eps = len(episodes)
        batch = collate(obs).to(dev)
        counts = torch.bincount(batch.action_index_batch, minlength=len(obs))
        offsets = torch.cumsum(counts, 0) - counts
        chosen = offsets + torch.tensor([a for ep in episodes for a in ep.act_pos], device=dev)
        old_logp = torch.tensor([lp for ep in episodes for lp in ep.logp], device=dev)
        G, A = self._targets(episodes)
        G, A = G.to(dev), A.to(dev)

        def reduce(x: torch.Tensor) -> torch.Tensor:
            if p.loss_reduction == "sum":
                return x.sum()
            if p.loss_reduction == "episode_mean":
                return scatter(x, ep_id, dim=0, dim_size=n_eps, reduce="mean").sum()
            if p.loss_reduction == "mean":
                return x.mean()
            raise ValueError(f"unknown loss_reduction {p.loss_reduction}")

        stats: dict[str, float] = {}
        for epoch in range(p.epochs):
            out = self.model(batch)
            new_logp = out.log_probs[chosen]
            ratio = torch.exp(new_logp - old_logp)
            surr = torch.min(ratio * A, torch.clamp(ratio, 1 - p.clip, 1 + p.clip) * A)
            l_clip = reduce(surr)
            l_v = reduce((out.value - G) ** 2)
            l_e = reduce(out.entropy)
            objective = p.c_p * l_clip - p.c_v * l_v + p.c_e * l_e
            loss = -objective
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            if epoch == 0:
                stats["ratio_dev_epoch0"] = float((ratio.detach() - 1).abs().max())
            stats.update(
                loss=float(loss.detach()),
                policy_loss=float(-p.c_p * l_clip.detach()),
                value_loss=float(p.c_v * l_v.detach()),
                entropy_loss=float(-l_e.detach()),
                entropy=float(out.entropy.detach().mean()),
                approx_kl=float((old_logp - new_logp.detach()).mean()),
                clip_frac=float(((ratio.detach() - 1).abs() > p.clip).float().mean()),
            )
        if self.rollout_model is not self.model:
            self.rollout_model.load_state_dict({k: v.cpu() for k, v in self.model.state_dict().items()})
        return stats

    def validate(self) -> float:
        eps = evaluate_greedy(self.rollout_model, self.val_cases, env_kw=self.env_kw)
        return float(np.mean([e.makespan for e in eps]))

    def save(self, name: str, val: float | None = None) -> None:
        torch.save({"model": self.model.state_dict(), "cfg": to_dict(self.cfg),
                    "iteration": self.iteration, "val_makespan": val}, self.run_dir / name)

    # --------------------------------------------------------------- loop

    def _log(self, row: dict) -> None:
        new = not self._csv_path.exists()
        with open(self._csv_path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        if self._tb is not None:
            for k, v in row.items():
                if k != "iteration" and v != "" and v is not None:
                    self._tb.add_scalar(k, float(v), row["iteration"])

    def train(self, iterations: int | None = None, verbose_every: int = 10) -> None:
        total = iterations if iterations is not None else self.cfg.ppo.iterations
        t_start = time.perf_counter()
        if self.iteration == 0:
            v0 = self.validate()
            print(f"[{self.cfg.name}] iter 0  val makespan {v0:.2f}", flush=True)
            self._log_val_only(0, v0)
        while self.iteration < total:
            t0 = time.perf_counter()
            episodes = self.collect()
            t_roll = time.perf_counter() - t0
            stats = self.update(episodes)
            self.iteration += 1
            self.pool.popleft()
            self.pool.append(self._new_instance())
            t_iter = time.perf_counter() - t0
            val, t_val = "", ""
            if self.iteration % self.cfg.val_every == 0 or self.iteration == total:
                t1 = time.perf_counter()
                val = self.validate()
                t_val = time.perf_counter() - t1
                if val < self.best_val:
                    self.best_val = val
                    self.save("best.pt", val)
                self.save("last.pt", val)
            row = dict(iteration=self.iteration,
                       mean_reward=float(np.mean([e.total_reward for e in episodes])),
                       mean_makespan=float(np.mean([e.makespan for e in episodes])),
                       **stats,
                       rollout_time=t_roll, iter_time=t_iter,
                       elapsed=time.perf_counter() - t_start, val_makespan=val, val_time=t_val)
            self._log(row)
            if verbose_every and (self.iteration % verbose_every == 0 or val != ""):
                vs = f"  val {val:.2f} (best {self.best_val:.2f})" if val != "" else ""
                print(f"[{self.cfg.name}] iter {self.iteration}  makespan {row['mean_makespan']:.1f}  "
                      f"reward {row['mean_reward']:.1f}  loss {row['loss']:.3f}  ent {row['entropy']:.3f}  "
                      f"{row['iter_time']:.2f}s/it{vs}", flush=True)
        if self._tb is not None:
            self._tb.flush()

    def _log_val_only(self, iteration: int, val: float) -> None:
        path = self.run_dir / "val0.txt"
        path.write_text(f"{iteration},{val}\n", encoding="utf-8")
