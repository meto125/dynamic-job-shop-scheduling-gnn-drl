"""Build step 7 (smoke level): PPO mechanics. The learning check is the 200-iteration run."""
import dataclasses

import numpy as np
import pytest
import torch

from djssp.config import EnvConfig, PPOConfig, TrainConfig
from djssp.features import Env
from djssp.instances import make_case, make_rng
from djssp.ppo import Trainer, episode_returns, run_episodes


def tiny_cfg(**ppo) -> TrainConfig:
    return TrainConfig(name="t", seed=3, env=EnvConfig(n_jobs=4, n_machines=4),
                       ppo=dataclasses.replace(PPOConfig(iterations=3, episodes=4), **ppo),
                       val_every=2, val_size=8, device="cpu", log_tensorboard=False)


def test_returns_undiscounted():
    assert episode_returns([1.0, -2.0, 0.5], 1.0).tolist() == [-0.5, -1.5, 0.5]


@pytest.mark.parametrize("mode", [dict(), dict(return_norm="episode", loss_reduction="episode_mean"),
                                  dict(return_norm="episode", loss_reduction="mean", adv_norm=True),
                                  dict(return_norm="none", gae=True, gae_lambda=0.95)])
def test_trainer_runs_and_old_policy_matches(tmp_path, mode):
    tr = Trainer(tiny_cfg(**mode), run_dir=tmp_path)
    tr.train(verbose_every=0)
    rows = (tmp_path / "metrics.csv").read_text().strip().splitlines()
    assert len(rows) == 4  # header + 3 iterations
    assert (tmp_path / "best.pt").exists() and (tmp_path / "last.pt").exists()
    # pi_old (rollout) and pi (update) agree before the first step: ratio == 1
    eps = tr.collect()
    stats = tr.update(eps)
    assert stats["ratio_dev_epoch0"] < 1e-4
    assert all(np.isfinite(v) for v in stats.values())


def test_episode_reward_sum_and_seeded_rollouts(tmp_path):
    tr = Trainer(tiny_cfg(), run_dir=tmp_path)
    a = tr.collect()
    b = tr.collect()  # same iteration index -> same sampling streams -> same episodes
    for ea, eb in zip(a, b):
        assert ea.act_pos == eb.act_pos and ea.makespan == eb.makespan
        assert ea.total_reward == pytest.approx(ea.lb0 - ea.makespan)


def test_lockstep_equals_one_at_a_time():
    torch.manual_seed(0)
    from djssp.model import ActorCritic
    model = ActorCritic().eval()
    cases = [make_case((12, 6, 6, k), 6, 6, dynamic=bool(k % 2)) for k in range(6)]
    rngs_a = [make_rng(1, k) for k in range(6)]
    rngs_b = [make_rng(1, k) for k in range(6)]
    together = run_episodes(model, [Env(c.instance, c.trace) for c in cases], greedy=False,
                            rngs=rngs_a, record=True)
    alone = [run_episodes(model, [Env(c.instance, c.trace)], greedy=False, rngs=[rngs_b[k]], record=True)[0]
             for k, c in enumerate(cases)]
    for x, y in zip(together, alone):
        assert x.act_pos == y.act_pos and x.makespan == y.makespan
        np.testing.assert_allclose(x.logp, y.logp, atol=1e-5)
