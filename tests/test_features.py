"""Build step 5: graph, node features, reward, information rules."""
import numpy as np
import pytest

from djssp.baselines.pdr import make_rule
from djssp.baselines.random import make_random
from djssp.features import Env, GraphBuilder
from djssp.instances import EventTrace, Instance, make_case, make_rng
from djssp.sim import Simulator


def toy() -> Instance:
    # ops: 0 = O11 (M0, 3), 1 = O12 (M1, 2), 2 = O21 (M1, 4), 3 = O22 (M0, 1); high = 10, T = 20
    return Instance(machines=[[0, 1], [1, 0]], durations=[[3, 2], [4, 1]], name="toy", high=10)


def edges(g, role):
    ei = getattr(g, f"edge_index_{role}")
    return sorted(map(tuple, ei.T.tolist()))


def feats(g):
    return g.x.round(6)


def test_toy_static_three_decision_points():
    env = Env(toy())
    g = env.reset()
    # decision point 1, t = 0
    np.testing.assert_allclose(feats(g), [
        [-1, 0.3, 1.0, 0.6, 0.15],
        [-1, 0.2, 0.5, 0.4, 0.25],
        [-1, 0.4, 1.0, 0.8, 0.20],
        [-1, 0.1, 0.5, 0.2, 0.25],
    ], atol=1e-6)
    assert edges(g, "pc") == [(0, 1), (2, 3)]
    assert edges(g, "sc") == [(1, 0), (3, 2)]
    assert edges(g, "pd") == [] and edges(g, "sd") == []
    assert g.mgroup.tolist() == [0, 1, 1, 0] and g.unsched.tolist() == [True] * 4
    assert sorted(g.action_op.tolist()) == [0, 2] and g.action_index.tolist() == g.action_op.tolist()
    assert g.t[0] == 0.0 and env.lb == 5.0

    g, r, done = env.step(0)        # O11 at t = 0
    assert r == 0.0 and not done
    assert g.x[:, 0].tolist() == [0, -1, -1, -1]
    assert g.unsched.tolist() == [False, True, True, True]
    assert g.action_op.tolist() == [2]

    g, r, done = env.step(2)        # O21 at t = 0; next decision point is t = 4
    # decision point 2 of the check, t = 4
    assert r == 0.0 and env.sim.now == 4
    np.testing.assert_allclose(feats(g), [
        [1, 0.3, 1.0, 0.6, 0.15],
        [-1, 0.2, 0.5, 0.4, 0.25],   # F4: ECT = pred end 3 + 2 = 5, not now + 2
        [1, 0.4, 1.0, 0.8, 0.20],
        [-1, 0.1, 0.5, 0.2, 0.25],
    ], atol=1e-6)
    assert g.t[0] == pytest.approx(0.2)
    assert sorted(g.action_op.tolist()) == [1, 3]
    assert edges(g, "pd") == [] and edges(g, "sd") == []

    g, r, done = env.step(1)        # O12 at t = 4 on M1, after O21
    # decision point 3 of the check, t = 4
    assert r == -1.0 and env.lb == 6.0
    np.testing.assert_allclose(g.x[:, 4], [0.15, 0.30, 0.20, 0.25], atol=1e-6)
    assert edges(g, "pd") == [(2, 1)]   # O21 started immediately before O12 on M1
    assert edges(g, "sd") == [(1, 2)]
    assert g.action_op.tolist() == [3]

    g, r, done = env.step(3)
    assert done and g is None and r == 0.0
    assert env.sim.makespan == 6


def test_reward_sum_equals_c0_minus_cmax_static():
    rng = make_rng(3)
    for k in range(50):
        case = make_case((4, 6, 6, k), 6, 6)
        env = Env(case.instance, case.trace)
        env.reset()
        c0 = env.lb0
        assert c0 == case.instance.durations.sum(axis=1).max()
        total = 0.0
        done = False
        while not done:
            legal = env.sim.legal_actions()
            _, r, done = env.step(int(legal[rng.integers(len(legal))]))
            total += r
        assert total == pytest.approx(c0 - env.sim.makespan)


def test_dynamic_unarrived_jobs_absent_and_repair_estimate():
    inst = toy()
    trace = EventTrace(arrivals=[0, 2], bd_start=[[1], []], bd_dur=[[2], []])
    env = Env(inst, trace)
    g = env.reset()
    assert g.num_nodes == 2 and g.action_op.tolist() == [0]
    assert g.x.shape == (2, 5)
    g, _, _ = env.step(0)
    # t = 2: J2 has arrived, machine 0 down since t = 1 with O11 on it
    assert env.sim.now == 2 and g.num_nodes == 4
    # F3: ECT(O11) = 0 + 3 + 1 (downtime so far) + max(5.5 - 1, 1) = 8.5
    x = g.x
    assert x[0, 1] == pytest.approx(0.4)            # p + downtime so far = 4
    assert x[0, 3] == pytest.approx(4 / 6)          # 4 / (4 + 2)
    np.testing.assert_allclose(x[:, 4] * 20, [8.5, 10.5, 6.0, 7.0], atol=1e-5)
    assert env.lb == pytest.approx(10.5)


def _perturb_after(trace: EventTrace, t_star: int, extra: int = 7) -> EventTrace:
    """Lengthen every repair ongoing at t_star and change every later breakdown."""
    starts, durs = [], []
    for s, d in zip(trace.bd_start, trace.bd_dur):
        s, d = s.copy(), d.copy()
        prev_end = -1
        for k in range(len(s)):
            if s[k] <= t_star < s[k] + d[k]:
                d[k] += extra
                prev_end = s[k] + d[k]
            elif s[k] > t_star:
                s[k] = max(s[k] + extra, prev_end)
                d[k] = d[k] % 10 + 1
                prev_end = s[k] + d[k]
        starts.append(s)
        durs.append(d)
    return EventTrace(trace.arrivals.copy(), starts, durs)


def _observations(case_inst, trace, upto=None):
    env = Env(case_inst, trace)
    g = env.reset()
    fifo = make_rule("FIFO")
    out = []
    done = False
    while not done and (upto is None or env.sim.now <= upto):
        down_busy = bool((env.sim.m_down & (env.sim.m_job >= 0)).any())
        out.append((env.sim.now, g, down_busy))
        g, _, done = env.step(fifo(env.sim, env.sim.legal_actions()))
    return out


def test_repair_durations_never_leak_into_observations():
    found = 0
    for k in range(200):
        case = make_case((8, 6, 6, k), 6, 6, dynamic=True, dyn_kwargs=dict(breakdown_prob=0.1))
        obs_a = _observations(case.instance, case.trace)
        hits = [(t, g) for t, g, down_busy in obs_a if down_busy]
        if not hits:
            continue
        t_star = hits[len(hits) // 2][0]
        trace_b = _perturb_after(case.trace, t_star)
        obs_b = _observations(case.instance, trace_b, upto=t_star)
        a_upto = [(t, g) for t, g, _ in obs_a if t <= t_star]
        assert len(a_upto) == len(obs_b)
        for (ta, ga), (tb, gb, _) in zip(a_upto, obs_b):
            assert ta == tb
            for key in ("x", "edge_index_pc", "edge_index_sc", "edge_index_pd", "edge_index_sd",
                        "mgroup", "unsched", "action_index", "action_op", "t"):
                assert np.array_equal(getattr(ga, key), getattr(gb, key)), (k, ta, key)
        found += 1
        if found >= 10:
            break
    assert found >= 10


def test_lower_bound_is_max_ect_and_features_finite():
    rng = make_rng(9)
    for k in range(20):
        case = make_case((10, 8, 8, k), 8, 8, dynamic=True, dyn_kwargs=dict(breakdown_prob=0.05))
        env = Env(case.instance, case.trace)
        g = env.reset()
        pick = make_random(rng)
        done = False
        while not done:
            assert np.isfinite(g.x).all()
            assert env.lb == pytest.approx(float(g.x[:, 4].max()) * env.builder.T, rel=1e-5)
            g, _, done = env.step(pick(env.sim, env.sim.legal_actions()))


def test_ect_from_now_flag():
    inst = toy()
    sim = Simulator(inst)
    sim.step(0)
    sim.step(2)   # now t = 4
    gb = GraphBuilder(sim, ect_from_now=True)
    ect, _ = gb.ect_and_ptime(sim)
    assert ect[0, 1] == 6.0 and ect[1, 1] == 5.0   # max(now=4, pred ECT) + p
    ect0, _ = GraphBuilder(sim).ect_and_ptime(sim)
    assert ect0[0, 1] == 5.0
