"""Build step 6: model shapes, batching, size-agnosticism, masked softmax."""
import dataclasses

import pytest
import torch

from djssp.config import ModelConfig
from djssp.features import Env
from djssp.instances import Instance, make_case, make_rng
from djssp.model import ActorCritic
from djssp.features import collate


def graphs_for(J, M, n, seed=0, steps=3, dynamic=False):
    rng = make_rng(seed)
    out = []
    for k in range(n):
        case = make_case((seed, J, M, k), J, M, dynamic=dynamic)
        env = Env(case.instance, case.trace)
        g = env.reset()
        for _ in range(int(rng.integers(0, steps + 1))):
            legal = env.sim.legal_actions()
            g2, _, done = env.step(int(legal[0]))
            if done:
                break
            g = g2
        out.append(g)
    return out


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return ActorCritic(ModelConfig()).eval()


def test_shapes_single_graph(model):
    g = graphs_for(6, 6, 1)[0]
    out = model(g)
    A = g.action_index.size
    assert out.logits.shape == (A,) and out.log_probs.shape == (A,)
    assert out.value.shape == (1,) and out.entropy.shape == (1,)
    assert torch.exp(out.log_probs).sum().item() == pytest.approx(1.0, abs=1e-6)


def test_batched_graphs_of_different_sizes(model):
    gs = graphs_for(4, 4, 2) + graphs_for(6, 6, 2, seed=1) + graphs_for(12, 12, 2, seed=2)
    out = model(collate(gs))
    assert out.value.shape == (6,) and out.entropy.shape == (6,)
    sums = torch.zeros(6).index_add_(0, out.action_batch, out.log_probs.exp())
    torch.testing.assert_close(sums, torch.ones(6))
    # per-graph batch norm: a graph's outputs do not depend on its batch companions (N1)
    offset = 0
    for k, g in enumerate(gs):
        single = model(g)
        A = g.action_index.size
        torch.testing.assert_close(out.log_probs[offset:offset + A], single.log_probs, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out.value[k:k + 1], single.value, atol=1e-5, rtol=1e-5)
        offset += A


def test_size_agnostic_same_weights(model):
    for J in (4, 8, 12, 20):
        out = model(collate(graphs_for(J, J if J <= 12 else 10, 3, seed=J)))
        assert torch.isfinite(out.value).all() and torch.isfinite(out.log_probs).all()


def test_only_valid_actions_get_probability(model):
    g = graphs_for(10, 10, 1, seed=5, steps=6)[0]
    out = model(g)
    # the policy is defined over the candidate actions only: one probability per legal operation
    legal = set(g.action_op.tolist())
    assert len(legal) == out.log_probs.numel() < g.num_nodes
    assert torch.exp(out.log_probs).sum().item() == pytest.approx(1.0, abs=1e-6)


def test_dynamic_graphs(model):
    out = model(collate(graphs_for(8, 8, 4, seed=3, steps=10, dynamic=True)))
    assert torch.isfinite(out.value).all()


@pytest.mark.parametrize("variant", [dict(use_solved_disjunctive=False), dict(use_mlp_a=False),
                                     dict(single_node="layernorm"), dict(d_include_self=True)])
def test_variants_run(variant):
    m = ActorCritic(dataclasses.replace(ModelConfig(), **variant)).eval()
    out = m(collate(graphs_for(6, 6, 3)))
    assert torch.isfinite(out.log_probs).all()


def test_single_node_graph_does_not_crash(model):
    inst = Instance(machines=[[0]], durations=[[5]], high=10)
    env = Env(inst)
    g = env.reset()
    assert g.num_nodes == 1
    out = model(collate([g, graphs_for(4, 4, 1)[0]]))
    assert torch.isfinite(out.value).all()


def test_gradients_reach_every_parameter():
    torch.manual_seed(1)
    m = ActorCritic(ModelConfig()).train()
    out = m(collate(graphs_for(6, 6, 4, steps=8)))
    (out.log_probs.sum() + out.value.sum() + out.entropy.sum()).backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing, missing


def test_reshape_and_scatter_batchnorm_agree(model):
    gs = graphs_for(6, 6, 5, seed=4, steps=10)
    fast = collate(gs)
    assert fast.equal_n == 36
    slow = collate(gs)
    slow.equal_n = None
    a, b = model(fast), model(slow)
    torch.testing.assert_close(a.log_probs, b.log_probs, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a.value, b.value, atol=1e-5, rtol=1e-5)


def test_to_pyg_roundtrip():
    g = graphs_for(4, 4, 1, steps=5)[0]
    d = g.to_pyg()
    assert d.num_nodes == g.num_nodes and torch.equal(d.x, torch.from_numpy(g.x))
    assert torch.equal(d.edge_index_pd, torch.from_numpy(g.edge_index_pd))
