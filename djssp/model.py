"""GNN encoder (Eqs. 10-11), actor (Eq. 12) and critic (Eq. 13) of Liu & Huang (2023).

Batch normalization (decision N1) normalizes over the nodes of each graph with
the current statistics, in training and in rollouts alike, so a graph's output
never depends on which other graphs share its batch. When every graph in a
batch has the same number of nodes (always the case for static instances of one
size) the per-graph statistics are computed with a reshape instead of scatter.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter

from .config import ModelConfig
from .features import N_FEATURES, GraphBatch, JSSPGraph, collate


@dataclass
class GraphCtx:
    """Per-batch index helpers shared by all layers."""

    batch: torch.Tensor        # node -> graph
    num_graphs: int
    counts: torch.Tensor       # nodes per graph
    equal_n: int | None        # nodes per graph if all graphs have the same size
    mgroup: torch.Tensor       # node -> machine group (offset per graph)
    num_groups: int
    unsched: torch.Tensor      # bool per node

    def graph_sum(self, h: torch.Tensor) -> torch.Tensor:
        if self.equal_n is not None:
            return h.view(self.num_graphs, self.equal_n, -1).sum(dim=1)
        return scatter(h, self.batch, dim=0, dim_size=self.num_graphs, reduce="sum")


class PerGraphBatchNorm(nn.Module):
    """BatchNorm over the nodes of each graph, batch statistics only, learnable affine."""

    def __init__(self, dim: int, eps: float = 1e-5, single_node: str = "skip"):
        super().__init__()
        self.eps = eps
        self.single_node = single_node
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def _single(self, x: torch.Tensor) -> torch.Tensor:
        if self.single_node == "layernorm":
            return F.layer_norm(x, x.shape[-1:]) * self.weight + self.bias
        return x

    def forward(self, x: torch.Tensor, ctx: GraphCtx) -> torch.Tensor:
        n = ctx.equal_n
        if n is not None:
            if n == 1:
                return self._single(x)
            xv = x.view(ctx.num_graphs, n, -1)
            xc = xv - xv.mean(dim=1, keepdim=True)
            var = (xc * xc).mean(dim=1, keepdim=True)   # 5x faster than torch.var_mean on CPU here
            out = xc * torch.rsqrt(var + self.eps)
            return out.view_as(x) * self.weight + self.bias
        b = ctx.batch
        mean = scatter(x, b, dim=0, dim_size=ctx.num_graphs, reduce="mean")
        xc = x - mean[b]
        var = scatter(xc * xc, b, dim=0, dim_size=ctx.num_graphs, reduce="mean")
        out = xc * torch.rsqrt(var[b] + self.eps) * self.weight + self.bias
        single = (ctx.counts == 1)[b]
        if bool(single.any()):
            out = torch.where(single[:, None], self._single(x), out)
        return out


class NodeMLP(nn.Module):
    """Linear(in -> hidden) -> per-graph BN -> ReLU -> Linear(hidden -> out)  (decision N3)."""

    def __init__(self, d_in: int, hidden: int, d_out: int, single_node: str):
        super().__init__()
        self.lin1 = nn.Linear(d_in, hidden)
        self.bn = PerGraphBatchNorm(hidden, single_node=single_node)
        self.lin2 = nn.Linear(hidden, d_out)

    def forward(self, x: torch.Tensor, ctx: GraphCtx) -> torch.Tensor:
        return self.lin2(F.relu(self.bn(self.lin1(x), ctx)))


def tanh_mlp(d_in: int, hidden: int, d_out: int) -> nn.Sequential:
    """Two hidden layers with tanh (MLP_theta, MLP_phi_e, MLP_phi)."""
    return nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, d_out))


def _gather_sum(h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(h)
    if edge_index.numel():
        out.index_add_(0, edge_index[1], h[edge_index[0]])
    return out


class GraphEmbeddingLayer(nn.Module):
    """One graph embedding layer, Eqs. (10) and (11)."""

    def __init__(self, d_in: int, cfg: ModelConfig):
        super().__init__()
        H, E, sn = cfg.hidden, cfg.embed, cfg.single_node
        self.use_solved = cfg.use_solved_disjunctive
        self.use_mlp_a = cfg.use_mlp_a
        self.d_include_self = cfg.d_include_self
        self.mlp_pc = NodeMLP(d_in, H, E, sn)
        self.mlp_sc = NodeMLP(d_in, H, E, sn)
        self.mlp_d = NodeMLP(d_in, H, E, sn)
        if self.use_solved:
            self.mlp_pd = NodeMLP(d_in, H, E, sn)
            self.mlp_sd = NodeMLP(d_in, H, E, sn)
        n_branches = 5 if self.use_solved else 3
        if self.use_mlp_a:
            self.mlp_a = NodeMLP(n_branches * E, H, E, sn)
        self.mlp_n = NodeMLP(E + 2 * d_in, H, E, sn)

    def forward(self, h: torch.Tensor, data: GraphBatch, ctx: GraphCtx) -> torch.Tensor:
        branches = [
            F.relu(self.mlp_pc(_gather_sum(h, data.edge_index_pc), ctx)),
            F.relu(self.mlp_sc(_gather_sum(h, data.edge_index_sc), ctx)),
        ]
        # unsolved disjunctive set: sum of unscheduled nodes on the same machine (G1, G2)
        u = ctx.unsched
        uf = u[:, None].to(h.dtype)
        group_sum = torch.zeros(ctx.num_groups, h.shape[1], dtype=h.dtype, device=h.device)
        group_sum.index_add_(0, ctx.mgroup, h * uf)
        h_d = group_sum[ctx.mgroup]
        if not self.d_include_self:
            h_d = h_d - h * uf
        branches.append(F.relu(self.mlp_d(h_d, ctx)))
        if self.use_solved:
            branches.append(F.relu(self.mlp_pd(_gather_sum(h, data.edge_index_pd), ctx)))
            branches.append(F.relu(self.mlp_sd(_gather_sum(h, data.edge_index_sd), ctx)))
        if self.use_mlp_a:
            h_a = self.mlp_a(torch.cat(branches, dim=1), ctx)
        else:
            h_a = torch.stack(branches, dim=0).sum(dim=0)
        g = F.relu(ctx.graph_sum(h))
        return self.mlp_n(torch.cat([h_a, g[ctx.batch], h], dim=1), ctx)


@dataclass
class PolicyOutput:
    logits: torch.Tensor       # per candidate action (all graphs concatenated)
    log_probs: torch.Tensor    # log pi over each graph's valid actions
    action_batch: torch.Tensor  # candidate action -> graph
    entropy: torch.Tensor      # per graph
    value: torch.Tensor        # per graph


def grouped_log_softmax(logits: torch.Tensor, group: torch.Tensor, num_groups: int) -> torch.Tensor:
    """log-softmax of ``logits`` within each group (the valid actions of one state)."""
    gmax = torch.full((num_groups,), float("-inf"), dtype=logits.dtype, device=logits.device)
    gmax = gmax.scatter_reduce(0, group, logits.detach(), reduce="amax", include_self=True)
    z = logits - gmax[group]
    sums = torch.zeros(num_groups, dtype=logits.dtype, device=logits.device).index_add_(0, group, z.exp())
    return z - torch.log(sums)[group]


class ActorCritic(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        cfg = cfg or ModelConfig()
        self.cfg = cfg
        dims = [N_FEATURES] + [cfg.embed] * cfg.num_layers
        self.layers = nn.ModuleList(GraphEmbeddingLayer(dims[k], cfg) for k in range(cfg.num_layers))
        self.actor = tanh_mlp(1 + cfg.embed, cfg.actor_hidden, 1)
        self.critic_e = tanh_mlp(cfg.embed, cfg.critic_hidden, cfg.critic_hidden)
        self.critic = tanh_mlp(1 + cfg.critic_hidden, cfg.critic_hidden, 1)

    @staticmethod
    def context(data: GraphBatch) -> GraphCtx:
        return GraphCtx(data.batch, data.num_graphs, data.counts, data.equal_n, data.mgroup,
                        data.num_groups, data.unsched)

    def encode(self, data: GraphBatch, ctx: GraphCtx) -> torch.Tensor:
        h = data.x
        for layer in self.layers:
            h = layer(h, data, ctx)
        return h

    def forward(self, data: GraphBatch | JSSPGraph) -> PolicyOutput:
        if isinstance(data, JSSPGraph):
            data = collate([data]).to(next(self.parameters()).device)
        ctx = self.context(data)
        h = self.encode(data, ctx)
        t = data.t.view(-1, 1)
        ab = data.action_index_batch
        logits = self.actor(torch.cat([t[ab], h[data.action_index]], dim=1)).squeeze(-1)
        logp = grouped_log_softmax(logits, ab, ctx.num_graphs)
        ent = torch.zeros(ctx.num_graphs, dtype=logp.dtype, device=logp.device)
        entropy = -ent.index_add_(0, ab, logp.exp() * logp)
        pooled = ctx.graph_sum(self.critic_e(h))
        value = self.critic(torch.cat([t, pooled], dim=1)).squeeze(-1)
        return PolicyOutput(logits, logp, ab, entropy, value)
