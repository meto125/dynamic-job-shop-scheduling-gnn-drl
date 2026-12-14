"""Graph state, node features, lower bound and reward (SPEC §3).

The state is a disjunctive graph over the operations of *arrived* jobs. Each
node has five features (status, processing time, remaining operations, degree
of completion, estimated completion time); the graph also carries the time
feature t. Neighbour roles are stored for message passing:

* ``edge_index_pc`` / ``edge_index_sc``: conjunctive predecessor / successor,
* ``edge_index_pd`` / ``edge_index_sd``: solved disjunctive predecessor / successor
  (the operations started immediately before / after on the same machine),
* the unsolved disjunctive set D(v) is not stored as edges: the model sums the
  unscheduled nodes of each machine group (``mgroup``, ``unsched``) and removes v.

Edges point from the neighbour (source) to the node that receives the message
(target), so a missing neighbour simply contributes a zero vector.

Nothing here may read the simulator's private fields (realized end of a running
operation, repair end of a down machine): see the information rules B3 and F3.
"""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from .instances import EventTrace, Instance
from .sim import COMPLETED, UNSCHEDULED, Simulator

N_FEATURES = 5


EDGE_KEYS = ("edge_index_pc", "edge_index_sc", "edge_index_pd", "edge_index_sd")


class JSSPGraph:
    """One observation, held as numpy arrays (cheap to build, cheap to batch).

    ``to_pyg()`` returns the same graph as a PyTorch Geometric ``Data`` object.
    The training loop batches observations with :func:`collate` instead of
    ``Batch.from_data_list``, which was the largest cost of a rollout step
    (decision S2).
    """

    __slots__ = ("x", *EDGE_KEYS, "mgroup", "unsched", "action_index", "action_op", "t", "n_groups",
                 "num_nodes")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)

    def to_pyg(self) -> Data:
        data = Data(x=torch.from_numpy(self.x), num_nodes=self.num_nodes)
        for k in EDGE_KEYS + ("mgroup", "unsched", "action_index", "action_op", "t"):
            data[k] = torch.from_numpy(np.asarray(getattr(self, k)))
        data.n_groups = self.n_groups
        return data


class GraphBatch:
    """Several observations concatenated into one disjoint graph, as torch tensors."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def to(self, device) -> "GraphBatch":
        return GraphBatch(**{k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                             for k, v in self.__dict__.items()})


def collate(graphs) -> GraphBatch:
    """Concatenate observations, offsetting node and machine-group indices per graph."""
    graphs = list(graphs)
    B = len(graphs)
    n_nodes = np.fromiter((g.num_nodes for g in graphs), dtype=np.int64, count=B)
    n_groups = np.fromiter((g.n_groups for g in graphs), dtype=np.int64, count=B)
    n_act = np.fromiter((g.action_index.shape[0] for g in graphs), dtype=np.int64, count=B)
    node_off = np.concatenate([[0], np.cumsum(n_nodes)[:-1]])
    group_off = np.concatenate([[0], np.cumsum(n_groups)[:-1]])
    out = dict(
        x=torch.from_numpy(np.concatenate([g.x for g in graphs])),
        mgroup=torch.from_numpy(np.concatenate([g.mgroup + o for g, o in zip(graphs, group_off)])),
        unsched=torch.from_numpy(np.concatenate([g.unsched for g in graphs])),
        action_index=torch.from_numpy(np.concatenate([g.action_index + o for g, o in zip(graphs, node_off)])),
        action_op=torch.from_numpy(np.concatenate([g.action_op for g in graphs])),
        t=torch.from_numpy(np.concatenate([g.t for g in graphs])),
        batch=torch.from_numpy(np.repeat(np.arange(B), n_nodes)),
        action_index_batch=torch.from_numpy(np.repeat(np.arange(B), n_act)),
        counts=torch.from_numpy(n_nodes),
        num_graphs=B,
        num_groups=int(n_groups.sum()),
        equal_n=int(n_nodes[0]) if B and (n_nodes == n_nodes[0]).all() else None,
    )
    for k in EDGE_KEYS:
        out[k] = torch.from_numpy(np.concatenate([getattr(g, k) + o for g, o in zip(graphs, node_off)], axis=1))
    return GraphBatch(**out)


class GraphBuilder:
    """Builds observations for one episode (precomputes what does not change)."""

    def __init__(self, sim: Simulator, high: float | None = None, ect_from_now: bool = False,
                 expected_repair: float | None = None):
        inst = sim.inst
        self.J, self.O, self.M = sim.J, sim.O, sim.M
        self.high = float(inst.high if high is None else high)
        self.T = self.high * self.M                                   # F5 time scale
        self.ER = (1.0 + self.high) / 2.0 if expected_repair is None else float(expected_repair)
        self.ect_from_now = ect_from_now
        self.p = inst.durations.astype(np.float64)
        self.cs = np.cumsum(self.p, axis=1)
        self.rem_ops = np.broadcast_to((self.O - np.arange(self.O)) / self.M, (self.J, self.O))  # F1
        self.machines = inst.machines
        self.arrivals = sim.arrivals.astype(np.float64)

    # ----------------------------------------------------------------- ECT

    def ect_and_ptime(self, sim: Simulator) -> tuple[np.ndarray, np.ndarray]:
        """Estimated completion times (F3, F4) and effective processing times (feature 2)."""
        st = sim.status
        ect = np.zeros((self.J, self.O))
        ptime = self.p.copy()
        comp = st == COMPLETED
        if comp.any():
            ect[comp] = sim.end[comp]
            ptime[comp] = (sim.end - sim.start)[comp]
        now = sim.now
        for m in np.flatnonzero(sim.m_job >= 0):
            i = int(sim.m_job[m])
            j = int(sim.next_op[i]) - 1
            dt = float(sim.dt_done[i, j])
            extra = 0.0
            if sim.m_down[m]:
                elapsed = float(now - sim.m_down_start[m])
                dt += elapsed
                extra = max(self.ER - elapsed, 1.0)                    # F3, never the true repair
            ptime[i, j] = self.p[i, j] + dt
            ect[i, j] = sim.start[i, j] + self.p[i, j] + dt + extra
        k = sim.next_op
        rows = np.arange(self.J)
        has_prev = k > 0
        prev = np.clip(k - 1, 0, None)
        base = np.where(has_prev, ect[rows, prev], self.arrivals)       # F4
        if self.ect_from_now:
            base = np.maximum(base, float(now))
        prefix = np.where(has_prev, self.cs[rows, prev], 0.0)
        unsched = st == UNSCHEDULED
        if unsched.any():
            chain = base[:, None] + self.cs - prefix[:, None]
            ect[unsched] = chain[unsched]
        return ect, ptime

    def lower_bound(self, sim: Simulator) -> float:
        ect, _ = self.ect_and_ptime(sim)
        arrived = np.flatnonzero(sim.arrived)
        return float(ect[arrived, -1].max()) if arrived.size else 0.0

    # --------------------------------------------------------------- graph

    def build(self, sim: Simulator) -> tuple[JSSPGraph, float]:
        """Observation at the current decision point and the lower bound C_max^t."""
        J, O = self.J, self.O
        ect, ptime = self.ect_and_ptime(sim)
        A = np.flatnonzero(sim.arrived)
        nA = A.size
        N = nA * O
        node_of_job = np.full(J, -1, dtype=np.int64)
        node_of_job[A] = np.arange(nA)

        pt = ptime[A]
        x = np.empty((nA, O, N_FEATURES), dtype=np.float32)
        x[..., 0] = sim.status[A]
        x[..., 1] = pt / self.high
        x[..., 2] = self.rem_ops[A]
        x[..., 3] = pt / pt.sum(axis=1, keepdims=True)                  # F2
        x[..., 4] = ect[A] / self.T
        lb = float(ect[A, -1].max())

        # conjunctive arcs
        src = ((np.arange(nA) * O)[:, None] + np.arange(O - 1)[None, :]).ravel()
        pc = np.stack([src, src + 1])
        sc = np.stack([src + 1, src])
        # solved disjunctive arcs
        v = np.flatnonzero(sim.pred_md >= 0)
        u = sim.pred_md[v]
        nv = node_of_job[v // O] * O + v % O
        nu = node_of_job[u // O] * O + u % O
        pd = np.stack([nu, nv])
        sd = np.stack([nv, nu])

        legal = sim.legal_actions()
        action_index = node_of_job[legal // O] * O + legal % O

        g = JSSPGraph(
            x=x.reshape(N, N_FEATURES),
            edge_index_pc=pc,
            edge_index_sc=sc,
            edge_index_pd=pd,
            edge_index_sd=sd,
            mgroup=self.machines[A].ravel(),
            unsched=(sim.status[A] == UNSCHEDULED).ravel(),
            action_index=action_index,
            action_op=legal,
            t=np.array([sim.now / self.T], dtype=np.float32),
            n_groups=self.M,
            num_nodes=N,
        )
        return g, lb


class Env:
    """Simulator + observations + reward r_t = C_max^{t-1} - C_max^t (SPEC §3.3).

    Null steps are never returned; the reward of a decision covers everything
    simulated until the next decision point, and the last decision's reward
    goes down to the realized makespan.
    """

    def __init__(self, inst: Instance, trace: EventTrace | None = None, *, high: float | None = None,
                 ect_from_now: bool = False, expected_repair: float | None = None):
        self.inst = inst
        self.trace = trace
        self.kw = dict(high=high, ect_from_now=ect_from_now, expected_repair=expected_repair)
        self.sim: Simulator | None = None
        self.lb = 0.0
        self.lb0 = 0.0

    def reset(self) -> JSSPGraph | None:
        self.sim = Simulator(self.inst, self.trace)
        self.builder = GraphBuilder(self.sim, **self.kw)
        if self.sim.done:
            return None
        obs, self.lb = self.builder.build(self.sim)
        self.lb0 = self.lb
        return obs

    def step(self, op_id: int) -> tuple[JSSPGraph | None, float, bool]:
        done = self.sim.step(op_id)
        if done:
            obs, new_lb = None, float(self.sim.makespan)
        else:
            obs, new_lb = self.builder.build(self.sim)
        reward = self.lb - new_lb
        self.lb = new_lb
        return obs, reward, done
