# Implementation spec: Liu & Huang (2023), GNN + PPO for dynamic job-shop scheduling

**Paper:** C.-L. Liu and T.-H. Huang, "Dynamic Job-Shop Scheduling Problems Using Graph Neural Network and Deep Reinforcement Learning," *IEEE Trans. Systems, Man, and Cybernetics: Systems*, 53(11):6836–6848, 2023. DOI 10.1109/TSMC.2023.3287655. The PDF should sit next to this file; read it alongside the spec.

**Goal:** an exact-as-possible replication of the paper, minus the L2D (Zhang et al. 2020) comparison, plus a few extra metrics that are reported but never used for training or model selection.

**Hardware it must run well on:** one machine with a flagship Ryzen CPU (12–16 cores) and an RTX 3060.

**Ground rules for the implementer:**
- Write all code from scratch. L2D and DFJSSPLib have no license and may only be used as reading material.
- Allowed dependencies: Python 3.11, PyTorch 2.x (CUDA), PyTorch Geometric, OR-Tools (CP-SAT), NumPy, SciPy, pandas, matplotlib, PyYAML, pytest. Numba is optional for the simulator.
- The paper used DGL. Use PyG instead (DGL is hard to install now) and note the swap in the README.
- Every choice the paper leaves open is listed in §9 with the value to use. Each one must be a config option.
- Do not silently invent anything else. If a new gap appears, add it to `DECISIONS.md` with the choice and the reason.

---

## 1. Problem

The setting is a classical job shop `Jm||Cmax`:
- **Jobs and operations:** |J| jobs, |M| machines. Each job has exactly |M| operations, one per machine, visited in a random permutation order.
- **Processing times:** integers drawn from U(1, high), inclusive, with high = 10.
- **Objective:** minimize the makespan.
- **Constraints:**
  - No due dates, setups or transport in the paper's model. The extras in §8 add due dates for reporting only.
  - No job cancellation.
  - Operations of a job follow their fixed order.
  - A machine processes one operation at a time.
  - Operations are non-preemptive, except that a breakdown pauses the running operation, which resumes on the same machine after repair (§2.3).

**Time** is integer-valued, with discrete steps of 1.

---

## 2. Environment (event-driven simulator)

### 2.1 Decision points (paper §IV-D)
- The agent acts only when at least one machine is idle and up, and at least one ready operation needs such a machine.
- An operation is **ready** when its job has arrived, its predecessor is completed, and it is not yet started.
- An action is one ready operation whose machine is idle and up. It starts at the current time; the schedule is **non-delay**.
- After an action, if another decision is possible at the same time, ask again without advancing the clock.
- Otherwise advance the clock to the next event: an operation completes, a job arrives, a breakdown starts, or a repair ends.
- Times with no possible decision ("null actions") are simulated but never returned to the agent and never stored as transitions.
- The episode ends when all operations of all jobs are completed. In the dynamic setting, all jobs arrive eventually.

### 2.2 Job arrivals (dynamic only)
- **Paper:** arrival times "follow the Poisson distribution with a mean rate equal to (|M| × high)/(|J| × 2)".
- **Decision A1:** read this as a Poisson arrival process whose mean inter-arrival time is β = (|M|·high)/(|J|·2). That gives β = 5 for every square size used.
- Draw gaps from Exponential(mean β) and round to the nearest integer.
- Job 1 arrives at t = 0, and job k at the cumulative sum of the first k−1 gaps.
- Job order is random.
- **Why:** reading it as "5 jobs per time unit" would make every job arrive within about two time units, so the dynamic setting would be indistinguishable from static. With a mean gap of 5, a 10-job instance has arrivals spread over about 45 time units against a makespan of roughly 100, which is meaningful.
- **Information rule:** a job is invisible before it arrives. It is absent from the graph, the action set and the features.

### 2.3 Machine breakdowns (dynamic only)
- **Paper:** "The breakdown of the machine occurs with a probability of 0.01 at each time step and then follows the uniform distribution between 1 and high." Breakdowns "increase the processing time of the operations being processed".
- **Decision B1, independence:** each machine fails independently.
  - At every integer time step where it is up, it fails with probability p_b = 0.01, whether it is busy or idle.
  - Repair duration is an integer drawn from U(1, high).
  - A machine cannot fail while under repair.
- **Decision B2, effect:**
  - If the machine is busy, the running operation pauses and resumes after repair. Its realized duration becomes p_ij plus the downtime it suffered.
  - If the machine is idle, it simply cannot start operations until the repair ends.
- **Decision B3, information:** the agent observes that a machine is down and the downtime so far. It does **not** see the realized repair duration (see the feature rules in §3.2).
- **Pre-sampling:** failures do not depend on the schedule, so pre-sample each machine's breakdown trace from the instance seed. The trace is a list of (start, duration) pairs generated step by step with the Bernoulli rule. Make it long enough to cover any makespan; for example, generate up to 20 × the sum of processing times.
- **Same events for every method:** every method, including RL, PDRs, GA/TS and random, sees the identical arrival times and breakdown trace for a given seed. The paper requires this for fair comparison.

### 2.4 Static environment
- This is the same simulator with all arrivals at t = 0 and no breakdowns.
- Static scheduling is also non-delay and time-forward. The paper evaluates static instances this way, so do not use L2D-style left-shift insertion.

### 2.5 Schedule validator (must exist and be used in tests and evaluation)
Given an instance, its event trace and a realized schedule, the validator checks:
- precedence;
- machine capacity;
- no start before arrival;
- no processing during downtime;
- each operation's realized duration = p + overlapping downtime;
- the makespan.

Every evaluation run asserts validity, and the feasibility rate is reported (§8).

---

## 3. State (paper §IV-C)

### 3.1 Graph
Nodes are all operations of **arrived** jobs: unscheduled, in-progress or completed. There are no source or sink nodes.

There are three arc types, giving five neighbour roles per node:

| Role | Definition |
|---|---|
| precedent conjunctive (pc) | the job predecessor O_i,j−1 (at most 1) |
| succedent conjunctive (sc) | the job successor O_i,j+1 (at most 1) |
| unsolved disjunctive set (d) | all *unscheduled* operations of arrived jobs on the same machine (any number); defined for every node |
| precedent solved disjunctive (pd) | the operation started immediately before this one on the same machine (at most 1; only for started operations) |
| succedent solved disjunctive (sd) | the operation started immediately after this one on the same machine (at most 1) |

- **Arc reading (Decision G1):** the text of Eq. (10) calls pd/sd "unsolved", but Fig. 4 labels them "precedent/succedent **solved** disjunctive node features". Follow Fig. 4: only solved arcs have an order. The unsolved disjunctive neighbours are an unordered set and are summed.
- **Missing neighbour:** when a role has no neighbour, its input is a zero vector.

### 3.2 Node features (five; all normalized as below)

1. **Status:** −1 unscheduled, 0 scheduled (in progress), 1 completed. Raw.
2. **Processing time:** p_ij, plus downtime suffered so far if the operation is in progress on a broken machine or was delayed by one. Divide by `high`.
3. **Remaining operations:** the number of operations of this job still to be processed from this operation on. For example, a 3-operation job has 3, 2, 1. Divide by |M|.
   - **Decision F1:** count inclusive of this operation. The paper only says the value "gradually decreases for the same job".
4. **Degree of completion:** the paper names this "degree of completion of the job when the operation is complete", but its example (operations of 3 and 1 units give **0.75 and 0.25**) is each operation's own share of the job's total processing time, p_ij / Σ_j p_ij. A cumulative reading would give 0.75 and 1.0 instead.
   - **Decision F2:** follow the paper's example. Use (feature 2's time) / (sum of feature-2 times of the job). Downtime therefore changes it dynamically, as the paper says it should.
5. **Estimated completion time (ECT):**
   - completed: actual end time;
   - in progress: start + p_ij + downtime so far + estimated remaining repair if the machine is currently down;
   - unscheduled: the operation is assumed to start right after its predecessor's ECT, or at its job's arrival time if it is the first operation. The paper says "time 0", which is the arrival time in static instances.
   - **Decision F3:** the estimated remaining repair is max(E[R] − elapsed, 1), with E[R] = (1 + high)/2 = 5.5. Using the true remaining repair would leak the future.
   - **Decision F4:** unscheduled ECT does not use the current time. This matches the paper's lower-bound style. Keep a config flag `ect_from_now` (default false) that uses max(now, ·).
   - Divide by the time scale T = high × |M|.

**Time feature t (Fig. 4, Eqs. 12–13):** the current time divided by T. **Decision F5.**

### 3.3 Reward (paper §IV-E, Eqs. 8–9)
- **Lower bound:** C^t_max = max ECT over all graph nodes at decision t.
- **Reward:** r_t = C^{t−1}_max − C^t_max, with γ = 1. Because null steps are skipped, the reward for a decision covers everything simulated until the next decision point. The last decision also receives the difference down to the final realized makespan.
- **Test:** for static episodes, the rewards sum to C^0_max − C_max.

---

## 4. Network (paper §IV-F, Eqs. 10–13, Fig. 4)

### 4.1 Graph embedding layer, repeated k = 2 times
For each node v at layer k:

```
h_a = MLP_a( [ ReLU(MLP_pc(h_pc)) ‖ ReLU(MLP_sc(h_sc)) ‖ ReLU(MLP_d(Σ_{i∈D(v)} h_i))
              ‖ ReLU(MLP_pd(h_pd)) ‖ ReLU(MLP_sd(h_sd)) ] )                 (10)
h_v' = MLP_n( [ h_a ‖ ReLU(Σ_{i∈V} h_i) ‖ h_v ] )                             (11)
```

- **The MLPs:** every one of MLP_pc, sc, d, pd, sd, a, n has one hidden layer of 16 units, followed by batch normalization and ReLU. The output dimension is 16, and the input dimension is 5 at layer 1.
- **The graph sum:** Σ_{i∈V} h_i is the per-graph sum over all nodes. It must be per-graph when graphs are batched.
- **Separate weights:** each of the k layers has its own parameters.
- **Batch norm (Decision N1):**
  - Normalize over the node dimension of each graph, using current batch statistics in both training and rollouts (`track_running_stats=False`).
  - Handle graphs with a single node: skip normalization there, or fall back to LayerNorm (config option). PyTorch errors on BatchNorm over one sample.
  - Why: the paper doesn't say which mode it uses, and running statistics are unreliable while the policy is changing.

### 4.2 Actor (Eq. 12)
- **Logits:** for each valid action u, logit_u = MLP_θ([t ‖ h_u^(k)]). MLP_θ has two hidden layers of 32 units with tanh and a scalar output.
- **Policy:** π = softmax over the valid actions only.

### 4.3 Critic (Eq. 13)
- **Value:** V = MLP_φ([t ‖ Σ_{i∈V} MLP_φe(h_i^(k))]).
- **Layer sizes:** MLP_φe and MLP_φ have two hidden layers of 64 units with tanh. MLP_φe outputs 64, and MLP_φ outputs a scalar.
- **Shared encoder:** the GNN is shared between the actor and the critic.

### 4.4 Inference at test time (Decision N2)
- Use greedy (argmax) actions, as is standard for this family. The paper doesn't say.
- Keep a config option for sampling.

---

## 5. Training (Algorithm 1, Table II)

### 5.1 Hyperparameters (Table II)

| Hyperparameter | Value |
|---|---|
| Iterations I | 5000 |
| Episodes per rollout N | 10 |
| Update epochs K | 2 |
| Optimizer | Adam |
| Learning rate η | 2 × 10⁻⁴ |
| Discount γ | 1 |
| Clip ε | 0.2 |
| c_p (policy loss) | 1 |
| c_v (value loss) | 0.5 |
| c_e (entropy) | 0.01 |

### 5.2 Procedure
1. **Instance pool:** generate N = 10 static training instances of the target size, with p ~ U(1,10).
2. **Rollout:** each iteration, run one episode per pool instance with the behaviour policy π_old, sampling actions. Store only valid transitions.
3. **Returns and advantages:** compute G_t as the undiscounted sum of future rewards, and A = G_t − V_old(s_t).
   - **Decision T1:** no advantage normalization and no GAE, because neither appears in Algorithm 1. Keep config switches for both, default off.
4. **Update:** for K = 2 epochs, compute L_T over all transitions of all N episodes and take one Adam step per epoch, so there are 2 gradient steps per iteration.
   - L_T = Σ_n [ c_p·L^CLIP − c_v·L^V + c_e·L^E ], maximized. Implement it as minimizing −L_T.
   - L^V = Σ_t (V(s_t) − G_t)².
   - L^E = the entropy of π over the valid actions.
   - **Decision T2:** sum over time steps and episodes, as written. Keep a `loss_reduction: sum|mean` switch, default `sum`.
5. **Sync and refresh:** set θ_old ← θ, then replace the **oldest** pool instance with a newly generated one.

**Two trained models, as in the paper:** 6×6 and 10×10, both static-only training. The dynamic tests reuse these exact models with no fine-tuning; that is the paper's central claim.

### 5.3 Model selection (Decision T3)
- Every 100 iterations, evaluate greedily on a fixed validation set of 100 static instances of the training size.
- Keep both the best checkpoint and the final one. Report results for the **best** checkpoint, and state this in the README.
- The paper doesn't say how it selects models. Never select on test sets.

### 5.4 Performance engineering (for the Ryzen + 3060)
- **Rollouts:** the 10 episodes per iteration run in parallel worker processes. `num_workers` is a config option; default min(10, cores − 1).
- **Inference in workers:** each worker holds a CPU copy of the policy, which is tiny, and receives the new weights each iteration.
- **Updates:** run on the GPU with PyG-batched graphs, with a CPU fallback.
- **Speed:** keep the simulator in NumPy and profile it. Use Numba only if profiling shows the simulator dominates.
- **Logging:** per iteration, record mean episode reward, makespan, policy loss, value loss, entropy and wall time to CSV and TensorBoard. The paper's Fig. 5 shows reward, loss and entropy curves.
- **Reproducibility:** seed everything, and make one seed control the instance pool, the policy and the event traces.

---

## 6. Baselines (paper §V-A)

All baselines run in the same event-driven simulator, at the same decision points and with the same events.

| Name | Rule: pick the valid operation with... |
|---|---|
| Random | uniform choice |
| FIFO / LIFO | earliest / latest time it became ready. **Decision P1:** ties broken by job arrival time, then job index |
| SPT / LPT | shortest / longest p_ij |
| STPT / LTPT | shortest / longest total processing time of its job |
| LPTR / MPTR | least / most remaining processing time of its job, including this operation |
| LPSR / MPSR | least / most remaining operations of its job, including this operation |

### 6.1 OPT (static only)
- The paper used CPLEX. Use **CP-SAT** instead: the standard interval-variable job-shop model, solved to proven optimality with no time limit at these sizes.
- Record the solve time. The paper's Fig. 7 compares computation times.
- Note: OPT is the true optimum over *all* schedules, not just non-delay ones. That matches the paper's RSE definition.

### 6.2 GA and TS ("same finite computation time as the proposed method")
- **Encoding (Decision M1):** operation-based job-repetition encoding, decoded into a non-delay schedule with the same rule set as the simulator.
- **GA:** population 50, tournament selection (size 3), job-order crossover (JOX), swap mutation (rate 0.1), elitism of 2.
- **TS:**
  - Start from the best PDR solution.
  - Use the N5 neighbourhood: swap the first two or last two operations of each critical block.
  - Tabu tenure 10; aspiration on a new best.
- **Budget (Decision M2):**
  - Static: wall time equal to the trained model's measured inference time on that instance.
  - Dynamic: the same total per instance, split equally across rescheduling events, with a floor of 50 ms per event. A config option allows a fixed budget instead.
- **Dynamic rescheduling (paper: "reschedule the problems once the environment changes"):**
  - At t = 0 and at every arrival or breakdown event, re-optimize the sequence of unstarted operations of arrived jobs, holding started operations fixed.
  - A machine that is down is assumed available at the current time plus the estimated remaining repair from F3, so the true duration is never used.
  - Execution: at each decision point, start the next operation in each free machine's planned sequence if it is ready. Otherwise wait.
  - These are textbook versions, because the paper gives no GA/TS details. Say so in the README.

---

## 7. Experiments to reproduce

| ID | Paper | Setting | Instances | Model | Metrics | Paper reference values |
|---|---|---|---|---|---|---|
| E1 | Fig. 5 | training curves | — | 6×6, 10×10 | reward, loss, entropy vs iteration | — |
| E2 | Fig. 7 | static computation time | 100 each of 4×4…12×12 | — | mean wall time per method | — |
| E3 | Fig. 8, Table IV | static | 100 each of 4×4, 6×6, 8×8 (6×6 model) and 10×10, 12×12 (10×10 model) | both | RSE mean, RSE SD, OR | see below |
| E4 | Table III | static significance | E3 results | — | Wilcoxon tests vs MPTR, MPSR, FIFO, SPT, GA, TS, one- and two-sided, α = 0.05 | all p < 0.001 |
| E5 | Fig. 9 | public benchmarks | abz5–9, ft06/10/20, la01–40, orb01–10, swv01–20, ta01–80, yn1–4 | 10×10 | average RSE per family and size | — |
| E6 | Fig. 12 | dynamic | 500 each of 6×6, 8×8 (6×6 model) and 10×10 (10×10 model) | both | total RSS and WR over all methods | proposed method best in all sizes |
| E7 | Fig. 13 | ablation | 100 static + 500 dynamic | retrain variants | average makespan | full model best |

**Table IV reference RSE (%), for sanity-checking E3:**
- Proposed: 7.46 / 9.00 / 12.44 / 14.43 / 16.04 for 4×4 / 6×6 / 8×8 / 10×10 / 12×12.
- MPTR: 8.96 / 10.29 / 14.11 / 15.52 / 17.40.
- TS: 0.09 / 0.64 / 3.13 / 5.39 / 7.14.

The model should beat every PDR but not TS in the static setting. Exact numbers will differ because the instances and seeds are unpublished.

**Notes:**
- **E4, test choice:** the paper says "rank-sum" but describes paired groups. Run both the Wilcoxon rank-sum test (to match the paper) and the signed-rank test (correct for paired data), and report both.
- **E5, benchmark count:** the paper says 162 benchmarks in the text and 152 in the Fig. 9 caption. Use the listed families, and take optimal or best-known makespans from the standard literature tables. Store them in `data/benchmarks/bks.csv` with the source noted.
- **E6, metrics:** dynamic instances have no OPT, so use RSS (Eq. 15) and WR across the compared methods: Proposed, MPTR, MPSR, FIFO, SPT, GA, TS. Also run all other PDRs and Random.
- **E7, ablations (Decision X1):** (a) no solved-disjunctive branches (drop pd/sd from Eq. 10); (b) no MLP_a (sum the five branch outputs instead of concatenating and applying MLP_a). Retrain each variant with the same seeds.

### Metric definitions (Eqs. 14–15)
- **OR:** the fraction of instances where the makespan equals OPT.
- **WR:** the fraction where the method ties or achieves the best makespan among the compared methods.
- **RSE:** (C − C*) / C*.
- **RSS:** (min of the other methods' makespans − C) / C, if C is the strict or tied minimum; otherwise 0.

---

## 8. Extra metrics (not in the paper; reported only)

- **Due dates for reporting:** d_j = r_j + 1.5 · Σ_j p_ij (total-work-content rule; the factor is configurable).
- **Total tardiness:** Σ max(0, C_j − d_j).
- **Critical ratio (CR) baseline:** a dispatching rule that picks the minimum of (d_j − now) / remaining processing time. Add it to the baseline set in the dynamic experiments.
- **Utilization:** Σ processing time / (|M| · C_max). Downtime does not count as processing.
- **Feasibility rate:** the fraction of schedules that pass the validator. It should be 100%, since masking makes infeasible actions impossible.
- **Recovery metrics (Decision R1):**
  - *Breakdown cost* = C_max with breakdowns − C_max on the same instance with the same arrivals and no breakdowns, under the same method.
  - *Recovery time* = for each repair end, the time until that machine's queue of ready operations is first empty. Report the mean over events.
- **Hindsight optimum (optional):** CP-SAT on the realized dynamic instance with full knowledge of arrivals and downtime. This is a lower bound for the dynamic RSE and goes in a separate table.

---

## 9. Decisions log (copy into `DECISIONS.md`)

**Environment:**

| ID | Topic | Choice |
|---|---|---|
| A1 | arrival "mean rate" | mean inter-arrival time β = (\|M\|·high)/(\|J\|·2); exponential gaps, rounded; first job at t = 0 |
| B1 | breakdown process | per machine, per integer step, p = 0.01, busy or idle; none while under repair |
| B2 | breakdown effect | the running operation pauses and resumes on the same machine |
| B3 | repair visibility | hidden; the agent sees down status and elapsed downtime |

**State, graph and network:**

| ID | Topic | Choice |
|---|---|---|
| G1 | pd/sd arcs | solved disjunctive predecessor/successor (Fig. 4); d = unsolved set, summed |
| F1 | remaining operations | inclusive count |
| F2 | degree of completion | the operation's share of the job's total time (paper's example) |
| F3 | ECT during repair | add max(E[R] − elapsed, 1) |
| F4 | ECT of unscheduled operations | after the predecessor's ECT, or the job's arrival; flag `ect_from_now` |
| F5 | normalization | p/high, remaining/\|M\|, times/(high·\|M\|) |
| N1 | batch norm | per-graph batch statistics; single-node guard |
| N2 | test-time policy | greedy |

**Training, baselines and evaluation:**

| ID | Topic | Choice |
|---|---|---|
| T1 | advantages | A = G − V; no normalization or GAE (switchable) |
| T2 | loss reduction | sum (switchable) |
| T3 | model selection | best on a 100-instance static validation set, every 100 iterations |
| P1 | FIFO | earliest ready time; ties by arrival, then index |
| M1 | GA/TS | textbook operators (§6.2) |
| M2 | GA/TS budget | the RL model's inference time, split across events, 50 ms floor |
| X1 | ablations | drop pd/sd; replace MLP_a by a sum |
| R1 | recovery | breakdown cost + queue-clearing time |

---

## 10. Repository layout

```
djssp/
  README.md  DECISIONS.md  SPEC.md  pyproject.toml
  configs/  train_6x6.yaml  train_10x10.yaml  eval_static.yaml  eval_dynamic.yaml  ablation_*.yaml
  djssp/
    instances.py      # generation, seeds, benchmark parsers (Taillard/OR-Library formats), event traces
    sim.py            # event-driven simulator (static + dynamic)
    validate.py       # schedule validator
    features.py       # graph construction + 5 features + time feature (PyG Data)
    model.py          # GNN layers (Eqs. 10–11), actor, critic
    ppo.py            # Algorithm 1, parallel rollouts
    baselines/ pdr.py random.py cpsat.py ga.py ts.py
    metrics.py  stats.py  gantt.py
  scripts/ train.py  eval_static.py  eval_benchmarks.py  eval_dynamic.py  ablation.py  make_figures.py
  tests/
  data/benchmarks/  results/  runs/
```

---

## 11. Build order, each step with tests before moving on

1. **Instances and event traces.**
   - Same seed gives the same instance and trace.
   - Arrival gap mean ≈ β over 10⁴ samples.
   - Breakdown frequency ≈ 0.01 per up-step.
   - Repair durations lie in [1, 10].
2. **Simulator and validator.**
   - Hand-checked toy cases. Static: J1: O11 (M1, 3) → O12 (M2, 2); J2: O21 (M2, 4) → O22 (M1, 1). The sequence O11, O21, O12, O22 gives makespan 6.
   - A dynamic toy case with one breakdown mid-operation and one late arrival.
   - Random policies on 1000 random instances must all pass the validator.
3. **PDRs.** Each rule on the toy cases gives the hand-computed result. Run all rules on 100 6×6 static instances and print mean makespans.
4. **CP-SAT OPT.**
   - ft06 = 55, la01 = 666, ft10 = 930.
   - OPT ≤ the best PDR on every instance.
5. **Features and graph.**
   - The toy example's node features and edges match hand-computed values at three decision points.
   - Reward sum = C⁰_max − C_max.
   - Unarrived jobs are absent.
   - The repair duration never appears in the features. Write a test that changes future repair durations and checks the observation is identical.
6. **Model.**
   - Shapes are correct.
   - The model works on batched graphs of different sizes.
   - It is size-agnostic: the same weights run on 4×4 and 12×12.
   - Masked softmax puts zero probability on invalid operations.
7. **PPO, single process, 6×6.**
   - A run of 200 iterations must show the mean training makespan clearly decreasing.
   - It must beat Random on the validation set.
   - If it doesn't, stop and debug before scaling up.
8. **Parallel rollouts.** Results are identical to single-process with the same seeds. Report the speed-up.
9. **Full training.** Run 6×6 and 10×10 for 5000 iterations each. Save curves, which is E1.
10. **GA and TS (static first, then dynamic rescheduling).**
    - Static TS on 6×6 should land near Table IV (RSE of a few percent) when given generous time.
11. **Experiments E2–E7 and the extras.** One script per experiment writes CSVs to `results/`, and `make_figures.py` makes the plots and tables.

**Definition of done:**
- All tests pass.
- Every evaluation schedule passes the validator.
- E3 shows the trained model beating all PDRs on average RSE at every size.
- The README gives the commands to reproduce every table and figure, the hardware used, the run times, and a link to `DECISIONS.md`.
