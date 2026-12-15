# Decisions log

This file records every choice the paper leaves open. Section 1 is copied from SPEC.md §9. Section 2 records what changed while checking the spec against the paper and while building. Every choice that changes behaviour is a config option; the config key is given in the last column where there is one.

Paper: C.-L. Liu and T.-H. Huang, "Dynamic Job-Shop Scheduling Problems Using Graph Neural Network and Deep Reinforcement Learning," IEEE TSMC: Systems 53(11), 2023.

## 1. Decisions from SPEC.md §9

**Environment**

| ID | Topic | Choice | Config |
|---|---|---|---|
| A1 | arrival "mean rate" | mean inter-arrival time β = (\|M\|·high)/(\|J\|·2); exponential gaps, rounded to the nearest integer; first job at t = 0 | `dynamic.arrival_mean_gap` (null = formula) |
| B1 | breakdown process | per machine, per integer step, p = 0.01, busy or idle; none while under repair | `dynamic.breakdown_prob` |
| B2 | breakdown effect | the running operation pauses and resumes on the same machine | — |
| B3 | repair visibility | hidden; the agent sees down status and elapsed downtime | — |

**State, graph and network**

| ID | Topic | Choice | Config |
|---|---|---|---|
| G1 | pd/sd arcs | solved disjunctive predecessor/successor (Fig. 4); d = unsolved set, summed | — |
| F1 | remaining operations | inclusive count | — |
| F2 | degree of completion | the operation's share of the job's total time (paper's example) | — |
| F3 | ECT during repair | add max(E[R] − elapsed, 1), E[R] = (1 + high)/2 | `env.expected_repair` |
| F4 | ECT of unscheduled operations | after the predecessor's ECT, or the job's arrival | `env.ect_from_now` (default false) |
| F5 | normalization | p/high, remaining/\|M\|, times/(high·\|M\|) | — |
| N1 | batch norm | per-graph batch statistics, no running statistics; single-node guard | `model.single_node` (`skip` \| `layernorm`) |
| N2 | test-time policy | greedy | `eval.greedy` |

**Training, baselines and evaluation**

| ID | Topic | Choice | Config |
|---|---|---|---|
| T1 | advantages | A = G − V_old; no advantage normalization or GAE (switchable) | `ppo.adv_norm`, `ppo.gae` |
| T2 | loss reduction | sum over steps and episodes, as written (kept after the T4 comparison) | `ppo.loss_reduction` |
| T3 | model selection | best greedy mean makespan on a 100-instance static validation set, every 100 iterations | `val_every`, `val_size` |
| P1 | FIFO | earliest ready time; ties by arrival, then job index | — |
| M1 | GA/TS | textbook operators (SPEC §6.2) | — |
| M2 | GA/TS budget | the RL model's inference time, split across events, 50 ms floor | — |
| X1 | ablations | drop pd/sd; replace MLP_a by a sum | `model.use_solved_disjunctive`, `model.use_mlp_a` |
| R1 | recovery | breakdown cost + queue-clearing time | — |

## 2. Decisions added during review and implementation

| ID | Topic | Choice | Reason | Config |
|---|---|---|---|---|
| T4 | return normalization and loss reduction | **Final (2026-12-15): the literal Algorithm 1 version**, raw returns and every loss term summed over all steps of all episodes. The alternative, inferred from Fig. 5, stays available: each episode's returns z-scored (mean 0, std 1), each loss term averaged over its episode's steps, and the N episode losses summed, L_T = Σ_n [c_p·mean_t L^CLIP − c_v·mean_t L^V + c_e·mean_t L^E]. | **Choice made on the validation set only (T3).** Full 5,000-iteration 6×6 runs, same seed: best validation makespan 58.49 (literal) vs 61.13 (Fig. 5 setup); mean of the last 5 validations 58.84 vs 62.62; MPTR 59.88, Random 63.79 (`results/full_6x6_ab.md`). The 200-iteration A/B at build step 7 pointed the same way (`results/step7_ab.md`). A likely cause: per-episode z-scoring removes how good each episode was relative to the others, leaving only within-episode differences. On 10×10 the Fig. 5 setup ended slightly ahead: 100.41 vs 100.80 best, 100.83 vs 101.40 over the last 5 validations; MPSR 103.30 (`results/full_10x10_ab.md`). **Reporting (agreed 2026-12-15):** the literal models are the main "Proposed" method at both sizes, used for E4 and as the E7 reference (the ablations use the same setup). The Fig. 5 models are reported as an extra row, "Proposed, Fig. 5 loss setup", in E3, E5 and E6, scored against the same comparison pool as if they replaced the main model, so they never change other methods' WR or RSS. Consequence: our loss curves (E1) are on a far larger scale than Fig. 5's; E1 shows both setups. Original reasoning for the Fig. 5 setup, kept for the record: Fig. 5 only fits that setup. Its loss starts near 5: with z-scored returns and V ≈ 0, the value term is 0.5 × 1 × 10 episodes = 5. Raw returns (≈ −40 per episode) summed over ≈ 1,000 steps would start in the hundreds of thousands. Its entropy loss starts near −6, which is −Σ_n mean_t H with a mean per-step entropy of ≈ 0.6; a per-step mean alone could never reach −6 with ≤ 10 actions (max ln 10 ≈ 2.3). Fig. 5(a) still plots raw rewards (≈ −33 at the end for 10×10, which matches C⁰_max − C_max). Agreed with the project owner on 2026-12-14 to compare both and keep the one that does better on validation. | `ppo.return_norm` (`episode` \| `none`), `ppo.loss_reduction` (`episode_mean` \| `sum` \| `mean`) |
| T5 | entropy term | L^E is the full entropy −Σ_a π(a\|s) log π(a\|s) over the valid actions of each state | Algorithm 1 line 16 writes the sum over a but indexes π by a_t; the full entropy is the standard bonus | — |
| T6 | advantage baseline | A uses V_old(s_t), computed once during the rollout (Algorithm 1 line 10), not the value recomputed in each epoch | follows Algorithm 1 | — |
| D1 | graph library | PyTorch Geometric instead of DGL | DGL is hard to install now (SPEC ground rules) | — |
| N3 | MLP layout | each "MLP with one hidden layer of 16 neurons followed by batch normalization and ReLU" is Linear(in→16) → BN → ReLU → Linear(16→16) | the paper's wording; no activation after the output layer, as in Fig. 4 | `model.hidden`, `model.embed` |
| G2 | unsolved disjunctive set D(v) | excludes v itself | a node is not its own neighbour | `model.d_include_self` |
| E1 | order of events at the same time step | operation completions → repair ends → job arrivals → new breakdowns → decision | an operation whose work finishes exactly when a breakdown starts is completed; a machine that breaks at t cannot start an operation at t | — |
| B4 | breakdown sampling | per machine, the gap to the next failure is drawn as Geometric(p) − 1 steps from the first step the machine is up | identical in distribution to a Bernoulli(p) draw at every up step, and much faster | — |
| A2 | "job order is random" | the arrival slots (0, g₁, g₁+g₂, …) are assigned to jobs by a random permutation | the spec says job order is random | — |
| P2 | tie-breaking in the other rules | LIFO: ties by arrival, then job index (as FIFO). All other rules: ties by lowest job index | the paper gives no tie rule; the rule is deterministic so every method sees reproducible results | — |
| F6 | `high` for benchmark instances | the instance's own maximum processing time | benchmark times go up to 99, and the paper gives no rule; using the instance maximum keeps features in the same range as in training | `Instance.high` |
| S1 | rollout engineering (changes SPEC §5.4) | the N training episodes run in lockstep in one process: at each step all active episodes' graphs are batched into one forward pass on the CPU. Worker processes are used for evaluation sets and GA/TS instead | on the 8-core laptop this replaces 10 forward calls by one and avoids Windows process start-up and per-iteration weight copies. Per-graph batch norm (N1) makes every graph's output independent of the batch, so results match one-episode-at-a-time rollouts | `rollout_threads` |
| S2 | graph container (refines D1) | observations are built as numpy arrays (`JSSPGraph`) and batched by a hand-written `collate`; `JSSPGraph.to_pyg()` returns the PyG `Data` object, and the model uses PyG's scatter utilities. Per-graph batch norm uses a reshape when all graphs in a batch have the same node count, scatter otherwise | profiling showed PyG `Batch.from_data_list`, `Data` construction and scatter-based normalization dominated a rollout step. Together with one torch thread per process, a training iteration went from 1.65 s to 0.88 s (10×10) and from 0.54 s to 0.36 s (6×6). Tests check both normalization paths agree and that batching never changes a graph's outputs | `rollout_threads` |
| L1 | TensorBoard | `tensorboard` is not in the SPEC's allowed-dependency list, but SPEC §5.4 asks for TensorBoard logs. It is installed as an optional extra and used only if importable; the CSV log is the primary record | resolves a conflict inside the SPEC | `log_tensorboard` |
| E4b | Wilcoxon direction | E4 runs one-sided tests in both directions and reports which method is better | Table IV shows TS better than the model at every size and GA better at 4×4 and 6×6 (0.16 vs 7.46, 7.08 vs 9.00), so the paper's "all p < 0.001" cannot all mean the model wins | — |
| E5b | Fig. 9 instance count | Fig. 9 averages over 152 instances = the 162 listed minus ta71–80 (100×20). ta71–80 are reported separately as mean makespan, as in the paper's Fig. 10 | Fig. 9's x-axis has no 100×20 entry; 162 − 10 = 152 | — |
| E6b | WR/RSS comparison pool | computed over all 13 paper methods: the 10 PDRs, Random, GA, TS and the proposed model. The extra CR rule is reported in a separate pool | Fig. 12 plots WR and total RSS for all 13 methods; adding CR to the pool would change every other method's scores | — |
| X2 | ablation scope | the paper's Fig. 13 shows only the "no solved disjunctions" variant (6×6, 8×8, 10×10; static and dynamic). The "no MLP_a" variant is mentioned in the text only and is reported as an extra | what the paper actually shows | — |
| V1 | sanity reference values | Fig. 13 gives mean makespans of about 60 / 81 / 103 (static) and 68 / 91 / 116 (dynamic) for 6×6 / 8×8 / 10×10; Fig. 5(a) ends near −33 mean reward for 10×10 | read off the paper's figures, for sanity checks only | — |
| M1b | GA/TS decoding (refines M1) | **TS works on machine orders evaluated as semi-active schedules (longest path); the GA keeps M1's job-repetition encoding decoded as non-delay schedules.** Both decoders stay available for both methods. The non-delay decoder reproduces the simulator exactly (tested against it for random priorities and every PDR) | SPEC §11 step 10 requires TS on 6×6 near Table IV given generous time. On 100 random 6×6 instances (`results/step10_search_check.md`), TS ends 0.40% above OPT semi-active vs 4.40% non-delay (paper: 0.64%): most N5 swaps cannot be realized by a non-delay schedule. The GA is better non-delay at a 0.05 s budget (2.68% vs 3.74%; paper GA: 7.08%). Proposed 2026-12-15, pending the project owner's OK | `decoder` argument (`nondelay` \| `semiactive`) |
| M3 | what the GA/TS budget covers | the starting point is always built, even past the budget: TS's best-PDR start (10 fast decodes) and the GA's evaluated initial population (50 decodes). The budget applies to the search after that | otherwise a few-millisecond budget could return nothing; this is at most ~10 ms on 10×10 | `time_limit`, `max_evals` |
| TS1 | N5 boundary rule | standard N5: no swap of the first pair of the first block or the last pair of the last block; if the critical path is a single block, both swaps are allowed | the SPEC's wording omits the boundary rule of Nowicki & Smutnicki (1996); the single-block case avoids an empty neighbourhood under release times | — |
| TS2 | TS details | tabu attribute = the swapped operation pair, tenure 10; if all moves are tabu and none aspirates, the best tabu move is taken; if no move changes the schedule, one random adjacent swap perturbs the current solution | textbook choices; the paper gives none | `tenure` |
| GA1 | GA details | random initial population; JOX on every selected pair (each job kept from the first parent with probability 0.5), giving two children; swap mutation with probability 0.1 per child; generational replacement with 2 elites | textbook choices; the paper gives none | `pop_size`, `tournament`, `mutation`, `elite` |
| R2 | dynamic re-planning details | re-plan at the first decision point and at any decision point where a new arrival or breakdown is visible; a breakdown that starts and ends between two decision points is noticed by its repair end. Each re-plan starts fresh: TS from the best PDR on the sub-problem, the GA from a random population. Running operations are fixed, with ends estimated as in F3. Execution follows the plan's machine orders and may leave machines idle (`Simulator.wait`) | follows SPEC §6.2; a test checks that changing a future repair duration never changes decisions made before either repair ends | `event_budget`, `max_evals` |
