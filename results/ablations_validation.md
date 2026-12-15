# Ablation runs (E7): validation-set check only

All runs: literal Algorithm 1 loss setup, seed 0, 5,000 iterations, same instance pool. Mean greedy makespan on the
100 fixed validation instances of the training size. This is not experiment E7 itself, which evaluates the best
checkpoints on separate test sets (100 static and 500 dynamic instances per size).

| Size | Variant | Best val. (iteration) | Mean of last 10 val. | Mean of last 25 val. |
|---|---|---|---|---|
| 6x6 | Full model | 58.49 (4900) | 58.83 | 59.01 |
| 6x6 | No solved disjunctive arcs (pd/sd) | 58.36 (1800) | 59.02 | 58.97 |
| 6x6 | No MLP_a (branch outputs summed) | 58.47 (3300) | 59.16 | 59.09 |
| 10x10 | Full model | 100.80 (2900) | 101.38 | 101.50 |
| 10x10 | No solved disjunctive arcs (pd/sd) | 100.59 (1300) | 102.66 | 103.89 |
| 10x10 | No MLP_a (branch outputs summed) | 101.34 (1500) | 101.91 | 102.03 |

Best dispatching rule on the same validation sets: 6x6: MPTR 59.88, 10x10: MPSR 103.30.
