# Trained models

Every run: seed 0, 5,000 iterations, the paper's Table II hyperparameters. Each folder holds `best.pt` (the reported
checkpoint, chosen on the validation set, DECISIONS T3), `last.pt` (iteration 5000), and the run's `config.yaml`,
`metrics.csv` and `val0.txt`.

| Folder | Size | Loss setup (T4) | Model | Best val. makespan (iteration) |
|---|---|---|---|---|
| `6x6/` | 6x6 | literal Algorithm 1 | full | 58.49 (4900) |
| `10x10/` | 10x10 | literal Algorithm 1 | full | 100.80 (2900) |
| `6x6_fig5/` | 6x6 | Fig. 5 fit | full | 61.13 (4100) |
| `10x10_fig5/` | 10x10 | Fig. 5 fit | full | 100.41 (4900) |
| `ablations/nosd_6x6/` | 6x6 | literal | no solved disjunctive arcs | 58.36 (1800) |
| `ablations/nomlpa_6x6/` | 6x6 | literal | no MLP_a | 58.47 (3300) |
| `ablations/nosd_10x10/` | 10x10 | literal | no solved disjunctive arcs | 100.59 (1300) |
| `ablations/nomlpa_10x10/` | 10x10 | literal | no MLP_a | 101.34 (1500) |

Best dispatching rule on the same validation sets: 6x6 MPTR 59.88, 10x10 MPSR 103.30.

Load with `torch.load(path, weights_only=False)["model"]` into `djssp.model.ActorCritic(cfg.model)`, where `cfg` comes
from `djssp.config.load_train_config(<folder>/config.yaml, [])`.
