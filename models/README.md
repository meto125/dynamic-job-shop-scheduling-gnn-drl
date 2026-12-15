# Trained models

`6x6/`: the 6x6 model used in the experiments (literal Algorithm 1 loss setup, seed 0, 5,000 iterations).
- `best.pt`: the reported checkpoint, iteration 4900, validation mean makespan 58.49 (DECISIONS T3).
- `last.pt`: iteration 5000.
- `config.yaml`, `metrics.csv`, `val0.txt`: the run's settings and training log.

Load with `torch.load(path, weights_only=False)["model"]` into `djssp.model.ActorCritic(cfg.model)`.
