# Full 5,000-iteration training on 6x6: loss setup comparison (decision T4)

| Run | Val. makespan at 0 | Best val. makespan (iteration) | Final val. makespan | Mean of last 5 val. | Train makespan, first 100 it. | Train makespan, last 100 it. | s/iteration |
|---|---|---|---|---|---|---|---|
| Fig. 5 setup | 66.22 | 61.13 (4100) | 63.29 | 62.62 | 64.44 | 61.95 | 0.35 |
| Literal Algorithm 1 | 66.22 | 58.49 (4900) | 58.84 | 58.84 | 64.24 | 59.58 | 0.34 |

Baselines on the same validation instances (mean makespan):

| MPTR | MPSR | FIFO | SPT | LTPT | Random | LIFO | LPT | STPT | LPSR | LPTR |
|---|---|---|---|---|---|---|---|---|---|---|
| 59.88 | 60.35 | 61.87 | 62.53 | 62.99 | 63.79 | 65.77 | 66.14 | 67.25 | 67.98 | 68.40 |
