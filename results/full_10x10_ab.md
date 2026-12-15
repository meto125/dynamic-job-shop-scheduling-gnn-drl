# Full 5,000-iteration training on 10x10: loss setup comparison (decision T4)

| Run | Val. makespan at 0 | Best val. makespan (iteration) | Final val. makespan | Mean of last 5 val. | Train makespan, first 100 it. | Train makespan, last 100 it. | s/iteration |
|---|---|---|---|---|---|---|---|
| Fig. 5 setup | 117.00 | 100.41 (4900) | 100.97 | 100.83 | 112.32 | 103.05 | 0.91 |
| Literal Algorithm 1 | 117.00 | 100.80 (2900) | 101.31 | 101.40 | 112.56 | 101.66 | 0.95 |

Baselines on the same validation instances (mean makespan):

| MPSR | MPTR | FIFO | SPT | Random | LTPT | LIFO | STPT | LPT | LPSR | LPTR |
|---|---|---|---|---|---|---|---|---|---|---|
| 103.30 | 103.67 | 107.66 | 107.67 | 111.32 | 112.74 | 113.20 | 118.71 | 119.75 | 120.16 | 120.81 |
