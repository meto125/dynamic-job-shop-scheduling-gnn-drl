# Build step 7: 200-iteration A/B on 6x6

| Run | Val. makespan at 0 | Best val. makespan (iteration) | Final val. makespan | Mean of last 5 val. | Train makespan, first 10 it. | Train makespan, last 10 it. | s/iteration |
|---|---|---|---|---|---|---|---|
| Fig. 5 setup (default) | 66.22 | 62.71 (175) | 63.18 | 63.27 | 65.27 | 62.53 | 0.42 |
| Literal Algorithm 1 | 66.22 | 59.86 (125) | 60.04 | 60.24 | 65.20 | 61.59 | 0.42 |

Baselines on the same validation instances (mean makespan):

| MPTR | MPSR | FIFO | SPT | LTPT | Random | LIFO | LPT | STPT | LPSR | LPTR |
|---|---|---|---|---|---|---|---|---|---|---|
| 59.88 | 60.35 | 61.87 | 62.53 | 62.99 | 63.79 | 65.77 | 66.14 | 67.25 | 67.98 | 68.40 |
