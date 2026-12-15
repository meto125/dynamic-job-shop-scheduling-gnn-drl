# Build step 10 check: static GA and TS on 100 random 6x6 instances

Instances: `make_dataset(4242, 6, 6, 100)`, p ~ U{1..10}. OPT from CP-SAT (all proven optimal). RSE = mean (C - OPT) / OPT; OR = share of instances solved to optimality. Every schedule passed the validator.

Paper, Table IV (6x6): TS RSE 0.64%, MPTR 10.29%, proposed method 9.00%.

| Method | Decoder | Time limit (s) | RSE (%) | OR (%) | Evaluations per instance |
|---|---|---|---|---|---|
| Best PDR (MPTR) | - | - | 11.64 | 2 | - |
| TS | nondelay | 1 | 4.40 | 20 | 13688 |
| TS | semiactive | 1 | 0.40 | 84 | 41438 |
| GA | nondelay | 1 | 2.66 | 35 | 14115 |
| GA | semiactive | 1 | 2.43 | 44 | 44997 |
| TS | nondelay | 0.05 | 4.64 | 16 | 660 |
| TS | semiactive | 0.05 | 0.43 | 83 | 2055 |
| GA | nondelay | 0.05 | 2.68 | 35 | 755 |
| GA | semiactive | 0.05 | 3.74 | 26 | 2274 |
