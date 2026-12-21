# Liu & Huang (2023) replication: GNN + PPO for dynamic job-shop scheduling

A from-scratch replication of

> C.-L. Liu and T.-H. Huang, "Dynamic Job-Shop Scheduling Problems Using Graph Neural Network and Deep Reinforcement Learning," *IEEE Trans. Systems, Man, and Cybernetics: Systems* 53(11):6836–6848, 2023. DOI 10.1109/TSMC.2023.3287655.

The specification is [SPEC.md](SPEC.md). Every choice the paper leaves open, and every deviation, is in [DECISIONS.md](DECISIONS.md).

**Status:** build steps 1–10 of SPEC §11 are done (simulator, baselines, features, model, PPO, batched rollouts), with 75 passing tests. The step-7 check is in [results/step7_ab.md](results/step7_ab.md). Step 9 is done: the 6×6 and 10×10 models are trained with both loss setups ([results/full_6x6_ab.md](results/full_6x6_ab.md), [results/full_10x10_ab.md](results/full_10x10_ab.md)), and the E7 ablation variants are retrained ([results/ablations_validation.md](results/ablations_validation.md)). All models are in [models/](models/README.md). Step 10 is done: GA and TS, static and with dynamic re-planning (`djssp/baselines/`). Step 11 is done: the experiments E2–E7 and the extra metrics, with all results in **[results/REPORT.md](results/REPORT.md)**.

## Differences from the paper you should know about

- **PyTorch Geometric instead of DGL** (DGL is hard to install now). The GNN is written by hand on top of PyG's data batching and scatter utilities.
- **Loss scaling (DECISIONS T4).** The main model ("Proposed") uses Algorithm 1 as written: raw returns, and every loss term summed over all steps of all episodes. The paper's Fig. 5 loss and entropy curves fit a different setup (returns z-scored per episode, loss terms averaged per episode), so our loss curves are on a much larger scale than Fig. 5. That setup is available with `--set ppo.return_norm=episode ppo.loss_reduction=episode_mean`, but on 6×6 it learned far worse: best validation makespan 61.1 against 58.5 (`results/full_6x6_ab.md`). Models trained that way are reported as an extra row, "Proposed (Fig. 5 setup)", in every experiment.
- **Model selection (DECISIONS T3).** Results are reported for the checkpoint with the best greedy mean makespan on a fixed 100-instance static validation set, evaluated every 100 iterations. The paper does not say how it selected models.
- **GA and TS** are textbook versions (the paper gives no details), with the time budget of SPEC §6.2. TS evaluates semi-active schedules rather than the SPEC's non-delay decoding, which kept it far from the paper's TS quality (4.4% vs 0.4% above OPT on 6×6; DECISIONS M1b, `results/step10_search_check.md`). Both get the model's own time on each instance. With fast decoders that is thousands of evaluations, so our GA and TS are much stronger than the paper's at large sizes (12×12: GA 5.1% above OPT against the paper's ≈ 45%, TS 3.3% against 7.1%). In dynamic runs the 50 ms floor per re-plan usually gives them more total time than the model (DECISIONS M2b).
- **OPT** uses OR-Tools CP-SAT instead of CPLEX. It proves every static test instance optimal and is far faster than the paper's CPLEX: 0.8 s per 12×12 instance, about 1.3× the model's time rather than the paper's 10×.
- **Test instances** are our own (the paper's are not published), from seeds kept apart from training and validation (DECISIONS S3).

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

```powershell
.\.venv\Scripts\python.exe -m pip install torch_geometric ortools numpy scipy pandas matplotlib pyyaml pytest tensorboard
```

Benchmarks: the 162 public instances (abz, ft, la, orb, swv, ta, yn) are in `data/benchmarks/instances/`, copied from [JSPLIB](https://github.com/tamy0612/JSPLIB) by `scripts/prepare_benchmarks.py`, with optimum or best-known makespans in `data/benchmarks/bks.csv`. JSPLIB lists no bounds for ta71–80; the paper reports those as raw makespans only. A few open instances have slightly better published upper bounds than JSPLIB lists, which moves their RSE by at most about 0.3%. `scripts/verify_benchmarks.py` checks every instance against an independent source, [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/jobshopinfo.html): the 82 classic instances against its `jobshop1.txt`, and ta01–80 by regenerating them with Taillard's published generator and seeds. All 162 match.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

`tests/test_trained_model.py` checks the trained models themselves, one question per test (about 30 s):
feasible schedules, a validator that rejects broken ones, the same answer every time, the saved
results reproduce exactly, never better than the proven optimum, better than the rules on average,
runs on a size it never saw, and no peeking at future arrivals or breakdowns.

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_trained_model.py -v
```

## Demo

One test instance in a few seconds: MPTR, the model, the model with sampling, tabu search and (static)
the CP-SAT optimum, with makespans, times, the validator's verdict and Gantt charts in `results/demo/`.
The numbers match the saved experiment results for the same instance.

```powershell
.\.venv\Scripts\python.exe scripts\demo.py              # static 10x10, test instance 0
.\.venv\Scripts\python.exe scripts\demo.py --dynamic    # dynamic 10x10, test instance 16
```

`--size`, `--index` pick another instance, `--samples 0` skips the sampled model, `--show` opens the chart.

## Training

```powershell
.\.venv\Scripts\python.exe scripts\train.py --config configs\train_6x6.yaml
```

Runs write `runs/<name>/metrics.csv` (per-iteration reward, makespan, losses, entropy, wall time, validation makespan), TensorBoard events, `best.pt` and `last.pt`.

## Experiments (SPEC §7, §8)

Each script appends to its CSV as instances finish and skips what is already there, so an interrupted run can simply be restarted. GA and TS get the model's time on each instance, so time measurements are only meaningful when nothing else heavy runs on the machine.

```powershell
.\.venv\Scripts\python.exe scripts\exp_static.py
```

```powershell
.\.venv\Scripts\python.exe scripts\exp_benchmarks.py
```

```powershell
.\.venv\Scripts\python.exe scripts\exp_dynamic.py
```

```powershell
.\.venv\Scripts\python.exe scripts\make_figures.py
```

- `exp_static.py`: E2, E3, E4 and the static half of E7. CP-SAT optima first (`results/static/opt.csv`), then every method on 100 instances per size, 4×4–12×12 (`results/static/runs.csv`). About 4 min on the development machine (1.5 min of CP-SAT, then 2.6 min).
- `exp_benchmarks.py`: E5, the 162 public instances with the 10×10 models (`results/benchmarks/runs.csv`). About 7 min; ta71–80 (100×20) take about 15 s per model run.
- `exp_dynamic.py`: E6, the dynamic half of E7 and the extra metrics. Every method on 500 dynamic instances per size (6×6, 8×8, 10×10), once as generated and once with the breakdowns removed (`results/dynamic/runs.csv`). About 20 min (54,000 schedules).
- `check_dynamic_budget.py`: reruns the dynamic GA and TS with their total time capped at the model's, and with no search at all, and rescores E6 (`results/dynamic_budget_check.md`, about 5 min; DECISIONS V3). Needs `exp_dynamic.py` first.
- `exp_sampling.py`: extra, not in the paper. The model as a schedule generator: best of 1 greedy + 50 sampled schedules at every re-planning point, against GA and TS given the same time (`results/sampling.md`, about 35 min; DECISIONS P1).
- `make_figures.py`: tables (`results/tables/`), figures (`results/figures/`) and `results/REPORT.md`, in a few seconds.

The three experiment scripts take `--workers` (default 6 parallel processes); `exp_static.py` and `exp_dynamic.py` also take `--sizes` and `--count`, and `exp_benchmarks.py` takes `--names`, for a smaller run.

## Layout

```
djssp/        instances, simulator, validator, features, model, PPO, baselines
configs/      training and evaluation configs
scripts/      train, prepare_benchmarks, verify_benchmarks, check_search_baselines,
              exp_static, exp_benchmarks, exp_dynamic, make_figures, demo, ...
models/       the trained models used in the experiments
results/      reports, experiment CSVs, tables and figures
tests/        one test file per build step
data/         benchmark instances and best-known makespans
```

## Hardware

Development machine: AMD Ryzen 7 5800H (8 cores / 16 threads), NVIDIA RTX 3060 Laptop GPU (6 GB), 16 GB RAM, Windows 11, PyTorch 2.11 (CUDA 12.8), PyG 2.8, OR-Tools 9.15.

Measured training speed (rollouts on 1 CPU thread, updates on the GPU; `scripts/profile_iteration.py`): 0.36 s per iteration for 6×6 and 0.88 s for 10×10, so a 5,000-iteration run takes about 30 min (6×6) or 75 min (10×10), plus about 1 min and 4 min of validation. Measured with two runs side by side: 27–32 min for 6×6 and 71–84 min for 10×10. Updates on the CPU instead of the GPU make 10×10 iterations about 3× slower.
