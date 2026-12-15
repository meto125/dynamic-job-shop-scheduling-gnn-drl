"""Check data/benchmarks/instances against an independent source, OR-Library (J. E. Beasley, MIT licence).

- The 82 classic instances (abz, ft, la, orb, swv, yn) are compared with OR-Library's jobshop1.txt.
- ta01-ta80 are regenerated with Taillard's published generator and seeds (OR-Library's jobshop2.txt),
  after checking the generator against the 4x4 example printed in that file.

    python scripts/verify_benchmarks.py            # downloads the two text files into data/benchmarks/raw/orlib
    python scripts/verify_benchmarks.py --offline  # uses files already there
"""
from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from djssp.instances import load_benchmark  # noqa: E402

ORLIB = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/"
INSTANCES = ROOT / "data" / "benchmarks" / "instances"


def matches(name: str, machines: np.ndarray, durations: np.ndarray) -> bool:
    path = INSTANCES / name
    if not path.exists():
        return False
    inst = load_benchmark(path)
    return (inst.machines.shape == machines.shape and np.array_equal(inst.machines, machines)
            and np.array_equal(inst.durations, durations))


def check_classic(text: str) -> list[str]:
    blocks = re.split(r"^\s*instance\s+(\S+)\s*$", text, flags=re.M)
    bad = []
    for name, body in zip(blocks[1::2], blocks[2::2]):
        lines = [line.split() for line in body.splitlines()]
        k = next(i for i, ln in enumerate(lines) if len(ln) == 2 and all(t.isdigit() for t in ln))
        n, m = map(int, lines[k])
        arr = np.array([list(map(int, ln)) for ln in lines[k + 1:k + 1 + n]]).reshape(n, m, 2)
        if not matches(name, arr[:, :, 0], arr[:, :, 1]):
            bad.append(name)
    count = len(blocks) // 2
    print(f"classic instances in jobshop1.txt: {count}; not matching the project's files: {bad or 'none'}")
    return bad if count == 82 else bad + ["<expected 82 instances>"]


def _unif(state: list[int], low: int, high: int) -> int:
    """Taillard (1993) Lehmer generator, as printed in jobshop2.txt."""
    m, a, b, c = 2147483647, 16807, 127773, 2836
    k = state[0] // b
    state[0] = a * (state[0] % b) - k * c
    if state[0] < 0:
        state[0] += m
    return low + int((state[0] / m) * (high - low + 1))


def taillard(time_seed: int, machine_seed: int, n_jobs: int, n_machines: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (machines, durations), shape (jobs, operations), machines 0-based."""
    t, s = [time_seed], [machine_seed]
    d = np.array([[_unif(t, 1, 99) for _ in range(n_machines)] for _ in range(n_jobs)])
    mach = np.tile(np.arange(1, n_machines + 1), (n_jobs, 1))
    for j in range(n_jobs):
        for i in range(n_machines):
            r = _unif(s, i + 1, n_machines) - 1
            mach[j, i], mach[j, r] = mach[j, r], mach[j, i]
    return mach - 1, d


def check_taillard(text: str) -> list[str]:
    mach, d = taillard(1166510396, 164000672, 4, 4)
    if (d.T.tolist() != [[54, 9, 38, 95], [34, 15, 19, 34], [61, 89, 28, 7], [2, 70, 87, 29]]
            or (mach.T + 1).tolist() != [[3, 4, 1, 1], [1, 1, 2, 3], [4, 2, 3, 2], [2, 3, 4, 4]]):
        print("generator does not reproduce the published 4x4 example")
        return ["<generator>"]
    data = text.split("********** data **********")[1].split("********** verification")[0]
    size, seeds = None, []
    for line in data.splitlines():
        h = re.match(r"\s*(\d+) jobs\s+(\d+) machines", line)
        if h:
            size = tuple(map(int, h.groups()))
            continue
        r = re.match(r"\s*(\d+)\s+(\d+)\s+ta", line)  # the file has a typo "ta4@" for ta42, so names come from order
        if r:
            seeds.append((int(r.group(1)), int(r.group(2)), *size))
    if len(seeds) != 80:
        return [f"<expected 80 seed pairs, found {len(seeds)}>"]
    bad = [f"ta{k:02d}" for k, (ts, ms, nj, nm) in enumerate(seeds, 1)
           if not matches(f"ta{k:02d}", *taillard(ts, ms, nj, nm))]
    print(f"Taillard instances regenerated from seeds: 80; not matching the project's files: {bad or 'none'}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "benchmarks" / "raw" / "orlib"))
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    folder = Path(args.dir)
    folder.mkdir(parents=True, exist_ok=True)
    texts = {}
    for fname in ("jobshop1.txt", "jobshop2.txt"):
        path = folder / fname
        if not args.offline:
            urllib.request.urlretrieve(ORLIB + fname, path)
        texts[fname] = path.read_text(encoding="ascii", errors="replace")
    bad = check_classic(texts["jobshop1.txt"]) + check_taillard(texts["jobshop2.txt"])
    print("OK: all 162 instances match OR-Library" if not bad else f"MISMATCH: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
