"""Copy the 162 public benchmark instances from a JSPLIB clone and write data/benchmarks/bks.csv.

Usage: python scripts/prepare_benchmarks.py [path/to/JSPLIB]

Source: https://github.com/tamy0612/JSPLIB (instances.json gives the optimum, or
lower/upper bounds for open instances). ``bks`` is the optimum when known, else
the best known upper bound listed there.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("abz", "ft", "la", "orb", "swv", "ta", "yn")


def family(name: str) -> str:
    return re.match(r"[a-z]+", name).group(0)


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "benchmarks" / "raw" / "JSPLIB"
    meta = json.loads((src / "instances.json").read_text(encoding="utf-8"))
    try:
        commit = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except Exception:
        commit = "unknown"
    out_dir = ROOT / "data" / "benchmarks" / "instances"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in meta:
        name = str(item["name"])
        if family(name) not in FAMILIES:
            continue
        shutil.copyfile(src / item["path"], out_dir / name)
        opt = item.get("optimum")
        bounds = item.get("bounds") or {}
        lower = opt if opt is not None else bounds.get("lower")
        upper = opt if opt is not None else bounds.get("upper")
        # ta71-80 have no bounds in JSPLIB; the paper reports them as raw makespans only (Fig. 10)
        as_int = lambda v: "" if v is None else int(v)  # noqa: E731
        rows.append(dict(name=name, family=family(name), jobs=int(item["jobs"]), machines=int(item["machines"]),
                         bks=as_int(upper), optimal=opt is not None, lower=as_int(lower), upper=as_int(upper),
                         source=f"JSPLIB instances.json @ {commit[:12]}"))
    rows.sort(key=lambda r: (FAMILIES.index(r["family"]), int(re.sub(r"\D", "", r["name"]) or 0)))
    with open(ROOT / "data" / "benchmarks" / "bks.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} instances, {sum(r['optimal'] for r in rows)} with proven optimum")


if __name__ == "__main__":
    main()
