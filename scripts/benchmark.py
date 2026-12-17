#!/usr/bin/env python3
"""Check that all installed versions agree, then time them.

  python scripts/benchmark.py            full test (10 blocks, several minutes)
  python scripts/benchmark.py --quick    short check (1 block)

Run scripts/build.sh first. Versions that are not built or installed are skipped.
Timings are written to results/timings.csv; the published data in data/ are not touched.
"""
import argparse
import csv
import importlib.util
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC, BUILD = ROOT / "src", ROOT / "build"
ENV = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def versions():
    """Command of each version that can run here."""
    found = {}
    for name, stem in (("C++", "injector_cpp"), ("Rust", "injector_rs"), ("Go", "injector_go")):
        path = next((p for p in (BUILD / stem, BUILD / f"{stem}.exe") if p.exists()), None)
        if path:
            found[name] = [str(path)]
    if importlib.util.find_spec("numba"):
        found["Numba"] = [sys.executable, str(SRC / "injector_numba.py")]
    if shutil.which("julia"):
        found["Julia"] = ["julia", "-O3", "-t", "2", str(SRC / "injector.jl")]
    found["NumPy"] = [sys.executable, str(SRC / "injector_numpy.py")]
    return found


def call(cmd, *args):
    r = subprocess.run([*cmd, *map(str, args)], capture_output=True, text=True, env=ENV)
    if r.returncode:
        sys.exit(f"{cmd} failed:\n{r.stderr[-2000:]}")
    return r.stdout


def search(cmd, out, seed=1, threads=1, repeats=1):
    """Runs searches with the published settings; returns [total, variation, physics, selection] rows."""
    text = call(cmd, "run", 200, 300, 3, threads, seed, repeats, out)
    return [list(map(float, line.split()[1:])) for line in text.splitlines() if line.startswith("time")]


def check_agreement(cmds, tmp, n):
    sys.path.insert(0, str(SRC))
    import injector_numpy as model

    rng = np.random.default_rng(5)
    X = model.snap(model.LO + rng.random((n, 9)) * (model.HI - model.LO))
    np.savetxt(tmp / "genes.csv", X, delimiter=",", fmt="%.17g")
    results = {}
    for name, cmd in cmds.items():
        call(cmd, "eval", tmp / "genes.csv", tmp / "out.csv")
        results[name] = np.loadtxt(tmp / "out.csv", delimiter=",")[:, :3]
    base = next(iter(results))
    ok = True
    print(f"Largest relative difference from {base} on {n} designs:")
    for name, r in results.items():
        d = float(np.max(np.abs(r - results[base]) / np.abs(results[base])))
        ok &= d < 1e-12
        print(f"  {name:6s} {d:.1e}")
    return ok


def check_fronts(cmds, tmp, seeds):
    """The compiled versions share one random stream, so they must find the same designs."""
    ok, compiled = True, [k for k in cmds if k != "NumPy"]
    for seed in seeds:
        fronts = {}
        for name in compiled:
            search(cmds[name], tmp / "front.csv", seed)
            fronts[name] = np.loadtxt(tmp / "front.csv", delimiter=",")[:, :9]
        if not fronts:
            return ok
        base = next(iter(fronts.values()))
        same = all(f.shape == base.shape and np.allclose(f, base, rtol=0, atol=1e-9) for f in fronts.values())
        print(f"Seed {seed}: {len(base)} Pareto designs, compiled versions {'agree' if same else 'DIFFER'}")
        ok &= same
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--blocks", type=int, default=10)
    a = p.parse_args()
    cmds = versions()
    print("Versions:", ", ".join(cmds))
    blocks = 1 if a.quick else a.blocks
    rows, rng = [], np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        ok = check_agreement(cmds, tmp, 2000 if a.quick else 20000)
        ok &= check_fronts(cmds, tmp, [1] if a.quick else range(1, 6))
        for block in range(blocks):
            for name in rng.permutation(list(cmds)):
                # the first search of each process is discarded: it includes run-time compilation
                for rep, r in enumerate(search(cmds[name], tmp / "front.csv", repeats=4)[1:]):
                    rows.append([block, name, rep, *r])
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "timings.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["block", "code", "rep", "total", "variation", "physics", "selection"])
        w.writerows(rows)
    print("Median search time, one core:")
    for name in cmds:
        print(f"  {name:6s} {statistics.median(r[3] for r in rows if r[1] == name):.3f} s")
    if not ok:
        sys.exit("Versions disagree: see above.")


if __name__ == "__main__":
    main()
