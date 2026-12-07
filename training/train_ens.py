"""Reproduce the 8-head ensemble: train eight imitation students (train.py) and merge their heads.

Usage: THREADS=4 bash run_pinned.sh train_ens.py --out runs/ens4
Each student is trained exactly as in train.py; the merged state dict is written to {out}/policy.pt.
"""
import determinism  # noqa: F401

import argparse
import os
import subprocess
import sys
from pathlib import Path

determinism.require_pinned()

import torch  # noqa: E402

# (seed, dagger_iters) of the eight students used in the ensemble
STUDENTS = [(0, 12), (1, 12), (2, 12), (3, 12), (4, 12), (5, 12), (6, 12), (7, 12)]


def merge(paths):
    from policy_ens_agent import EnsPolicy  # the exact policy.py of the agent zip
    sds = [torch.load(p, weights_only=True) for p in paths]
    merged = dict(sds[0])
    for i, sd in enumerate(sds[1:]):
        for k, v in sd.items():
            if k.startswith("mlp."):
                merged[f"heads.{i}.{k[4:]}"] = v
    m = EnsPolicy(len(paths))
    m.load_state_dict(merged)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    paths = []
    for seed, iters in STUDENTS:
        sub = args.out / f"student{seed}"
        cmd = [sys.executable, "-s", str(here / "train.py"), "--seed", str(seed), "--out", str(sub),
               "--epochs", "14", "--dagger_iters", str(iters), "--dagger_episodes", "500"]
        print("running", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, env=os.environ.copy(), cwd=here)
        paths.append(sub / "policy.pt")
    torch.save(merge(paths).state_dict(), args.out / "policy.pt")
    print("saved", args.out / "policy.pt", flush=True)


if __name__ == "__main__":
    main()
