"""Segment driver for train.json (KONGO, DroneRescue, final job #282 "soup_S").

Recipe:
  1. Eight imitation students (train.py via train_ens.STUDENTS, seeds 0..7, 12 DAgger rounds, 3 threads).
  2. PPO fine-tuning of the 8-head ensemble (train_ppo_v.py): 32 workers x 64 envs, schedule "bd", seed 0,
     update on 32 threads, 18 segments of 25 iterations (450 iterations). Training levels come from
     dronerescue.splits.sample_train_seed (common.py).
  3. Export: the agent weights are the element-wise mean of the exports of segments 12, 14 and 18.

  first : seg.py first --out {out}                                   -> {out}/checkpoint.pt (= ckpt/01.pt)
  resume: seg.py resume --start {start} --segment {index} --out {out} -> {out}/checkpoint.pt (= ckpt/{index}.pt)
  export: seg.py export --ckpt {ckpt} --out {out}                     -> {out}/policy.pt
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PPO = ["--workers", "32", "--bw", "64", "--sched", "bd", "--seed", "0", "--threads", "32", "--save_every", "25"]
STUDENT_THREADS = "3"
SOUP = [12, 14, 18]


def run(cmd, env=None):
    print("running", " ".join(map(str, cmd)), flush=True)
    subprocess.run([sys.executable, "-s"] + [str(c) for c in cmd], check=True, cwd=HERE, env=env or os.environ.copy())


def students(out):
    from train_ens import STUDENTS
    env = os.environ.copy()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "THREADS"):
        env[v] = STUDENT_THREADS
    paths = []
    for seed, iters in STUDENTS:
        sub = out / f"student{seed}"
        run([HERE / "train.py", "--seed", seed, "--out", sub, "--epochs", "14", "--dagger_iters", iters,
             "--dagger_episodes", "500"], env)
        paths.append(sub / "policy.pt")
    return paths


def stub_students(ckpt, out):
    """Resume only needs tensors of the right shapes (they are overwritten by the checkpoint)."""
    import torch
    actor = torch.load(ckpt, weights_only=True)["actor"]
    n = 1 + max(int(k.split(".")[1]) for k in actor)
    paths = []
    for i in range(n):
        sd = {"mlp." + k.split(".", 2)[2]: v for k, v in actor.items() if k.split(".")[1] == str(i)}
        p = out / f"stub{i}.pt"
        torch.save(sd, p)
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["first", "resume", "export"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", default="")
    ap.add_argument("--segment", type=int, default=1)
    ap.add_argument("--ckpt", default="")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    work = a.out / "run"
    if a.mode == "first":
        st = students(a.out / "students")
        run([HERE / "train_ppo_v.py", "--students", ",".join(map(str, st)), "--out", work, "--segments", 1] + PPO)
        shutil.copyfile(work / "ckpt_01.pt", a.out / "checkpoint.pt")
    elif a.mode == "resume":
        st = stub_students(a.start, a.out)
        run([HERE / "train_ppo_v.py", "--students", ",".join(map(str, st)), "--resume", a.start, "--out", work,
             "--segments", a.segment] + PPO)
        shutil.copyfile(work / f"ckpt_{a.segment:02d}.pt", a.out / "checkpoint.pt")
    else:
        import torch
        import train_ppo_v
        ck = Path(a.ckpt)
        sds = [train_ppo_v.export(str(ck.with_name(f"{s:02d}.pt")), str(a.out)) for s in SOUP[:-1]]
        sds.append(train_ppo_v.export(str(ck), str(a.out)))
        avg = {}
        for k, v in sds[0].items():
            if v.is_floating_point():
                avg[k] = sum(sd[k] for sd in sds) / len(sds)
            else:
                assert all(torch.equal(sd[k], v) for sd in sds), k
                avg[k] = v
        torch.save(avg, a.out / "policy.pt")
        print("saved", a.out / "policy.pt", flush=True)


if __name__ == "__main__":
    main()
