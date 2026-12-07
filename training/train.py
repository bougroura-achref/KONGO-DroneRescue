"""Train the DroneRescue policy by imitation (behaviour cloning + DAgger) of an observation-only teacher.

Usage: THREADS=4 bash run_pinned.sh train.py --seed 0 --out runs/example
All data (teacher demonstrations included) is generated here from training seeds.
"""
import determinism  # noqa: F401  (must load before numpy/torch)

import argparse
import json
import time
from pathlib import Path

determinism.require_pinned()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from common import BatchRunner, expert_batch, make_state, run_eval, eval_seeds, summarize  # noqa: E402
from policy import Policy  # noqa: E402


def collect(model, rng, n_episodes, beta, B=40):
    """Roll out a mixture of teacher and student; label every visited state with the teacher."""
    runner = BatchRunner(B, rng)
    feats, labels = [], []
    while len(runner.results) < n_episodes:
        idx = runner.active()
        local, glob, vec, state = runner.inputs(idx)
        feat, mem, v, acts = expert_batch(model, local, glob, vec, state)
        feats.append(feat.numpy().copy())
        labels.append(acts.copy())
        if beta < 1.0:
            with torch.no_grad():
                student = model.mlp(feat).argmax(1).numpy()
            use_t = rng.random(len(idx)) < beta
            acts = np.where(use_t, acts, student)
        runner.step(idx, acts, make_state(mem, v, acts))
    return np.concatenate(feats), np.concatenate(labels), runner.results


def fit(model, X, Y, epochs, rng, lr=1e-3, bs=1024):
    opt = torch.optim.Adam(model.mlp.parameters(), lr=lr)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y.astype(np.int64))
    n = len(Xt)
    steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for ep in range(epochs):
        perm = torch.from_numpy(rng.permutation(n))
        tot, correct = 0.0, 0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            logits = model.mlp(Xt[b])
            loss = F.cross_entropy(logits, Yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(b)
            correct += int((logits.argmax(1) == Yt[b]).sum())
        print(f"    epoch {ep}: loss {tot / n:.4f} acc {correct / n:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes0", type=int, default=600)
    ap.add_argument("--dagger_iters", type=int, default=6)
    ap.add_argument("--dagger_episodes", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--eval", type=int, default=0, help="episodes per config for a final local evaluation")
    args = ap.parse_args()
    determinism.seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    model = Policy()
    t0 = time.time()

    X, Y, res = collect(model, rng, args.episodes0, beta=1.0)
    print(f"teacher: {len(X)} samples, score {summarize(res)['all']:.2f}  [{time.time() - t0:.0f}s]", flush=True)
    fit(model, X, Y, args.epochs * 2, rng)
    for it in range(1, args.dagger_iters + 1):
        beta = 0.5 ** it
        Xn, Yn, res = collect(model, rng, args.dagger_episodes, beta=beta)
        X, Y = np.concatenate([X, Xn]), np.concatenate([Y, Yn])
        print(f"dagger {it} (beta {beta:.3f}): mixture score {summarize(res)['all']:.2f}, {len(X)} samples "
              f"[{time.time() - t0:.0f}s]", flush=True)
        fit(model, X, Y, args.epochs, rng, lr=5e-4)

    torch.save(model.state_dict(), args.out / "policy.pt")
    print(f"saved {args.out / 'policy.pt'} [{time.time() - t0:.0f}s]", flush=True)
    if args.eval:
        model.eval()
        res = run_eval(model, eval_seeds(args.eval, seed=999))
        s = summarize(res)
        print(json.dumps(s, indent=1))
        (args.out / "eval.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
