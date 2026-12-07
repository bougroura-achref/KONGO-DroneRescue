"""[VPS version: --workers/--bw/--sched; defaults = original recipe]
Stage 2 of the training recipe: PPO fine-tuning of the 4-head imitation ensemble on the CPU.

Deterministic: W worker processes (1 thread each, fixed W) step fixed shards of batched simulators; the main
process gathers the shards in a fixed order and runs the update with THREADS threads. Training is split into
segments of SEG iterations; every segment starts fresh environments from seeds derived from (seed, segment),
so a segment resumed from its checkpoint reproduces the same weights as an uninterrupted run.

  first : train_ppo.py --students s0.pt,s1.pt,s2.pt,s3.pt --out OUT --segments 1
  resume: train_ppo.py --students ... --resume OUT/ckpt_01.pt --segments 2 --out OUT
  export: train_ppo.py --export OUT/ckpt_NN.pt --out OUT          -> OUT/policy.pt (agent ensemble format)
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn

W = 8            # worker processes (fixed: part of the recipe, not of the machine)
BW = 256         # environments per worker
T = 64           # steps per rollout
SEG = 25         # iterations per segment
POOL_N = 1000    # training levels per scenario
LR, CLR, CLIP, EPOCHS, MB, KL, WARM, TEMP, LAM = 1e-4, 5e-4, 0.1, 3, 16384, 0.01, 6, 5.0, 0.95


def pool_path(out):
    return os.path.join(out, "pool.npz")


def make_pool(out, seed):
    import gsim  # noqa: F401
    import common
    p = pool_path(out)
    if os.path.exists(p):
        return
    pairs = common.eval_seeds(POOL_N, seed=99000 + 1000 * seed + POOL_N)
    d = gsim.gen_levels(pairs, procs=8)
    tmp = p + ".tmp.npz"
    np.savez_compressed(tmp, **d)
    os.replace(tmp, p)


def worker(wid, seed, seg, out, conn, small, bw):
    global BW, T
    BW = bw
    if small:
        BW, T = 32, 16
    torch.set_num_threads(1)
    import gsim
    import gteach
    import levels
    import policy as _pol
    import fastpool
    from ppo_gpu import Heads, Critic, priv
    fastpool.install(_pol)
    pool = dict(np.load(pool_path(out)))
    npool = len(pool["scal"])
    rng = np.random.default_rng([seed, seg, wid])
    fe = _pol.Policy().eval()
    G = gsim.GSim(levels.subset(pool, rng.choice(npool, BW, replace=False)), "cpu", seed=(seed * 1009 + seg) * 64 + wid)
    gen = torch.Generator()
    gen.manual_seed((seed * 7919 + seg) * 64 + wid)
    actor, critic = None, Critic()
    state = torch.zeros(BW, _pol.NS, 32, 32)
    local, glob, vec = G.obs()
    with torch.no_grad():
        feat, mem, v, _ = fe.core(local, glob, vec, state)
    pv = priv(G)
    while True:
        msg = conn.recv()
        if msg is None:
            break
        asd, csd = msg
        if actor is None:
            n = 1 + max(int(k.split(".")[1]) for k in asd if k.startswith("heads."))
            actor = Heads([{"mlp." + k[len("heads.0."):]: t for k, t in asd.items() if k.startswith("heads.0.")}] * n)
        actor.load_state_dict(asd)
        critic.load_state_dict(csd)
        bf, bp, ba, blp, bv, br, bd, fin = [], [], [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(T):
                logits = actor(feat) / TEMP
                a = torch.multinomial(torch.softmax(logits, 1), 1, generator=gen).squeeze(1)
                lp = torch.log_softmax(logits, 1).gather(1, a[:, None]).squeeze(1)
                val = critic(feat, pv)
                state = gteach.make_state(mem, v, a)
                M = G.max_ret.float()
                r, end = G.step(a)
                bf.append(feat.half()); bp.append(pv.half()); ba.append(a.to(torch.uint8)); blp.append(lp)
                bv.append(val); br.append(r.float() / M); bd.append(end)
                if bool(end.any()):
                    fin.append(torch.stack([G.scores()[end].float(), G.cfg_id[end].float()], 1))
                    k = int(end.sum())
                    G.reset_where(end, levels.subset(pool, rng.choice(npool, k, replace=False)))
                    state[end] = 0
                local, glob, vec = G.obs()
                feat, mem, v, _ = fe.core(local, glob, vec, state)
                pv = priv(G)
            lastv = critic(feat, pv)
        conn.send(dict(f=torch.stack(bf), p=torch.stack(bp), a=torch.stack(ba), lp=torch.stack(blp),
                       v=torch.stack(bv), r=torch.stack(br), d=torch.stack(bd), lastv=lastv,
                       fin=torch.cat(fin) if fin else torch.zeros(0, 2)))


def update(actor, critic, oa, oc, outs, it, seed, epochs=EPOCHS):
    fs, ps, as_, lps, As, Rs = [], [], [], [], [], []
    for o in outs:
        r, vals, d = o["r"], o["v"], o["d"].float()
        adv = torch.zeros_like(r)
        last = torch.zeros(r.shape[1])
        for t in range(r.shape[0] - 1, -1, -1):
            nv = o["lastv"] if t == r.shape[0] - 1 else vals[t + 1]
            nt = 1 - d[t]
            last = r[t] + nv * nt - vals[t] + LAM * nt * last
            adv[t] = last
        fs.append(o["f"].flatten(0, 1)); ps.append(o["p"].flatten(0, 1)); as_.append(o["a"].flatten(0, 1))
        lps.append(o["lp"].flatten(0, 1)); As.append(adv.flatten()); Rs.append((adv + vals).flatten())
    f = torch.cat(fs).float(); p = torch.cat(ps).float(); a = torch.cat(as_).long(); lp0 = torch.cat(lps)
    A = torch.cat(As); R = torch.cat(Rs)
    A = (A - A.mean()) / (A.std() + 1e-8)
    n = len(f)
    kls, cls = [], []
    g = torch.Generator()
    g.manual_seed(seed * 100003 + it)
    stop = False
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, MB):
            b = perm[i:i + MB]
            closs = F.mse_loss(critic(f[b], p[b]), R[b])
            oc.zero_grad(); closs.backward(); oc.step()
            cls.append(closs.item())
            if it <= WARM:
                continue
            lp = torch.log_softmax(actor(f[b]) / TEMP, 1).gather(1, a[b, None]).squeeze(1)
            ratio = torch.exp(lp - lp0[b])
            pl = -torch.min(ratio * A[b], ratio.clamp(1 - CLIP, 1 + CLIP) * A[b]).mean()
            oa.zero_grad(); pl.backward(); nn.utils.clip_grad_norm_(actor.parameters(), 0.5); oa.step()
            kl = (lp0[b] - lp.detach()).mean().item()
            kls.append(kl)
            if kl > 1.5 * KL:
                stop = True
                break
        if stop:
            break
    return n, float(np.mean(cls)), float(np.mean(kls)) if kls else 0.0


def export(ckpt, out):
    """Write the actor as the agent's ensemble state dict (head 0 -> mlp.*, head i -> heads.{i-1}.*)."""
    import policy as _pol
    ck = torch.load(ckpt, weights_only=True)
    sd = dict(_pol.Policy().state_dict())
    for k, v in ck["actor"].items():
        i, rest = k.split(".", 2)[1], k.split(".", 2)[2]
        if i == "0":
            sd["mlp." + rest] = v
        else:
            sd[f"heads.{int(i) - 1}.{rest}"] = v
    torch.save(sd, os.path.join(out, "policy.pt"))
    return sd


def main():
    global W, SEG, POOL_N, MB
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--segments", type=int, default=1, help="run up to (and including) this segment index")
    ap.add_argument("--resume", default="")
    ap.add_argument("--export", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=5)
    ap.add_argument("--small", action="store_true", help="tiny settings for determinism tests")
    ap.add_argument("--workers", type=int, default=W, help="rollout worker processes (part of the recipe)")
    ap.add_argument("--bw", type=int, default=BW, help="environments per worker (part of the recipe)")
    ap.add_argument("--sched", default="const", help="const: lr 1e-4 / 3 epochs; bd: lr 5e-5 / 2 epochs up to it 300, then 1e-4 / 3")
    args = ap.parse_args()
    W = args.workers
    if args.small:
        W, SEG, POOL_N, MB = 3, 2, 40, 512
    recipe = dict(workers=W, bw=args.bw, sched=args.sched, seed=args.seed, threads=args.threads)
    os.makedirs(args.out, exist_ok=True)
    if args.export:
        export(args.export, args.out)
        return
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    import gsim
    from ppo_gpu import Heads, Critic
    make_pool(args.out, args.seed)
    sds = [torch.load(p, weights_only=True, map_location="cpu") for p in args.students.split(",")]
    actor, critic = Heads(sds), Critic()
    oa = torch.optim.Adam(actor.parameters(), lr=LR)
    oc = torch.optim.Adam(critic.parameters(), lr=CLR)
    seg0 = 1
    if args.resume:
        ck = torch.load(args.resume, weights_only=True)
        actor.load_state_dict(ck["actor"]); critic.load_state_dict(ck["critic"])
        oa.load_state_dict(ck["oa"]); oc.load_state_dict(ck["oc"])
        seg0 = ck["segment"] + 1
        if ck.get("recipe", recipe) != recipe:
            raise SystemExit(f"recipe mismatch: checkpoint {ck.get('recipe')} vs now {recipe}")
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    ctx = mp.get_context("spawn")
    for seg in range(seg0, args.segments + 1):
        pipes, procs = [], []
        for w in range(W):
            a, b = ctx.Pipe()
            pr = ctx.Process(target=worker, args=(w, args.seed, seg, args.out, b, args.small, args.bw), daemon=True)
            pr.start()
            pipes.append(a); procs.append(pr)
        for it in range((seg - 1) * SEG + 1, seg * SEG + 1):
            t0 = time.time()
            asd = {k: v.clone() for k, v in actor.state_dict().items()}
            csd = {k: v.clone() for k, v in critic.state_dict().items()}
            for c in pipes:
                c.send((asd, csd))
            outs = [c.recv() for c in pipes]
            t_roll = time.time() - t0
            lr, ep = (5e-5, 2) if (args.sched == "bd" and it <= 300) else (LR, EPOCHS)
            for g in oa.param_groups:
                g["lr"] = lr
            n, cl, kl = update(actor, critic, oa, oc, outs, it, args.seed, ep)
            fa = torch.cat([o["fin"] for o in outs]).numpy()
            rec = dict(it=it, seg=seg, n=n, closs=round(cl, 5), kl=round(kl, 5), n_ep=len(fa),
                       train_iqm=round(gsim.iqm(fa[:, 0]), 2) if len(fa) else None,
                       sec=round(time.time() - t0, 1), roll_sec=round(t_roll, 1), lr=lr, epochs=ep)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            if it % args.save_every == 0:
                torch.save(actor.state_dict(), os.path.join(args.out, f"actor_{it}.pt"))
        for c in pipes:
            c.send(None)
        for pr in procs:
            pr.join()
        torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), oa=oa.state_dict(), oc=oc.state_dict(),
                        segment=seg, it=seg * SEG, recipe=recipe), os.path.join(args.out, f"ckpt_{seg:02d}.pt"))


if __name__ == "__main__":
    main()
