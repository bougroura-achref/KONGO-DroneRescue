"""PPO fine-tuning of the MLP head(s) on top of the fixed feature extractor, with the batched simulator.

Each iteration runs B full episodes (fresh training levels) in lockstep; returns are exact (no bootstrap).
The critic is asymmetric: it also sees privileged simulator state (training only; never in the agent).
python ppo_gpu.py --init ens:runs/v8s0/policy.pt,... --out runs_ppo/x --iters 100
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import gsim
import gteach
import levels
import policy as _pol

DEV = gteach.DEV


class Heads(nn.Module):
    """Sum of log-softmax over heads (the ensemble agent's decision rule)."""

    def __init__(self, sds, hidden=384):
        super().__init__()
        self.heads = nn.ModuleList()
        for sd in sds:
            h = nn.Sequential(nn.Linear(_pol.FEAT_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                              nn.Linear(hidden, 13))
            h.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("mlp.")})
            self.heads.append(h)

    def forward(self, f):
        out = 0
        for h in self.heads:
            out = out + torch.log_softmax(h(f), 1)
        return out


NPRIV = 12


def priv(G):
    B = G.B
    w = (G.ss == 0)
    T = G.max_steps.float()
    M = G.max_ret.float()
    return torch.stack([
        G.t.float() / T, (T - G.t.float()) / 400, w.sum(1).float() / 14, (G.ss == 1).sum(1).float() / 3,
        torch.where(w, G.sc * 20, 0).sum(1).float() / M, G.rescued.float() / 14,
        G.ret.float() / M, G.battery.float() / 1000, G.health.float() / 100,
        (G.pos == G.base).all(1).float(), G.cfg_id.float() / 3, G.n_surv.float() / 14], 1)


class Critic(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(_pol.FEAT_DIM + NPRIV, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                 nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, f, p):
        return self.net(torch.cat([f, p], 1)).squeeze(1)


@torch.no_grad()
def collect(lv, fe, actor, critic, seed, temp=1.0):
    G = gsim.GSim(lv, DEV, seed=seed)
    B = G.B
    gen = torch.Generator(device=DEV)
    gen.manual_seed(seed + 99)
    state = torch.zeros(B, _pol.NS, 32, 32, device=DEV)
    local, glob, vec = G.obs()
    buf = dict(f=[], p=[], a=[], lp=[], v=[], r=[], act=[])
    M = G.max_ret.float()
    while not bool(G.done.all()):
        act = ~G.done
        feat, mem, v, _ = fe.core(local, glob, vec, state)
        logits = actor(feat)
        probs = torch.softmax(logits / temp, 1)
        a = torch.multinomial(probs, 1, generator=gen).squeeze(1)
        lp = torch.log_softmax(logits / temp, 1).gather(1, a[:, None]).squeeze(1)
        pv = priv(G)
        val = critic(feat, pv)
        state = gteach.make_state(mem, v, a)
        r, end = G.step(a)
        buf["f"].append(feat.half()); buf["p"].append(pv.half()); buf["a"].append(a.to(torch.uint8))
        buf["lp"].append(lp); buf["v"].append(val); buf["r"].append(r.float() / M); buf["act"].append(act)
        local, glob, vec = G.obs()
    out = {k: torch.stack(v) for k, v in buf.items()}   # (T,B,...)
    return out, G


def gae(r, v, act, lam=0.95, gamma=1.0):
    T, B = r.shape
    adv = torch.zeros_like(r)
    last = torch.zeros(B, device=r.device)
    for t in range(T - 1, -1, -1):
        nv = v[t + 1] * act[t + 1].float() if t + 1 < T else torch.zeros(B, device=r.device)
        delta = r[t] + gamma * nv - v[t]
        last = delta + gamma * lam * last * (act[t + 1].float() if t + 1 < T else 0)
        adv[t] = last
    adv = adv * act.float()
    return adv, adv + v


def evaluate(fe, actor, lv, seed=0):
    from types import SimpleNamespace
    G = gsim.GSim(lv, DEV, seed=seed)
    B = G.B
    state = torch.zeros(B, _pol.NS, 32, 32, device=DEV)
    local, glob, vec = G.obs()
    with torch.no_grad():
        while not bool(G.done.all()):
            feat, mem, v, _ = fe.core(local, glob, vec, state)
            a = actor(feat).argmax(1)
            state = gteach.make_state(mem, v, a)
            G.step(a)
            local, glob, vec = G.obs()
    sc = G.scores().cpu().numpy()
    info = dict(cfg=G.cfg_id.cpu().numpy(), crashed=G.crashed.cpu().numpy())
    return gteach.summary(sc, info), sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--B", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--clr", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--mb", type=int, default=8192)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--kl", type=float, default=0.01)
    ap.add_argument("--warm", type=int, default=3, help="critic-only iterations first")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--pool", default="train4000")
    ap.add_argument("--evalset", default="big500")
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    paths = args.init.split(":", 1)[1].split(",")
    sds = [torch.load(os.path.join(gsim.WORK, p), weights_only=True, map_location="cpu") for p in paths]
    fe = _pol.Policy().to(DEV).eval()
    actor = Heads(sds).to(DEV)
    critic = Critic().to(DEV)
    oa = torch.optim.Adam(actor.parameters(), lr=args.lr)
    oc = torch.optim.Adam(critic.parameters(), lr=args.clr)
    pool = levels.load(args.pool)
    evl = levels.load(args.evalset)
    npool = len(pool["scal"])
    rng = np.random.default_rng(args.seed)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    s0, _ = evaluate(fe, actor, evl, seed=12345)
    print("init eval", s0, flush=True)
    log.write(json.dumps(dict(it=0, eval=s0)) + "\n")
    best = s0["iqm"]
    t0 = time.time()
    for it in range(1, args.iters + 1):
        idx = rng.choice(npool, args.B, replace=False)
        lv = levels.subset(pool, idx)
        buf, G = collect(lv, fe, actor, critic, seed=args.seed * 100000 + it, temp=args.temp)
        adv, ret = gae(buf["r"], buf["v"], buf["act"], lam=args.lam)
        m = buf["act"]
        f = buf["f"][m].float(); p = buf["p"][m].float(); a = buf["a"][m].long(); lp0 = buf["lp"][m]
        A = adv[m]; R = ret[m]
        A = (A - A.mean()) / (A.std() + 1e-8)
        n = len(f)
        kls, cls, pls = [], [], []
        stop = False
        for ep in range(args.epochs):
            perm = torch.randperm(n, device=DEV)
            for i in range(0, n, args.mb):
                b = perm[i:i + args.mb]
                vpred = critic(f[b], p[b])
                closs = F.mse_loss(vpred, R[b])
                oc.zero_grad(); closs.backward(); oc.step()
                cls.append(float(closs))
                if it <= args.warm:
                    continue
                logits = actor(f[b]) / args.temp
                lpa = torch.log_softmax(logits, 1)
                lp = lpa.gather(1, a[b, None]).squeeze(1)
                ratio = torch.exp(lp - lp0[b])
                pl = -torch.min(ratio * A[b], ratio.clamp(1 - args.clip, 1 + args.clip) * A[b]).mean()
                ent = -(lpa.exp() * lpa).sum(1).mean()
                loss = pl - args.ent * ent
                oa.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(actor.parameters(), 0.5); oa.step()
                with torch.no_grad():
                    kl = float((lp0[b] - lp).mean())
                kls.append(kl); pls.append(float(pl))
                if kl > 1.5 * args.kl:
                    stop = True
                    break
            if stop:
                break
        sc = G.scores().cpu().numpy()
        rec = dict(it=it, train_iqm=round(gsim.iqm(sc), 2), n=n, closs=round(float(np.mean(cls)), 5),
                   kl=round(float(np.mean(kls)), 5) if kls else 0, ep=ep, sec=round(time.time() - t0))
        if it % args.eval_every == 0 or it == args.iters:
            s, _ = evaluate(fe, actor, evl, seed=12345)
            rec["eval"] = s
            torch.save(actor.state_dict(), os.path.join(args.out, f"actor_{it}.pt"))
            if s["iqm"] > best:
                best = s["iqm"]
                torch.save(actor.state_dict(), os.path.join(args.out, "actor_best.pt"))
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()


if __name__ == "__main__":
    main()
