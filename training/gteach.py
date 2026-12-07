"""Batched torch port of work/common.py `_expert_action` (v8 teacher) + GPU rollout/eval helpers.

Teacher options beyond v8 are added here with defaults that reproduce v8 exactly.
"""
import copy
import math

import numpy as np
import torch

import gsim  # noqa: F401  (sets sys.path to work/)
import policy as _pol
import common as _com

DEV = "cuda" if torch.cuda.is_available() else "cpu"
F_SURV, F_U1, F_U2, F_BASE, F_CHG = range(5)
PICKUP, DROPOFF, CHARGE, SCAN, HOVER = 8, 9, 10, 11, 12
DY = [-1, -1, 0, 1, 1, 1, 0, -1]
DX = [0, 1, 1, 1, 0, -1, -1, -1]

V8 = copy.deepcopy(_com.EXPERT_P)
V8.update(idle="", idle_th=0.0, idle_slope=0.0, sweep_t=0.0, sweep_d=0.0, scan_every=0)


def regime_params(P, vec, nb):
    """Per-sample parameter tensors: lg if map > 28, default if nb, else bo (blackout)."""
    Pd, Pb, Pl = P, dict(P, **P.get("bo", {})), dict(P, **P.get("lg", {}))
    lg = vec[:, 12] > 28
    nbm = nb > 0.5
    out = {}
    for k, v in P.items():
        if isinstance(v, (dict, str)):
            continue
        vd, vb, vl = float(Pd[k]), float(Pb[k]), float(Pl[k])
        if vd == vb == vl:
            out[k] = vd
        else:
            t = torch.where(lg, vl, torch.where(nbm, vd, vb))
            out[k] = t
    return out


def _first_argmax(v):
    m = v.max(1, keepdim=True).values
    w = (v == m).float() * torch.arange(8, 0, -1, device=v.device, dtype=torch.float32)
    return m.squeeze(1), w.argmax(1)


def teacher(patch, local, vec, feat, P, extra=None):
    """Vectorized v8 teacher. patch (B,5,3,3), local (B,8,15,15), vec (B,13), feat (B,F)."""
    B = patch.shape[0]
    dev = patch.device
    ucol = 5 * 9 + 5 + 18 + 8
    unexpl, last_scan = feat[:, ucol], feat[:, ucol + 1]
    nb = feat[:, -1] if _pol.ADAPT else torch.ones(B, device=dev)
    Q = regime_params(P, vec, nb)
    bat, carried, cap = vec[:, 4], vec[:, 6], vec[:, 7]
    wstr, t, T = vec[:, 9], vec[:, 10], vec[:, 11]
    steps_left = T - t
    dy = torch.tensor(DY, device=dev) + 1
    dx = torch.tensor(DX, device=dev) + 1
    nbp = patch[:, :, dy, dx]                    # (B,5,8)
    blocked = local[:, 0, 6:9, 6:9][:, dy, dx] > 0.5
    fire_nb = local[:, 4, 6:9, 6:9][:, dy, dx] > 0.5
    fire_c = local[:, 4, 7, 7] > 0.5
    fmul = torch.where(fire_nb & ~fire_c[:, None], torch.as_tensor(Q["fire_avoid"], device=dev).view(-1, 1)
                       if torch.is_tensor(Q["fire_avoid"]) else Q["fire_avoid"], 1.0)
    center = patch[:, :, 1, 1]

    def dist(f):
        c = center[:, f]
        return torch.where(c > 1e-5, torch.log(c.clamp(min=1e-30)) / math.log(_pol.GAMMA), torch.full_like(c, 1e9))

    NEG = torch.tensor(-1e30, device=dev)

    def go(f, tiebreak=True):
        v = nbp[:, f] * fmul
        vm = torch.where(blocked, NEG, v)
        m, best = _first_argmax(vm)
        thr = torch.clamp(center[:, f] * 1.0001, min=1e-5)
        ok = m > thr
        if tiebreak and P["tiebreak"] and f != F_U1:
            tol = m * (1 - P["tie_tol"])
            cand = (~blocked) & (vm >= tol[:, None])
            sec = torch.where(cand, nbp[:, F_U1], NEG)
            ms, sbest = _first_argmax(sec)
            use = (cand.sum(1) > 1) & (ms > 1e-5)
            best = torch.where(use, sbest, best)
        return ok, best

    at_base, at_chg, surv_here = local[:, 2, 7, 7] > 0.5, local[:, 3, 7, 7] > 0.5, local[:, 6, 7, 7] > 0.5
    dB, dC = dist(F_BASE), dist(F_CHG)
    cpm = 7 + carried + torch.where(wstr >= 2, wstr, 0.0)
    endgame = steps_left <= dB * Q["end_f"] + 3
    act = torch.full((B,), HOVER, dtype=torch.long, device=dev)
    decided = torch.zeros(B, dtype=torch.bool, device=dev)
    code = torch.zeros(B, dtype=torch.long, device=dev)
    ncode = [0]

    def put(cond, a):
        nonlocal act, decided, code
        ncode[0] += 1
        c = cond & ~decided
        act = torch.where(c, a if torch.is_tensor(a) else torch.full_like(act, a), act)
        code = torch.where(c, ncode[0], code)
        decided = decided | c

    put(at_base & (carried > 0), DROPOFF)
    put((at_base | at_chg) & (bat <= Q["charge_th"]) & (steps_left > dB + 10), CHARGE)
    put(surv_here & (carried < cap) & ~endgame, PICKUP)
    ok, a = go(F_CHG)
    put((bat < dC * cpm + Q["bat_margin"]) & ok, a)
    if P.get("scan_every", 0) and extra is not None:
        # periodic scan wherever the drone is (also on survivor runs / cargo trips / scanned ground)
        put(~endgame & (last_scan < 0.5) & (extra["since_scan"] >= Q["scan_every"]), SCAN)
    put((Q["scan_enroute"] > 0) & ~endgame & (last_scan < 0.5) & (unexpl * 50 >= Q["scan_enroute"]), SCAN)
    ok, a = go(F_BASE)
    eg = endgame | (carried >= cap)
    put(eg & ok, a)
    put(eg, HOVER)
    okS, aS = go(F_SURV)
    chase = (dist(F_SURV) <= Q["surv_maxd"]) | (center[:, F_U1] < 1e-5)
    if P.get("sweep_t", 0):
        # early sweep: before t < sweep_t * T only chase survivors within sweep_d
        chase = chase & ((t >= Q["sweep_t"] * T) | (dist(F_SURV) <= Q["sweep_d"]) | (center[:, F_U1] < 1e-5))
    put(okS & chase, aS)
    put((carried >= Q["carry_ret"]) & ok, a)
    if P.get("idle", "") and extra is not None:
        idle = idle_cond(P, Q, extra, t, T, carried, okS, center, dist)
        put(idle & ok, a)
        put(idle, HOVER)
    put((last_scan < 0.5) & (unexpl * 50 >= Q["scan_th"]), SCAN)
    okU, aU = go(F_U1)
    put(okU, aU)
    put(okS, aS)
    if P["u2"]:
        ok2, a2 = go(F_U2)
        put(ok2 & (dist(F_U2) <= Q["u2_maxd"]), a2)
    put(ok, a)
    if extra is not None:
        extra["code"] = code
    return act


def idle_cond(P, Q, extra, t, T, carried, okS, center, dist):
    """Conditions under which the drone stops searching and waits at base (nothing carried, no known survivor)."""
    base = (carried < 0.5) & ~okS
    kind = P["idle"]
    if kind == "oracle":
        return base & extra["no_unknown_alive"]
    if kind == "frac":
        return base & (extra["unsc_frac"] < Q["idle_th"])
    if kind == "time":
        return base & (t >= Q["idle_th"] * T)
    if kind == "frac_time":
        return base & (extra["unsc_frac"] < Q["idle_th"] + Q["idle_slope"] * (t / T))
    raise ValueError(kind)


def make_extra(G, mem, v, glob):
    """Global quantities for optional teacher rules (unscanned fraction) + privileged oracle flags."""
    wall, water, base, chg = glob[:, 0], glob[:, 1], glob[:, 2], glob[:, 3]
    cand = (1 - wall - water - base - chg) * (v[:, 3] < _pol.GAMMA ** 3.5).float()
    seen_s = mem[:, 4]
    u1 = cand * (1 - seen_s)
    frac = u1.sum((1, 2)) / cand.sum((1, 2)).clamp(min=1)
    smem = mem[:, 0].reshape(G.B, -1).gather(1, G.sp[:, :, 0] * 32 + G.sp[:, :, 1])
    unknown_alive = ((G.ss == 0) & (smem < 0.5)).any(1)
    return dict(unsc_frac=frac, no_unknown_alive=~unknown_alive)


def make_state(mem, v, acts):
    B = mem.shape[0]
    ls = (acts == SCAN).float().view(B, 1, 1, 1).expand(B, 1, 32, 32)
    return torch.cat([mem, ls, v], 1)


@torch.no_grad()
def rollout(lv, model=None, P=None, seed=0, mode="teacher", device=DEV, beta=1.0, collect=False, gen_seed=None,
            teacher_fn=None):
    """Run every level in lv once. mode: teacher | student | mix (DAgger with teacher prob beta).
    Returns per-episode scores (np) and optionally (feat, label) samples."""
    G = gsim.GSim(lv, device, seed=seed)
    if model is None:
        model = _pol.Policy()
    model = model.to(device).eval()
    P = P or V8
    tf = teacher_fn or teacher
    B = G.B
    state = torch.zeros(B, _pol.NS, 32, 32, device=device)
    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed) + 17)
    feats, labels = [], []
    local, glob, vec = G.obs()
    since = torch.full((B,), 100.0, device=device)
    while not bool(G.done.all()):
        act = ~G.done
        if mode == "student" and not collect:
            logits, state = model(local, glob, vec, state)
            acts = logits.argmax(1)
        else:
            feat, mem, v, patch = model.core(local, glob, vec, state)
            ex = make_extra(G, mem, v, glob) if P.get("idle") else None
            if P.get("scan_every"):
                ex = ex or {}
                ex["since_scan"] = since
            tacts = tf(patch, local, vec, feat, P, ex)
            if collect:
                feats.append(feat[act].half().cpu())
                labels.append(tacts[act].to(torch.uint8).cpu())
            if mode == "teacher":
                acts = tacts
            else:
                sacts = model.mlp(feat).argmax(1) if hasattr(model, "mlp") else model.head_logits(feat).argmax(1)
                if mode == "student":
                    acts = sacts
                else:
                    use_t = torch.rand(B, generator=rng, device=device) < beta
                    acts = torch.where(use_t, tacts, sacts)
            state = make_state(mem, v, acts)
        since = torch.where(acts == SCAN, 0.0, since + 1)
        G.step(acts)
        local, glob, vec = G.obs()
    sc = G.scores().cpu().numpy()
    info = dict(cfg=G.cfg_id.cpu().numpy(), crashed=G.crashed.cpu().numpy(), home=None,
                rescued_w=G.rescued_w.cpu().numpy(), t=G.t.cpu().numpy())
    if collect:
        return sc, info, torch.cat(feats), torch.cat(labels)
    return sc, info


def summary(sc, info):
    out = {"iqm": round(gsim.iqm(sc), 2)}
    for i, c in enumerate(gsim.CFG_NAMES):
        m = info["cfg"] == i
        if m.any():
            out[c] = round(gsim.iqm(sc[m]), 2)
    out["crash"] = round(float(info["crashed"].mean()) * 100, 1)
    return out
