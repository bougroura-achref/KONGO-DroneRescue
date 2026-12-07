"""Shared rollout utilities: batched simulation, observation-only expert, scoring."""
import math

import numpy as np
import torch

from dronerescue.core import DroneRescueCore
from dronerescue.splits import sample_train_seed
import policy as _pol
from policy import GAMMA, Policy

CONFIG_NAMES = ["standard", "large", "inferno", "blackout"]
LOG_G = math.log(GAMMA)
DIRS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
PICKUP, DROPOFF, CHARGE, SCAN, HOVER = 8, 9, 10, 11, 12
F_SURV, F_U1, F_U2, F_BASE, F_CHG = range(5)
EXPERT_P = dict(scan_th=20, fire_avoid=0.3, bat_margin=100, charge_th=800, end_f=1.15, carry_ret=1, scan_enroute=30, surv_maxd=1e9, scan_bat=0, tiebreak=1, tie_tol=0.01, double_scan=0, u2=1, u2_maxd=1e9, bo=dict(scan_th=14, scan_enroute=20, carry_ret=2), lg=dict(scan_th=20, scan_enroute=20, carry_ret=2))


def obs_to_arrays(obs):
    st = obs["global_static"]
    h, w = st.shape[-2:]
    g = np.zeros((4, 32, 32), np.float32)
    g[0] = 1
    g[:, :h, :w] = st
    return obs["local"].astype(np.float32), g, obs["vector"].astype(np.float32)


MODE = ['']


def expert_action(patch, loc_c, blocked3, fire3, vec, unexpl, last_scan, P, last2=0.0):
    a = _expert_action(patch, loc_c, blocked3, fire3, vec, unexpl, last_scan, P, last2)
    return a


def _expert_action(patch, loc_c, blocked3, fire3, vec, unexpl, last_scan, P, last2=0.0):
    """Rule-based teacher that only uses what the network's feature extractor exposes."""
    bat, carried, cap = vec[4], vec[6], vec[7]
    wstr, t, T = vec[9], vec[10], vec[11]
    steps_left = T - t

    def dist(f):
        c = patch[f, 1, 1]
        return math.log(c) / LOG_G if c > 1e-5 else 1e9

    def go(f):
        c = patch[f, 1, 1]
        best, bv = None, max(c * 1.0001, 1e-5)
        vals = []
        for a, (dy, dx) in enumerate(DIRS):
            if blocked3[1 + dy, 1 + dx] > 0.5:
                continue
            v = patch[f, 1 + dy, 1 + dx]
            if fire3[1 + dy, 1 + dx] > 0.5 and fire3[1, 1] < 0.5:
                v = v * P['fire_avoid']
            vals.append((a, v))
            if v > bv:
                best, bv = a, v
        if best is None or not P['tiebreak'] or f == F_U1:
            return best
        # among (near-)equally short moves, prefer the one leading through unexplored ground
        tol = bv * (1 - P['tie_tol'])
        cand = [a for a, v in vals if v >= tol]
        if len(cand) > 1:
            sec = [patch[F_U1, 1 + DIRS[a][0], 1 + DIRS[a][1]] for a in cand]
            if max(sec) > 1e-5:
                best = cand[int(np.argmax(sec))]
        return best

    at_base, at_chg, surv_here = loc_c[2] > 0.5, loc_c[3] > 0.5, loc_c[6] > 0.5
    dB, dC = dist(F_BASE), dist(F_CHG)
    cpm = 7 + carried + (wstr if wstr >= 2 else 0)
    endgame = steps_left <= dB * P['end_f'] + 3
    if at_base and carried > 0:
        return DROPOFF
    if (at_base or at_chg) and bat <= P['charge_th'] and steps_left > dB + 10:
        return CHARGE
    if surv_here and carried < cap and not endgame:
        return PICKUP
    if P['scan_bat'] and last_scan < 0.5 and unexpl * 50 >= P['scan_enroute'] and bat >= dC * cpm + P['bat_margin'] * 0.6:
        return SCAN
    if P['double_scan'] and last_scan > 0.5 and last2 < 0.5 and not endgame and bat >= dC * cpm + P['bat_margin']:
        return SCAN
    if bat < dC * cpm + P['bat_margin']:
        a = go(F_CHG)
        if a is not None:
            return a
    if P['scan_enroute'] and not endgame and last_scan < 0.5 and unexpl * 50 >= P['scan_enroute']:
        return SCAN
    if endgame or carried >= cap:
        a = go(F_BASE)
        return HOVER if a is None else a
    a = go(F_SURV) if dist(F_SURV) <= P['surv_maxd'] or patch[F_U1, 1, 1] < 1e-5 else None
    if a is not None:
        return a
    if carried >= P['carry_ret']:
        a = go(F_BASE)
        if a is not None:
            return a
    if last_scan < 0.5 and unexpl * 50 >= P['scan_th']:
        return SCAN
    fl = (F_U1, F_SURV, F_U2, F_BASE) if P['u2'] and dist(F_U2) <= P['u2_maxd'] else (F_U1, F_SURV, F_BASE)
    for f in fl:
        a = go(f)
        if a is not None:
            return a
    return HOVER


class BatchRunner:
    """Runs B environments in lockstep; configs cycle across the four scenario types."""

    def __init__(self, B, rng, seeds=None):
        self.B = B
        self.rng = rng
        self.seed_list = list(seeds) if seeds is not None else None
        self.envs = [None] * B
        self.obs = [None] * B
        self.meta = [None] * B
        self.state = torch.zeros(B, _pol.NS, 32, 32)
        self.counter = 0
        self.results = []
        for i in range(B):
            self._reset(i)

    def _next(self):
        if self.seed_list is not None:
            if not self.seed_list:
                return None
            return self.seed_list.pop(0)
        cfg = CONFIG_NAMES[self.counter % 4]
        self.counter += 1
        return cfg, sample_train_seed(self.rng)

    def _reset(self, i):
        nxt = self._next()
        if nxt is None:
            self.envs[i] = None
            return
        cfg, seed = nxt
        env = DroneRescueCore(cfg)
        self.obs[i] = env.reset(seed)
        self.envs[i] = env
        self.meta[i] = (cfg, seed)
        self.state[i].zero_()

    def active(self):
        return [i for i in range(self.B) if self.envs[i] is not None]

    def inputs(self, idx):
        arrs = [obs_to_arrays(self.obs[i]) for i in idx]
        local = torch.from_numpy(np.stack([a[0] for a in arrs]))
        glob = torch.from_numpy(np.stack([a[1] for a in arrs]))
        vec = torch.from_numpy(np.stack([a[2] for a in arrs]))
        return local, glob, vec, self.state[idx]

    def step(self, idx, actions, new_state):
        self.state[idx] = new_state
        for j, i in enumerate(idx):
            env = self.envs[i]
            obs, r, term, trunc, info = env.step(int(actions[j]))
            self.obs[i] = obs
            if term or trunc:
                m = env.max_return()
                self.results.append(dict(config=self.meta[i][0], seed=self.meta[i][1], ret=env.s.ret, max=m,
                                         score=min(1.0, max(-1.0, env.s.ret / m)), rescued=info["rescued"],
                                         n=info["n_survivors"], crashed=info["crashed"], dead=info["dead"]))
                self._reset(i)


def expert_batch(model, local, glob, vec, state):
    """Return features, the new memory/fields and the expert's labels for a batch."""
    with torch.no_grad():
        feat, mem, v, patch = model.core(local, glob, vec, state)
    pn = patch.numpy()
    ln = local.numpy()
    vn = vec.numpy()
    fn = feat.numpy()
    unexpl_col = 5 * 9 + 5 + 18 + 8  # margins appended after vector
    P0 = EXPERT_P
    Pb, Pl = (dict(P0, **P0['bo']), dict(P0, **P0['lg'])) if _pol.ADAPT else (P0, P0)
    ls2c = -1 - _pol.ADAPT

    def pick(b):
        if not _pol.ADAPT:
            return P0
        if vn[b, 12] > 28:
            return Pl
        return P0 if fn[b, -1] > 0.5 else Pb
    acts = np.array([expert_action(pn[b], ln[b, :, 7, 7], ln[b, 0, 6:9, 6:9], ln[b, 4, 6:9, 6:9], vn[b],
                                   fn[b, unexpl_col], fn[b, unexpl_col + 1], pick(b),
                                   fn[b, ls2c] if _pol.LS2 else 0.0) for b in range(len(pn))])
    return feat, mem, v, acts


def make_state(mem, v, actions):
    B = mem.shape[0]
    ls = torch.from_numpy((np.asarray(actions) == SCAN).astype(np.float32)).view(B, 1, 1, 1).expand(B, 1, 32, 32)
    return torch.cat([mem, ls, v], 1)


def iqm(scores):
    s = np.sort(np.asarray(scores))
    n = len(s)
    k = n // 4
    return float(np.mean(s[k:n - k])) * 100


def summarize(results):
    out = {"all": iqm([r["score"] for r in results]), "n": len(results)}
    for c in CONFIG_NAMES:
        rs = [r for r in results if r["config"] == c]
        if rs:
            out[c] = dict(iqm=round(iqm([r["score"] for r in rs]), 2),
                          mean=round(100 * float(np.mean([r["score"] for r in rs])), 2),
                          crash=sum(r["crashed"] for r in rs), resc=round(float(np.mean([r["rescued"] / r["n"] for r in rs])), 3))
    return out


def run_eval(model, seeds, B=40, use_expert=False):
    runner = BatchRunner(B, None, seeds=seeds)
    while True:
        idx = runner.active()
        if not idx:
            break
        local, glob, vec, state = runner.inputs(idx)
        if use_expert:
            feat, mem, v, acts = expert_batch(model, local, glob, vec, state)
            new_state = make_state(mem, v, acts)
        else:
            with torch.no_grad():
                logits, new_state = model(local, glob, vec, state)
            acts = logits.argmax(1).numpy()
        runner.step(idx, acts, new_state)
    return runner.results


def eval_seeds(n_per_cfg, seed=12345):
    rng = np.random.default_rng(seed)
    return [(c, sample_train_seed(rng)) for _ in range(n_per_cfg) for c in CONFIG_NAMES]
