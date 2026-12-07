"""DroneRescue policy: differentiable memory + wavefront feature extractor and a trained MLP head.

The extractor keeps map memories (seen survivors, fire, radiation, explored cells) in the state
tensor and propagates five attraction fields (survivors, unscanned cells, unseen cells, base,
chargers) a few cells per step. The trained MLP reads the fields around the drone, the local
sensors and the vector and outputs the 13 action logits.
"""
from pathlib import Path

import math

import torch
import torch.nn.functional as F
from torch import nn

GAMMA = 0.95
LOG_G = math.log(GAMMA)
K_ITERS = 10
SCAN_R = 7
FIRE_F = 0.3
RAD_C = 0.08
U1_BLUR = 2
SURV_POW = 1
U2_BLUR = 0
FIRE_NEAR = 0.0
CRIT_OFF = 0.0
TRIG_R = 5
FIRE_EXPLORE = 0.0
FIRE_EXPLORE_R = 4
EMPTY_ONLY = 1
PROB_SCAN = 0       # scanned cells keep residual probability (1 - efficacy)
SCAN_EFF = 0.8
U1_SRC_ALL = 0     # >0: explore toward the best scan position (window radius)
DECAY_S = 0.5      # per-step persistence of the survivor field
DECAY_U = 0.5      # per-step persistence of the exploration fields
VIEW_R = 2         # radius treated as exact direct view (3 in all scenarios but blackout)
FAR_W = 0.0        # >0: weight exploration toward cells far from base
MEM_DECAY = 1.0    # <1: forget unconfirmed detections after a scan
RING_EFF = 0.6      # efficacy for the ring outside SCAN_R up to radius 7 (absent in blackout)
ADAPT = 1          # 1: infer blackout (scan 5 / view 2) vs others (scan 7 / view 3) from observations
VIEW_NB = 3        # ADAPT: view radius outside blackout
SCAN_B, TRIG_B = 5, 4    # ADAPT: blackout scan-mark / trigger radius
SCAN_NB, TRIG_NB = 7, 5  # ADAPT: other scenarios
RAD3 = 0           # 1: add the 3x3 local radiation to the features
LS2 = 0            # 1: also remember whether the step before last was a scan (enables double scans)
NF = 5           # number of fields
NS = 6 + LS2 + ADAPT + NF      # state channels
FEAT_DIM = NF * 9 + NF + 18 + 8 + 2 + 13 + 4 + LS2 + ADAPT + 9 * RAD3


def derive():
    """Recompute the derived sizes after changing module options at run time."""
    global NS, FEAT_DIM
    NS = 6 + LS2 + ADAPT + NF
    FEAT_DIM = NF * 9 + NF + 18 + 8 + 2 + 13 + 4 + LS2 + ADAPT + 9 * RAD3
    Policy.state_shape = (1, NS, 32, 32)


class Policy(nn.Module):
    state_shape = (1, NS, 32, 32)

    def __init__(self, hidden=384):
        super().__init__()
        a32 = torch.arange(32).float()
        a15 = torch.arange(15).float()
        a3 = torch.arange(3).float()
        self.register_buffer("dy15", a32[:, None] - a15[None, :])          # (32,15)  Y - i
        self.register_buffer("dy3", a32[None, :] - a3[:, None])            # (3,32)   Y - r
        ii, jj = torch.meshgrid(a15, a15, indexing="ij")
        cheb = torch.maximum((ii - 7).abs(), (jj - 7).abs())
        scan_m = (cheb <= SCAN_R).float()
        if PROB_SCAN:
            scan_m = SCAN_EFF * scan_m + RING_EFF * ((cheb > SCAN_R) & (cheb <= 7)).float()
        if ADAPT:
            vb, sb, tb = (cheb <= VIEW_R).float(), (cheb <= SCAN_B).float(), (cheb <= TRIG_B).float()
            m = [vb, sb, tb, (cheb <= VIEW_NB).float() - vb, (cheb <= SCAN_NB).float() - sb, (cheb <= TRIG_NB).float() - tb]
            # evidence that this is not blackout: fire/radiation at ring 3, scan detections at ring 6-7
            self.register_buffer("evid", torch.stack([(cheb == 3).float(), (cheb == 3).float(), (cheb >= 6).float()])[None])
        else:
            m = [(cheb <= VIEW_R).float(), scan_m, (cheb <= (TRIG_R or SCAN_R)).float()]
        self.register_buffer("masks", torch.stack(m)[None])  # (1,3|6,15,15)
        self.register_buffer("decay", torch.tensor([DECAY_S, DECAY_U, DECAY_U, 1.0, 1.0]).view(1, NF, 1, 1))
        self.register_buffer("vscale", torch.tensor([1 / 32, 1 / 32, 1 / 32, 1 / 32, 1 / 1000, 1 / 100, 1 / 3, 1 / 3,
                                                     1 / 8, 1 / 3, 1 / 400, 1 / 400, 1 / 32]))
        self.register_buffer("mscale", torch.tensor([1 / 100, 1 / 100, 1 / 20, 1 / 20]))
        self.mlp = nn.Sequential(nn.Linear(FEAT_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 13))

    def core(self, local, glob, vector, state):
        B = local.shape[0]
        py = vector[:, 0:1].view(B, 1, 1)
        px = vector[:, 1:2].view(B, 1, 1)
        one = torch.ones((), dtype=local.dtype)
        zero = torch.zeros((), dtype=local.dtype)
        Py = torch.where(self.dy15 == py - 7, one, zero)                   # (B,32,15)
        Px = torch.where(self.dy15 == px - 7, one, zero)
        L = torch.cat([local[:, 4:7], self.masks.expand(B, -1, -1, -1)], 1)   # fire, rad, surv, V2, V5
        G = Py.unsqueeze(1) @ L @ Px.unsqueeze(1).transpose(-1, -2)          # (B,5,32,32)
        parts = state.split([1] * (6 + LS2 + ADAPT) + [NF], 1)
        sm, fm, rm, sd, ss = parts[:5]
        ls2 = parts[5] if LS2 else None
        nbm = parts[5 + LS2] if ADAPT else None
        ls, prev = parts[-2], parts[-1]
        if ADAPT:
            fire_o, rad_o, surv_o, V2, V5, VT, dV2, dV5, dVT = G.split(1, 1)
            ev = (local[:, 4:7] * self.evid).amax((1, 2, 3)).view(B, 1, 1, 1)
            large = (vector[:, 12:13] > 28).float().view(B, 1, 1, 1)
            nb = torch.maximum(torch.maximum(nbm[:, :, :1, :1], large), (ev > 0.5).float())   # (B,1,1,1)
            V2 = V2 + nb * dV2
            V5 = V5 + nb * dV5
            VT = VT + nb * dVT
        else:
            fire_o, rad_o, surv_o, V2, V5, VT = G.split(1, 1)
        wall, _, base, charger = glob.split(1, 1)
        v2 = V2 > 0.5
        surv_mem = torch.where(v2, surv_o, torch.maximum(sm, surv_o))
        if MEM_DECAY < 1:
            # after a scan, remembered detections inside radius TRIG_R that were not re-detected fade out
            miss = (VT * ls > 0.5) & (surv_o < 0.5)
            surv_mem = torch.where(miss, surv_mem * MEM_DECAY, surv_mem)
        fire_mem = torch.where(v2, fire_o, fm)
        rad_mem = torch.maximum(rm, rad_o)
        seen_d = torch.maximum(sd, V2)
        if PROB_SCAN:
            seen_s = torch.maximum(seen_d, ss + (1 - ss) * V5 * ls)
        else:
            seen_s = torch.maximum(seen_d, torch.maximum(ss, V5 * ls))
        passable = 1 - wall
        nofire = torch.where(fire_mem < 0.5, passable, passable * FIRE_F)
        pg = nofire * (GAMMA - RAD_C * rad_mem)
        if EMPTY_ONLY:
            cand = passable - glob[:, 1:2] - base - charger
            cand = cand * (prev[:, 3:4] < GAMMA ** 3.5)          # survivors spawn >= 4 steps from base
            u1 = cand - cand * seen_s
        else:
            u1 = passable - passable * seen_s
        if U1_SRC_ALL:
            # value of scanning from each reachable cell = unexplored mass inside its window
            u1t = passable * F.avg_pool2d(u1, 2 * U1_SRC_ALL + 1, 1, U1_SRC_ALL)
        else:
            u1t = u1 * F.avg_pool2d(u1, 2 * U1_BLUR + 1, 1, U1_BLUR) if U1_BLUR else u1
        if FAR_W:
            # survivors near base are safe from early fires (ignitions start >= 6 steps away): explore far areas first
            u1t = u1t * (1 + FAR_W * (1 - prev[:, 3:4]))
        if FIRE_EXPLORE:
            near = F.max_pool2d(fire_mem, 2 * FIRE_EXPLORE_R + 1, 1, FIRE_EXPLORE_R).clamp(max=1)
            u1t = u1t * (1 + FIRE_EXPLORE * near) / (1 + FIRE_EXPLORE)
        sv = surv_mem * nofire / 3
        sv = sv * sv if SURV_POW == 2 else sv
        if CRIT_OFF:
            sv = torch.where(sv > 0, (sv + CRIT_OFF) / (1 + CRIT_OFF), sv)
        if FIRE_NEAR:
            sv = sv * (1 + FIRE_NEAR * F.max_pool2d(fire_mem, 5, 1, 2).clamp(max=1)) / (1 + FIRE_NEAR)
        u2 = passable - passable * seen_d
        u2t = u2 * F.avg_pool2d(u2, 2 * U2_BLUR + 1, 1, U2_BLUR) if U2_BLUR else u2
        src = torch.cat([sv, u1t, u2t, base,
                         torch.maximum(base, charger)], 1)
        v = torch.maximum(src, prev * self.decay)
        for _ in range(K_ITERS):
            v = torch.maximum(src, F.max_pool2d(v, 3, 1, 1) * pg)
        P3y = torch.where(self.dy3 == py - 1, one, zero)                  # (B,3,32)
        P3x = torch.where(self.dy3 == px - 1, one, zero)
        patch = P3y.unsqueeze(1) @ v @ P3x.unsqueeze(1).transpose(-1, -2)   # (B,5,3,3)
        lp = torch.log(patch + 1e-6).flatten(1)                              # (B,45)
        center = lp[:, 4::9]
        diff = (lp - center.repeat_interleave(9, 1)).clamp(-3, 3)
        unexpl = (u1 * VT).sum((1, 2, 3)).view(B, 1) / 50
        lsf = ls[:, 0, 0, 0].view(B, 1)
        loc = local[:, :, 6:9, 6:9].flatten(2)                               # (B,8,9)
        dists = center[:, 3:5] * (1 / LOG_G)                                 # est. distance to base, charger
        need = dists * (vector[:, 6:7] + 7)                                  # battery needed (base, charger)
        margins = torch.cat([vector[:, 4:5] - need, vector[:, 11:12] - vector[:, 10:11] - dists * 1.15], 1)
        feat = torch.cat([diff, center / 10, loc[:, 0], loc[:, 4], loc[:, :, 4], unexpl, lsf, vector * self.vscale,
                          (margins * self.mscale).clamp(-3, 3)] + ([ls2[:, 0, 0, 0].view(B, 1)] if LS2 else [])
                         + ([nb.view(B, 1)] if ADAPT else []) + ([loc[:, 5] / 3] if RAD3 else []), 1)
        mem = torch.cat([surv_mem, fire_mem, rad_mem, seen_d, seen_s] + ([ls] if LS2 else [])
                        + ([nb.expand(B, 1, 32, 32)] if ADAPT else []), 1)
        return feat, mem, v, patch

    def forward(self, local, glob, vector, state):
        feat, mem, v, _ = self.core(local, glob, vector, state)
        logits = self.mlp(feat)
        B = logits.shape[0]
        is_scan = (logits[:, 11:12] >= logits.amax(1, keepdim=True)).float().view(B, 1, 1, 1)
        new_state = torch.cat([mem, is_scan.expand(B, 1, 32, 32), v], 1)
        return logits, new_state



class EnsPolicy(Policy):
    def __init__(self, n_heads=2, hidden=384):
        super().__init__(hidden)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(FEAT_DIM, hidden), nn.ReLU(),
                                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 13))
                                    for _ in range(n_heads - 1)])

    def forward(self, local, glob, vector, state):
        feat, mem, v, _ = self.core(local, glob, vector, state)
        logits = torch.log_softmax(self.mlp(feat), 1)
        for h in self.heads:
            logits = logits + torch.log_softmax(h(feat), 1)
        B = logits.shape[0]
        is_scan = (logits[:, 11:12] >= logits.amax(1, keepdim=True)).float().view(B, 1, 1, 1)
        return logits, torch.cat([mem, is_scan.expand(B, 1, 32, 32), v], 1)



def build_policy():
    policy = EnsPolicy(8)
    weights_path = Path(__file__).with_name("policy.pt")
    policy.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return policy.eval()
