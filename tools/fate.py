"""Where are points lost? Survivor fates under the teacher, plus privileged-info ablations.
Usage: python fate.py MODE [n_per_cfg] [seed]
 MODE: base | detperfect (scan finds every survivor in range, no false positives) | oracle (perfect knowledge)
"""
import sys, collections, json; sys.path.insert(0, '.')
import numpy as np, torch
torch.set_num_threads(1)
import policy, common
from common import *
from dronerescue.core import S_WAITING, S_DEAD, S_RESCUED, S_CARRIED

mode = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 777
m = policy.Policy().eval()
r = BatchRunner(40, None, seeds=eval_seeds(n, seed=seed))
first_seen = {}      # (envid,k) -> t
covered = {}         # envid -> bool map of cells inside some scan window
fate = collections.defaultdict(collections.Counter)
det_t = collections.defaultdict(list)
epi = collections.defaultdict(list)
while r.active():
    idx = r.active(); l, g, v, s = r.inputs(idx)
    for j, i in enumerate(idx):
        e = r.envs[i]; st = e.s
        if mode == 'oracle':
            s[j, 0] = 0
            for (py, px), sts, c in zip(st.surv_pos, st.surv_status, st.surv_crit):
                if sts == S_WAITING: s[j, 0, py, px] = float(c)
        elif mode == 'nofp' and e._scan_mask is not None:
            y, x = st.pos; sv = l[j, 6]
            real = np.zeros((15, 15), bool)
            for (py, px), sts in zip(st.surv_pos, st.surv_status):
                if sts == S_WAITING and abs(py - y) <= 7 and abs(px - x) <= 7: real[py - y + 7, px - x + 7] = True
            sv[~torch.from_numpy(real)] = 0
        elif mode == 'detperfect' and e._scan_mask is not None:
            # replace the noisy scan result in the observation with the true one
            R = e.cfg.scan_radius; y, x = st.pos; k = 7
            sv = l[j, 6]
            for yy in range(15):
                for xx in range(15):
                    if max(abs(yy - 7), abs(xx - 7)) <= R: sv[yy, xx] = 0
            for (py, px), sts, c in zip(st.surv_pos, st.surv_status, st.surv_crit):
                if sts == S_WAITING and max(abs(py - y), abs(px - x)) <= R:
                    sv[py - y + 7, px - x + 7] = float(c)
    feat, mem, vv, a = expert_batch(m, l, g, v, s)
    envs = {i: r.envs[i] for i in idx}
    for j, i in enumerate(idx):
        e = envs[i]; st = e.s; key = e.__dict__.setdefault('_uid', len(covered) + 10**6 * len(first_seen))
        cov = covered.setdefault(key, np.zeros((e.cfg.size,) * 2, bool))
        if int(a[j]) == 11:
            y, x = st.pos; R = e.cfg.scan_radius
            cov[max(0, y - R):y + R + 1, max(0, x - R):x + R + 1] = True
        smem = mem[j, 0].numpy()
        for k, (py, px) in enumerate(st.surv_pos):
            if st.surv_status[k] == S_WAITING and smem[py, px] > 0 and (key, k) not in first_seen:
                first_seen[(key, k)] = st.t
    r.step(idx, a, make_state(mem, vv, a))
    for i in idx:
        e = envs[i]
        if e.s.done:
            key = e._uid; cfg = e.cfg.name; cov = covered[key]
            st_ = e.s; inv = st_.stats['invalid']; home = int(st_.pos == st_.base and not st_.crashed)
            resc_pts = st_.ret + inv + 50 * int(st_.crashed) - 10 * home
            wsum = int(st_.surv_crit.sum()); rw = st_.stats['rescued_weight']
            epi[cfg].append((rw / wsum, resc_pts / max(1, rw * 20), home, inv, int(st_.crashed), st_.t, e.max_return()))
            for k, (py, px) in enumerate(e.s.surv_pos):
                stt = e.s.surv_status[k]; f = (key, k) in first_seen
                if stt == S_RESCUED: lab = 'rescued'
                elif stt == S_DEAD: lab = 'dead_found' if f else ('dead_unfound_scanned' if cov[py, px] else 'dead_unfound_unscanned')
                elif stt == S_CARRIED: lab = 'carried_at_end'
                else: lab = 'alive_found' if f else ('alive_unfound_scanned' if cov[py, px] else 'alive_unfound_unscanned')
                fate[cfg][lab] += 1
                if f: det_t[cfg].append(first_seen[(key, k)])
d = summarize(r.results)
print(mode, 'IQM', round(d['all'], 2), {c: d[c]['iqm'] for c in CONFIG_NAMES})
for c in CONFIG_NAMES:
    tot = sum(fate[c].values())
    print(f"  {c:9s}", {k: f"{v / tot:.0%}" for k, v in sorted(fate[c].items())}, 'median detect t', int(np.median(det_t[c])))

for c in CONFIG_NAMES:
    a = np.array(epi[c])
    print(f"  {c:9s} crit-weight rescued {a[:,0].mean():.3f}  health factor {a[:,1][a[:,0]>0].mean():.3f}  home {a[:,2].mean():.2f}  invalid/ep {a[:,3].mean():.1f}  crash {a[:,4].mean():.2f}  len {a[:,5].mean():.0f}")
