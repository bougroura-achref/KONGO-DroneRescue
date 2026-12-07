"""Pooled IQM from search2 rows. For every scenario pick the best variant (by pooled IQM gain vs base).
Usage: python combine.py out.jsonl [base_index]
"""
import json, sys
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
bi = int(sys.argv[2]) if len(sys.argv) > 2 else 0
base = rows[bi]
SC = ["standard", "large", "inferno", "blackout"]


def iqm(s):
    s = np.sort(np.asarray(s)); n = len(s); k = n // 4
    return 100 * float(np.mean(s[k:n - k]))


def pooled(choice):
    sc = []
    for c in SC:
        sc += [e[1] for e in choice[c]["eps"][c]]
    return iqm(sc)


b = {c: base for c in SC}
print("base pooled IQM", round(pooled(b), 3), json.dumps(base["cfg"]))
best = dict(b)
for c in SC:
    cand = []
    for r in rows:
        if c not in r["eps"] or len(r["eps"][c]) != len(base["eps"][c]):
            continue
        ch = dict(b); ch[c] = r
        cand.append((pooled(ch) - pooled(b), r))
    cand.sort(key=lambda x: -x[0])
    print(f"--- {c}")
    for g, r in cand[:6]:
        crashes = sum(e[2] for e in r["eps"][c])
        print(f"   {g:+.3f}  mean {r['mean'][c]:6.2f}  crash {crashes:3d}  {json.dumps(r['cfg'])}")
    if cand and cand[0][0] > 0:
        best[c] = cand[0][1]
print("best-per-scenario pooled IQM", round(pooled(best), 3))
