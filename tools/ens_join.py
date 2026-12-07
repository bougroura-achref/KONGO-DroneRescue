"""Join two 8-head agents into one 16-head ensemble (sum of log-softmax over all heads).
Usage: python ens_join.py OUT_DIR agentA/policy.pt agentB/policy.pt
"""
import os, sys, re
import torch
out, pa, pb = sys.argv[1:4]
a = torch.load(pa, weights_only=True); b = torch.load(pb, weights_only=True)
na = 1 + max(int(k.split('.')[1]) for k in a if k.startswith('heads.')) + 1
sd = dict(a)
for k, v in b.items():
    if k.startswith('mlp.'):
        sd[f'heads.{na - 1}.{k[4:]}'] = v
    elif k.startswith('heads.'):
        i = int(k.split('.')[1]); sd[f'heads.{na + i}.' + k.split('.', 2)[2]] = v
    else:
        assert torch.equal(v, a[k]), k   # shared, weightless buffers must match
n = na * 2
os.makedirs(out, exist_ok=True)
torch.save(sd, os.path.join(out, 'policy.pt'))
src = open('runs/ens8_v8/agent/policy.py').read()
src2 = re.sub(r'EnsPolicy\(8\)', f'EnsPolicy({n})', src)
assert src2 != src
open(os.path.join(out, 'policy.py'), 'w').write(src2)
print(n, 'heads ->', out)
