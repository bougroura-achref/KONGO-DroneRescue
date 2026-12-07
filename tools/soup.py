"""Model soup: average the weights of several agent policy.pt files (same architecture, same init).
Usage: python soup.py OUT_DIR a/policy.pt b/policy.pt ...   -> OUT_DIR/{policy.py, policy.pt}
"""
import sys, os, shutil
import torch
out, paths = sys.argv[1], sys.argv[2:]
sds = [torch.load(p, weights_only=True) for p in paths]
avg = {}
for k in sds[0]:
    if sds[0][k].is_floating_point():
        avg[k] = sum(sd[k] for sd in sds) / len(sds)
    else:
        assert all(torch.equal(sd[k], sds[0][k]) for sd in sds), k
        avg[k] = sds[0][k]
os.makedirs(out, exist_ok=True)
torch.save(avg, os.path.join(out, 'policy.pt'))
shutil.copy('runs/ens8_v8/agent/policy.py', os.path.join(out, 'policy.py'))
print('soup of', len(paths), '->', out)
