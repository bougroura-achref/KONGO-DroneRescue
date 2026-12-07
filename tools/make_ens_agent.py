"""Build a self-contained ensemble agent: python make_ens_agent.py OUTDIR w1.pt w2.pt ..."""
import sys, re, zipfile
from pathlib import Path
sys.path.insert(0, '.')
import torch, policy_ens
out = Path(sys.argv[1]); paths = sys.argv[2:]
out.mkdir(parents=True, exist_ok=True)
m = policy_ens.combine(paths)
torch.save(m.state_dict(), out / 'policy.pt')
base = open('policy.py').read().split('\ndef build_policy():')[0]
ens = open('policy_ens.py').read()
ens = ens.split('class EnsPolicy')[1].split('\ndef combine(')[0]
src = base + '\n\nclass EnsPolicy' + ens.replace('base.Policy', 'Policy').replace('base.FEAT_DIM', 'FEAT_DIM') + f'''

def build_policy():
    policy = EnsPolicy({len(paths)})
    weights_path = Path(__file__).with_name("policy.pt")
    policy.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return policy.eval()
'''
(out / 'policy.py').write_text(src)
print('wrote', out)
