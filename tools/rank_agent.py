"""Rank an agent directory (its own policy.py + policy.pt) on the held-out set (seed 4242, 400 levels).
Usage: python rank_agent.py NAME AGENT_DIR [threads] [policy.pt override]
"""
import importlib.util, json, sys; sys.path.insert(0, '.')
import torch
import common
name, d = sys.argv[1], sys.argv[2]
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 2)
wpath = sys.argv[4] if len(sys.argv) > 4 else d + '/policy.pt'
spec = importlib.util.spec_from_file_location('agent_policy', d + '/policy.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
m = mod.load_policy(d) if hasattr(mod, 'load_policy') and len(sys.argv) <= 4 else None
if m is None:
    import re
    n = int(re.search(r'EnsPolicy\((\d+)\)', open(d + '/policy.py').read()).group(1))
    m = mod.EnsPolicy(n); m.load_state_dict(torch.load(wpath, weights_only=True))
m.eval()
res = common.run_eval(m, common.eval_seeds(100, seed=4242))
s = common.summarize(res)
row = dict(name=name, iqm=round(s['all'], 2), **{c: s[c]['iqm'] for c in common.CONFIG_NAMES},
           crashes=sum(s[c]['crash'] for c in common.CONFIG_NAMES), episodes=s['n'])
print(json.dumps(row)); open('ranking.jsonl', 'a').write(json.dumps(row) + '\n')
