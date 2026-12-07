"""Rank candidate agents on a held-out set of training-split levels (not used for any selection)."""
import sys, json; sys.path.insert(0, '.')
import torch, policy, common
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4)
name, spec = sys.argv[1], json.loads(sys.argv[2])
for k, v in spec.get('cfg', {}).items(): setattr(policy, k, v)
if spec.get('ens'):
    import policy_ens; m = policy_ens.combine(spec['ens'])
else:
    m = policy.Policy()
    if spec.get('weights'): m.load_state_dict(torch.load(spec['weights'], weights_only=True))
m.eval()
res = common.run_eval(m, common.eval_seeds(100, seed=4242), use_expert=spec.get('expert', False))
s = common.summarize(res)
row = dict(name=name, iqm=round(s['all'], 2), **{c: s[c]['iqm'] for c in common.CONFIG_NAMES},
           crashes=sum(s[c]['crash'] for c in common.CONFIG_NAMES), episodes=s['n'])
print(json.dumps(row)); open('ranking.jsonl', 'a').write(json.dumps(row) + '\n')
