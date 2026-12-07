"""Parallel held-out ranking of agent dirs (own policy.py + policy.pt), one process per core.
Usage: python par_rank.py SEED N_PER_SCENARIO PROCS dir1 [dir2 ...]
Appends rows (name, seed, iqm, per scenario, crashes) to par_ranking.jsonl.
"""
import importlib.util, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load(d):
    import torch
    spec = importlib.util.spec_from_file_location('ag%d' % os.getpid(), os.path.join(d, 'policy.py'))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    n = int(re.search(r'EnsPolicy\((\d+)\)', open(os.path.join(d, 'policy.py')).read()).group(1))
    m = mod.EnsPolicy(n); m.load_state_dict(torch.load(os.path.join(d, 'policy.pt'), weights_only=True))
    return m.eval()


def chunk(args):
    d, seeds = args
    os.environ['OMP_NUM_THREADS'] = '1'
    import torch; torch.set_num_threads(1)
    import common
    return common.run_eval(load(d), seeds, B=min(40, len(seeds)))


if __name__ == '__main__':
    seed, n, procs, dirs = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
    import common
    seeds = common.eval_seeds(n, seed=seed)
    k = max(1, len(seeds) // (procs * 2))
    jobs = [(d, seeds[i:i + k]) for d in dirs for i in range(0, len(seeds), k)]
    with ProcessPoolExecutor(procs) as ex:
        outs = list(ex.map(chunk, jobs))
    for d in dirs:
        res = [r for (dd, _), o in zip(jobs, outs) if dd == d for r in o]
        s = common.summarize(res)
        row = dict(name=os.path.basename(d.rstrip('/')), seed=seed, iqm=round(s['all'], 2),
                   **{c: s[c]['iqm'] for c in common.CONFIG_NAMES},
                   crashes=sum(s[c]['crash'] for c in common.CONFIG_NAMES), episodes=s['n'])
        print(json.dumps(row), flush=True)
        open('par_ranking.jsonl', 'a').write(json.dumps(row) + '\n')
