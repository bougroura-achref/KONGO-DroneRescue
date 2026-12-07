"""Per-scenario teacher search with per-episode scores (so pooled IQM can be recombined later).
Usage: python search2.py configs.json out.jsonl [procs] [n_per_cfg] [scenarios]
Each config is a dict of policy-module attrs + optional "P" (teacher params). Optional key "only": list of scenarios.
Every (config, seed set, scenario) job is evaluated on n_per_cfg levels; rows store scores per episode.
"""
import json, sys, math, os
from concurrent.futures import ProcessPoolExecutor

SETS = [777, 999, 31, 32]
SCEN = ["standard", "large", "inferno", "blackout"]


def job(args):
    cfg, S, scen, n = args
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import importlib, torch
    torch.set_num_threads(1)
    import policy
    common = importlib.import_module(os.environ.get("COMMON_MOD", "common"))
    importlib.reload(policy); importlib.reload(common)
    for k, v in cfg.items():
        if k not in ("P", "only", "name"):
            setattr(policy, k, v)
    if "GAMMA" in cfg:
        common.LOG_G = policy.LOG_G = math.log(cfg["GAMMA"])
    policy.derive()
    common.EXPERT_P.update(cfg.get("P", {}))
    m = policy.Policy().eval()
    seeds = [x for x in common.eval_seeds(n, seed=S) if x[0] == scen]
    res = common.run_eval(m, seeds, B=min(40, len(seeds)), use_expert=True)
    return [(r["seed"], round(r["score"], 5), r["crashed"]) for r in res]


if __name__ == "__main__":
    cfgs = json.load(open(sys.argv[1]))
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    scen_all = sys.argv[5].split(",") if len(sys.argv) > 5 else SCEN
    jobs = [(c, S, sc, n) for c in cfgs for sc in c.get("only", scen_all) for S in SETS]
    with ProcessPoolExecutor(procs) as ex:
        outs = list(ex.map(job, jobs))
    import numpy as np
    with open(sys.argv[2], "a") as f:
        rows = {}
        for (c, S, sc, _), o in zip(jobs, outs):
            key = json.dumps(c, sort_keys=True)
            rows.setdefault(key, dict(cfg=c, eps={}))["eps"].setdefault(sc, []).extend(o)
        for row in rows.values():
            summ = {sc: round(100 * float(np.mean([e[1] for e in v])), 2) for sc, v in row["eps"].items()}
            row["mean"] = summ
            f.write(json.dumps(row) + "\n")
            print(json.dumps(row["cfg"]), summ, flush=True)
