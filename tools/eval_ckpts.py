"""Watch a PPO run dir; for every new ckpt_NN.pt: export the agent, build the upload zip (with checkpoints.sha256),
and score it on the held-out set (seed 4242, 100 levels per scenario = 400 episodes) in parallel.
Also scores the starting 8-head ensemble once ("init") so every checkpoint has a paired baseline.

Usage: python eval_ckpts.py RUN_DIR [procs] [last_segment]
Writes RUN_DIR/evals.jsonl and RUN_DIR/agents/sNN/agent_ppo_sNN.zip; exits after last_segment is evaluated.
"""
import hashlib, json, os, sys, time, zipfile, importlib.util
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(os.path.dirname(HERE), "work")
sys.path.insert(0, HERE); sys.path.insert(0, WORK)


def load_agent(agent_dir):
    spec = importlib.util.spec_from_file_location("agent_policy_%d" % os.getpid(), os.path.join(agent_dir, "policy.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    import torch
    m = mod.EnsPolicy(8); m.load_state_dict(torch.load(os.path.join(agent_dir, "policy.pt"), weights_only=True))
    return m.eval()


def chunk_eval(args):
    agent_dir, seeds = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch; torch.set_num_threads(1)
    import common
    m = load_agent(agent_dir)
    return common.run_eval(m, seeds, B=min(40, len(seeds)))


def score(agent_dir, procs):
    import common
    seeds = common.eval_seeds(int(os.environ.get("EVAL_N", 100)), seed=4242)
    k = max(1, len(seeds) // procs)
    chunks = [(agent_dir, seeds[i:i + k]) for i in range(0, len(seeds), k)]
    with ProcessPoolExecutor(procs) as ex:
        res = [r for part in ex.map(chunk_eval, chunks) for r in part]
    s = common.summarize(res)
    return dict(iqm=round(s["all"], 2), **{c: s[c]["iqm"] for c in common.CONFIG_NAMES},
                crashes=sum(s[c]["crash"] for c in common.CONFIG_NAMES), episodes=s["n"])


def build_init(run):
    """Agent dir for the starting ensemble (8 imitation students merged, no PPO)."""
    import torch, policy as _pol
    d = os.path.join(run, "agents", "init"); os.makedirs(d, exist_ok=True)
    sd = dict(_pol.Policy().state_dict())
    for i in range(8):
        s = torch.load(os.path.join(WORK, "runs", f"v8s{i}", "policy.pt"), weights_only=True)
        for kk, v in s.items():
            if kk.startswith("mlp."):
                sd[kk if i == 0 else f"heads.{i - 1}.{kk[4:]}"] = v
    torch.save(sd, os.path.join(d, "policy.pt"))
    open(os.path.join(d, "policy.py"), "w").write(open(os.path.join(WORK, "agent_policy.py")).read())
    return d


def build_agent(run, seg):
    import train_ppo_v
    d = os.path.join(run, "agents", f"s{seg:02d}"); os.makedirs(d, exist_ok=True)
    train_ppo_v.export(os.path.join(run, f"ckpt_{seg:02d}.pt"), d)
    open(os.path.join(d, "policy.py"), "w").write(open(os.path.join(WORK, "agent_policy.py")).read())
    lines = []
    for j in range(1, seg + 1):
        h = hashlib.sha256(open(os.path.join(run, f"ckpt_{j:02d}.pt"), "rb").read()).hexdigest()
        lines.append(f"{h}  ckpt/{j:02d}.pt")
    open(os.path.join(d, "checkpoints.sha256"), "w").write("\n".join(lines) + "\n")
    z = os.path.join(d, f"agent_ppo_s{seg:02d}.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in ("policy.py", "policy.pt", "checkpoints.sha256"):
            zf.write(os.path.join(d, f), f)
    return d, z


def main():
    run = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    last = int(sys.argv[3]) if len(sys.argv) > 3 else 18
    os.makedirs(os.path.join(run, "agents"), exist_ok=True)
    log_path = os.path.join(run, "evals.jsonl")
    done = set()
    if os.path.exists(log_path):
        done = {json.loads(l)["name"] for l in open(log_path)}
    if "init" not in done:
        row = dict(name="init", **score(build_init(run), procs), t=time.strftime("%H:%M"))
        print(json.dumps(row), flush=True); open(log_path, "a").write(json.dumps(row) + "\n")
    seg = 1
    while seg <= last:
        name = f"s{seg:02d}"
        ck = os.path.join(run, f"ckpt_{seg:02d}.pt")
        if name in done:
            seg += 1; continue
        if not os.path.exists(ck):
            time.sleep(20); continue
        time.sleep(5)  # let torch.save finish
        d, z = build_agent(run, seg)
        row = dict(name=name, it=seg * 25, **score(d, procs), zip=z, t=time.strftime("%H:%M"))
        print(json.dumps(row), flush=True); open(log_path, "a").write(json.dumps(row) + "\n")
        seg += 1
    rows = [json.loads(l) for l in open(log_path)]
    best = max((r for r in rows if r["name"] != "init"), key=lambda r: r["iqm"])
    init = [r for r in rows if r["name"] == "init"][0]
    print("=" * 60 + "\nSUMMARY\n" + "=" * 60)
    print(f"Init (8 heads, no PPO): {init['iqm']}")
    for r in rows:
        if r["name"] != "init":
            print(f"{r['name']} it {r['it']:4d}: {r['iqm']:6.2f}  ({r['iqm'] - init['iqm']:+.2f})  std {r['standard']} lg {r['large']} inf {r['inferno']} bo {r['blackout']} crash {r['crashes']}")
    print(f"BEST: {best['name']} {best['iqm']} -> {best['zip']}")


if __name__ == "__main__":
    main()
