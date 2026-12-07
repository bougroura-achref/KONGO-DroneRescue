"""Model soup over PPO checkpoints (any runs that start from the same 8 students):
average the actor weights of the given ckpt files -> agent dir (policy.py, policy.pt, checkpoints.sha256) + zip.

Usage (from gpu_lab):  python soup_runs.py NAME RUN_DIR:SEG,SEG,... [RUN_DIR:SEG,...] ...
  e.g. python soup_runs.py big runs_ppo/V32bd:12,14,18 runs_ppo/C1:8,10,12 runs_ppo/C2:8,10,12
Writes runs_ppo/V32bd/agents/NAME/ (so recheck.py runs_ppo/V32bd NAME works) and agent_NAME.zip there.
checkpoints.sha256 lists every ckpt_01..ckpt_MAX of each run used (the full chain needed to reproduce them).
"""
import hashlib, os, sys, zipfile
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(os.path.dirname(HERE), "work")
sys.path.insert(0, WORK)


def main():
    name, specs = sys.argv[1], sys.argv[2:]
    import policy as _pol
    ckpts, chain = [], []
    for sp in specs:
        run, segs = sp.split(":")
        segs = [int(s) for s in segs.split(",")]
        ckpts += [os.path.join(run, f"ckpt_{s:02d}.pt") for s in segs]
        chain += [(run, j) for j in range(1, max(segs) + 1)]
    actors = [torch.load(c, weights_only=True, map_location="cpu")["actor"] for c in ckpts]
    avg = {k: sum(a[k] for a in actors) / len(actors) for k in actors[0]}
    sd = dict(_pol.Policy().state_dict())
    for k, v in avg.items():
        i, rest = k.split(".", 2)[1], k.split(".", 2)[2]
        sd[("mlp." + rest) if i == "0" else f"heads.{int(i) - 1}.{rest}"] = v
    out = os.path.join(specs[0].split(":")[0], "agents", name)
    os.makedirs(out, exist_ok=True)
    torch.save(sd, os.path.join(out, "policy.pt"))
    open(os.path.join(out, "policy.py"), "w").write(open(os.path.join(WORK, "agent_policy.py")).read())
    lines = []
    for run, j in chain:
        h = hashlib.sha256(open(os.path.join(run, f"ckpt_{j:02d}.pt"), "rb").read()).hexdigest()
        lines.append(f"{h}  ckpt/{os.path.basename(run.rstrip('/'))}/{j:02d}.pt")
    open(os.path.join(out, "checkpoints.sha256"), "w").write("\n".join(lines) + "\n")
    z = os.path.join(out, f"agent_{name}.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in ("policy.py", "policy.pt", "checkpoints.sha256"):
            zf.write(os.path.join(out, f), f)
    print(f"soup of {len(ckpts)} checkpoints -> {out}  zip: {z}")


if __name__ == "__main__":
    main()
