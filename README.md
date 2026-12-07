# DroneRescue: an imitation + PPO drone agent (team KONGO, EXAI 2026)

Our solution to **DroneRescue**, a challenge of the EXAI 2026 National AI Datathon. A small neural network flies a rescue drone on a grid world:
- it explores under fire and radiation;
- it scans for survivors and carries them home;
- it manages its battery.

The same network plays four scenarios: `standard`, `large`, `inferno` and `blackout`.

**Final entry: job #282. Public score 34.73.** We climbed from 24.2 (first upload) to 34.7 in two days.

| Upload | What changed | Public score |
|---|---|---|
| #2 | first imitation model | 24.23 |
| #10 | larger battery margin | 28.21 |
| #40 | blurred exploration target, 4-head ensemble | 31.04 |
| #96 | scan marking, en-route scanning | 32.30 |
| #156 | scenario-adaptive network, per-regime teacher | 33.39 |
| #238 | + CPU PPO fine-tuning | 34.76 |
| **#282** | **+ model soup of 3 PPO checkpoints** | **34.73** (best on our 1,400-level test) |

Score = 100 × IQM of R/M over episodes, where R is the episode's return and M the best possible return. The range is −100 to 100.

## How it works

1. **Fixed, weightless front end.** The rules allow at most 150 operations without trained weights. Within that budget the network keeps a 32×32 memory of what it has seen:
   - survivors, fire, radiation;
   - cells it has seen directly, and cells covered by scans;
   - a flag that detects the scenario (blackout or not, large map or not).

   From this memory it spreads **five attraction fields** by repeated `max_pool`: toward survivors (weighted by how critical they are), unscanned areas, unseen cells, the base and the chargers. Walls block the fields, and fire and radiation weaken them.
2. **Trained head.** An MLP (102 → 384 → 384 → 13 actions) reads:
   - the fields around the drone;
   - the local walls and fire, and its own sensors;
   - its margins (battery, time).
3. **Imitation.** A rule-based teacher sees only what the network sees. Eight students learn from it by behaviour cloning, then 12 DAgger rounds. The agent sums the log-softmax of all 8 heads (an ensemble).
4. **PPO fine-tuning on CPU, deterministic.** Rollouts run in 32 worker processes with a fixed shard order, so a run gives the same weights every time. We ran 450 iterations in 18 checkpointed segments. This gave about **+1.1** over the imitation ensemble.
5. **Model soup.** The final weights are the element-wise average of PPO checkpoints 12, 14 and 18. This had the fewest crashes and the best score on our held-out test.

The public board uses only 120 episodes, which adds about ±0.7 points of luck. We chose the final agent on **1,400 held-out levels** instead (`tools/par_rank.py`).

## Repository

| Path | Content |
|---|---|
| `agent/` | the submitted agent: `policy.py`, `policy.pt` and `checkpoints.sha256` |
| `training/` | the full training source. `train.json` uses the kit's segmented format; `seg.py` drives the `first`, `resume` and `export` steps. |
| `tools/` | evaluation (`par_rank.py`, `rank_agent.py`), teacher search (`search2.py`, `combine.py`), loss analysis (`fate.py`), soups and ensembles (`soup.py`, `soup_runs.py`, `ens_join.py`) |
| `results/` | training logs and every local and VPS evaluation |

## Reproduce

Get the official DroneRescue kit (the `dronerescue` simulator package is not included here). Then use Python 3.12 and install the pinned dependencies:

```bash
pip install numpy==2.5.5 gymnasium==1.4.0 pandas==3.1.1
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

```bash
cd training      # with the kit's dronerescue/ package on PYTHONPATH
THREADS=32 bash run_pinned.sh seg.py first  --out runs/s01
THREADS=32 bash run_pinned.sh seg.py resume --start ckpt/01.pt --segment 2 --out runs/s02   # ... up to 18
python seg.py export --ckpt ckpt/18.pt --out runs/final       # -> policy.pt (average of segments 12, 14, 18)
python ../tools/par_rank.py 6161 250 10 ../agent              # 1,000-level local evaluation
```

The 18 training checkpoints (19 MB each) are too large for this repository; they are kept outside it. Exporting from them rebuilds `agent/policy.pt` bit for bit.

## Team

KONGO, EXAI 2026 National AI Datathon.
