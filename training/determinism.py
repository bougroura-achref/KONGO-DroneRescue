"""Helpers for reproducible training in the reference CPU environment.

Example for your own entry point.

    import determinism as det          # FIRST, before numpy / torch are imported anywhere
    det.require_pinned()               # checks the runtime versions and CPU settings
    det.seed_everything(seed)
    ...
    det.save_checkpoint(path, model=net.state_dict(), optim=opt.state_dict(), rng=det.rng_state(gen), step=step)
    ck = det.load_checkpoint(path);  det.set_rng_state(ck["rng"], gen)

Rules of thumb: CPU only (CUDA kernels are not bit-reproducible); one fixed thread count (THREADS, 4 by default);
no threads/processes racing each other (vectorised envs stepped in a fixed order are fine); seed EVERY random
generator you create from the one seed; never use wall-clock time, os.urandom, uuid, hash() of objects or set
iteration order to make decisions.
"""
from __future__ import annotations

import os
import random
import sys

# The environment the retrain runs in (same CPU pins as the evaluation). They must be set before numpy/torch load,
# so they come from the process environment (run_pinned.sh sets them), not from this module.
PINS = {
    "NPY_ENABLE_CPU_FEATURES": "X86_V3", "OPENBLAS_CORETYPE": "Haswell", "ATEN_CPU_CAPABILITY": "avx2",
    "MKL_ENABLE_INSTRUCTIONS": "AVX2", "MKL_CBWR": "AVX2", "ONEDNN_MAX_CPU_ISA": "AVX2", "DNNL_MAX_CPU_ISA": "AVX2",
    "PYTHONHASHSEED": "0", "CUDA_VISIBLE_DEVICES": "",
}
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
VERSIONS = {"python": "3.12.16", "numpy": "2.5.5", "torch": "2.11.0"}


def threads() -> int:
    return int(os.environ.get("OMP_NUM_THREADS", "0") or 0)


def require_pinned():
    """Refuse to train in an environment the retrain cannot reproduce."""
    if os.environ.get("DRONERESCUE_UNPINNED") == "1":     # skip these checks for local experiments
        print("WARNING: DRONERESCUE_UNPINNED=1, reproducibility not checked", file=sys.stderr)
        return
    bad = [f"{k}={os.environ.get(k)!r} (want {v!r})" for k, v in PINS.items() if os.environ.get(k) != v]
    t = {os.environ.get(k) for k in THREAD_VARS}
    if len(t) != 1 or not next(iter(t)) or not next(iter(t)).isdigit():
        bad.append(f"thread variables {', '.join(THREAD_VARS)} must all be the same number")
    if ("numpy" in sys.modules or "torch" in sys.modules) and not os.environ.get("DRONERESCUE_RETRAIN_HOST"):
        bad.append("import determinism BEFORE numpy/torch (they read the pins when they load)")
    import platform
    if platform.python_version() != VERSIONS["python"]:
        bad.append(f"python {platform.python_version()} (want {VERSIONS['python']})")
    import numpy
    import torch
    if numpy.__version__ != VERSIONS["numpy"]:
        bad.append(f"numpy {numpy.__version__} (want {VERSIONS['numpy']})")
    if torch.__version__.split("+")[0] != VERSIONS["torch"]:
        bad.append(f"torch {torch.__version__} (want {VERSIONS['torch']})")
    if bad:
        sys.exit("not a reproducible training environment:\n  " + "\n  ".join(bad) +
                 "\nWith the reference dependencies installed, run: THREADS=4 bash run_pinned.sh your_script.py ...")


def seed_everything(seed: int):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads() or 1)
    torch.use_deterministic_algorithms(True)


def rng_state(*generators) -> dict:
    """Every RNG's state, in a form torch.load(weights_only=True) accepts: python, numpy global, torch, plus any
    numpy Generators you pass (e.g. the one that draws your training levels)."""
    import numpy as np
    import torch
    name, keys, pos, has_g, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": [name, keys.tolist(), pos, has_g, cached],
            "torch": torch.get_rng_state(), "generators": [g.bit_generator.state for g in generators]}


def set_rng_state(st: dict, *generators):
    import numpy as np
    import torch
    v, internal, g = st["python"]
    random.setstate((v, tuple(internal), g))
    name, keys, pos, has_g, cached = st["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_g, cached))
    torch.set_rng_state(st["torch"])
    for gen, s in zip(generators, st["generators"]):
        gen.bit_generator.state = s


def save_checkpoint(path, **state):
    """torch.save of plain state (tensors, numbers, strings, lists, dicts): loadable with weights_only=True, which
    is how the organisers read it (they never unpickle code from your files)."""
    import torch
    tmp = f"{path}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path) -> dict:
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)
