"""Surrogate-driven design exploration for a given patient/injury scenario."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .design import CONTINUOUS_BOUNDS, N_SCREWS_CHOICES, Design, _snap
from .materials import PLATE_MATERIALS, plate_material

# Patient / injury parameters are fixed per scenario; the implant parameters
# (material, lattice density, plate thickness, working length, screw number and
# spacing) are the design variables.
SCENARIOS = {
    "healthy": dict(E_bone=18.0, t_cortex=4.5, gap=3.0, load=300.0),
    "osteoporotic": dict(E_bone=12.0, t_cortex=2.8, gap=3.0, load=300.0),
}
DESIGN_VARS = ["t_plate", "rel_density", "d_inner", "screw_spacing"]

FATIGUE_FRACTION = 0.5  # plate stress must stay below this fraction of the fatigue strength
IFS_WINDOW = (2.0, 10.0)  # % ; Perren's strain window, applied at the near cortex


def candidates(scenario: dict, n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < n:
        kw = dict(scenario)
        for v in DESIGN_VARS:
            lo, hi, res = CONTINUOUS_BOUNDS[v]
            kw[v] = _snap(rng.uniform(lo, hi), res)
        kw["n_screws"] = int(rng.choice(N_SCREWS_CHOICES))
        kw["material"] = str(rng.choice(PLATE_MATERIALS))
        if kw["material"] != "Ti64_lattice":
            kw["rel_density"] = 1.0
        d = Design(**kw)
        try:
            d.validate()
        except ValueError:
            continue
        rows.append(d.to_dict())
    df = pd.DataFrame(rows)
    df["fatigue_strength"] = [plate_material(m, r).fatigue for m, r in zip(df.material, df.rel_density)]
    return df


def pareto_mask(F: np.ndarray) -> np.ndarray:
    """Non-dominated rows of F (all objectives minimised)."""
    n = len(F)
    keep = np.ones(n, bool)
    order = np.argsort(F[:, 0])
    best = np.inf
    # two objectives: sweep along the first, keep strictly improving second
    if F.shape[1] == 2:
        keep[:] = False
        for i in order:
            if F[i, 1] < best:
                keep[i] = True
                best = F[i, 1]
        return keep
    for i in range(n):
        if keep[i]:
            dom = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
            if dom.any():
                keep[i] = False
    return keep


def spread_pick(F: np.ndarray, k: int) -> np.ndarray:
    """Indices of k points spread along a 2-objective front (sorted by objective 0)."""
    o = np.argsort(F[:, 0])
    if len(o) <= k:
        return o
    return o[np.unique(np.linspace(0, len(o) - 1, k).round().astype(int))]
