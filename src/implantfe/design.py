"""Design parameters of the plated-bone construct and Latin-hypercube sampling."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import numpy as np
from scipy.stats import qmc

from .materials import PLATE_MATERIALS, plate_material

# ---------------------------------------------------------------- fixed geometry
BONE_OD = 26.0  # outer diameter of the diaphysis [mm]
BONE_LENGTH = 230.0  # free length of bone between the fixtures [mm]
FIXTURE_LENGTH = 20.0  # length of each potting/loading block [mm]
STANDOFF = 1.0  # plate-bone clearance (locked plate, no contact) [mm]
PLATE_WIDTH = 12.0  # out-of-plane plate width [mm]
SCREW_DIAM = 3.5  # screw diameter (2D strip width) [mm]
PLATE_END_MARGIN = 6.0  # plate overhang beyond the outermost screw centre [mm]
# Offset of the axial load line towards the far cortex [mm]. 20 mm puts the
# near (plated) cortex of the intact bone in tension for every cortical
# thickness in the design space (plate on the tension side, as in lateral
# femoral plating); the kern radius of the tube section is 8.6-10.7 mm.
LOAD_ECCENTRICITY = 20.0

# --------------------------------------------------------------- design space
# name: (low, high, snapping resolution)
CONTINUOUS_BOUNDS = {
    "t_plate": (2.0, 6.0, 0.1),  # plate thickness [mm]
    "rel_density": (0.30, 0.80, 0.01),  # lattice relative density (lattice only)
    "d_inner": (8.0, 35.0, 0.1),  # fracture centre -> innermost screw [mm]
    "screw_spacing": (12.0, 20.0, 0.1),  # screw pitch [mm]
    "gap": (1.0, 6.0, 0.1),  # fracture gap width [mm]
    "E_bone": (10.0, 20.0, 0.1),  # cortical modulus [GPa]
    "t_cortex": (2.5, 5.0, 0.1),  # cortical thickness [mm]
    "load": (100.0, 700.0, 1.0),  # axial load [N]
}
N_SCREWS_CHOICES = (2, 3, 4)  # screws per fragment


@dataclass(frozen=True)
class Design:
    t_plate: float = 4.0
    material: str = "Ti64"
    rel_density: float = 1.0  # only used for Ti64_lattice
    d_inner: float = 15.0
    n_screws: int = 3
    screw_spacing: float = 16.0
    gap: float = 3.0
    E_bone: float = 17.0  # GPa
    t_cortex: float = 4.0
    load: float = 500.0

    # derived quantities -------------------------------------------------
    @property
    def plate(self):
        return plate_material(self.material, self.rel_density)

    @property
    def screw_x(self) -> np.ndarray:
        """x-coordinates of all screw centres (fracture centre at x = 0)."""
        right = self.d_inner + self.screw_spacing * np.arange(self.n_screws)
        return np.concatenate([-right[::-1], right])

    @property
    def plate_half_length(self) -> float:
        return self.d_inner + (self.n_screws - 1) * self.screw_spacing + PLATE_END_MARGIN

    @property
    def working_length(self) -> float:
        return 2.0 * self.d_inner

    def validate(self) -> None:
        if self.material not in PLATE_MATERIALS:
            raise ValueError(f"unknown material {self.material}")
        if self.plate_half_length > BONE_LENGTH / 2 - 5.0:
            raise ValueError("plate does not fit on the bone segment")
        if self.d_inner - SCREW_DIAM / 2 < self.gap / 2 + 1.0:
            raise ValueError("innermost screw too close to the fracture gap")
        if 2 * self.t_cortex >= BONE_OD - 2.0:
            raise ValueError("cortex too thick")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Design":
        names = {f.name for f in fields(cls)}
        kw = {k: d[k] for k in names if k in d}
        kw["n_screws"] = int(kw.get("n_screws", 3))
        kw["material"] = str(kw.get("material", "Ti64"))
        return cls(**kw)


def _snap(v: float, res: float) -> float:
    return float(np.round(np.round(v / res) * res, 6))


def sample_designs(n: int, seed: int = 0) -> list[Design]:
    """Latin-hypercube sample of the design space.

    10 LHS dimensions: 8 continuous parameters, number of screws and plate
    material (the last two are mapped from uniform LHS strata to categories).
    Values are snapped to a manufacturing-style resolution so that all
    geometric breakpoints fall on a 0.05 mm grid.
    """
    names = list(CONTINUOUS_BOUNDS)
    sampler = qmc.LatinHypercube(d=len(names) + 2, seed=seed)
    u = sampler.random(n)
    designs = []
    for row in u:
        kw = {}
        for j, name in enumerate(names):
            lo, hi, res = CONTINUOUS_BOUNDS[name]
            kw[name] = _snap(lo + row[j] * (hi - lo), res)
        kw["n_screws"] = int(N_SCREWS_CHOICES[min(int(row[-2] * 3), 2)])
        kw["material"] = PLATE_MATERIALS[min(int(row[-1] * 4), 3)]
        if kw["material"] != "Ti64_lattice":
            kw["rel_density"] = 1.0
        d = Design(**kw)
        d.validate()
        designs.append(d)
    return designs
