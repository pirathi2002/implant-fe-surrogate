"""Material models (linear elastic, isotropic).

Units throughout the package: mm, N, MPa.

The fatigue-strength values are nominal round numbers taken from the general
implant-materials literature. They are used only to define a *design
constraint* in the design-exploration demo; they are not material data for
real implant design.
"""
from __future__ import annotations

from dataclasses import dataclass

# Gibson-Ashby constants for a bending-dominated open-cell lattice:
#   E*/E_s = C1 * rho^2 ,   sigma*/sigma_s = C2 * rho^1.5
GA_C1 = 1.0
GA_C2 = 0.3


@dataclass(frozen=True)
class Material:
    name: str
    E: float  # Young's modulus [MPa]
    nu: float  # Poisson's ratio [-]
    fatigue: float  # nominal (macroscopic) fatigue strength at ~1e7 cycles [MPa]


TI64 = Material("Ti-6Al-4V", E=110_000.0, nu=0.34, fatigue=500.0)
SS316L = Material("316L stainless steel", E=193_000.0, nu=0.30, fatigue=300.0)
# Continuous-fibre CF-PEEK idealised as isotropic (in reality orthotropic).
CFPEEK = Material("CF-PEEK", E=50_000.0, nu=0.30, fatigue=250.0)

PLATE_MATERIALS = ("Ti64", "SS316L", "CFPEEK", "Ti64_lattice")

BONE_NU = 0.30
FIXTURE = Material("loading fixture", E=200_000.0, nu=0.30, fatigue=float("inf"))
SCREW = TI64  # all screws are solid Ti-6Al-4V


def lattice_ti64(rel_density: float) -> Material:
    """Homogenised Ti-6Al-4V lattice via Gibson-Ashby scaling.

    E = C1 * rho^2 * E_s ; fatigue strength scaled like plastic-collapse
    strength, C2 * rho^1.5 * sigma_f,s (an assumption; lattice fatigue depends
    strongly on cell type and surface finish). Poisson's ratio set to 0.3.
    """
    if not 0.0 < rel_density <= 1.0:
        raise ValueError("relative density must be in (0, 1]")
    return Material(
        f"Ti-6Al-4V lattice (rho={rel_density:.2f})",
        E=GA_C1 * rel_density**2 * TI64.E,
        nu=0.30,
        fatigue=GA_C2 * rel_density**1.5 * TI64.fatigue,
    )


def plate_material(name: str, rel_density: float = 1.0) -> Material:
    if name == "Ti64":
        return TI64
    if name == "SS316L":
        return SS316L
    if name == "CFPEEK":
        return CFPEEK
    if name == "Ti64_lattice":
        return lattice_ti64(rel_density)
    raise KeyError(name)
