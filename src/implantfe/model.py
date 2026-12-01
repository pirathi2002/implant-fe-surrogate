"""Parametric 2D plane-stress model of a plated diaphyseal fracture.

Geometry (x along the bone axis, fracture centre at x = 0; y transverse):

    y = D+s+t  +------------- plate (locked, stand-off s) -------------+
    y = D+s    +---||-------||--------         --------||-------||-----+
    y = D      ====||=======||=======  near  | ========||=======||=====  near cortex
                   ||       ||               |         ||       ||       (medullary canal: void)
    y = 0      ====||=======||=======  far   | ========||=======||=====  far cortex
               <- fixture |              gap g              | fixture ->

* Bone diaphysis = two cortical strips (near/far) of thickness t_c on a 26 mm
  outer diameter; the medullary canal is empty.
* Out-of-plane thicknesses: bone b_bone chosen so that the 2D section has the
  same flexural rigidity (E*I) as a circular tube with the same outer diameter
  and cortical thickness; plate = plate width (12 mm); screws b_s such that a
  strip of width d has the second moment of area of a circular screw of
  diameter d (b_s = 3*pi*d/16).
* Inside the cortex the screw strip is a bonded bone+screw mixture
  (E*b = E_s*b_s + E_bone*(b_bone - b_s)); screws are tied to bone and plate
  (perfect bond, no threads, no pull-out).
* Three configurations are solved per design:
    - "fractured": empty transverse gap (early post-operative state, no callus);
      exact frictionless node-to-node contact prevents the fragments interpenetrating
      if the gap closes. -> plate stress, interfragmentary strain, stiffness.
    - "healed": gap filled with cortical bone, implant retained. -> bone stress
      under the plate.
    - "intact": same bone, no fracture, no implant. -> reference bone stress.
* Both bone ends are potted in stiff blocks; left block clamped, right block
  loaded with an axial compressive force F whose line of action is offset by
  e = 20 mm towards the far cortex (axial + bending; plate on tension side).
"""
from __future__ import annotations

import time

import numpy as np
from skfem import MeshQuad

from . import design as dz
from .design import Design
from .fem import Solution, component_dofs, solve_plane_stress, subdivide
from .materials import BONE_NU, FIXTURE, SCREW

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2 compatibility

# element labels
VOID, FIXT, CORTEX, SCREW_IN_BONE, SCREW_FREE, PLATE = -1, 0, 1, 2, 3, 4
MODES = ("fractured", "healed", "intact")

DEFAULT_H = 1.0  # default element size [mm]; chosen from the convergence study
SINGULAR_EXCLUSION = 1.0  # radius around screw/plate re-entrant corners [mm]


def bone_out_of_plane_thickness(D: float, tc: float) -> float:
    di = D - 2 * tc
    return 3 * np.pi / 16 * (D**4 - di**4) / (D**3 - di**3)


def screw_out_of_plane_thickness(d: float) -> float:
    return 3 * np.pi * d / 16


def build_mesh(des: Design, h: float = DEFAULT_H, mode: str = "fractured"):
    """Return mesh, per-element labels and (E, nu, b) arrays for one configuration."""
    if mode not in MODES:
        raise ValueError(mode)
    D, so, tc, tp = dz.BONE_OD, dz.STANDOFF, des.t_cortex, des.t_plate
    Lb, Lf = dz.BONE_LENGTH, dz.FIXTURE_LENGTH
    ds = dz.SCREW_DIAM
    xs = des.screw_x
    Lp = des.plate_half_length
    g = des.gap

    # the same breakpoints (hence identical grids) are used for all modes
    xb = [-Lb / 2 - Lf, -Lb / 2, -Lp, -g / 2, g / 2, Lp, Lb / 2, Lb / 2 + Lf]
    xb += list(xs - ds / 2) + list(xs + ds / 2)
    yb = [0.0, tc, D - tc, D, D + so, D + so + tp]
    x = subdivide(np.array(xb), h)
    y = subdivide(np.array(yb), h, min_div=2)  # >= 2 Q2 elements per layer
    mesh = MeshQuad.init_tensor(x, y)
    cx, cy = mesh.p[:, mesh.t].mean(axis=1)

    in_screw = np.zeros_like(cx, bool)
    for xc in xs:
        in_screw |= np.abs(cx - xc) < ds / 2
    in_cortex = (cy < tc) | ((cy > D - tc) & (cy < D))
    in_canal = (cy > tc) & (cy < D - tc)
    in_fixture = (cy < D) & (np.abs(cx) > Lb / 2)
    in_gap = np.abs(cx) < g / 2
    in_standoff = (cy > D) & (cy < D + so)
    in_plate = (cy > D + so) & (np.abs(cx) < Lp)

    lab = np.full(cx.shape, VOID)
    if mode == "intact":
        lab[in_cortex] = CORTEX
    else:
        lab[in_cortex] = CORTEX
        if mode == "fractured":
            lab[in_cortex & in_gap] = VOID
        lab[in_cortex & in_screw] = SCREW_IN_BONE
        lab[(in_canal | in_standoff) & in_screw] = SCREW_FREE
        lab[in_plate] = PLATE
    lab[in_fixture] = FIXT

    keep = lab != VOID
    mesh = mesh.remove_elements(np.nonzero(~keep)[0])
    lab = lab[keep]

    plate = des.plate
    b_bone = bone_out_of_plane_thickness(D, tc)
    b_s = screw_out_of_plane_thickness(ds)
    Eb_mpa = des.E_bone * 1000.0
    E = np.empty(lab.shape)
    nu = np.empty(lab.shape)
    b = np.empty(lab.shape)
    for code, (Ei, nui, bi) in {
        FIXT: (FIXTURE.E, FIXTURE.nu, b_bone),
        CORTEX: (Eb_mpa, BONE_NU, b_bone),
        # bonded mixture through the thickness; E*b is what enters the stiffness
        SCREW_IN_BONE: ((SCREW.E * b_s + Eb_mpa * (b_bone - b_s)) / b_bone, BONE_NU, b_bone),
        SCREW_FREE: (SCREW.E, SCREW.nu, b_s),
        PLATE: (plate.E, plate.nu, dz.PLATE_WIDTH),
    }.items():
        m = lab == code
        E[m], nu[m], b[m] = Ei, nui, bi
    return mesh, lab, E, nu, b


def _gap_contact_pairs(des: Design):
    """Callable building node-to-node contact pairs across the fracture gap."""
    D, tc, g = dz.BONE_OD, des.t_cortex, des.gap

    def build(mesh, dofs):
        idx, X = component_dofs(mesh, dofs, 0)  # global DOFs of u_x and locations
        im_all, ip_all = [], []
        for y0, y1 in ((0.0, tc), (D - tc, D)):
            in_y = (X[1] >= y0 - 1e-7) & (X[1] <= y1 + 1e-7)
            lm = np.nonzero(np.isclose(X[0], -g / 2, atol=1e-7) & in_y)[0]
            lp = np.nonzero(np.isclose(X[0], g / 2, atol=1e-7) & in_y)[0]
            lm = lm[np.argsort(X[1, lm])]
            lp = lp[np.argsort(X[1, lp])]
            assert np.allclose(X[1, lm], X[1, lp]), "gap faces must have matching nodes"
            yy = X[1, lm]
            im_all.append(idx[lm])
            ip_all.append(idx[lp])
        im = np.concatenate(im_all)
        ip = np.concatenate(ip_all)
        return im, ip, np.full(len(im), g)

    return build


def solve_mode(des: Design, h: float = DEFAULT_H, mode: str = "fractured"):
    mesh, lab, E, nu, b = build_mesh(des, h, mode)
    D = dz.BONE_OD
    xmax = dz.BONE_LENGTH / 2 + dz.FIXTURE_LENGTH
    F, e = des.load, dz.LOAD_ECCENTRICITY
    yc = D / 2

    # Linearly varying line load on the right fixture face. Resultant: axial
    # compression F acting at y = yc - e (towards the far cortex).
    def line_load(X):
        qx = -F / D + 12.0 * e * F * (X[1] - yc) / D**3
        return qx, 0.0 * qx

    sol = solve_plane_stress(
        mesh, E, nu, b,
        clamp=lambda X: np.isclose(X[0], -xmax),
        traction_facets=lambda X: np.isclose(X[0], xmax) & (X[1] <= D + 1e-9),
        line_load=line_load,
        contact=_gap_contact_pairs(des) if mode == "fractured" else None,
    )
    return sol, lab


def _face_mean(u, comp, xface, y0, y1):
    """Trapezoid mean over y in [y0, y1] of nodal values on the line x = xface."""
    idx, X = comp
    vals = u[idx]
    m = np.isclose(X[0], xface, atol=1e-7) & (X[1] >= y0 - 1e-7) & (X[1] <= y1 + 1e-7)
    yy, vv = X[1, m], vals[m]
    o = np.argsort(yy)
    yy, vv = yy[o], vv[o]
    return float(_trapz(vv, yy) / (yy[-1] - yy[0]))


def _under_plate_mask(sol: Solution, lab, des: Design, cortex: str = "near"):
    """Cortical bone elements between the outermost screws, excluding the
    screw strips (identical in healed and intact models). cortex = "near"
    (directly under the plate) or "far"."""
    cx, cy = sol.mesh.p[:, sol.mesh.t].mean(axis=1)
    hi = des.d_inner + (des.n_screws - 1) * des.screw_spacing
    side = cy > dz.BONE_OD / 2 if cortex == "near" else cy < dz.BONE_OD / 2
    m = (lab == CORTEX) & (np.abs(cx) < hi) & side
    for xc in des.screw_x:
        m &= np.abs(cx - xc) > dz.SCREW_DIAM / 2
    return m


def _region_mean(sol: Solution, field, mask):
    w = sol.dx[mask] * sol.b[mask, None]
    return float((field[mask] * w).sum() / w.sum())


def run_design(des: Design, h: float = DEFAULT_H, r_excl: float = SINGULAR_EXCLUSION,
               return_solution: bool = False):
    """Solve fractured, healed and intact models; return scalar outputs (dict)."""
    des.validate()
    t0 = time.perf_counter()
    D, so, tc, g = dz.BONE_OD, dz.STANDOFF, des.t_cortex, des.gap
    xmax = dz.BONE_LENGTH / 2 + dz.FIXTURE_LENGTH

    # ------------------------------------------------ fractured (early) state
    sol, lab = solve_mode(des, h, "fractured")
    # peak stresses at element nodes (surface values), unaveraged per element
    vm = sol.stresses(at="nodes")[3]
    P = sol.qp_coords(at="nodes")
    pm = lab == PLATE
    px, py = P[0][pm], P[1][pm]
    corners_x = np.concatenate([des.screw_x - dz.SCREW_DIAM / 2, des.screw_x + dz.SCREW_DIAM / 2])
    dist = np.sqrt((px[..., None] - corners_x) ** 2 + (py[..., None] - (D + so)) ** 2).min(-1)
    dist = np.round(dist, 9)
    vm_plate = vm[pm]
    plate_vm_raw = float(vm_plate.max())
    plate_vm = float(vm_plate[dist >= r_excl].max())

    cx_, cy_ = sol.component(0), sol.component(1)
    u = sol.u
    res = {}
    for name, (y0, y1) in {"near": (D - tc, D), "far": (0.0, tc)}.items():
        dux = _face_mean(u, cx_, g / 2, y0, y1) - _face_mean(u, cx_, -g / 2, y0, y1)
        duy = _face_mean(u, cy_, g / 2, y0, y1) - _face_mean(u, cy_, -g / 2, y0, y1)
        res[f"ifs_{name}"] = -dux / g * 100.0  # % ; positive = gap closing
        res[f"shear_{name}"] = duy  # mm
    u_load = -_face_mean(u, cx_, xmax, 0.0, D)
    t_fractured = time.perf_counter() - t0

    # ------------------------------------------- healed vs intact (shielding)
    sol_h, lab_h = solve_mode(des, h, "healed")
    sol_i, lab_i = solve_mode(des, h, "intact")
    vm_h = sol_h.stresses()[3]
    vm_i = sol_i.stresses()[3]
    bone = {}
    for c in ("near", "far"):
        bone[c] = (_region_mean(sol_h, vm_h, _under_plate_mask(sol_h, lab_h, des, c)),
                   _region_mean(sol_i, vm_i, _under_plate_mask(sol_i, lab_i, des, c)))
    bone_vm_healed, bone_vm_intact = bone["near"]

    out = dict(
        plate_vm=plate_vm,
        plate_vm_raw=plate_vm_raw,
        ifs_near=res["ifs_near"],
        ifs_far=res["ifs_far"],
        shear_near=res["shear_near"],
        shear_far=res["shear_far"],
        stiffness=des.load / u_load,
        gap_contact=bool(sol.n_contact_active > 0),
        n_contact_nodes=sol.n_contact_active,
        ssi=1.0 - bone_vm_healed / bone_vm_intact,
        bone_vm_healed=bone_vm_healed,
        bone_vm_intact=bone_vm_intact,
        ssi_far=1.0 - bone["far"][0] / bone["far"][1],
        fatigue_ratio=plate_vm / des.plate.fatigue,
        n_dofs=sol.n_dofs,
        t_fe_fractured=t_fractured,
        t_fe_total=time.perf_counter() - t0,
    )
    if return_solution:
        return out, dict(fractured=(sol, lab, vm), healed=(sol_h, lab_h, vm_h),
                         intact=(sol_i, lab_i, vm_i))
    return out
