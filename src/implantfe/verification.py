"""Code-verification problems with closed-form reference solutions."""
from __future__ import annotations

import numpy as np
from skfem import MeshQuad

from . import design as dz
from .design import Design
from .fem import solve_plane_stress, subdivide

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2 compatibility


def _tip_deflection(sol, L, y0, y1):
    idx, X = sol.component(1)
    m = np.isclose(X[0], L) & (X[1] >= y0 - 1e-9) & (X[1] <= y1 + 1e-9)
    yy, vv = X[1, m], sol.u[idx][m]
    o = np.argsort(yy)
    return float(_trapz(vv[o], yy[o]) / (yy[o][-1] - yy[o][0]))


def cantilever(L=200.0, H=10.0, h=1.0, E=110_000.0, nu=0.3, b=12.0, P=100.0):
    """Clamped-free beam with a transverse end load P (parabolic shear traction).

    Returns FE tip deflection and the Euler-Bernoulli and Timoshenko values.
    """
    x = subdivide(np.array([0.0, L]), h)
    y = subdivide(np.array([0.0, H]), h, min_div=2)
    mesh = MeshQuad.init_tensor(x, y)
    n = mesh.t.shape[1]
    E_ = np.full(n, E)
    nu_ = np.full(n, nu)
    b_ = np.full(n, b)
    I = b * H**3 / 12
    A = b * H

    def line_load(X):  # parabolic shear, integrates to -P
        s = X[1] - H / 2
        qy = -6 * P / H**3 * (H**2 / 4 - s**2)
        return 0.0 * qy, qy

    sol = solve_plane_stress(mesh, E_, nu_, b_,
                             clamp=lambda X: np.isclose(X[0], 0.0),
                             traction_facets=lambda X: np.isclose(X[0], L),
                             line_load=line_load)
    d_fe = -_tip_deflection(sol, L, 0.0, H)
    d_eb = P * L**3 / (3 * E * I)
    G = E / (2 * (1 + nu))
    d_timo = d_eb + P * L / (5 / 6 * G * A)
    return dict(fe=d_fe, euler_bernoulli=d_eb, timoshenko=d_timo, n_dofs=sol.n_dofs,
                err_eb=(d_fe - d_eb) / d_eb, err_timo=(d_fe - d_timo) / d_timo)


def bilayer_cantilever(L=200.0, h=0.5, P=50.0):
    """Two bonded layers with different E and out-of-plane thickness b.

    Checks the E*b weighting used for plate/bone/screw parts against
    transformed-section (composite) beam theory.
    """
    E1, b1, h1 = 17_000.0, 18.0, 4.0  # bone-like layer
    E2, b2, h2 = 110_000.0, 12.0, 3.0  # plate-like layer
    nu = 0.3
    x = subdivide(np.array([0.0, L]), h)
    y = subdivide(np.array([0.0, h1, h1 + h2]), h, min_div=2)
    mesh = MeshQuad.init_tensor(x, y)
    cy = mesh.p[:, mesh.t].mean(axis=1)[1]
    top = cy > h1
    E_ = np.where(top, E2, E1)
    b_ = np.where(top, b2, b1)
    nu_ = np.full(len(cy), nu)

    def line_load(X):  # uniform shear over the end face; resultant -P
        qy = -P / (h1 + h2) + 0.0 * X[1]
        return 0.0 * qy, qy

    sol = solve_plane_stress(mesh, E_, nu_, b_,
                             clamp=lambda X: np.isclose(X[0], 0.0),
                             traction_facets=lambda X: np.isclose(X[0], L),
                             line_load=line_load)
    d_fe = -_tip_deflection(sol, L, 0.0, h1 + h2)
    EA1, EA2 = E1 * b1 * h1, E2 * b2 * h2
    yc = (EA1 * h1 / 2 + EA2 * (h1 + h2 / 2)) / (EA1 + EA2)
    EI = (E1 * (b1 * h1**3 / 12 + b1 * h1 * (h1 / 2 - yc) ** 2)
          + E2 * (b2 * h2**3 / 12 + b2 * h2 * (h1 + h2 / 2 - yc) ** 2))
    d_eb = P * L**3 / (3 * EI)
    return dict(fe=d_fe, euler_bernoulli=d_eb, err_eb=(d_fe - d_eb) / d_eb, n_dofs=sol.n_dofs)


def plate_section_check(h: float = 1.0, design: Design | None = None):
    """Statically determinate check on the full construct model.

    With an open (non-contacting) fracture gap the plate is the only load path,
    so at the fracture plane it must carry the full axial force F and the
    moment F*(y_plate - y_load). Compares FE sigma_xx through the plate
    thickness at x = 0 with N/A + M*z/I.
    """
    from . import model

    des = design or Design(t_plate=5.0, material="SS316L", d_inner=35.0, n_screws=2,
                           gap=5.0, load=200.0)
    sol, lab = model.solve_mode(des, h, "fractured")
    assert sol.n_contact_active == 0, "check requires an open gap"
    sxx = sol.stresses()[0]
    P = sol.qp_coords()
    pm = lab == model.PLATE
    px, py, ps = P[0][pm].ravel(), P[1][pm].ravel(), sxx[pm].ravel()
    near = np.abs(px) < h  # quadrature points within one element of x = 0
    D, so, tp, F = dz.BONE_OD, dz.STANDOFF, des.t_plate, des.load
    y_plate = D + so + tp / 2
    y_load = D / 2 - dz.LOAD_ECCENTRICITY
    A = dz.PLATE_WIDTH * tp
    I = dz.PLATE_WIDTH * tp**3 / 12
    M = -F * (y_plate - y_load)  # sign: compressive force below the plate
    s_beam = -F / A - M * (py[near] - y_plate) / I
    err = np.max(np.abs(ps[near] - s_beam)) / np.max(np.abs(s_beam))
    return dict(max_rel_err=float(err), sigma_beam_max=float(np.max(np.abs(s_beam))),
                sigma_fe_max=float(np.max(np.abs(ps[near]))))


# ------------------------------------------------------------ study drivers

CONVERGENCE_CASES = {
    "A (open gap)": Design(t_plate=5.0, material="SS316L", d_inner=15.0, n_screws=3,
                           screw_spacing=16.0, gap=5.0, E_bone=17.0, t_cortex=4.0, load=100.0),
    "B (gap contact)": Design(t_plate=3.0, material="CFPEEK", d_inner=20.0, n_screws=3,
                              screw_spacing=16.0, gap=2.0, E_bone=12.0, t_cortex=3.0, load=500.0),
}
CONVERGENCE_QOIS = ["plate_vm", "plate_vm_raw", "ifs_near", "ifs_far", "ssi", "stiffness"]


def analytic_table() -> "pd.DataFrame":
    import pandas as pd

    rows = []
    for h in (4.0, 2.0, 1.0, 0.5):
        r = cantilever(L=200.0, H=10.0, h=h)
        rows.append({"check": "cantilever L/H=20, end shear", "h": h, "fe": r["fe"],
                     "reference": r["timoshenko"], "ref_name": "Timoshenko beam",
                     "rel_err": r["err_timo"], "rel_err_vs_euler_bernoulli": r["err_eb"],
                     "n_dofs": int(r["n_dofs"])})
    for h in (1.0, 0.5):
        r = bilayer_cantilever(h=h)
        rows.append({"check": "bilayer cantilever (E and thickness differ)", "h": h, "fe": r["fe"],
                     "reference": r["euler_bernoulli"], "ref_name": "composite Euler-Bernoulli",
                     "rel_err": r["err_eb"], "n_dofs": int(r["n_dofs"])})
    r = plate_section_check(h=1.0)
    rows.append({"check": "construct: plate sigma_xx at open gap (x=0)", "h": 1.0,
                 "fe": r["sigma_fe_max"], "reference": r["sigma_beam_max"],
                 "ref_name": "statics N/A + M z/I", "rel_err": r["max_rel_err"]})
    return pd.DataFrame(rows)


def _conv_job(args):
    from .model import run_design

    name, h = args
    out = run_design(CONVERGENCE_CASES[name], h=h)
    return {"case": name, "h": h,
            **{k: out[k] for k in CONVERGENCE_QOIS + ["n_dofs", "gap_contact", "t_fe_total"]}}


def convergence_table(h_levels, workers: int = 1) -> "pd.DataFrame":
    import pandas as pd

    jobs = [(c, h) for c in CONVERGENCE_CASES for h in h_levels]
    if workers > 1:
        from multiprocessing import Pool

        with Pool(min(workers, len(jobs))) as p:
            rows = p.map(_conv_job, jobs)
    else:
        rows = [_conv_job(j) for j in jobs]
    conv = pd.DataFrame(rows)
    for c in CONVERGENCE_CASES:
        m = conv.case == c
        ref = conv[m & (conv.h == min(h_levels))].iloc[0]
        for q in CONVERGENCE_QOIS:
            conv.loc[m, f"{q}_rel_diff_finest"] = (conv.loc[m, q] - ref[q]) / abs(ref[q])
    return conv
