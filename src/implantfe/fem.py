"""2D plane-stress linear-elastic solver for structured rectangular grids.

Biquadratic (9-node Lagrange, Q2) quadrilaterals. scikit-fem provides the
element, the DOF numbering and the reference element matrices; because every
element is an axis-aligned rectangle, the element stiffness is an exact
closed-form combination of six reference matrices,

    K_e = c [ (b/a) P1 + (a/b) P2 + nu P3 + (1-nu)/2 ((a/b) P4 + (b/a) P5 + P6) ],
    c   = E t / (1 - nu^2),

(a, b = element width/height, t = out-of-plane thickness), which makes the
assembly fully vectorised. `tests/test_fem.py` checks the result against
scikit-fem's generic assembly.

Element-wise properties: Young's modulus E [MPa], Poisson's ratio nu and
out-of-plane thickness t [mm]. Stiffness uses E*t, stresses use E only, so
the thickness may differ between parts (plate, screws, bone) of one 2D model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy import sparse
from scipy.optimize import nnls
from scipy.sparse.linalg import splu
from skfem import Basis, BilinearForm, ElementQuad2, ElementVector, MeshQuad, asm
from skfem.assembly import Dofs
from skfem.helpers import ddot, sym_grad, trace

INTORDER = 4  # 3x3 Gauss points

def subdivide(breaks: np.ndarray, h: float, min_div: int = 1) -> np.ndarray:
    """Node coordinates that include every breakpoint, spacing <= h."""
    breaks = np.unique(np.round(np.asarray(breaks, float), 9))
    out = [breaks[:1]]
    for a, b in zip(breaks[:-1], breaks[1:]):
        n = max(min_div, int(np.ceil((b - a) / h - 1e-9)))
        out.append(np.linspace(a, b, n + 1)[1:])
    return np.concatenate(out)


def _elem():
    return ElementVector(ElementQuad2())


@BilinearForm
def stiffness_form(u, v, w):
    """Generic plane-stress form (used for verification of the fast assembly)."""
    Eb, nu = w["Eb"], w["nu"]
    lam = Eb * nu / (1.0 - nu**2)
    mu = Eb / (2.0 * (1.0 + nu))
    eu = sym_grad(u)
    return 2.0 * mu * ddot(eu, sym_grad(v)) + lam * trace(eu) * trace(sym_grad(v))


def _pattern(mesh: MeshQuad) -> np.ndarray:
    """Local vertex pattern (4 x 2 array of 0/1) of every element; must be uniform."""
    P = mesh.p[:, mesh.t]  # (2, 4, nel)
    lo = P.min(axis=1, keepdims=True)
    hi = P.max(axis=1, keepdims=True)
    pat = np.rint((P - lo) / (hi - lo)).astype(int)  # (2, 4, nel)
    if not np.all(pat == pat[:, :, :1]):
        raise ValueError("elements do not share a common local orientation")
    return pat[:, :, 0].T  # (4, 2)


@lru_cache(maxsize=4)
def _reference(pattern: tuple):
    """Reference data on the unit square with the given local vertex order."""
    p = np.array(pattern, float).T  # (2, 4)
    ref = MeshQuad(p, np.arange(4)[:, None])
    basis = Basis(ref, _elem(), intorder=INTORDER)
    ed = basis.element_dofs[:, 0]

    def mat(form):
        return asm(BilinearForm(form), basis).toarray()[np.ix_(ed, ed)]

    g = lambda u, i, j: u.grad[i][j]  # noqa: E731  d u_i / d x_j
    P = [
        mat(lambda u, v, w: g(u, 0, 0) * g(v, 0, 0)),  # (b/a)
        mat(lambda u, v, w: g(u, 1, 1) * g(v, 1, 1)),  # (a/b)
        mat(lambda u, v, w: g(u, 0, 0) * g(v, 1, 1) + g(u, 1, 1) * g(v, 0, 0)),  # nu
        mat(lambda u, v, w: g(u, 0, 1) * g(v, 0, 1)),  # (1-nu)/2 (a/b)
        mat(lambda u, v, w: g(u, 1, 0) * g(v, 1, 0)),  # (1-nu)/2 (b/a)
        mat(lambda u, v, w: g(u, 0, 1) * g(v, 1, 0) + g(u, 1, 0) * g(v, 0, 1)),  # (1-nu)/2
    ]
    # physical gradients d phi_i[comp] / d x_dir on the unit square, per local DOF
    G = np.stack([basis.basis[i][0].grad[:, :, 0, :] for i in range(len(ed))])
    xi = basis.global_coordinates().value[:, 0, :]  # (2, nqp) in the unit square
    w = basis.dx[0].copy()  # sums to 1
    # the same at the 3x3 Lagrange node positions (for surface/peak stresses);
    # the node grid is invariant under the symmetries of the square, so the
    # physical locations follow from global_coordinates()
    g1 = np.array([0.0, 0.5, 1.0])
    Xn = np.array(np.meshgrid(g1, g1)).reshape(2, -1)
    bn = Basis(ref, _elem(), quadrature=(Xn, np.full(9, 1.0 / 9)))
    Gn = np.stack([bn.basis[i][0].grad[:, :, 0, :] for i in range(len(ed))])
    xin = bn.global_coordinates().value[:, 0, :]
    return dict(P=np.array(P), G=G, xi=xi, w=w, Gn=Gn, xin=xin)


@dataclass
class Solution:
    mesh: MeshQuad
    dofs: Dofs
    u: np.ndarray
    E: np.ndarray  # per element
    nu: np.ndarray
    b: np.ndarray
    n_dofs: int
    n_contact_active: int = 0
    _geo: dict = field(default_factory=dict, repr=False)

    def _geometry(self):
        if not self._geo:
            P = self.mesh.p[:, self.mesh.t]
            self._geo = dict(x0=P[0].min(0), y0=P[1].min(0),
                             a=P[0].max(0) - P[0].min(0), b=P[1].max(0) - P[1].min(0))
        return self._geo

    @property
    def ref(self):
        return _reference(tuple(map(tuple, _pattern(self.mesh))))

    @property
    def dx(self):
        """Quadrature weights in physical area, shape (nel, nqp)."""
        g = self._geometry()
        return (g["a"] * g["b"])[:, None] * self.ref["w"][None, :]

    def qp_coords(self, at: str = "qp"):
        g = self._geometry()
        xi = self.ref["xi" if at == "qp" else "xin"]
        return np.stack([g["x0"][:, None] + g["a"][:, None] * xi[0][None],
                         g["y0"][:, None] + g["b"][:, None] * xi[1][None]])

    def grad(self, at: str = "qp"):
        """Displacement gradient at quadrature points (at="qp") or at the element
        nodes (at="nodes", unaveraged), shape (2, 2, nel, npts)."""
        g = self._geometry()
        ue = self.u[self.dofs.element_dofs]  # (ndof_loc, nel)
        G = self.ref["G" if at == "qp" else "Gn"]  # (ndof_loc, comp, dir, npts)
        out = np.einsum("ie,icdq->cdeq", ue, G)
        out[:, 0] /= g["a"][None, :, None]
        out[:, 1] /= g["b"][None, :, None]
        return out

    def stresses(self, at: str = "qp"):
        """Stress components and von Mises, shape (nel, npts); see grad()."""
        Gr = self.grad(at)
        exx, eyy = Gr[0, 0], Gr[1, 1]
        gxy = Gr[0, 1] + Gr[1, 0]
        E = self.E[:, None]
        nu = self.nu[:, None]
        c = E / (1.0 - nu**2)
        sxx = c * (exx + nu * eyy)
        syy = c * (eyy + nu * exx)
        sxy = c * (1.0 - nu) / 2.0 * gxy
        vm = np.sqrt(sxx**2 - sxx * syy + syy**2 + 3.0 * sxy**2)
        return sxx, syy, sxy, vm

    def component(self, i: int):
        """(DOF indices, locations) of displacement component i on all nodes."""
        return component_dofs(self.mesh, self.dofs, i)


def component_dofs(mesh: MeshQuad, dofs: Dofs, i: int):
    """Global DOF indices and (2, n) locations of displacement component i."""
    fmid = mesh.p[:, mesh.facets].mean(axis=1)
    cen = mesh.p[:, mesh.t].mean(axis=1)
    idx = np.concatenate([dofs.nodal_dofs[i], dofs.facet_dofs[i], dofs.interior_dofs[i]])
    loc = np.concatenate([mesh.p, fmid, cen], axis=1)
    return idx, loc


def assemble_stiffness(mesh: MeshQuad, dofs: Dofs, E, nu, b):
    ref = _reference(tuple(map(tuple, _pattern(mesh))))
    P = mesh.p[:, mesh.t]
    a = P[0].max(0) - P[0].min(0)
    h = P[1].max(0) - P[1].min(0)
    c = E * b / (1.0 - nu**2)
    r, s = h / a, a / h
    coef = np.stack([c * r, c * s, c * nu, c * (1 - nu) / 2 * s, c * (1 - nu) / 2 * r,
                     c * (1 - nu) / 2])  # (6, nel)
    Ke = np.einsum("ke,kij->eij", coef, ref["P"])  # (nel, nloc, nloc)
    ed = dofs.element_dofs  # (nloc, nel)
    rows = np.repeat(ed.T, ed.shape[0], axis=1).ravel()
    cols = np.tile(ed.T, (1, ed.shape[0])).ravel()
    n = dofs.N
    return sparse.coo_matrix((Ke.ravel(), (rows, cols)), shape=(n, n)).tocsc()


def _edge_load(mesh, dofs, facets, line_load):
    """Consistent nodal loads of a traction line load on straight Q2 edges."""
    f = np.zeros(dofs.N)
    gp, gw = np.polynomial.legendre.leggauss(4)
    s = 0.5 * (gp + 1.0)
    w = 0.5 * gw
    N = np.stack([(1 - s) * (1 - 2 * s), s * (2 * s - 1), 4 * s * (1 - s)])  # end0, end1, mid
    for fa in facets:
        v0, v1 = mesh.facets[:, fa]
        X0, X1 = mesh.p[:, v0], mesh.p[:, v1]
        L = np.linalg.norm(X1 - X0)
        Xq = X0[:, None] + (X1 - X0)[:, None] * s[None, :]
        qx, qy = line_load(Xq)
        qx = np.broadcast_to(qx, s.shape)
        qy = np.broadcast_to(qy, s.shape)
        for comp, q in ((0, qx), (1, qy)):
            vals = (N * q * w).sum(axis=1) * L
            f[dofs.nodal_dofs[comp, v0]] += vals[0]
            f[dofs.nodal_dofs[comp, v1]] += vals[1]
            f[dofs.facet_dofs[comp, fa]] += vals[2]
    return f


def solve_plane_stress(
    mesh: MeshQuad,
    E: np.ndarray,
    nu: np.ndarray,
    b: np.ndarray,
    clamp: Callable[[np.ndarray], np.ndarray],
    traction_facets: Callable[[np.ndarray], np.ndarray],
    line_load: Callable[[np.ndarray], tuple],
    contact: Callable[[MeshQuad, Dofs], tuple] | None = None,
) -> Solution:
    """Solve K u = f, optionally with exact frictionless node-to-node contact.

    clamp(x) -> bool mask of facet midpoints where u = 0 (all components).
    traction_facets(x) -> bool mask of facet midpoints carrying the load.
    line_load(x) -> (qx, qy): force per unit length of boundary [N/mm]
        (i.e. traction already multiplied by the out-of-plane thickness).
    contact(mesh, dofs) -> (dof_minus, dof_plus, gap0): pairs of x-displacement
        DOFs facing each other across an initial opening gap0 > 0. The
        Signorini conditions  gap = gap0 + u_plus - u_minus >= 0,  lambda >= 0,
        gap * lambda = 0  are solved exactly: the stiffness matrix is factorised
        once, condensed onto the m contact pairs (C = B K^-1 B^T, SPD), and the
        resulting linear complementarity problem is solved as a non-negative
        least-squares problem.
    """
    E = np.asarray(E, float)
    nu = np.asarray(nu, float)
    b = np.asarray(b, float)
    dofs = Dofs(mesh, _elem())
    n = dofs.N
    K = assemble_stiffness(mesh, dofs, E, nu, b)
    f = _edge_load(mesh, dofs, mesh.facets_satisfying(traction_facets), line_load)

    cf = mesh.facets_satisfying(clamp)
    cv = np.unique(mesh.facets[:, cf])
    D = np.unique(np.concatenate([dofs.nodal_dofs[:, cv].ravel(), dofs.facet_dofs[:, cf].ravel()]))
    free = np.setdiff1d(np.arange(n), D)
    lu = splu(K[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A")
    u = np.zeros(n)
    u[free] = lu.solve(f[free])
    n_active = 0
    if contact is not None:
        im, ip, g0 = contact(mesh, dofs)
        pos = np.full(n, -1)
        pos[free] = np.arange(len(free))
        m = len(im)
        Bt = np.zeros((len(free), m))  # B^T restricted to free DOFs
        Bt[pos[ip], np.arange(m)] += 1.0
        Bt[pos[im], np.arange(m)] -= 1.0
        gap_free = g0 + u[ip] - u[im]
        if np.any(gap_free < 0.0):
            G = lu.solve(Bt)  # K^-1 B^T
            C = Bt.T @ G
            C = 0.5 * (C + C.T)
            L = np.linalg.cholesky(C)
            # min 0.5 l^T C l + q^T l, l >= 0   <=>   min ||L^T l + L^-1 q||, l >= 0
            lam, _ = nnls(L.T, -np.linalg.solve(L, gap_free), maxiter=50 * m)
            u[free] += G @ lam
            n_active = int((lam > 1e-9 * max(1.0, lam.max())).sum())
    return Solution(mesh, dofs, u, E, nu, b, n, n_active)


def generic_stiffness(mesh: MeshQuad, E, nu, b):
    """Stiffness via scikit-fem's generic assembly (reference for tests)."""
    basis = Basis(mesh, _elem(), intorder=INTORDER)
    nqp = basis.dx.shape[1]
    return asm(stiffness_form, basis,
               Eb=np.repeat((np.asarray(E) * np.asarray(b))[:, None], nqp, axis=1),
               nu=np.repeat(np.asarray(nu, float)[:, None], nqp, axis=1))
