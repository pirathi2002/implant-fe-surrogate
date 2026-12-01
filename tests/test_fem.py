"""Verification tests for the FE code (run: pytest -q)."""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from implantfe import Design, run_design  # noqa: E402
from implantfe import model, verification  # noqa: E402
from implantfe.materials import TI64, lattice_ti64  # noqa: E402


def test_cantilever_matches_beam_theory():
    r = verification.cantilever(L=200.0, H=10.0, h=1.0)
    # slender beam (L/H = 20): FE within 0.5 % of Euler-Bernoulli and Timoshenko
    assert abs(r["err_eb"]) < 5e-3
    assert abs(r["err_timo"]) < 5e-3


def test_cantilever_converges_under_refinement():
    errs = [abs(verification.cantilever(L=100.0, H=10.0, h=h)["err_timo"]) for h in (5.0, 2.5, 1.25)]
    assert errs[-1] < 1e-2
    assert errs[-1] <= errs[0] + 1e-4


def test_bilayer_thickness_weighting():
    # different E and out-of-plane thickness per layer vs transformed-section theory
    r = verification.bilayer_cantilever(L=200.0, h=0.5)
    assert abs(r["err_eb"]) < 5e-3


def test_plate_carries_full_load_across_open_gap():
    r = verification.plate_section_check(h=1.0)
    assert r["max_rel_err"] < 1e-3


def test_gibson_ashby_limits():
    assert lattice_ti64(1.0).E == pytest.approx(TI64.E)
    assert lattice_ti64(0.5).E == pytest.approx(0.25 * TI64.E)


def test_gap_contact_prevents_interpenetration():
    # very flexible plate, small gap, high load -> far cortex must close and touch
    des = Design(t_plate=2.0, material="Ti64_lattice", rel_density=0.3, gap=1.0, load=700.0)
    out = run_design(des, h=1.0)
    assert out["gap_contact"]
    assert out["ifs_far"] <= 100.0 + 1e-6  # closure cannot exceed the gap (exact contact)


def test_no_contact_solution_is_linear_in_load():
    des = Design(t_plate=6.0, material="SS316L", gap=6.0, load=100.0)
    a = run_design(des, h=1.5)
    b = run_design(Design(**{**des.to_dict(), "load": 200.0}), h=1.5)
    assert not a["gap_contact"] and not b["gap_contact"]
    assert b["plate_vm"] == pytest.approx(2 * a["plate_vm"], rel=1e-6)
    assert b["ifs_far"] == pytest.approx(2 * a["ifs_far"], rel=1e-6)
    assert b["ssi"] == pytest.approx(a["ssi"], abs=1e-9)  # SSI is load-independent


def test_stiffer_plate_shields_more_and_reduces_motion():
    soft = run_design(Design(material="CFPEEK", gap=6.0, load=150.0), h=1.5)
    stiff = run_design(Design(material="SS316L", gap=6.0, load=150.0), h=1.5)
    assert stiff["ssi"] > soft["ssi"]
    assert stiff["ifs_far"] < soft["ifs_far"]


def test_mesh_labels_and_breakpoints():
    des = Design()
    mesh, lab, E, nu, b = model.build_mesh(des, h=1.0, mode="fractured")
    assert np.isclose(mesh.p[0], des.gap / 2).any()
    assert (lab == model.PLATE).any() and (lab == model.SCREW_FREE).any()
    assert np.all(E > 0) and np.all(b > 0)


def test_fast_assembly_matches_scikit_fem():
    from skfem.assembly import Dofs

    from implantfe import fem

    mesh, lab, E, nu, b = model.build_mesh(Design(), h=2.0, mode="fractured")
    K_fast = fem.assemble_stiffness(mesh, Dofs(mesh, fem._elem()), E, nu, b)
    K_ref = fem.generic_stiffness(mesh, E, nu, b)
    assert abs(K_fast - K_ref).max() / abs(K_ref).max() < 1e-12


def test_peak_plate_stress_is_mesh_converged():
    des = verification.CONVERGENCE_CASES["A (open gap)"]
    a = run_design(des, h=2.0)["plate_vm"]
    b = run_design(des, h=1.0)["plate_vm"]
    assert abs(a - b) / b < 1e-3
