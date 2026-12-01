# implant-fe-surrogate

Machine-learning surrogates with calibrated uncertainty for the virtual assessment of a
bone-fracture fixation plate. The project builds a parametric finite-element (FE) model of a
plated diaphyseal fracture, verifies it, samples it with a Latin hypercube, trains surrogate
models on the FE results, wraps them in split-conformal prediction intervals, and uses them for
a constrained design exploration whose best designs are checked again with the FE model.

## Motivation

Personalised implants and patient-specific fixation choices need performance estimates (implant
stress, fracture-gap motion, stress shielding) for many candidate designs and for each patient's
bone and loading. FE models can provide these numbers, but one FE analysis per candidate is too slow
for interactive design or for large searches. A surrogate fitted to a set of FE runs can be evaluated
in microseconds to milliseconds. However, its errors have to be quantified before a design decision
relies on it. This project tests one way to do that: distribution-free split-conformal intervals
around each surrogate prediction, used as robust constraints in the design search, with FE
re-verification of the selected designs.

## FE model

2D plane-stress, linear-elastic model in `src/implantfe/model.py`, solved with biquadratic
(9-node, Q2) quadrilaterals. scikit-fem supplies the element, the DOF numbering and the reference
matrices. Because every element is an axis-aligned rectangle, the stiffness assembly is vectorised
in closed form (`src/implantfe/fem.py`). It matches scikit-fem's generic assembly to machine
precision (test `test_fast_assembly_matches_scikit_fem`).

Geometry (x along the bone axis, fracture centre at x = 0):

- Diaphysis: outer diameter 26 mm, free length 230 mm, represented by a near cortex (plate side)
  and a far cortex of thickness t_c with an empty medullary canal between them. Both ends are
  potted in stiff loading blocks (E = 200 GPa, 20 mm long).
- Transverse fracture with an empty gap of width g (no callus), i.e. the early post-operative
  state.
- Locked plate, 12 mm wide, thickness t_p, with a 1 mm stand-off from the bone (no plate-bone
  contact), and n screws per fragment at pitch s. The innermost screws are at distance d_in from
  the fracture centre, so the working length is 2 d_in.
- Screws: 3.5 mm wide strips through both cortices, tied to plate and bone.
- Out-of-plane thicknesses: the bone thickness is set so that the 2D section has the flexural
  rigidity (E I) of a circular tube with the same outer diameter and cortical thickness. The screw
  thickness (3 pi d / 16) gives a strip the second moment of area of a circular screw. Inside the
  cortex, the screw strip is a bonded bone-screw mixture through the thickness.

Loading: the left block is clamped. The right block carries an axial compressive force F whose line
of action is offset 20 mm towards the far cortex. This combines axial load and bending, with the
plate on the tension side, as in lateral femoral plating. The offset exceeds the kern radius of the
tube section for every cortical thickness in the design space (8.6-10.7 mm), so the near cortex of
the intact bone is in tension.

Three configurations are solved per design:

| configuration | purpose |
|---|---|
| fractured (empty gap, frictionless contact across the gap) | plate stress, interfragmentary strain, construct stiffness |
| healed (gap filled with cortical bone, implant retained) | bone stress under the plate |
| intact (no fracture, no implant) | reference bone stress |

If the gap closes, the fragments touch. Contact across the gap is node-to-node and frictionless,
and it is solved exactly: the stiffness is factorised once and condensed onto the contact pairs,
and the resulting linear complementarity problem is solved as a non-negative least-squares problem.

### Design space (Latin hypercube, `src/implantfe/design.py`)

| parameter | range |
|---|---|
| plate thickness t_p | 2.0-6.0 mm |
| plate material | Ti-6Al-4V, 316L stainless steel, CF-PEEK, Ti-6Al-4V lattice |
| lattice relative density (lattice only) | 0.30-0.80 |
| fracture centre to innermost screw d_in | 8-35 mm (working length 16-70 mm) |
| screws per fragment | 2, 3, 4 |
| screw pitch | 12-20 mm |
| gap width g | 1-6 mm |
| cortical modulus E_bone | 10-20 GPa |
| cortical thickness t_c | 2.5-5.0 mm |
| axial load F | 100-700 N |

Materials (isotropic, linear elastic; `src/implantfe/materials.py`):

| material | E [GPa] | nu | nominal fatigue strength [MPa] |
|---|---|---|---|
| Ti-6Al-4V | 110 | 0.34 | 500 |
| 316L stainless steel | 193 | 0.30 | 300 |
| CF-PEEK (idealised as isotropic) | 50 | 0.30 | 250 |
| Ti-6Al-4V lattice, relative density rho | 110 rho^2 | 0.30 | 0.3 rho^1.5 x 500 |

The lattice uses Gibson-Ashby scaling for a bending-dominated cell (C1 = 1, C2 = 0.3). The fatigue
strength is scaled like the plastic-collapse strength, which is an assumption. The fatigue values
are nominal round numbers. They only define a design constraint and are not design data.

### Outputs

- `plate_vm`: peak von Mises stress in the plate in the fractured state, evaluated at element nodes.
  Points within 1 mm of the re-entrant screw-plate corners are excluded, because the linear-elastic
  stress there is singular and never converges with refinement (see verification).
- `ifs_near`, `ifs_far`: axial interfragmentary strain = mean relative axial displacement of the two
  gap faces over the cortex thickness / gap width, in %. Positive means gap closing.
- `ssi`: stress-shielding index = 1 - (mean von Mises in the near cortex under the plate, healed
  state) / (same region, intact bone). The region is the near cortex between the outermost screws,
  excluding the screw holes.
- Also stored: raw (singular) plate stress maximum, gap shear motion, construct stiffness, contact
  flag, far-cortex SSI and solve times.

One physical property follows from statics: while the gap is open, the plate is the only load path
across the fracture. The plate stress at the fracture plane is then fixed by F and the geometry and
does not depend on the plate modulus. The plate material influences plate stress only through
whether, and how far, the gap closes and the fragments share load by contact.

### Modelling simplifications

- 2D plane stress. The 3D tube, plate and screws are represented by strips with equivalent
  out-of-plane thicknesses. Bending rigidity of the bone is matched, but the axial area of the bone
  is underestimated by roughly half.
- Linear elastic, isotropic, homogeneous materials. Bone anisotropy, cancellous bone, CF-PEEK
  orthotropy and lattice micro-stresses are not represented. The lattice plate stress is the
  homogenised (macroscopic) stress.
- Screws are tied to plate and bone (perfect bond). There are no threads, no screw-hole stress
  concentrations in the plate, no pull-out and no locking-mechanism compliance.
- No plate-bone contact or friction. Only frictionless, small-sliding node-to-node contact between
  the fracture faces is modelled.
- Empty fracture gap: no callus and no healing-stage tissue properties. The healed state assumes
  full cortical union.
- One static load case (eccentric axial force). No torsion, no muscle forces, no cyclic loading. The
  fatigue check is a static stress compared with a nominal endurance limit.
- The model has not been validated against experiments. Its outputs are used to demonstrate the
  surrogate and uncertainty workflow and are not clinical predictions.

## Verification (measured locally, `results/verification_analytic.csv`, `results/mesh_convergence.csv`)

Analytic checks:

| check | h [mm] | FE | reference | relative error |
|---|---|---|---|---|
| cantilever, L/H = 20, end shear: tip deflection [mm] | 1.0 | 2.42682 | 2.42897 (Timoshenko) | -0.088 % (+0.106 % vs Euler-Bernoulli) |
| same | 0.5 | 2.42688 | 2.42897 (Timoshenko) | -0.086 % |
| bilayer cantilever, layers with different E and thickness: tip deflection [mm] | 0.5 | 8.30708 | 8.30440 (composite Euler-Bernoulli) | +0.032 % |
| full construct, open gap: plate sigma_xx through the thickness at the fracture plane [MPa] | 1.0 | 142.752 | 142.752 (statics, N/A + M z/I) | 6.4e-8 (max over section) |

Mesh convergence of the full construct model was run for two designs, one with an open gap and one
where the gap closes and contact is active, at h = 2.0 to 0.25 mm (up to 494,014 DOFs). The table
gives the relative difference at the production mesh h = 1.0 mm with respect to h = 0.25 mm:

| quantity | case A (open gap) | case B (gap contact) |
|---|---|---|
| plate von Mises (1 mm corner exclusion) | 4e-6 % | 0.22 % |
| plate von Mises, raw maximum (singular corner) | -26.5 % | -39.2 % |
| IFS near cortex | -0.16 % | -0.05 % |
| IFS far cortex | -0.32 % | -0.08 % |
| stress-shielding index | -0.09 % | -0.06 % |
| construct stiffness | 0.28 % | 0.06 % |

The raw maximum stress keeps increasing under refinement, from 91 to 137 MPa in case A and from 162
to 317 MPa in case B, as expected at a re-entrant corner. The excluded-corner peak stress converges.
In case A it equals the statics value (74.67 MPa) to within 1e-5. h = 1.0 mm (about 30,000-36,000
DOFs per solve) is therefore used for the dataset.

![mesh convergence](results/figures/mesh_convergence.png)

![geometry and von Mises field](results/figures/geometry_mesh_vonmises.png)

`pytest` (14 tests) covers the analytic checks, agreement of the fast assembly with scikit-fem,
no interpenetration with contact, linearity in load without contact, monotonic trends with plate
stiffness, mesh convergence of the peak stress, the finite-sample conformal quantile, conformal
coverage on synthetic data and the Pareto filter.

## Surrogates and uncertainty

- Inputs (10): plate thickness, log10 plate modulus, plate Poisson's ratio, d_in, screws per
  fragment, screw pitch, gap, bone modulus, cortical thickness, load. Material enters through its
  elastic constants.
- Targets: plate_vm (fitted in log space), ifs_near, ifs_far, ssi.
- Models: ridge linear baseline; Gaussian process per target (ARD Matern-5/2 + white noise; training
  set subsampled to at most 1000 points because exact GP training is O(n^3)); MLP (3 x 128, ReLU,
  early stopping).
- Split: 70 % train, 15 % conformal calibration, 15 % test. Learning curves refit every model on
  nested training subsets and evaluate on the same test set.
- Split-conformal intervals at 90 % nominal coverage: absolute-residual scores for the linear model
  and the MLP (constant width); GP-standard-deviation-normalised scores for the GP (adaptive width).
  Intervals for plate_vm are formed in log space and transformed back. Empirical coverage is
  reported on the test set, over repeated random calibration/test re-partitions, and over a sweep of
  nominal levels. The uncalibrated GP Gaussian interval is reported for comparison.
- Speed-up: median single-core FE time per design (three solves) divided by the measured surrogate
  prediction time per design, both batched and for one design at a time.

## Design exploration

Two patient scenarios with a 3 mm gap and a 300 N load: "healthy" (E_bone = 18 GPa, t_c = 4.5 mm)
and "osteoporotic" (12 GPa, 2.8 mm). The design variables are plate material, lattice density,
plate thickness, working length, screw number and pitch. 20,000 random candidates per scenario are
screened with the best surrogate per target. A design is kept if:

- plate stress <= 0.5 x nominal fatigue strength of its material, and
- near-cortex interfragmentary strain within 2-10 % (Perren's strain window, applied at the cortex
  under the plate, where locked plates suppress motion most).

"Robust-feasible" means the constraints hold for the whole 90 % conformal interval. "Nominal" means
they hold for the point prediction. The Pareto front of plate-stress ratio against
stress-shielding index (both minimised) is taken over the robust-feasible set, or over the
nominal-feasible set if no design is robust-feasible. Up to six Pareto designs per scenario, spread
along the front, are re-run with the FE model, and the surrogate-FE differences are reported.

Applying the strain window at the near cortex is a modelling choice. In the bending-dominated load
case the far cortex moves much more, and the gap often closes there.

## Results

<!-- RESULTS -->

The full pipeline writes these files to `results/`: `surrogate_test_metrics.csv`,
`learning_curve.csv`, `conformal_coverage.csv`, `conformal_alpha_sweep.csv`,
`conformal_repeated_splits.csv`, `speedup.csv`, `design_pareto_front.csv`,
`design_fe_reverification.csv`, `summary.json`, `RESULTS.md` (tables for this section), the FE
dataset `data/fe_dataset.csv`, and the figures `learning_curve.png`, `parity_test.png`,
`conformal_coverage.png` and `pareto_front.png` in `results/figures/`.

## Limitations

- All conclusions are about agreement between the surrogate and this simplified FE model. They say
  nothing about real constructs. Validation against bench tests (for example construct stiffness
  and gap motion of a plated composite bone) would be the next step.
- Conformal coverage is marginal over the sampled design distribution (the Latin hypercube). It is
  not guaranteed for an individual design, for a scenario subset (the exploration fixes the patient
  parameters), or for designs selected by optimisation, which concentrate where the surrogate
  happens to be optimistic. The FE re-verification step is a check of this, not a guarantee.
- The peak plate stress ignores screw holes and uses a fixed 1 mm exclusion radius around the
  singular corners. Real plate failure usually starts at a screw hole near the fracture.
- The 2D idealisation and the single load case limit how far the trends transfer to 3D.

## Reproduce

Google Colab (CPU runtime): open `colab/run_colab.ipynb`. It clones the repository, installs
`requirements.txt`, runs `pytest` and `python scripts/run_pipeline.py --fe-minutes 22`, then zips
and downloads `results/`.

Locally (Python 3.10-3.12):

```bash
pip install -r requirements.txt
python -m pytest -q
python scripts/run_pipeline.py --quick --workers 4      # smoke test, about 30 designs
python scripts/run_pipeline.py --only-verification       # analytic checks + mesh convergence
python scripts/run_pipeline.py                           # full run; FE sweep sized to --fe-minutes
python scripts/run_pipeline.py --n 2000 --workers 8      # fixed dataset size
```

The number of FE designs defaults to whatever fits `--fe-minutes`, estimated from a short timing
probe and clipped to 300-3000. `--workers` defaults to `os.cpu_count()`. Everything runs on CPU.

## Layout

```
src/implantfe/   design.py (parameters, LHS), materials.py, fem.py (solver), model.py (construct),
                 verification.py, surrogate.py (models, conformal), explore.py, figures.py
scripts/         run_pipeline.py (single entry point)
tests/           pytest suite
colab/           run_colab.ipynb
results/         CSV tables, figures, RESULTS.md
```

## License

MIT, see `LICENSE`.
