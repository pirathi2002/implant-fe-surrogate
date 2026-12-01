"""End-to-end pipeline: verification -> LHS FE sweep -> surrogates -> conformal
-> design exploration + FE re-verification -> figures, CSVs and RESULTS.md.

    python scripts/run_pipeline.py                 # full run (designs sized to --fe-minutes)
    python scripts/run_pipeline.py --n 2000        # fixed number of FE designs
    python scripts/run_pipeline.py --quick         # ~30-design smoke test (a few minutes)

CPU only. Worker count defaults to os.cpu_count().
"""
import argparse
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from implantfe import Design, explore, figures, run_design, sample_designs  # noqa: E402
from implantfe import surrogate as sg  # noqa: E402
from implantfe import verification  # noqa: E402

TG = list(sg.TARGETS)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _fe_job(args):
    i, des = args
    row = {"id": i, **des.to_dict()}
    try:
        row.update(run_design(des))
        row["ok"] = True
    except Exception as exc:  # recorded, excluded from training
        row["ok"] = False
        row["error"] = repr(exc)
    return row


def fe_sweep(designs, workers):
    rows = []
    t0 = time.perf_counter()
    with Pool(workers) as pool:
        for k, row in enumerate(pool.imap_unordered(_fe_job, enumerate(designs), chunksize=2)):
            rows.append(row)
            if (k + 1) % max(1, len(designs) // 10) == 0:
                log(f"  FE {k + 1}/{len(designs)} ({time.perf_counter() - t0:.0f} s)")
    return pd.DataFrame(rows).sort_values("id").reset_index(drop=True), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=None,
                    help="number of LHS designs (default: sized to --fe-minutes, clipped to [--n-min, --n-max])")
    ap.add_argument("--fe-minutes", type=float, default=22.0, help="wall-time budget for the FE sweep")
    ap.add_argument("--n-min", type=int, default=300, help="lower clip for the budget-sized n")
    ap.add_argument("--n-max", type=int, default=3000, help="upper clip for the budget-sized n")
    ap.add_argument("--gp-max-train", type=int, default=1000,
                    help="GP training-set cap (exact GP is O(n^3); larger sets are subsampled)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--quick", action="store_true", help="smoke test: ~30 designs, coarse settings")
    ap.add_argument("--reuse-data", action="store_true", help="reuse results/data/fe_dataset.csv if present")
    ap.add_argument("--skip-verification", action="store_true")
    ap.add_argument("--only-verification", action="store_true",
                    help="run only the analytic checks, mesh convergence and geometry figure")
    a = ap.parse_args()

    out = a.out
    figdir = os.path.join(out, "figures")
    os.makedirs(figdir, exist_ok=True)
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    timings = {}
    T0 = time.perf_counter()
    q = a.quick
    W = max(1, a.workers)
    log(f"workers={W} quick={q}")

    # ------------------------------------------------------------ 1. verification
    t = time.perf_counter()
    if not a.skip_verification:
        ana = verification.analytic_table()
        ana.to_csv(os.path.join(out, "verification_analytic.csv"), index=False, float_format="%.6g")
        log("analytic checks:\n" + ana[["check", "h", "fe", "reference", "rel_err"]].to_string())
        h_levels = [2.0, 1.0, 0.5] if q else [2.0, 1.5, 1.0, 0.75, 0.5, 0.35, 0.25]
        conv = verification.convergence_table(h_levels, workers=W)
        conv.to_csv(os.path.join(out, "mesh_convergence.csv"), index=False, float_format="%.6g")
        log("mesh convergence:\n" + conv[["case", "h", "n_dofs"] + verification.CONVERGENCE_QOIS].to_string())
        figures.convergence(conv, os.path.join(figdir, "mesh_convergence.png"))
        figures.geometry_and_field(Design(), os.path.join(figdir, "geometry_mesh_vonmises.png"))
    timings["verification_s"] = time.perf_counter() - t
    if a.only_verification:
        log(f"verification done in {timings['verification_s']:.0f} s")
        return

    # ------------------------------------------------------------ 2. FE dataset
    t = time.perf_counter()
    data_path = os.path.join(out, "data", "fe_dataset.csv")
    if a.reuse_data and os.path.exists(data_path):
        df_all = pd.read_csv(data_path)
        sweep_wall = float("nan")
        log(f"reusing {data_path} ({len(df_all)} rows)")
    else:
        if q:
            n = a.n or 30
        elif a.n:
            n = a.n
        else:  # size the sweep to the time budget from a short probe
            probe = sample_designs(2 * W, seed=a.seed + 999)
            _, tp = fe_sweep(probe, W)
            per_design_wall = tp / len(probe)
            n = int(np.clip(a.fe_minutes * 60 / per_design_wall, a.n_min, a.n_max))
            log(f"probe: {per_design_wall:.3f} s wall per design with {W} workers -> n = {n}")
        designs = sample_designs(n, seed=a.seed)
        df_all, sweep_wall = fe_sweep(designs, W)
        df_all.to_csv(data_path, index=False, float_format="%.6g")
    df = df_all[df_all.ok.astype(bool)].reset_index(drop=True)
    timings["fe_sweep_s"] = time.perf_counter() - t
    ds_stats = dict(n_designs=int(len(df_all)), n_ok=int(len(df)), n_failed=int(len(df_all) - len(df)),
                    workers=W, sweep_wall_s=float(sweep_wall),
                    fe_s_per_design_single_core_mean=float(df.t_fe_total.mean()),
                    fe_s_per_design_single_core_median=float(df.t_fe_total.median()),
                    gap_contact_fraction=float(df.gap_contact.astype(bool).mean()),
                    mean_n_dofs=float(df.n_dofs.mean()))
    log(f"dataset: {ds_stats}")

    # ------------------------------------------------------------ 3. splits
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(df))
    n_test = int(round(0.15 * len(df)))
    n_cal = int(round(0.15 * len(df)))
    i_test, i_cal, i_tr = perm[:n_test], perm[n_test:n_test + n_cal], perm[n_test + n_cal:]
    X, Z = sg.features(df), sg.targets(df)
    Y = df[TG].values.astype(float)

    # ------------------------------------------------------------ 4. surrogates
    t = time.perf_counter()
    gp_kw = dict(max_train=a.gp_max_train, restarts=0)
    models, preds_test, rows = {}, {}, []
    for name, cls in sg.MODELS.items():
        m = cls(seed=a.seed, **(gp_kw if name == "gp" else {}))
        tf = time.perf_counter()
        m.fit(X[i_tr], Z[i_tr])
        fit_s = time.perf_counter() - tf
        models[name] = m
        mu, _ = m.predict(X[i_test])
        preds_test[name] = sg.inverse(mu)
        for j, tname in enumerate(TG):
            rows.append({"model": name, "target": tname, "n_train": len(i_tr), "fit_s": fit_s,
                         **sg.metrics(Y[i_test, j], preds_test[name][:, j])})
        log(f"  fitted {name} in {fit_s:.1f} s")
    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(out, "surrogate_test_metrics.csv"), index=False, float_format="%.6g")
    log("test metrics:\n" + met.to_string())
    best = {tname: met[met.target == tname].sort_values("rmse").iloc[0].model for tname in TG}

    # learning curve
    sizes = [s for s in (25, 50, 100, 200, 400, 800, 1600) if s < len(i_tr)] + [len(i_tr)]
    lc_rows = []
    for s in sizes:
        sub = i_tr[:s]
        for name, cls in sg.MODELS.items():
            if s == len(i_tr):  # full training set: reuse the models fitted above
                p = preds_test[name]
            else:
                m = cls(seed=a.seed, **(gp_kw if name == "gp" else {})).fit(X[sub], Z[sub])
                p = sg.inverse(m.predict(X[i_test])[0])
            for j, tname in enumerate(TG):
                lc_rows.append({"model": name, "target": tname, "n_train": s,
                                **sg.metrics(Y[i_test, j], p[:, j])})
        log(f"  learning curve n_train={s}")
    lc = pd.DataFrame(lc_rows)
    lc.to_csv(os.path.join(out, "learning_curve.csv"), index=False, float_format="%.6g")
    timings["surrogates_s"] = time.perf_counter() - t

    # ------------------------------------------------------------ 5. conformal
    t = time.perf_counter()
    alpha = 0.10
    cal_pred = {n_: models[n_].predict(X[i_cal]) for n_ in models}
    test_pred = {n_: models[n_].predict(X[i_test]) for n_ in models}
    qhat = {}
    cov_rows, sweep_rows, rep_rows = [], [], []
    nominals = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    for name in models:
        mu_c, sd_c = cal_pred[name]
        mu_t, sd_t = test_pred[name]
        for j, tname in enumerate(TG):
            s_c = sg.conformal_scores(Z[i_cal, j], mu_c[:, j], None if sd_c is None else sd_c[:, j])
            s_t = sg.conformal_scores(Z[i_test, j], mu_t[:, j], None if sd_t is None else sd_t[:, j])
            qa = sg.conformal_quantile(s_c, alpha)
            qhat[(name, tname)] = qa
            lo, hi = sg.conformal_interval(mu_t[:, j], None if sd_t is None else sd_t[:, j], qa)
            inv = sg.TARGETS[tname][1]
            lo_o, hi_o = inv(lo), inv(hi)
            yt = Y[i_test, j]
            cov_rows.append({"model": name, "target": tname, "nominal": 1 - alpha,
                             "coverage": float(((yt >= lo_o) & (yt <= hi_o)).mean()),
                             "mean_width": float((hi_o - lo_o).mean()),
                             "median_width": float(np.median(hi_o - lo_o)),
                             "adaptive": sd_t is not None, "n_cal": len(i_cal), "n_test": len(i_test)})
            for nom in nominals:
                qn = sg.conformal_quantile(s_c, 1 - nom)
                sweep_rows.append({"model": name, "target": tname, "nominal": nom,
                                   "coverage": float((s_t <= qn).mean())})
                if sd_t is not None:  # uncalibrated Gaussian GP interval
                    from scipy.stats import norm

                    zq = norm.ppf(0.5 + nom / 2)
                    sweep_rows.append({"model": "gp_raw", "target": tname, "nominal": nom,
                                       "coverage": float((s_t <= zq).mean())})
            # repeated random re-partitions of the calibration+test pool
            pool_s = np.concatenate([s_c, s_t])
            rr = np.random.default_rng(a.seed + 1)
            covs = []
            for _ in range(50 if q else 500):
                pp = rr.permutation(len(pool_s))
                c_, t_ = pool_s[pp[:len(s_c)]], pool_s[pp[len(s_c):]]
                covs.append((t_ <= sg.conformal_quantile(c_, alpha)).mean())
            rep_rows.append({"model": name, "target": tname, "nominal": 1 - alpha,
                             "coverage_mean": float(np.mean(covs)), "coverage_std": float(np.std(covs)),
                             "coverage_p05": float(np.percentile(covs, 5)),
                             "coverage_p95": float(np.percentile(covs, 95)), "n_repeats": len(covs)})
    cov = pd.DataFrame(cov_rows)
    cov.to_csv(os.path.join(out, "conformal_coverage.csv"), index=False, float_format="%.6g")
    sweep = pd.DataFrame(sweep_rows)
    sweep.to_csv(os.path.join(out, "conformal_alpha_sweep.csv"), index=False, float_format="%.6g")
    reps = pd.DataFrame(rep_rows)
    reps.to_csv(os.path.join(out, "conformal_repeated_splits.csv"), index=False, float_format="%.6g")
    log("conformal coverage (alpha=0.1):\n" + cov.to_string())
    timings["conformal_s"] = time.perf_counter() - t

    # ------------------------------------------------------------ 6. speed-up
    Xbig = sg.features(explore.candidates(explore.SCENARIOS["healthy"], 2000 if q else 10000, seed=7))
    sp_rows = []
    fe_t = float(df.t_fe_total.median())
    for name, m in models.items():
        tm = sg.time_per_eval(m, Xbig)
        sp_rows.append({"model": name, "fe_s_per_design_median": fe_t, **tm,
                        "speedup_batch": fe_t / tm["batch_s_per_design"],
                        "speedup_single": fe_t / tm["single_s_per_design"]})
    speed = pd.DataFrame(sp_rows)
    speed.to_csv(os.path.join(out, "speedup.csv"), index=False, float_format="%.6g")
    log("speed-up:\n" + speed.to_string())

    # ------------------------------------------------------------ 7. design exploration
    t = time.perf_counter()
    cands, ver_rows = {}, []
    n_cand = 2000 if q else 20000
    k_ver = 2 if q else 6
    for s_name, scen in explore.SCENARIOS.items():
        c = explore.candidates(scen, n_cand, seed=a.seed + 11)
        Xc = sg.features(c)
        for j, tname in enumerate(TG):
            m = models[best[tname]]
            mu, sd = m.predict(Xc)
            sdj = None if sd is None else sd[:, j]
            lo, hi = sg.conformal_interval(mu[:, j], sdj, qhat[(best[tname], tname)])
            inv = sg.TARGETS[tname][1]
            c[f"{tname}_pred"], c[f"{tname}_lo"], c[f"{tname}_hi"] = inv(mu[:, j]), inv(lo), inv(hi)
        c["fatigue_ratio_pred"] = c.plate_vm_pred / c.fatigue_strength
        c["fatigue_ratio_hi"] = c.plate_vm_hi / c.fatigue_strength
        lo_w, hi_w = explore.IFS_WINDOW
        ff = explore.FATIGUE_FRACTION
        c["feasible_nominal"] = ((c.fatigue_ratio_pred <= ff) & (c.ifs_near_pred >= lo_w)
                                 & (c.ifs_near_pred <= hi_w))
        c["feasible_robust"] = ((c.fatigue_ratio_hi <= ff) & (c.ifs_near_lo >= lo_w)
                                & (c.ifs_near_hi <= hi_w))
        basis_col = "feasible_robust" if c.feasible_robust.any() else "feasible_nominal"
        c["pareto"] = False
        f = c[c[basis_col]]
        if len(f):
            pm = explore.pareto_mask(f[["fatigue_ratio_pred", "ssi_pred"]].values)
            c.loc[f.index[pm], "pareto"] = True
        c["pareto_basis"] = basis_col
        c["scenario"] = s_name
        cands[s_name] = c
        par = c[c.pareto]
        pick = par.iloc[explore.spread_pick(par[["fatigue_ratio_pred", "ssi_pred"]].values, k_ver)] \
            if len(par) else par
        for _, r in pick.iterrows():
            des = Design.from_dict(r.to_dict())
            fe = run_design(des)
            row = {"scenario": s_name, "pareto_basis": basis_col, **des.to_dict()}
            for tname in TG:
                row[f"{tname}_pred"], row[f"{tname}_fe"] = r[f"{tname}_pred"], fe[tname]
                row[f"{tname}_lo"], row[f"{tname}_hi"] = r[f"{tname}_lo"], r[f"{tname}_hi"]
                row[f"{tname}_in_interval"] = bool(r[f"{tname}_lo"] <= fe[tname] <= r[f"{tname}_hi"])
            row["fatigue_ratio_pred"] = r.fatigue_ratio_pred
            row["fatigue_ratio_fe"] = fe["plate_vm"] / r.fatigue_strength
            row["gap_contact_fe"] = fe["gap_contact"]
            row["fe_satisfies_constraints"] = bool(row["fatigue_ratio_fe"] <= ff
                                                   and lo_w <= fe["ifs_near"] <= hi_w)
            ver_rows.append(row)
        log(f"  scenario {s_name}: nominal-feasible {int(c.feasible_nominal.sum())}, "
            f"robust-feasible {int(c.feasible_robust.sum())}, Pareto {int(c.pareto.sum())}")
    verify = pd.DataFrame(ver_rows)
    allc = pd.concat(cands.values())
    allc[allc.pareto].to_csv(os.path.join(out, "design_pareto_front.csv"), index=False, float_format="%.6g")
    verify.to_csv(os.path.join(out, "design_fe_reverification.csv"), index=False, float_format="%.6g")
    if len(verify):
        log("FE re-verification:\n" + verify[["scenario", "material", "t_plate", "d_inner", "n_screws"]
                                             + [f"{x}_{y}" for x in TG for y in ("pred", "fe")]].to_string())
    timings["exploration_s"] = time.perf_counter() - t

    # ------------------------------------------------------------ 8. figures
    figures.learning_curve(lc, os.path.join(figdir, "learning_curve.png"))
    figures.parity(df.iloc[i_test], preds_test, best, os.path.join(figdir, "parity_test.png"))
    tsel = "ifs_near"
    mname = best[tsel]
    j = TG.index(tsel)
    mu_t, sd_t = test_pred[mname]
    lo, hi = sg.conformal_interval(mu_t[:, j], None if sd_t is None else sd_t[:, j], qhat[(mname, tsel)])
    inv = sg.TARGETS[tsel][1]
    iv = pd.DataFrame({"y_true": Y[i_test, j], "y_pred": inv(mu_t[:, j]), "lo": inv(lo), "hi": inv(hi)})
    sweep_mean = sweep.groupby(["model", "nominal"]).coverage.mean().reset_index()
    figures.coverage(sweep_mean, iv, tsel, os.path.join(figdir, "conformal_coverage.png"))
    if any(c.pareto.any() for c in cands.values()):
        figures.pareto(cands, verify, os.path.join(figdir, "pareto_front.png"))

    # ------------------------------------------------------------ 9. summary
    timings["total_s"] = time.perf_counter() - T0
    summary = dict(dataset=ds_stats, best_model_per_target=best, timings=timings,
                   splits=dict(train=len(i_tr), calibration=len(i_cal), test=len(i_test)), quick=q)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    write_results_md(out, summary, met, cov, reps, speed, verify, cands)
    log(f"done in {timings['total_s'] / 60:.1f} min; see {out}/RESULTS.md")


def _md(df, floatfmt=".3g"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_results_md(out, summary, met, cov, reps, speed, verify, cands):
    d = summary["dataset"]
    s = summary["splits"]
    L = ["## Results (generated by scripts/run_pipeline.py)", ""]
    if summary["quick"]:
        L += ["**Smoke-test run (--quick): tiny dataset, numbers are not meaningful.**", ""]
    L += [f"FE dataset: {d['n_ok']} successful designs of {d['n_designs']} "
          f"(train/calibration/test = {s['train']}/{s['calibration']}/{s['test']}); "
          f"fracture gap closed (contact) in {100 * d['gap_contact_fraction']:.1f} % of designs; "
          f"median FE cost {d['fe_s_per_design_single_core_median']:.2f} s per design on one core "
          f"(3 solves, ~{d['mean_n_dofs']:.0f} DOFs each); sweep wall time "
          f"{d['sweep_wall_s'] / 60:.1f} min on {d['workers']} workers.", ""]
    L += ["### Surrogate accuracy on held-out test designs", ""]
    tab = met.pivot_table(index="target", columns="model", values="r2").reset_index()
    tab.columns = ["target"] + [f"R2 {c}" for c in tab.columns[1:]]
    tab2 = met.pivot_table(index="target", columns="model", values="mae").reset_index()
    for c in tab2.columns[1:]:
        tab[f"MAE {c}"] = tab2[c].values
    L += [_md(tab), "", "MAE in physical units (MPa, %, -).", ""]
    L += ["### Split-conformal 90 % intervals (test set)", ""]
    cc = cov[["model", "target", "coverage", "mean_width"]].copy()
    cc = cc.merge(reps[["model", "target", "coverage_p05", "coverage_p95"]], on=["model", "target"])
    L += [_md(cc), "", "coverage_p05/p95: 5th/95th percentile of test coverage over repeated random "
          "calibration/test re-partitions.", ""]
    L += ["### Speed-up (measured)", ""]
    L += [_md(speed[["model", "fe_s_per_design_median", "batch_s_per_design", "single_s_per_design",
                     "speedup_batch", "speedup_single"]]), ""]
    L += ["### Design exploration and FE re-verification", ""]
    for sname, c in cands.items():
        L.append(f"- {sname}: {int(c.feasible_nominal.sum())} nominal-feasible and "
                 f"{int(c.feasible_robust.sum())} robust-feasible of {len(c)} candidates; "
                 f"{int(c.pareto.sum())} Pareto designs (basis: {c.pareto_basis.iloc[0]}).")
    L.append("")
    if len(verify):
        cols = ["scenario", "material", "rel_density", "t_plate", "d_inner", "n_screws", "screw_spacing"]
        for tname in TG:
            cols += [f"{tname}_pred", f"{tname}_fe"]
        cols += ["fe_satisfies_constraints"]
        L += [_md(verify[cols]), ""]
        inside = np.mean([verify[f"{t}_in_interval"].mean() for t in TG])
        L += [f"Fraction of FE re-verified outputs inside their 90 % conformal intervals: "
              f"{100 * inside:.0f} % ({len(verify)} designs x {len(TG)} outputs).", ""]
    with open(os.path.join(out, "RESULTS.md"), "w") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    main()
