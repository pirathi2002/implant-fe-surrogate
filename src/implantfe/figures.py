"""Static PNG figures for the results/ folder."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from . import model  # noqa: E402
from .plotting import GRID, MATERIAL_STYLE, SERIES, TEXT2, style  # noqa: E402
from .surrogate import TARGETS  # noqa: E402

LABELS = {
    "plate_vm": "plate von Mises [MPa]",
    "ifs_near": "IFS near cortex [%]",
    "ifs_far": "IFS far cortex [%]",
    "ssi": "stress-shielding index [-]",
}
MODEL_STYLE = {"linear": (SERIES[3], "s", "linear (ridge)"),
               "gp": (SERIES[0], "o", "Gaussian process"),
               "mlp": (SERIES[1], "^", "MLP")}


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def geometry_and_field(des, path, h=model.DEFAULT_H, xlim=None):
    """Mesh (top) and element-mean von Mises field of the fractured state (bottom)."""
    style()
    out, sols = model.run_design(des, h=h, return_solution=True)
    sol, lab, vm = sols["fractured"]
    mesh = sol.mesh
    verts = np.transpose(mesh.p[:, mesh.t], (2, 1, 0))  # (nel, 4, 2)
    if xlim is None:
        xlim = (-des.plate_half_length - 15, des.plate_half_length + 15)
    cx = verts[:, :, 0].mean(1)
    sel = (cx > xlim[0] - 2) & (cx < xlim[1] + 2)
    colors = {model.FIXT: "#bdbdbd", model.CORTEX: "#e8d9b5", model.SCREW_IN_BONE: "#9aa7b8",
              model.SCREW_FREE: "#6b7a90", model.PLATE: "#84b9f3"}
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    ax = axes[0]
    pc = PolyCollection(verts[sel], facecolors=[colors[c] for c in lab[sel]], edgecolors="#555555",
                        linewidths=0.15)
    ax.add_collection(pc)
    ax.set_title(f"2D mesh (Q2 elements, h = {h} mm, {out['n_dofs']} DOFs). "
                 "Blue: plate; grey-blue: screws; beige: cortical bone; canal and gap are void")
    ax2 = axes[1]
    vme = vm.mean(axis=1)
    pc2 = PolyCollection(verts[sel], array=vme[sel], cmap="viridis",
                         norm=LogNorm(vmin=max(0.1, np.percentile(vme[sel], 2)), vmax=vme[sel].max()),
                         edgecolors="none")
    ax2.add_collection(pc2)
    cb = fig.colorbar(pc2, ax=ax2, fraction=0.025, pad=0.01)
    cb.set_label("von Mises [MPa] (element mean, log scale)")
    ax2.set_title(f"Fractured state, {des.material}, t = {des.t_plate} mm, gap = {des.gap} mm, "
                  f"F = {des.load:.0f} N (e = 20 mm): plate peak {out['plate_vm']:.0f} MPa, "
                  f"IFS near/far {out['ifs_near']:.1f}/{out['ifs_far']:.1f} %", fontsize=9)
    for a in axes:
        a.set_xlim(*xlim)
        a.set_ylim(-2, 26 + 1 + des.t_plate + 2)
        a.set_aspect("equal")
        a.grid(False)
        a.set_ylabel("y [mm]")
    axes[1].set_xlabel("x [mm] (fracture centre at 0)")
    fig.tight_layout()
    _save(fig, path)
    return out


def convergence(conv: pd.DataFrame, path, h_prod=model.DEFAULT_H):
    style()
    labels = {"plate_vm": "plate von Mises (1 mm corner exclusion)",
              "plate_vm_raw": "plate von Mises (raw max, singular corner)",
              "ifs_near": "IFS near cortex", "ifs_far": "IFS far cortex",
              "ssi": "stress-shielding index", "stiffness": "construct stiffness"}
    cases = list(dict.fromkeys(conv.case))
    fig, axes = plt.subplots(1, len(cases), figsize=(5 * len(cases), 4), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], cases):
        d = conv[conv.case == c].sort_values("h")
        hs = d.h.values
        for (q, lab), col, mk in zip(labels.items(), SERIES, "osd^vx"):
            fin = d[q].values[0]
            err = np.abs(d[q].values[1:] - fin) / abs(fin)
            ax.loglog(hs[1:], np.maximum(err, 1e-7), marker=mk, color=col, label=lab, markersize=6)
        ax.set_xlabel("element size h [mm]")
        ax.set_xticks(hs[1:])
        ax.set_xticklabels([f"{x:g}" for x in hs[1:]])
        ax.minorticks_off()
        ax.set_title(f"case {c}")
        ax.axvline(h_prod, color=TEXT2, ls=":", lw=1)
    axes[0, 0].set_ylabel(f"relative difference to finest mesh (h = {conv.h.min()} mm)")
    axes[0, -1].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Mesh convergence; dotted line = production mesh h = {h_prod} mm", fontsize=10)
    fig.tight_layout()
    _save(fig, path)


def learning_curve(lc: pd.DataFrame, path):
    style()
    tg = list(TARGETS)
    fig, axes = plt.subplots(1, len(tg), figsize=(4 * len(tg), 3.6))
    for ax, t in zip(axes, tg):
        for m, (col, mk, lab) in MODEL_STYLE.items():
            d = lc[(lc.model == m) & (lc.target == t)].sort_values("n_train")
            if len(d):
                ax.loglog(d.n_train, d.rmse, marker=mk, color=col, label=lab)
        ax.set_title(LABELS[t])
        ax.set_xlabel("number of FE simulations (training)")
    axes[0].set_ylabel("test RMSE (physical units)")
    axes[-1].legend()
    fig.tight_layout()
    _save(fig, path)


def parity(test_df: pd.DataFrame, preds: dict, best: dict, path):
    style()
    tg = list(TARGETS)
    fig, axes = plt.subplots(1, len(tg), figsize=(4 * len(tg), 3.9))
    for ax, t in zip(axes, tg):
        m = best[t]
        y = test_df[t].values
        p = preds[m][:, list(TARGETS).index(t)]
        lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
        ax.plot([lo, hi], [lo, hi], color=TEXT2, lw=1, ls="--")
        ax.scatter(y, p, s=10, color=MODEL_STYLE[m][0], alpha=0.6, edgecolors="none")
        r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        ax.set_title(f"{LABELS[t]}\n{MODEL_STYLE[m][2]}, test R$^2$ = {r2:.3f}")
        ax.set_xlabel("FE")
        if t == "plate_vm":
            ax.set_xscale("log")
            ax.set_yscale("log")
    axes[0].set_ylabel("surrogate")
    fig.tight_layout()
    _save(fig, path)


def coverage(sweep: pd.DataFrame, intervals: pd.DataFrame, target: str, path):
    """Left: empirical vs nominal coverage per model; right: test intervals for one target."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1, 1.6]))
    ax = axes[0]
    ax.plot([0.5, 1], [0.5, 1], color=TEXT2, ls="--", lw=1, label="ideal")
    for m, (col, mk, lab) in MODEL_STYLE.items():
        d = sweep[(sweep.model == m)].groupby("nominal").coverage.mean().reset_index()
        if len(d):
            ax.plot(d.nominal, d.coverage, marker=mk, color=col, label=f"{lab} + conformal")
    d = sweep[sweep.model == "gp_raw"].groupby("nominal").coverage.mean().reset_index()
    if len(d):
        ax.plot(d.nominal, d.coverage, marker="x", color=SERIES[6], ls=":",
                label="GP Gaussian interval (uncalibrated)")
    ax.set_xlabel("nominal coverage 1 - alpha")
    ax.set_ylabel("empirical test coverage (mean over targets)")
    ax.legend(fontsize=7)
    ax.set_title("Coverage calibration")
    ax = axes[1]
    d = intervals.sort_values("y_pred").reset_index(drop=True)
    i = np.arange(len(d))
    inside = (d.y_true >= d.lo) & (d.y_true <= d.hi)
    ax.vlines(i, d.lo, d.hi, color="#b6d5f8", lw=1.2, label="90 % conformal interval")
    ax.scatter(i, d.y_pred, s=4, color=SERIES[0], label="prediction", zorder=3)
    ax.scatter(i[inside], d.y_true[inside], s=6, color="#191919", label="FE (inside)", zorder=4)
    ax.scatter(i[~inside], d.y_true[~inside], s=14, color=SERIES[7], marker="x",
               label="FE (outside)", zorder=5)
    ax.set_xlabel("test designs, sorted by prediction")
    ax.set_ylabel(LABELS[target])
    ax.set_title(f"{LABELS[target]}: empirical coverage {inside.mean() * 100:.1f} % (target 90 %)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    _save(fig, path)


def pareto(cands: dict, verify: pd.DataFrame, path):
    style()
    sc = list(cands)
    fig, axes = plt.subplots(1, len(sc), figsize=(5.5 * len(sc), 4.4), squeeze=False)
    for ax, s in zip(axes[0], sc):
        c = cands[s]
        basis = c.pareto_basis.iloc[0]
        feas = c[c[basis]]
        ax.scatter(c.fatigue_ratio_pred, c.ssi_pred, s=3, color=GRID, label="all candidates",
                   rasterized=True)
        ax.scatter(feas.fatigue_ratio_pred, feas.ssi_pred, s=4, color="#9dc8f7",
                   label=("robust-feasible (90 % conformal intervals)" if basis == "feasible_robust"
                          else "nominal-feasible (no robust-feasible design)"), rasterized=True)
        par = feas[feas.pareto]
        for mat, st in MATERIAL_STYLE.items():
            p = par[par.material == mat]
            if len(p):
                ax.scatter(p.fatigue_ratio_pred, p.ssi_pred, s=36, color=st["color"],
                           marker=st["marker"], edgecolors="white", linewidths=0.8,
                           label=f"Pareto: {st['label']}", zorder=4)
        v = verify[verify.scenario == s]
        for _, r in v.iterrows():
            ax.annotate("", xy=(r.fatigue_ratio_fe, r.ssi_fe), xytext=(r.fatigue_ratio_pred, r.ssi_pred),
                        arrowprops=dict(arrowstyle="->", color=TEXT2, lw=0.8), zorder=5)
        if len(v):
            ax.scatter(v.fatigue_ratio_fe, v.ssi_fe, s=50, facecolors="none", edgecolors="#191919",
                       linewidths=1.2, label="FE re-verification", zorder=6)
        ax.set_xlabel("plate stress / fatigue strength (surrogate)")
        ax.set_ylabel("stress-shielding index (surrogate)")
        ax.set_title(f"scenario: {s}: {int(c.feasible_robust.sum())} robust- / "
                     f"{int(c.feasible_nominal.sum())} nominal-feasible of {len(c)}", fontsize=9)
        ax.legend(fontsize=6.5, loc="best")
    fig.tight_layout()
    _save(fig, path)
