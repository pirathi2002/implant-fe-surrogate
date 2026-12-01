"""Surrogate models (linear, Gaussian process, MLP) and split-conformal intervals."""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .materials import plate_material

FEATURES = ["t_plate", "log10_E_plate", "nu_plate", "d_inner", "n_screws", "screw_spacing",
            "gap", "E_bone", "t_cortex", "load"]
# target name -> (transform, inverse, unit, description)
TARGETS = {
    "plate_vm": (np.log, np.exp, "MPa", "peak plate von Mises stress"),
    "ifs_near": (lambda y: y, lambda y: y, "%", "interfragmentary strain, near cortex"),
    "ifs_far": (lambda y: y, lambda y: y, "%", "interfragmentary strain, far cortex"),
    "ssi": (lambda y: y, lambda y: y, "-", "stress-shielding index (near cortex)"),
}


def features(df: pd.DataFrame) -> np.ndarray:
    mats = [plate_material(m, r) for m, r in zip(df["material"], df["rel_density"])]
    X = pd.DataFrame({
        "t_plate": df["t_plate"].values,
        "log10_E_plate": np.log10([m.E for m in mats]),
        "nu_plate": [m.nu for m in mats],
        "d_inner": df["d_inner"].values,
        "n_screws": df["n_screws"].values,
        "screw_spacing": df["screw_spacing"].values,
        "gap": df["gap"].values,
        "E_bone": df["E_bone"].values,
        "t_cortex": df["t_cortex"].values,
        "load": df["load"].values,
    })
    return X[FEATURES].values.astype(float)


def targets(df: pd.DataFrame) -> np.ndarray:
    """Transformed targets, shape (n, n_targets)."""
    return np.column_stack([TARGETS[t][0](df[t].values.astype(float)) for t in TARGETS])


def inverse(Z: np.ndarray) -> np.ndarray:
    return np.column_stack([TARGETS[t][1](Z[:, j]) for j, t in enumerate(TARGETS)])


class Surrogate:
    """Common interface: fit(X, Z) / predict(X) -> (mean, std or None), transformed space."""

    name = "base"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.sx = StandardScaler()
        self.sz = StandardScaler()

    def fit(self, X, Z):
        Xs = self.sx.fit_transform(X)
        Zs = self.sz.fit_transform(Z)
        self._fit(Xs, Zs)
        return self

    def predict(self, X):
        mu, sd = self._predict(self.sx.transform(X))
        mu = self.sz.inverse_transform(mu)
        if sd is not None:
            sd = sd * self.sz.scale_
        return mu, sd


class LinearSurrogate(Surrogate):
    name = "linear"

    def _fit(self, X, Z):
        self.m = Ridge(alpha=1e-3).fit(X, Z)

    def _predict(self, X):
        return self.m.predict(X), None


class GPSurrogate(Surrogate):
    """Independent GP per target, ARD Matern-5/2 + white noise kernel."""

    name = "gp"

    def __init__(self, seed=0, max_train=1000, restarts=0):
        super().__init__(seed)
        self.max_train = max_train
        self.restarts = restarts

    def _fit(self, X, Z):
        rng = np.random.default_rng(self.seed)
        if len(X) > self.max_train:  # O(n^3): subsample for very large training sets
            idx = rng.choice(len(X), self.max_train, replace=False)
            X, Z = X[idx], Z[idx]
        d = X.shape[1]
        self.gps = []
        for j in range(Z.shape[1]):
            k = (ConstantKernel(1.0, (1e-3, 1e3))
                 * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e3), nu=2.5)
                 + WhiteKernel(1e-4, (1e-9, 1e-1)))
            gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=self.restarts,
                                          random_state=self.seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp.fit(X, Z[:, j])
            self.gps.append(gp)

    def _predict(self, X):
        out = [gp.predict(X, return_std=True) for gp in self.gps]
        return np.column_stack([o[0] for o in out]), np.column_stack([o[1] for o in out])


class MLPSurrogate(Surrogate):
    """MLP (3 x 128, ReLU, multi-output), early stopping on 10 % of the training data."""

    name = "mlp"

    def _fit(self, X, Z):
        self.m = MLPRegressor(hidden_layer_sizes=(128, 128, 128), activation="relu", alpha=1e-4,
                              learning_rate_init=1e-3, batch_size=min(64, len(X)), max_iter=2000,
                              early_stopping=len(X) >= 50, validation_fraction=0.1,
                              n_iter_no_change=60, random_state=self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.m.fit(X, Z)

    def _predict(self, X):
        mu = self.m.predict(X)
        return (mu[:, None] if mu.ndim == 1 else mu), None


MODELS = {"linear": LinearSurrogate, "gp": GPSurrogate, "mlp": MLPSurrogate}


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Metrics in original (physical) units."""
    res = y_true - y_pred
    ss = ((y_true - y_true.mean()) ** 2).sum()
    return dict(r2=float(1 - (res**2).sum() / ss), mae=float(np.abs(res).mean()),
                rmse=float(np.sqrt((res**2).mean())))


# ---------------------------------------------------------------- conformal

def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile: ceil((n+1)(1-alpha))-th smallest score."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return float(np.sort(scores)[k - 1])


def conformal_scores(z, mu, sd):
    """Nonconformity scores in transformed space; normalised by sd if available."""
    r = np.abs(z - mu)
    return r / np.maximum(sd, 1e-12) if sd is not None else r


def conformal_interval(mu, sd, q):
    half = q * (sd if sd is not None else 1.0)
    return mu - half, mu + half


def time_per_eval(model: Surrogate, X: np.ndarray, repeats: int = 3) -> dict:
    """Measured surrogate prediction time per design (batched and single-design)."""
    best_batch = np.inf
    for _ in range(repeats):
        t = time.perf_counter()
        model.predict(X)
        best_batch = min(best_batch, time.perf_counter() - t)
    single = []
    for i in range(min(50, len(X))):
        t = time.perf_counter()
        model.predict(X[i:i + 1])
        single.append(time.perf_counter() - t)
    return dict(batch_s_per_design=best_batch / len(X), single_s_per_design=float(np.median(single)))
