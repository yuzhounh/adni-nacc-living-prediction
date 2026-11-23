"""Independent fixed-horizon prediction, calibration, and intercept recalibration engine for dual-cohort ADNI/NACC fixed-horizon prediction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, roc_auc_score


# Official Monsell et al. (2016) NACC UDS Crosswalk Study Table 3 (PMC4834278):
# Education-adjusted MoCA (0..30) -> Equivalent MMSE (0..30)
MONSELL_2016_MOCA_TO_MMSE: Dict[int, int] = {
    0: 6, 1: 9, 2: 10, 3: 11, 4: 12, 5: 12, 6: 13, 7: 14, 8: 15, 9: 15,
    10: 16, 11: 17, 12: 18, 13: 19, 14: 20, 15: 21, 16: 22, 17: 23, 18: 24, 19: 25,
    20: 26, 21: 27, 22: 28, 23: 28, 24: 29, 25: 29, 26: 29, 27: 30, 28: 30, 29: 30, 30: 30,
}


def apply_monsell_moca_to_mmse(moca: np.ndarray, already_adj: bool = True) -> np.ndarray:
    """Apply Monsell et al. (2016) Table 3 static MoCA -> MMSE equipercentile lookup (zero leakage)."""
    arr = np.asarray(moca, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(arr) & (arr >= 0) & (arr <= 30)
    if not np.any(valid):
        return out
    ints = np.clip(np.rint(arr[valid]).astype(np.int64), 0, 30)
    out[valid] = np.array([MONSELL_2016_MOCA_TO_MMSE[int(v)] for v in ints], dtype=np.float64)
    return out


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def solve_calibration_intercept(y_true: np.ndarray, logit_pred: np.ndarray, max_iter: int = 30) -> float:
    """Solve calibration-in-the-large intercept alpha such that mean(sigmoid(alpha + eta)) == mean(y_true)."""
    y = np.asarray(y_true, dtype=np.float64)
    eta = np.asarray(logit_pred, dtype=np.float64)
    obs = float(np.mean(y))
    if obs <= 1e-6 or obs >= 1.0 - 1e-6:
        return float("nan")
    alpha = 0.0
    for _ in range(max_iter):
        p = _sigmoid(alpha + eta)
        g = float(np.mean(y - p))
        h = float(np.mean(p * (1.0 - p)))
        if h < 1e-12:
            break
        step = np.clip(g / h, -5.0, 5.0)
        alpha += step
        if abs(step) < 1e-10:
            break
    return float(alpha)


def solve_calibration_slope_binary(y_true: np.ndarray, logit_pred: np.ndarray) -> Tuple[float, float]:
    """Fit unpenalized 1D logistic calibration model y ~ sigmoid(a + b * logit_pred) returning (a, b)."""
    y = np.asarray(y_true, dtype=np.float64)
    eta = np.asarray(logit_pred, dtype=np.float64)
    if len(np.unique(y)) < 2 or float(np.std(eta)) < 1e-8:
        return float("nan"), float("nan")
    X_cal = np.column_stack([np.ones(len(eta)), eta])
    theta = np.array([0.0, 1.0], dtype=np.float64)
    for _ in range(30):
        p = _sigmoid(X_cal @ theta)
        w = np.maximum(p * (1.0 - p), 1e-12)
        grad = X_cal.T @ (y - p)
        hess = (X_cal.T * w) @ X_cal + 1e-8 * np.eye(2)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return float("nan"), float("nan")
        step = np.clip(step, -4.0, 4.0)
        theta += step
        if float(np.max(np.abs(step))) < 1e-9:
            break
    return float(theta[0]), float(theta[1])


@dataclass
class PredictionModelResult:
    task_type: str  # "binary" or "continuous"
    model_family: str  # "linear_l2" or "hgb"
    estimator: object
    medians: Optional[np.ndarray]
    mean_x: Optional[np.ndarray]
    sd_x: Optional[np.ndarray]
    add_missing_indicators: bool
    valid_fit: bool
    active_cols: Optional[np.ndarray] = None


def _fit_linear_design(X_train: np.ndarray, add_miss_ind: bool = True):
    X = np.asarray(X_train, dtype=np.float64)
    p = X.shape[1]
    medians = np.zeros(p, dtype=np.float64)
    X_imp = X.copy()
    miss_mat = (~np.isfinite(X)).astype(np.float64)
    for j in range(p):
        ok = np.isfinite(X[:, j])
        med = float(np.median(X[ok, j])) if np.any(ok) else 0.0
        medians[j] = med
        if not np.all(ok):
            X_imp[~ok, j] = med
    mean_x = X_imp.mean(axis=0)
    sd_x = X_imp.std(axis=0, ddof=0)
    sd_safe = np.where(sd_x > 1e-12, sd_x, 1.0)
    X_std = (X_imp - mean_x) / sd_safe
    if add_miss_ind:
        X_des = np.hstack([X_std, miss_mat])
    else:
        X_des = X_std
    return X_des, medians, mean_x, sd_safe


def _transform_linear_design(X: np.ndarray, medians: np.ndarray, mean_x: np.ndarray, sd_safe: np.ndarray, add_miss_ind: bool = True):
    X_arr = np.asarray(X, dtype=np.float64)
    miss_mat = (~np.isfinite(X_arr)).astype(np.float64)
    X_imp = X_arr.copy()
    for j in range(X_imp.shape[1]):
        bad = ~np.isfinite(X_imp[:, j])
        if np.any(bad):
            X_imp[bad, j] = medians[j]
    X_std = (X_imp - mean_x) / sd_safe
    return np.hstack([X_std, miss_mat]) if add_miss_ind else X_std


def fit_prediction_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    task_type: str,
    model_family: str,
    seed: int = 20261123,
    add_missing_indicators: bool = True,
) -> PredictionModelResult:
    """Fit binary (L2 logistic / HGB) or continuous (Ridge / HGB) model strictly on training data."""
    y = np.asarray(y_train, dtype=np.float64)
    if len(y) < 20:
        return PredictionModelResult(task_type, model_family, None, None, None, None, add_missing_indicators, False)
    if task_type == "binary" and len(np.unique(y)) < 2:
        return PredictionModelResult(task_type, model_family, None, None, None, None, add_missing_indicators, False)

    if model_family == "linear_l2":
        X_des, med, mu, sd = _fit_linear_design(X_train, add_miss_ind=add_missing_indicators)
        if task_type == "binary":
            est = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
            est.fit(X_des, y.astype(np.int64))
        else:
            est = Ridge(alpha=1.0)
            est.fit(X_des, y)
        return PredictionModelResult(task_type, model_family, est, med, mu, sd, add_missing_indicators, True)

    elif model_family == "hgb":
        X_raw = np.asarray(X_train, dtype=np.float64)
        active = np.any(np.isfinite(X_raw), axis=0)
        if not np.any(active):
            return PredictionModelResult(task_type, model_family, None, None, None, None, False, False, active)
        X_use = X_raw[:, active]
        min_leaf = max(5, min(20, len(y) // 10))
        if task_type == "binary":
            est = HistGradientBoostingClassifier(
                max_iter=100,
                max_leaf_nodes=15,
                min_samples_leaf=min_leaf,
                learning_rate=0.05,
                l2_regularization=1.0,
                random_state=seed,
            )
            est.fit(X_use, y.astype(np.int64))
        else:
            est = HistGradientBoostingRegressor(
                max_iter=100,
                max_leaf_nodes=15,
                min_samples_leaf=min_leaf,
                learning_rate=0.05,
                l2_regularization=1.0,
                random_state=seed,
            )
            est.fit(X_use, y)
        return PredictionModelResult(task_type, model_family, est, None, None, None, False, True, active)
    else:
        raise ValueError(f"Unknown model_family: {model_family}")


def predict_values(model: PredictionModelResult, X_eval: np.ndarray) -> np.ndarray:
    """Return predicted probabilities (binary) or point predictions (continuous)."""
    if not model.valid_fit:
        return np.full(len(X_eval), np.nan, dtype=np.float64)
    if model.model_family == "linear_l2":
        X_des = _transform_linear_design(X_eval, model.medians, model.mean_x, model.sd_x, model.add_missing_indicators)
    else:
        X_arr = np.asarray(X_eval, dtype=np.float64)
        X_des = X_arr[:, model.active_cols] if model.active_cols is not None else X_arr

    if model.task_type == "binary":
        return np.clip(model.estimator.predict_proba(X_des)[:, 1], 1e-6, 1.0 - 1e-6)
    return np.asarray(model.estimator.predict(X_des), dtype=np.float64)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, task_type: str) -> Dict[str, float]:
    """Compute discrimination/error and calibration metrics."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) == 0:
        return {"n_eval": 0}

    if task_type == "binary":
        brier = float(brier_score_loss(y, p))
        has_two = len(np.unique(y)) == 2
        auroc = float(roc_auc_score(y, p)) if has_two else float("nan")
        auprc = float(average_precision_score(y, p)) if has_two else float("nan")
        pred_m = float(np.mean(p))
        obs_r = float(np.mean(y))
        oe = float(pred_m / obs_r) if obs_r > 1e-8 else float("nan")
        bias_pct = float((pred_m - obs_r) * 100.0)
        eta = _logit(p)
        cal_int = solve_calibration_intercept(y, eta)
        _, cal_slope = solve_calibration_slope_binary(y, eta)
        return {
            "n_eval": int(len(y)),
            "n_events": int(np.sum(y)),
            "brier": brier,
            "auroc": auroc,
            "auprc": auprc,
            "pred_mean": pred_m,
            "obs_mean": obs_r,
            "oe_ratio": oe,
            "bias_pct_or_unit": bias_pct,
            "cal_intercept": cal_int,
            "cal_slope": cal_slope,
        }
    else:
        mae = float(mean_absolute_error(y, p))
        rmse = float(np.sqrt(np.mean((y - p) ** 2)))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1.0 - np.sum((y - p) ** 2) / ss_tot) if ss_tot > 1e-12 else float("nan")
        pred_m = float(np.mean(p))
        obs_m = float(np.mean(y))
        bias = float(pred_m - obs_m)
        if float(np.std(p)) > 1e-9:
            slope = float(np.cov(p, y, ddof=0)[0, 1] / np.var(p, ddof=0))
        else:
            slope = float("nan")
        return {
            "n_eval": int(len(y)),
            "n_events": 0,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "pred_mean": pred_m,
            "obs_mean": obs_m,
            "oe_ratio": float(pred_m / obs_m) if abs(obs_m) > 1e-8 else float("nan"),
            "bias_pct_or_unit": bias,
            "cal_intercept": float(obs_m - pred_m),
            "cal_slope": slope,
        }


def apply_intercept_recalibration(
    y_sentinel: np.ndarray, pred_sentinel: np.ndarray, pred_target: np.ndarray, task_type: str
) -> np.ndarray:
    """Recalibrate only the intercept (calibration-in-the-large) on sentinel samples and apply to disjoint target samples."""
    if task_type == "binary":
        alpha = solve_calibration_intercept(y_sentinel, _logit(pred_sentinel))
        if not np.isfinite(alpha):
            return pred_target.copy()
        return np.clip(_sigmoid(alpha + _logit(pred_target)), 1e-6, 1.0 - 1e-6)
    else:
        delta = float(np.mean(y_sentinel) - np.mean(pred_sentinel))
        return pred_target + delta
