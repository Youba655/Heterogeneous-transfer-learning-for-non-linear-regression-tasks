# Author: Youba Abed
"""
================================================================================
MCMC_LBFGSB_functions.py  --  Bayesian HTL (HBTL) + L-BFGS-B baselines
================================================================================

Merged / refactored module for the paper:

    "Heterogeneous transfer learning for highly non-linear regression tasks
     with application to the hydrotreatment of tire pyrolysis feedstocks"

This single file replaces the previous two modules
(`MCMC_LBFGSB_functions.py` + `MCMC_LBFGSB_functions_cop_num.py`).

--------------------------------------------------------------------------------
What changed compared to the two old files
--------------------------------------------------------------------------------
1. ONE unified MCMC class `MCMC` (the old `MCMC_Source` and `MCMC_Target`
   are gone). The behaviour is driven by a single argument:

        mode = "source"   ->  likelihood only, NO prior      (source calibration)
        mode = "target"   ->  posterior = likelihood + prior (transfer learning)

   In "source" mode the class simply ignores every prior-related argument, so
   there is no separate source class to maintain.

2. ONE Metropolis-within-Gibbs loop `run_mcmc` that handles both modes (it only
   evaluates / logs the prior when mode == "target").

3. The prior supports TWO flavours, selected by `prior_type`:

        prior_type = "gauss" ->  single multivariate-normal prior fitted on the
                                 standardized source posterior samples, scaled by g.
                                 (the "HBTL-Gauss" variant; `params_prior` is the
                                  DataFrame of source MCMC samples)

        prior_type = "gmm"   ->  Gaussian-mixture prior fitted on the transformed +
                                 standardized source posterior samples, scaled by g.
                                 (the full "HBTL" variant; `prior_gmm_info` is the
                                  output of `fit_prior_gmm`)

   Both are g-priors (covariance scaled by the hyperparameter g) and both give an
   implicit flat prior to target-specific parameters (p, sigma_t): those simply do
   not appear in the source samples, so they contribute 0 to the log-prior and are
   only constrained by their bounds.

4. The results now report the FOUR regression metrics (MAE, RMSE, MAPE, R2)
   on train / validation / test, PLUS the validation selection metric
   `val_loss = sum((y - y_pred)^2 / y)` (the relative MSE from utils.loss_function).
   See `compute_metrics` and `metrics_row`.

5. `run_bayesian_method_unified(...)` (HBTL / MHwG / MHwG_init / MHwG_source) and
   `run_lbfgsb_method(...)` (LBFGSB / LBFGSB_init) are kept at the bottom as the
   "launch" entry points, now writing the full metric set.
================================================================================
"""

import os
import sys
import time
import warnings
from time import strftime

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from scipy.special import logsumexp
from scipy.optimize import minimize          # used only by L-BFGS-B baselines
from sklearn.mixture import GaussianMixture
from dill import dump, load


import os, sys

# The ODE solver is reached through utils.output_data (compiled LSODE module
# `hdn_solver`, Fortran). It replaces a former proprietary IFPEN LSODE backend
# (not distributed) — the MCMC never calls it directly, only via f_model.
from .utils import *   # params_transform, output_data, loss_function, ...
_utils_loss_function = loss_function   # alias (the run_lbfgsb_method param shadows it locally)

# ============================================================================ #
#  SECTION 1 — Kinetic model pieces: thermodynamic term, hard constraint,
#              likelihood variance and log-likelihood.
#  (Unchanged physics; these are the same helpers used by both old files.)
# ============================================================================ #
def return_term(data, params):
    """
    Thermodynamic driving force  1 - reverse_reaction_factor  of the kinetic ODE.

    Must stay strictly positive for the reaction to be physically feasible; this
    is what `f_hard` checks below. Parameter order:
        [k0, Ea, m, n, alpha, b, A0, C0, u, l, v]  (+ optional p, sigma).

    Args:
        data   (DataFrame): operating conditions / feedstock properties
                            (Temperature, ppH2, TMP_chg, N_eq, ...).
        params (array-like): kinetic parameter vector.

    Returns:
        Series: the driving-force value at each data point (> 0 required).
    """
    # Gas constant and reference conditions
    R = 1.987                 # cal/mol.K
    T_ref = 375 + 273.15      # K
    ppH2_ref = 32.5           # bar
    TMP_ref = 370 + 273.15    # K

    T    = data["Temperature"]
    ppH2 = data["ppH2"]
    TMP  = data["TMP_chg"]
    N0   = data["N_eq"]

    # Parameters involved in the return (reverse) term
    alpha = params[4]
    b     = params[5]
    u     = params[8]
    l     = params[9]
    v     = params[10]

    out = 1 - u * np.exp(-b / R * (1/(T + 273.15) - 1/T_ref)) \
          * (ppH2 / ppH2_ref) ** alpha * N0 ** l * ((TMP + 273.15) / TMP_ref) ** v
    return out


# Physical band for the reverse-reaction return factor `return_term`.
# The simulated-data hypothesis constrains the return factor to [0.6, 1.0]
# (= KIN["band"] in the literature pickle); f_hard enforces the SAME band on
# the parameter optimisation. It is a plain module global so it generalises to
# any region: override it (e.g. from the pickle) with
#   import python_files.MCMC_LBFGSB_functions as m; m.RETURN_BAND = (lo, hi)
RETURN_BAND = (0.6, 1.0)


def f_hard(X, params):
    """
    Hard thermodynamic constraint: reject a parameter set whenever the
    reverse-reaction return factor leaves the physical band RETURN_BAND at any
    data point (min < lo or max > hi).

    The lower bound is the binding one (a non-positive driving force is
    unphysical); the upper bound is <= 1 by construction, so the default
    RETURN_BAND = (0.6, 1.0) effectively raises the floor from 0 to 0.6, in
    line with how the simulated data sets were generated.

    Returns:
        str  : an error message if the constraint is violated (truthy), or
        bool : False if the constraint is satisfied.
    """
    lo, hi = RETURN_BAND
    rt = return_term(X, params)
    rt_min = float(rt.min())
    rt_max = float(rt.max())
    if rt_min < lo or rt_max > hi:
        return (f"Return-factor band constraint violated: "
                f"[{rt_min:.6g}, {rt_max:.6g}] outside [{lo}, {hi}]")
    return False


def f_var(Y_exp, params):
    """
    Diagonal heteroscedastic covariance of the Gaussian likelihood:
        Cov_ii = sigma * y_i      (sigma is the last parameter).

    Args:
        Y_exp  (Series): observed nitrogen (ppm).
        params (array-like): parameter vector; `params[-1]` is sigma.

    Returns:
        ndarray: (n, n) diagonal covariance matrix.
    """
    sigma = params[-1]
    return np.diag([Y_exp.iloc[i] * sigma for i in range(len(Y_exp))])


def f_likelyhood(Y_true, Y_pred, VAR_mdl_diag):
    """
    Gaussian log-likelihood  log N(Y_true ; Y_pred, VAR_mdl_diag).
    Used in the Metropolis-Hastings acceptance ratio.
    """
    return multivariate_normal.logpdf(Y_true, Y_pred, VAR_mdl_diag, allow_singular=True)


# ============================================================================ #
#  SECTION 2 — Metrics helpers (NEW).
#  Four regression metrics (MAE, RMSE, MAPE, R2) + the validation selection
#  metric val_loss = sum((y - y_pred)^2 / y) (relative MSE, cf utils.loss_function).
# ============================================================================ #
def _val_loss(y_true, y_pred):
    """
    Validation selection metric: relative MSE  sum((y - y_pred)^2 / y).

    This is exactly the objective used in `utils.loss_function` / `CustomLoss`;
    it is the quantity minimised over folds to pick the best hyperparameter g
    (or the best source initialization). Kept as a `sum` (not a mean) to match utils.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sum((y_true - y_pred) ** 2 / y_true))


def compute_metrics(y_true, y_pred):
    """
    Compute the four regression metrics plus the validation selection metric.

    Returns a dict with keys: MAE, RMSE, MAPE, R2, val_loss.
        MAE   : mean(|y - y_pred|)
        RMSE  : sqrt(mean((y - y_pred)^2))
        MAPE  : mean(|y - y_pred| / |y|) * 100   (percentage)
        R2    : 1 - SS_res / SS_tot
        val_loss : sum((y - y_pred)^2 / y)       (the fold-selection metric)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / np.abs(y_true)) * 100.0)

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2,
            "val_loss": _val_loss(y_true, y_pred)}


def metrics_row(y_train, yhat_train, y_val, yhat_val, y_test, yhat_test):
    """
    Build a flat dict of metrics for the three splits, ready to drop into a
    results DataFrame row.

    Column naming:
        {MAE,RMSE,MAPE,R2}_{train,val,test}  + val_loss (on validation).

    `val_loss` is reported on the validation split because that is the quantity
    used to select the best hyperparameter / initialization.
    """
    out = {}
    for split, yt, yp in (("train", y_train, yhat_train),
                          ("val",   y_val,   yhat_val),
                          ("test",  y_test,  yhat_test)):
        m = compute_metrics(yt, yp)
        for k in ("MAE", "RMSE", "MAPE", "R2"):
            out[f"{k}_{split}"] = m[k]
    # single selection metric (relative MSE on the validation fold)
    out["val_loss"] = _val_loss(y_val, yhat_val)
    return out


# Ordered list of metric columns, reused by the launch functions and the notebook.
METRIC_COLUMNS = [
    "MAE_train", "RMSE_train", "MAPE_train", "R2_train",
    "MAE_val",   "RMSE_val",   "MAPE_val",   "R2_val",
    "MAE_test",  "RMSE_test",  "MAPE_test",  "R2_test",
    "val_loss",
]


# ============================================================================ #
#  SECTION 3 — MCMC mechanics shared by both modes:
#    adaptive step adjustment, bounds / constraint checks, logging, state saving.
#  (Unchanged from the original files.)
# ============================================================================ #
def adjust_param_step(params_df, Nacc_df, n_last=100, levels=None):
    """
    Adapt the per-parameter proposal step from recent acceptance rates
    (targets a ~30-70% acceptance band). Returns a log string.
    """
    i0 = max(0, Nacc_df.shape[0] - n_last)
    nacc = Nacc_df.iloc[i0:].sum() / (Nacc_df.shape[0] - i0) * 100

    log_str = "-" * 100 + "\n"
    log_str += f"Running Parameter Step Adjustment for iterations # {i0} - {Nacc_df.shape[0]}\n"
    param_step = params_df["param step"].tolist()

    if levels is None:
        levels = [[-np.inf, 10, 0.25],
                  [10, 20, 0.5],
                  [20, 30, 0.8],
                  [70, 80, 1.2],
                  [80, 90, 2.0],
                  [90, np.inf, 4.0]]

    for i, (p, pstep) in enumerate(zip(params_df.index, params_df["param step"])):
        m = 1
        for lower, upper, factor in levels:
            if (nacc[p] >= lower) and nacc[p] < upper:
                m = factor
                break
        if m != 1:
            pstep_new = pstep * m
            log_str += (f"\t{p}: Nacc=[{lower:0.1f}% < {nacc[p]:0.1f}% < {upper:0.1f}] "
                        f"step {pstep:0.2e} -> {pstep_new:0.2e}\n")
            param_step[i] = pstep_new
        else:
            log_str += f"\t{p}: Nacc={nacc[p]:0.1f}% step {pstep:0.2e} OK\n"

    params_df["param step"] = param_step
    log_str += "-" * 100
    return log_str


def check_bounds(params_new, params_current, i_param, i, upper_bound, lower_bound,
                 param_names, verbose, log_file):
    """Reject a proposal that falls outside the parameter box (upper/lower bounds)."""
    def _log(kind):
        out_str = (f"{i}: " + param_names[i_param].ljust(max(len(x) for x in param_names))
                   + f"  {params_current[i_param]: .4e} -> {params_new[i_param]: .4e} "
                   + f" reject on {kind} bound")
        if verbose:
            print(out_str)
        if log_file is not None:
            with open(log_file, "a") as log:
                log.write(out_str + "\n")

    if upper_bound is not None and params_new[i_param] > upper_bound[i_param]:
        _log("upper"); return True
    if lower_bound is not None and params_new[i_param] < lower_bound[i_param]:
        _log("lower"); return True
    return False


def check_constraints(X, params_new, params_current, i_param, i, f_hard_fn,
                      param_names, verbose, log_file):
    """Reject a proposal that violates the hard thermodynamic constraint `f_hard`."""
    try:
        constraint_check = f_hard_fn(X, params_new)
    except Exception as err:
        constraint_check = f"Call to f_hard failed with {err}"

    if constraint_check:
        out_str = (f"{i}: " + param_names[i_param].ljust(max(len(x) for x in param_names))
                   + f"  {params_current[i_param]: .4e} -> {params_new[i_param]: .4e} "
                   + " reject on hard constraint(s) : " + str(constraint_check))
        if verbose:
            print(out_str)
        if log_file is not None:
            with open(log_file, "a") as log:
                log.write(out_str + "\n")
        return True
    return False


def setup_logging(log_file, i, quiet, model_name):
    """Open (fresh, i==0) or append (continuation) the MCMC log file with a header."""
    if log_file is None:
        return
    if not quiet:
        print("Writing log to file", os.path.abspath(log_file))
    if i == 0:
        with open(log_file, "w") as log:
            log.write(strftime("%d/%m/%Y %H:%M") + f" Start MCMC iterations for {model_name} model\n")
            log.write("-" * 100 + "\n")
    else:
        with open(log_file, "a") as log:
            log.write("=" * 100 + "\n")
            log.write(strftime("%d/%m/%Y %H:%M") + f" Continue MCMC iterations for {model_name} model\n")
            log.write("-" * 100 + "\n")


def save_state(params_estim, iterations, Nacc, savefolder, file_format="csv"):
    """Checkpoint the chain (parameters, per-iteration metrics, acceptance counts)."""
    if file_format == "csv":
        params_estim.to_csv(os.path.join(savefolder, "param_estim_MCMC.csv"))
        iterations.to_csv(os.path.join(savefolder, "iterations_MCMC.csv"))
        Nacc.to_csv(os.path.join(savefolder, "Nacc_MCMC.csv"))
    elif file_format == "pickle":
        params_estim.to_pickle(os.path.join(savefolder, "param_estim_MCMC.pickle"))
        iterations.to_pickle(os.path.join(savefolder, "iterations_MCMC.pickle"))
        Nacc.to_pickle(os.path.join(savefolder, "Nacc_MCMC.pickle"))
    elif file_format.startswith("xls"):
        with pd.ExcelWriter(os.path.join(savefolder, "MCMC_state." + file_format)) as xls:
            params_estim.to_excel(xls, sheet_name="params_estim", freeze_panes=(1, 1))
            iterations.to_excel(xls, sheet_name="iterations", freeze_panes=(1, 1))
            Nacc.to_excel(xls, sheet_name="Nacc", freeze_panes=(1, 1))
    else:
        raise ValueError(f"Invalid file_format '{file_format}', must be 'csv', 'pickle' or an Excel format.")


def accept_reject_step(params_new, params_current, like_new, like_cur,
                       prior_new, prior_cur, i_param, i, param_names, verbose, log_file):
    """
    Single Metropolis-Hastings accept/reject used for BOTH modes.

    - source mode: prior_new = prior_cur = 0  -> ratio is the pure log-likelihood ratio.
    - target mode: ratio is the log-posterior ratio (likelihood + prior).

    Returns True to accept the proposal.
    """
    ratio = (like_new + prior_new) - (like_cur + prior_cur)
    rdm = np.random.uniform(0, 1)

    log_string = (f"{i}: " + param_names[i_param].ljust(max(len(x) for x in param_names))
                  + f"   {params_current[i_param]: .4e}->{params_new[i_param]: .4e}"
                  + f" L {like_cur: .2f}->{like_new: .2f}")
    # Only show the prior columns when a prior is actually in play.
    if prior_new != 0.0 or prior_cur != 0.0:
        log_string += f" P {prior_cur: .2f}->{prior_new: .2f}"
    log_string += (" accept" if ratio > np.log(rdm) else " reject")

    if log_file is not None:
        with open(log_file, "a") as log:
            log.write(log_string + "\n")
    if verbose:
        print(log_string)
    return ratio > np.log(rdm)


# ============================================================================ #
#  SECTION 4 — Prior construction.
#    (a) sign detection + monotone transform T (theta -> phi) and its Jacobian,
#    (b) GMM fit on transformed+standardized source samples (HBTL),
#    (c) Gaussian fit helper is implicit in `MCMC.calc_prior` (HBTL-Gauss).
# ============================================================================ #
def get_param_signs_from_bounds(bounds):
    """
    Per-parameter sign from its bounds, used to pick the transform T:
        +1 if the parameter is strictly positive  -> phi = log(theta)
        -1 if strictly negative                   -> phi = log(-theta)
         0 if it can change sign                   -> phi = theta (identity)
    """
    signs = []
    for pmin, pmax in bounds:
        if pmin >= 0:
            signs.append(+1)
        elif pmax <= 0:
            signs.append(-1)
        else:
            signs.append(0)
    return signs


def transform_T(theta, signs):
    """Apply T coordinate-wise: +1 -> log(theta), -1 -> log(-theta), 0 -> identity."""
    theta = np.asarray(theta, dtype=float)
    phi = np.empty_like(theta)
    for j, s in enumerate(signs):
        if s == +1:
            phi[j] = np.log(theta[j])
        elif s == -1:
            phi[j] = np.log(-theta[j])
        else:
            phi[j] = theta[j]
    return phi


def log_jacobian_T(theta, signs):
    """
    log|det J_T| at theta (T is diagonal/coordinate-wise):
        log|J| = -sum_j log(|theta_j|)  over the log-transformed coordinates.
    Needed so the prior is a proper density in the original theta-space.
    """
    theta = np.asarray(theta, dtype=float)
    out = 0.0
    for j, s in enumerate(signs):
        if s == +1:
            out -= np.log(theta[j])
        elif s == -1:
            out -= np.log(-theta[j])
    return out


def fit_prior_gmm(params_prior_samples, signs, K_max=15, random_state=0, reg_covar=1e-6):
    """
    Fit a Gaussian-mixture prior (HBTL) on the source posterior samples.

    Pipeline:
        theta -> phi = T(theta)              (log / log(-.) / identity per sign)
        phi   -> phi_tilde = phi / std(phi)  (marginal standardization)
        GMM(K) fitted on phi_tilde, K* chosen by BIC over K = 1..K_max.

    Returns a dict consumed by `MCMC.calc_prior` (prior_type="gmm"):
        gmm, K_star, bic_scores, col_names, signs, phi_std.
    """
    if hasattr(params_prior_samples, "columns"):
        col_names = list(params_prior_samples.columns)
        theta_S = params_prior_samples.values
    else:
        col_names = None
        theta_S = np.asarray(params_prior_samples)

    # theta -> phi
    phi_S = np.array([transform_T(row, signs) for row in theta_S])

    # marginal standardization (protect zero-variance dims)
    phi_std = phi_S.std(axis=0)
    phi_std = np.where(phi_std == 0, 1.0, phi_std)
    phi_S_tilde = phi_S / phi_std

    # select K* by BIC
    bic_scores, best = [], None
    for K in range(1, K_max + 1):
        gmm = GaussianMixture(n_components=K, covariance_type="full",
                              random_state=random_state, max_iter=500, reg_covar=reg_covar)
        gmm.fit(phi_S_tilde)
        bic = gmm.bic(phi_S_tilde)
        bic_scores.append(bic)
        if (best is None) or (bic < best["bic"]):
            best = {"gmm": gmm, "K": K, "bic": bic}

    return {"gmm": best["gmm"], "K_star": best["K"], "bic_scores": bic_scores,
            "col_names": col_names, "signs": signs, "phi_std": phi_std}


def log_gmm_pdf_scaled(phi, gmm, g):
    """log-density of a GMM whose covariances are all scaled by g (used for diagnostics)."""
    log_components = []
    for k in range(gmm.n_components):
        mean = gmm.means_[k]
        cov = gmm.covariances_[k] * g
        log_components.append(np.log(gmm.weights_[k])
                              + multivariate_normal.logpdf(phi, mean=mean, cov=cov, allow_singular=True))
    return logsumexp(log_components)


# ============================================================================ #
#  SECTION 5 — THE single MCMC class (replaces MCMC_Source + MCMC_Target).
# ============================================================================ #
class MCMC:
    """
    Metropolis-within-Gibbs sampler for the HDN kinetic model, used for BOTH the
    source calibration and the transfer-learning target step.

    The behaviour is controlled by two switches:

        mode : {"source", "target"}
            "source" -> sample the posterior with a FLAT prior (likelihood only).
                        This is the source calibration; every prior argument is ignored.
            "target" -> sample posterior = likelihood + informative prior from the
                        source (transfer learning).

        prior_type : {"gauss", "gmm"}   (only relevant when mode == "target")
            "gauss" -> single multivariate-normal prior on the standardized source
                       samples, covariance scaled by g  (HBTL-Gauss). Needs `params_prior`
                       = DataFrame of source MCMC samples.
            "gmm"   -> Gaussian-mixture prior on transformed+standardized source samples,
                       scaled by g (HBTL). Needs `prior_gmm_info` = output of fit_prior_gmm.

    Target-specific parameters (p, sigma_t) are not present in the source samples;
    they therefore receive an implicit flat prior and are constrained only by bounds.
    """

    def __init__(self, X, Y, params, f_model, f_var, f_likelyhood, f_hard,
                 mode="source",
                 # --- prior configuration (target mode only) ---
                 prior_type="gmm", params_prior=None, prior_gmm_info=None, g=None,
                 # --- pluggable helpers (kept for backward compatibility) ---
                 adjust_param_step_fn=None, check_bounds_fn=None, check_constraints_fn=None,
                 accept_reject_step_fn=None, setup_logging_fn=None, save_state_fn=None,
                 run_mcmc_fn=None, name=None, savefolder=None):
        """
        Args:
            X (DataFrame): operating conditions / feedstock properties.
            Y (Series): observed nitrogen (ppm).
            params (DataFrame): columns 'param init','param min','param max'
                                (+ optional 'param step','description').
            f_model (fn): nitrogen simulator (f_N_source or f_N_target).
            f_var (fn): heteroscedastic covariance builder.
            f_likelyhood (fn): Gaussian log-likelihood.
            f_hard (fn): hard thermodynamic constraint.
            mode (str): "source" or "target".
            prior_type (str): "gauss" or "gmm" (target mode).
            params_prior (DataFrame): source posterior samples (prior_type="gauss").
            prior_gmm_info (dict): fit_prior_gmm output (prior_type="gmm").
            g (float): g-prior scaling (higher g = weaker/flatter prior). Default 1.0.
            name (str): label for logs. Defaults to "MCMC_source"/"MCMC_target".
            savefolder (str): output directory.
        """
        assert mode in ("source", "target"), "mode must be 'source' or 'target'"
        assert prior_type in ("gauss", "gmm"), "prior_type must be 'gauss' or 'gmm'"

        self.X = X
        self.Y = Y
        self.Y_sim = None
        self.mode = mode
        self.name = name or (f"MCMC_{mode}")
        self.f_model = f_model
        self.f_var = f_var
        self.f_likelyhood = f_likelyhood
        self.f_hard = f_hard

        # --- prior configuration (only used when mode == "target") ---
        self.prior_type = prior_type
        self.params_prior = params_prior        # DataFrame of source samples (gauss)
        self.prior_gmm_info = prior_gmm_info     # fit_prior_gmm output (gmm)
        self.g = g if g is not None else 1.0

        # --- pluggable helpers ---
        self.adjust_param_step_fn = adjust_param_step_fn or adjust_param_step
        self.check_bounds_fn = check_bounds_fn or check_bounds
        self.check_constraints_fn = check_constraints_fn or check_constraints
        self.accept_reject_step_fn = accept_reject_step_fn or accept_reject_step
        self.setup_logging_fn = setup_logging_fn or setup_logging
        self.save_state_fn = save_state_fn or save_state
        self.run_mcmc_fn = run_mcmc_fn or run_mcmc

        self.set_params(params)
        self._savefolder = savefolder
        self.reset()

    # ---- configuration -----------------------------------------------------
    def set_params(self, params):
        """Store the parameter table; default step = 10% of |init|, default description = name."""
        self._params = params.copy()
        if "param step" not in self._params.columns:
            self._params["param step"] = self._params["param init"].abs() / 10
        if "description" not in self._params.columns:
            self._params["description"] = self._params.index

    def savefolder_property(self):
        return os.getcwd() if self._savefolder is None else self._savefolder

    def set_savefolder(self, value):
        if not os.path.exists(value):
            print("creating", value)
            os.makedirs(value, exist_ok=True)
        self._savefolder = value

    def reset(self):
        """
        Clear chain state. The per-iteration table carries the prior/posterior
        columns only in target mode (in source mode they would always be 0).
        """
        self._params_estim = pd.DataFrame(columns=self._params.index)
        if self.mode == "target":
            self._iterations = pd.DataFrame(columns=["likelyhood", "prior", "posterior"], dtype="float64")
        else:
            self._iterations = pd.DataFrame(columns=["likelyhood"], dtype="float64")
        self._Nacc = pd.DataFrame(columns=["Nacc"] + self._params.index.tolist(), dtype=int)

    # ---- persistence -------------------------------------------------------
    def to_pickle(self, fname=None):
        if fname is None:
            fname = os.path.join(self.savefolder_property(), f"{self.name}.pickle")
            print(f"Saving {self.name} model to {fname}")
        with open(fname, "wb") as f:
            dump(self, f)

    @classmethod
    def read_pickle(cls, fname):
        with open(fname, "rb") as f:
            model = load(f)
        if not isinstance(model, cls):
            raise IOError(f"{fname} is not a valid {str(cls)} pickle file")
        return model

    # ---- thin wrappers around the pluggable helpers ------------------------
    def _check_bounds(self, params_new, params_current, i_param, i, upper_bound, lower_bound, verbose, log_file):
        return self.check_bounds_fn(params_new, params_current, i_param, i, upper_bound, lower_bound,
                                    self._params.index, verbose, log_file)

    def _check_constraints(self, params_new, params_current, i_param, i, verbose, log_file):
        return self.check_constraints_fn(self.X, params_new, params_current, i_param, i, self.f_hard,
                                         self._params.index, verbose, log_file)

    def _calculate_likelihood(self, params_new):
        """Return (log-likelihood, covariance) for a proposal; (nan, None) on failure."""
        try:
            VAR_mdl_new = self.f_var(self.Y, params_new)
            self.Y_sim = self.f_model(self.X, params_new)
            like_new = self.f_likelyhood(self.Y, self.Y_sim, VAR_mdl_new)
            return like_new, VAR_mdl_new
        except KeyboardInterrupt:
            raise
        except Exception as err:
            print(str(err.__class__), str(err), "when computing new log-likelihood, step ignored")
            return np.nan, None

    def _accept_reject_step(self, params_new, params_current, like_new, like_cur,
                            prior_new, prior_cur, i_param, i, verbose, log_file):
        return self.accept_reject_step_fn(params_new, params_current, like_new, like_cur,
                                          prior_new, prior_cur, i_param, i,
                                          self._params.index, verbose, log_file)

    def _setup_logging(self, log_file, i, quiet):
        return self.setup_logging_fn(log_file, i, quiet, self.name)

    def run(self, init_params=None, iteration=np.inf, max_time=np.inf, verbose=False,
            quiet=False, save_state=False, log_file=None, adjust_par_step=False):
        if log_file is None:
            log_file = f"mcmc_{self.mode}.log"
        return self.run_mcmc_fn(self, init_params, iteration, max_time, verbose,
                                quiet, save_state, log_file, adjust_par_step)

    def save_state(self, file_format="csv"):
        self.save_state_fn(self._params_estim, self._iterations, self._Nacc,
                           self.savefolder_property(), file_format)

    # ---- posterior pieces --------------------------------------------------
    def calc_likelyhood(self, params):
        """Log-likelihood at a single parameter vector (used for initialization)."""
        self.Y_sim = self.f_model(self.X, params)
        return self.f_likelyhood(self.Y, self.Y_sim, self.f_var(self.Y, params))

    def calc_prior(self, params):
        """
        Log-prior at `params`.

        - mode == "source": always 0 (flat prior).
        - mode == "target", prior_type == "gauss":
              single MVN on the standardized source samples, covariance scaled by g
              (the HBTL-Gauss prior). Only the parameters present in the source
              samples contribute; p and sigma_t keep a flat prior.
        - mode == "target", prior_type == "gmm":
              GMM on transformed+standardized source samples, scaled by g,
              marginalised over the shared coordinates, plus the Jacobian of T.
        """
        if self.mode == "source":
            return 0.0

        if self.prior_type == "gauss":
            return self._calc_prior_gauss(params)
        else:
            return self._calc_prior_gmm(params)

    def _calc_prior_gauss(self, params):
        """
        HBTL-Gauss log-prior: standardize the shared parameters by the source std,
        then evaluate a single multivariate normal (mean/cov from the source samples)
        whose covariance is scaled by g.
        """
        if self.params_prior is None or self.g is None:
            return 0.0

        param_names = list(self._params.index)

        # Which target parameters have source information?
        if hasattr(self.params_prior, "columns"):
            available_params = [p for p in param_names if p in self.params_prior.columns]
        else:
            available_params = param_names[:self.params_prior.shape[1]]
        if len(available_params) == 0:
            return 0.0

        param_indices = [i for i, p in enumerate(param_names) if p in available_params]
        params_with_prior = np.array(params)[param_indices]

        if hasattr(self.params_prior, "columns"):
            prior_data = self.params_prior[available_params].values
        else:
            prior_data = self.params_prior[:, :len(available_params)]

        # Standardize by the source marginal std (stabilizes the covariance).
        param_scale = np.sqrt(np.diag(np.cov(prior_data.T)))
        param_scale = np.where(param_scale == 0, 1, param_scale)

        params_scaled = params_with_prior / param_scale
        prior_scaled = prior_data / param_scale
        cov_scaled = np.cov(prior_scaled.T) * self.g       # g-prior scaling
        mean_scaled = np.mean(prior_scaled, axis=0)

        return multivariate_normal.logpdf(params_scaled, mean=mean_scaled,
                                          cov=cov_scaled, allow_singular=True)

    def _calc_prior_gmm(self, params):
        """
        HBTL log-prior with the GMM prior:
            theta_shared -> phi = T(theta_shared) -> phi_tilde = phi / phi_std
            log pi(theta) = log GMM_g(phi_tilde) + log|J_T(theta_shared)|
        marginalised over the coordinates shared between source and target.
        The constant -sum(log phi_std) cancels in the MH ratio and is omitted.
        """
        if self.prior_gmm_info is None or self.g is None:
            return 0.0

        gmm = self.prior_gmm_info["gmm"]
        col_names = self.prior_gmm_info["col_names"]
        signs_full = self.prior_gmm_info["signs"]
        phi_std_full = self.prior_gmm_info["phi_std"]

        target_names = list(self._params.index)

        # Map target params to the source GMM coordinates.
        if col_names is not None:
            shared = [(j_t, col_names.index(p)) for j_t, p in enumerate(target_names) if p in col_names]
        else:
            d_src = gmm.means_.shape[1]
            shared = [(j, j) for j in range(min(d_src, len(target_names)))]
        if len(shared) == 0:
            return 0.0

        target_idx = [j_t for (j_t, _) in shared]
        source_idx = [j_s for (_, j_s) in shared]
        signs_shared = [signs_full[j_s] for j_s in source_idx]

        theta_shared = np.array(params)[target_idx]
        phi_shared = transform_T(theta_shared, signs_shared)
        phi_shared_tilde = phi_shared / phi_std_full[source_idx]

        # Marginal GMM over the shared coordinates, covariances scaled by g.
        log_components = []
        for k in range(gmm.n_components):
            mean_k = gmm.means_[k][source_idx]
            cov_k = gmm.covariances_[k][np.ix_(source_idx, source_idx)] * self.g
            log_components.append(np.log(gmm.weights_[k])
                                  + multivariate_normal.logpdf(phi_shared_tilde, mean=mean_k,
                                                               cov=cov_k, allow_singular=True))
        log_p_shared = logsumexp(log_components)
        log_J_shared = log_jacobian_T(theta_shared, signs_shared)
        return log_p_shared + log_J_shared


# ============================================================================ #
#  SECTION 6 — THE single MCMC loop (handles source & target).
# ============================================================================ #
def run_mcmc(mcmc_obj, init_params=None, iteration=np.inf, max_time=np.inf, verbose=False,
             quiet=False, save_state_flag=False, log_file=None, adjust_par_step=False):
    """
    Metropolis-within-Gibbs loop, shared by both modes.

    The ONLY difference between source and target is the prior:
      - source: `calc_prior` returns 0, so the acceptance ratio is the pure
                likelihood ratio and the prior/posterior columns are not tracked.
      - target: the prior is evaluated at every proposal and
                posterior = likelihood + prior is used for acceptance.

    Returns the per-iteration metrics joined with the acceptance counts.
    """
    is_target = (mcmc_obj.mode == "target")
    if log_file is None:
        log_file = f"mcmc_{mcmc_obj.mode}.log"

    # ---- banner ----
    if not quiet:
        print("-" * 60)
        if pd.to_numeric(iteration) < np.inf:
            print(f"Running up to {iteration} iterations.")
        if pd.to_numeric(max_time) < np.inf:
            print(f"Running iterations for a maximum of {max_time} minutes.")
        if not (pd.to_numeric(iteration) < np.inf) and not (pd.to_numeric(max_time) < np.inf):
            print("No max iterations/run-time specified -> runs indefinitely.\n"
                  "-> Stop with KeyboardInterrupt. <-")
        print("-" * 60)

    if log_file is not None and not os.path.isabs(log_file):
        log_file = os.path.join(mcmc_obj.savefolder_property(), log_file)

    upper_bound = mcmc_obj._params["param max"].tolist()
    lower_bound = mcmc_obj._params["param min"].tolist()
    step_params = mcmc_obj._params["param step"].tolist()

    if adjust_par_step is True:
        adjust_par_step = 100

    # ---- initialization ----
    i = 0
    if init_params is None:
        if mcmc_obj._params_estim.shape[0] == 0:
            init_params = mcmc_obj._params["param init"].tolist()
            mcmc_obj._params_estim.loc[0] = init_params
            mcmc_obj._Nacc.loc[i] = 0
        else:
            i = mcmc_obj._params_estim.index[-1]
            init_params = mcmc_obj._params_estim.loc[i].tolist()
            if not quiet:
                print(f"Continuing iterations from {i}")
    else:
        if (np.ndim(init_params) != 1) or (np.size(init_params) != len(mcmc_obj._params["param init"])):
            raise ValueError(f"Wrong shape of init_params argument {np.shape(init_params)}")
        mcmc_obj.reset()
        init_params = list(init_params)
        mcmc_obj._params_estim.loc[0] = init_params
        mcmc_obj._Nacc.loc[i] = 0
        i = 0

    # initial likelihood (+ prior/posterior in target mode)
    mcmc_obj._iterations.loc[i, "likelyhood"] = mcmc_obj.calc_likelyhood(init_params)
    if is_target:
        mcmc_obj._iterations.loc[i, "prior"] = mcmc_obj.calc_prior(init_params)
        mcmc_obj._iterations.loc[i, "posterior"] = (mcmc_obj._iterations.loc[i, "likelyhood"]
                                                    + mcmc_obj._iterations.loc[i, "prior"])

    t0 = time.time()
    i0 = i
    if not quiet:
        print("=" * 20 + "Starting Iterations" + "=" * 20)
    mcmc_obj._setup_logging(log_file, i, quiet)

    # ---- main loop ----
    try:
        while True:
            if (time.time() - t0) / 60 > max_time:
                raise TimeoutError

            params_current = mcmc_obj._params_estim.loc[i].tolist()
            like_cur = mcmc_obj._iterations.loc[i, "likelyhood"]
            prior_cur = mcmc_obj._iterations.loc[i, "prior"] if is_target else 0.0

            i += 1
            if log_file is not None:
                with open(log_file, "a") as log:
                    log.write(f"Iteration {i} " + strftime("%d/%m/%Y %H:%M") + "\n")
            mcmc_obj._Nacc.loc[i] = 0

            VAR_mdl = mcmc_obj.f_var(mcmc_obj.Y, params_current)

            # one Gibbs sweep over parameters
            for i_param, _ in enumerate(step_params):
                params_new = params_current.copy()
                params_new[i_param] = np.random.normal(params_current[i_param], step_params[i_param])

                if mcmc_obj._check_bounds(params_new, params_current, i_param, i,
                                          upper_bound, lower_bound, verbose, log_file):
                    continue
                if mcmc_obj._check_constraints(params_new, params_current, i_param, i, verbose, log_file):
                    continue

                like_new, VAR_mdl_new = mcmc_obj._calculate_likelihood(params_new)
                prior_new = mcmc_obj.calc_prior(params_new) if is_target else 0.0

                if not pd.isna(like_new):
                    if mcmc_obj._accept_reject_step(params_new, params_current, like_new, like_cur,
                                                    prior_new, prior_cur, i_param, i, verbose, log_file):
                        params_current = params_new.copy()
                        like_cur = like_new
                        prior_cur = prior_new
                        VAR_mdl = VAR_mdl_new.copy()
                        mcmc_obj._Nacc.loc[i, "Nacc"] += 1
                        mcmc_obj._Nacc.loc[i, mcmc_obj._params.index[i_param]] += 1

            # end-of-iteration logging
            if not quiet:
                if is_target:
                    print(i, f"L={like_cur: .2f} P={prior_cur: .2f}",
                          ", ".join(f"{p: .3e}" for p in params_current))
                else:
                    print(i, f"{like_cur: .2f}", ", ".join(f"{p: .3e}" for p in params_current))
            if verbose:
                print("-" * 60)
            if log_file is not None:
                with open(log_file, "a") as log:
                    log.write("-" * 100 + "\n")

            # store state
            mcmc_obj._params_estim.loc[i] = params_current
            mcmc_obj._iterations.loc[i, "likelyhood"] = like_cur
            if is_target:
                mcmc_obj._iterations.loc[i, "prior"] = prior_cur
                mcmc_obj._iterations.loc[i, "posterior"] = like_cur + prior_cur

            # adaptive step
            if adjust_par_step and i % adjust_par_step == 0:
                log_str_adj = mcmc_obj.adjust_param_step_fn(mcmc_obj._params, mcmc_obj._Nacc, adjust_par_step)
                if log_file is not None:
                    with open(log_file, "a") as log:
                        log.write(log_str_adj + "\n")
                if not quiet:
                    print(log_str_adj)
                step_params = mcmc_obj._params["param step"].tolist()

            # checkpoint
            if save_state_flag:
                mcmc_obj._params.to_csv(os.path.join(mcmc_obj.savefolder_property(), "params.csv"))
                mcmc_obj.save_state_fn(mcmc_obj._params_estim, mcmc_obj._iterations, mcmc_obj._Nacc,
                                       mcmc_obj.savefolder_property(), "pickle")

            if (i - i0) >= iteration:
                break

    except KeyboardInterrupt:
        msg = f"Interrupted... partial results for {i - i0} iterations in {(time.time() - t0)/60:.2f} min."
    except TimeoutError:
        msg = f"Maximum calculation time of {max_time} minutes reached, {i - i0} iterations done."
    except Exception as err:
        msg = "ERROR: " + str(err) + " returning partial results."
        raise err
    else:
        msg = f"Calculation with {i - i0} iterations finished in {(time.time() - t0)/60:.2f} min."
    finally:
        if not quiet:
            print(msg)
        if log_file is not None:
            with open(log_file, "a") as log:
                log.write("=" * 100 + "\n" + msg + "\n" + "=" * 100 + "\n")

    return mcmc_obj._iterations.join(mcmc_obj._Nacc)


# ============================================================================ #
#  SECTION 7 — Launch functions (entry points used by the notebook).
# ============================================================================ #
def run_bayesian_method_unified(method, iteration, fold_dir, base_index, train_size, fold_idx=None,
                                df_train=None, df_val=None, df_test=None, params_init=None, sigma_value=None,
                                g=None, params_prior=None, prior_type="gmm",
                                f_model=None, f_hard=None, f_var=None, f_likelyhood=None,
                                target_column="N_simul", index_name="base_index", bounds=None):
    """
    Single entry point for all Bayesian methods, now writing the full metric set.

    method:
        'MHwG_source' : source calibration (mode="source", no prior).
        'HBTL'        : transfer learning with informative prior (mode="target").
                        `prior_type` selects "gauss" (HBTL-Gauss) or "gmm" (HBTL);
                        `params_prior` is the DataFrame of source samples ("gauss")
                        or the dict {"gmm_info": fit_prior_gmm(...)} ("gmm").
        'MHwG'        : target, flat prior, generic initialization.
        'MHwG_init'   : target, flat prior, source-based initialization.

    For every TARGET method the result CSV now contains the four metrics
    (MAE, RMSE, MAPE, R2) on train / val / test plus `val_loss`
    (relative MSE on the validation fold), via `metrics_row`.
    """
    os.makedirs(fold_dir, exist_ok=True)
    warnings.filterwarnings("ignore")

    # ----------------------------------------------------------------- SOURCE
    if method == "MHwG_source":
        nte = False
        params_mcmc = params_init.copy()
        # sigma controls the likelihood covariance Cov = diag(sigma * y_i)
        params_mcmc.loc["sigma"] = {"param init": 0.001, "param min": 0, "param max": 3}
        params_mcmc["description"] = params_mcmc.index

        mcmc = MCMC(df_train, df_train[target_column], params=params_mcmc,
                    f_model=f_model, f_hard=f_hard, f_var=f_var, f_likelyhood=f_likelyhood,
                    mode="source", savefolder=fold_dir)
        mcmc.reset()

        sys.stdout = open(os.devnull, "w")
        mcmc.run(adjust_par_step=100, log_file="mcmc_source.log", quiet=True,
                 save_state=True, iteration=iteration)
        sys.stdout = sys.__stdout__
        mcmc.save_state()

        # keep only the chain, under a stable name, and clean the working files
        name = "param_estim_MCMC_source_" + str(iteration) + "it.csv"
        data = pd.read_csv(fold_dir + "/param_estim_MCMC.csv", index_col=0)
        for file in os.listdir(fold_dir):
            if any(file.endswith(ext) for ext in (".csv", ".pickle", ".log")):
                os.remove(os.path.join(fold_dir, file))
        data.to_csv(fold_dir + "/" + name)
        return

    # ----------------------------------------------------------------- TARGET
    nte = True
    params_mcmc_target = params_init.copy()

    # sigma_t : HBTL / MHwG_init start it from the source estimate; MHwG from a default.
    if method in ("HBTL", "MHwG_init"):
        params_mcmc_target.loc["sigma"] = {"param init": sigma_value, "param min": 0, "param max": 3}
    elif method == "MHwG":
        params_mcmc_target.loc["sigma"] = {"param init": 0.001, "param min": 0, "param max": 3}
    else:
        raise ValueError(f"Unknown method '{method}'")
    params_mcmc_target["description"] = params_mcmc_target.index

    # build the sampler
    if method == "HBTL":
        if g is None or params_prior is None:
            raise ValueError("HBTL requires both 'g' and 'params_prior'")
        if prior_type == "gmm":
            # params_prior is the dict {"gmm_info": fit_prior_gmm(...)}
            gmm_info = params_prior["gmm_info"] if isinstance(params_prior, dict) else params_prior
            mcmc = MCMC(df_train, df_train[target_column], params=params_mcmc_target,
                        f_model=f_model, f_hard=f_hard, f_var=f_var, f_likelyhood=f_likelyhood,
                        mode="target", prior_type="gmm", prior_gmm_info=gmm_info, g=g,
                        savefolder=fold_dir)
        else:  # "gauss": params_prior is the DataFrame of source samples
            mcmc = MCMC(df_train, df_train[target_column], params=params_mcmc_target,
                        f_model=f_model, f_hard=f_hard, f_var=f_var, f_likelyhood=f_likelyhood,
                        mode="target", prior_type="gauss", params_prior=params_prior, g=g,
                        savefolder=fold_dir)
    else:  # MHwG / MHwG_init -> target with a flat prior
        mcmc = MCMC(df_train, df_train[target_column], params=params_mcmc_target,
                    f_model=f_model, f_hard=f_hard, f_var=f_var, f_likelyhood=f_likelyhood,
                    mode="target", savefolder=fold_dir)
        # a flat prior is equivalent to source-mode acceptance; keep mode="target"
        # only to also report prior/posterior columns consistently.
        mcmc.params_prior = None
        mcmc.prior_gmm_info = None

    mcmc.reset()
    sys.stdout = open(os.devnull, "w")
    mcmc.run(adjust_par_step=100, log_file="mcmc_target.log", quiet=True,
             save_state=True, iteration=iteration)
    sys.stdout = sys.__stdout__
    mcmc.save_state()

    # save the chain and clean the working files
    data = pd.read_csv(fold_dir + "/param_estim_MCMC.csv", index_col=0)
    params_subdir = os.path.join(fold_dir)
    os.makedirs(params_subdir, exist_ok=True)
    data.to_csv(os.path.join(params_subdir, f"param_estim_MCMC_target_{iteration}it.csv"), index=False)
    for file in os.listdir(fold_dir):
        fp = os.path.join(fold_dir, file)
        if os.path.isfile(fp) and any(file.endswith(ext) for ext in (".pickle", ".log", ".csv")):
            os.remove(fp)

    # posterior-mean estimate from the last 1000 iterations (drop the sigma column, idx 12)
    data_infer = data.iloc[19000:, :].drop(data.columns[12], axis=1)
    params_estim = list(data_infer.mean())
    params_target_estim = params_transform(params_estim, nte, bounds=bounds)

    # predictions on the three splits
    y_train, y_val, y_test = df_train[target_column], df_val[target_column], df_test[target_column]
    yhat_train = output_data(df_train, params_target_estim, nte=True, N=True)
    yhat_val = output_data(df_val, params_target_estim, nte=True, N=True)
    yhat_test = output_data(df_test, params_target_estim, nte=True, N=True)

    # full metric row (4 metrics x 3 splits + val_loss)
    row = metrics_row(y_train, yhat_train, y_val, yhat_val, y_test, yhat_test)

    if method == "HBTL":
        base_cols = [index_name, "train_size", "g", "fold"]
        base_vals = [base_index, train_size, g, fold_idx]
    else:
        base_cols = [index_name, "train_size", "fold"]
        base_vals = [base_index, train_size, fold_idx]

    frame_results = pd.DataFrame(columns=base_cols + METRIC_COLUMNS)
    frame_results.loc[0] = base_vals + [row[c] for c in METRIC_COLUMNS]
    frame_results.to_csv(fold_dir + "/frame_results.csv", index=False, header=True)


def run_lbfgsb_method(method, fold_dir, base_index, train_size, fold_idx,
                      df_train, df_val, df_test, params_init, bounds, loss_function=None,
                      target_column="N_simul", index_name="base_index"):
    """
    L-BFGS-B baselines, now writing the full metric set (4 metrics x train/val/test + val_loss).

    method:
        'LBFGSB'      : loop over many random initializations (one row each).
        'LBFGSB_init' : single optimization from the source-based initialization.
    """
    os.makedirs(fold_dir, exist_ok=True)
    warnings.filterwarnings("ignore")
    if loss_function is None:                     # default: the utils loss (relative MSE)
        loss_function = _utils_loss_function

    y_train, y_val, y_test = df_train[target_column], df_val[target_column], df_test[target_column]

    def _row_for(params_lbfgsb):
        yhat_train = output_data(df_train, params_lbfgsb, nte=True, N=True)
        yhat_val = output_data(df_val, params_lbfgsb, nte=True, N=True)
        yhat_test = output_data(df_test, params_lbfgsb, nte=True, N=True)
        return metrics_row(y_train, yhat_train, y_val, yhat_val, y_test, yhat_test)

    if method == "LBFGSB":
        cols = ["param_index", index_name, "train_size", "fold"] + METRIC_COLUMNS
        frame_results = pd.DataFrame(columns=cols)
        for i in range(len(params_init)):
            result = minimize(loss_function, x0=params_init[i],
                              args=(df_train, bounds, target_column),
                              method="L-BFGS-B", bounds=bounds)
            print(f"Optimization {i+1} finished. Success: {result.success}")
            params_lbfgsb = params_transform(result.x, nte=True, bounds=bounds)
            row = _row_for(params_lbfgsb)
            frame_results.loc[i] = [i, base_index, train_size, fold_idx] + [row[c] for c in METRIC_COLUMNS]
        frame_results.to_csv(fold_dir + "/frame_results.csv", index=False, header=True)

    elif method == "LBFGSB_init":
        cols = [index_name, "train_size", "fold"] + METRIC_COLUMNS
        frame_results = pd.DataFrame(columns=cols)
        result = minimize(loss_function, x0=params_init,
                          args=(df_train, bounds, target_column),
                          method="L-BFGS-B", bounds=bounds)
        print(f"Optimization finished. Success: {result.success}")
        params_lbfgsb = params_transform(result.x, nte=True, bounds=bounds)
        row = _row_for(params_lbfgsb)
        frame_results.loc[0] = [base_index, train_size, fold_idx] + [row[c] for c in METRIC_COLUMNS]
        frame_results.to_csv(fold_dir + "/frame_results.csv", index=False, header=True)

    else:
        raise ValueError(f"Unknown L-BFGS-B method '{method}'")


# ============================================================================ #
#  SECTION 8 — Backward-compatibility shims.
#  Old notebooks referencing MCMC_Source / MCMC_Target / run_mcmc_source /
#  run_mcmc_target still work: they now map onto the single MCMC class.
# ============================================================================ #
def MCMC_Source(X, Y, params, f_model, f_var, f_likelyhood, f_hard, **kw):
    """Deprecated: use MCMC(..., mode='source'). Kept so old code keeps running."""
    kw.pop("mode", None)
    return MCMC(X, Y, params, f_model, f_var, f_likelyhood, f_hard, mode="source", **kw)


def MCMC_Target(X, Y, params, f_model, f_var, f_likelyhood, f_hard,
                params_prior=None, prior_gmm_info=None, g=None, **kw):
    """
    Deprecated: use MCMC(..., mode='target'). Infers prior_type from which prior
    object is supplied (prior_gmm_info -> 'gmm', params_prior -> 'gauss').
    """
    kw.pop("mode", None)
    prior_type = "gmm" if prior_gmm_info is not None else "gauss"
    return MCMC(X, Y, params, f_model, f_var, f_likelyhood, f_hard, mode="target",
                prior_type=prior_type, params_prior=params_prior,
                prior_gmm_info=prior_gmm_info, g=g, **kw)