"""
helper.py
=========
Shared code for the replication scripts of "Adaptive Estimation of Aggregated
Values of Conditional Linear Programs" (Khandamiryan and Semenova).  Every
table script imports this module and calls its functions; no estimation code
lives in the table scripts.

Contents
--------
  1. Paths and constants      data/output folders, covariate lists, seeds
  2. Run logging              start_log(): copy console output to a .log file
  3. Data preparation         Jobs First woman-quarter panel (Kline and Tartari
                              2016 sample), propensity-score weights
  4. Covariates               core (28) and expanded (255) design matrices
  5. Coarse design            5x9 flow matrix, signals, dual-vertex enumeration
  6. Granular designs         state definitions, the coarse design and the
                              eight granular specifications; A matrix and
                              signals for any specification
  7. First stage              cross-fitted OLS and LASSO, fold assignments
  8. Welfare schedule         AFDC / Jobs First transfer rules, the monetary
                              weight of every transition, monetary directions
  9. Completed programs       capacity rows, projection onto the feasible
                              cone, pooled program, multiplier bootstrap
 10. Coarse estimators        flow-only program (Table 1) and completed
                              program (Tables 2 and B.2)
 11. Granular estimator       batched dual simplex, targets
 12. Application              JobsFirst: the sample and everything derived
                              from it once; cells of one fold assignment
 13. Fold assignments         parallel runner, median over assignments
 14. Uniform bands            Table B.5
 15. LaTeX                    number formats and the common table frame

Notation follows the paper.  A is the (states x transitions) coefficient
matrix, B_i is the weighted vector of observed-state indicators with
E[B | X] = b0(X) = A beta0(X), and for a direction q the support function is
sigma(q) = E[ min_{nu : A'nu >= q} nu' b0(X) ].  The estimate averages
nu_hat(X_i)' B_i, where nu_hat(X_i) solves the dual program at the first-stage
fit of b0(X_i) (projected onto the feasible cone in the completed programs).

Data
----
The scripts read two files produced by the Stata code of Kline and Tartari
(2016) (DerivedData folder of their replication package):
    JF.dta, PolicyRules.dta
Put them in the folder data/ next to this file, or set CLP_DATA_DIR.  The
files are not distributed with this package; see README.md.
"""

import contextlib
import io
import multiprocessing
import re
import hashlib
import os
import sys
import time
import atexit
import platform
import warnings
from pathlib import Path
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, FrozenSet, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linprog, nnls
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits



# =============================================================================
# 1. PATHS AND CONSTANTS
# =============================================================================
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("CLP_DATA_DIR", os.path.join(REPO_DIR, "data"))
SMOKE = os.environ.get("CLP_SMOKE", "0") == "1"
OUTPUT_ROOT = os.environ.get(
    "CLP_OUTPUT_DIR", os.path.join(REPO_DIR, "output_smoke" if SMOKE else "output")
)

JF_DTA_PATH = os.path.join(DATA_DIR, "JF.dta")
POLICY_RULES_PATH = os.path.join(DATA_DIR, "PolicyRules.dta")

K_FOLDS = 5          # cross-fitting folds
RANDOM_SEED = 42     # multiplier draws
N_DRAWS = 200        # multiplier draws behind every confidence interval of Tables 1-4, B.2-B.4
FOLD_SEEDS = tuple(range(51))   # fold assignments behind every cross-fitted cell
Z975 = 1.959963984540054        # 97.5th percentile of the standard normal distribution

# Propensity-score covariates: the $pscorevars list of Kline and Tartari's
# AllGlobal.do, in their order.
PSCORE_VARS = (
    ["ernpq8"]
    + [f"ernpq{q}" for q in range(6, 0, -1)]
    + [f"adcpq{q}" for q in range(7, 0, -1)]
    + [f"fstpq{q}" for q in range(7, 0, -1)]
    + [f"anyernpq{q}" for q in range(1, 7)]
    + ["anyernpq8"]
    + [f"anyadcpq{q}" for q in range(1, 8)]
    + [f"anyfstpq{q}" for q in range(1, 8)]
    + ["yremp", "prevafdc", "white", "black", "hisp",
       "marnvr", "marapt", "agelt25", "age2534",
       "nohsged", "hsged", "kidctgt2", "applcant",
       "misshs", "misskidctgt2", "missmar",
       "ernpq7", "anyernpq7"]
)

# Core covariate set (28 variables).
COV_VARS = [
    "age2534", "black", "hisp", "white",
    "marnvr", "marapt", "hsged", "nohsged", "yngchtru", "kidcount",
    "ernpq1", "ernpq2", "ernpq3", "ernpq4",
    "ernpq5", "ernpq6", "ernpq7", "ernpq8",
    "adcpq1", "adcpq2", "adcpq3", "adcpq4",
    "adcpq5", "adcpq6", "adcpq7", "adcpq8",
    "applcant", "yremp",
]

# Sample definition: outcome quarters 1-7, FPL of the next-larger family size
# (Kline and Tartari's whichFPL = "nextsizeup").
JF_CONFIG = dict(
    first_quarter=1,
    last_quarter=7,
    which_fpl="nextsizeup",
    covariate_vars=COV_VARS,
)


def shown_path(path):
    """Path as printed in logs: relative to the package folder when it lies inside it."""
    rel = os.path.relpath(str(path), REPO_DIR)
    return str(path) if rel.startswith("..") else rel


def output_dir(name: str) -> str:
    """Return (and create) the output folder ``OUTPUT_ROOT/name``."""
    path = os.path.join(OUTPUT_ROOT, name)
    os.makedirs(path, exist_ok=True)
    return path


# =============================================================================
# 2. RUN LOGGING
# =============================================================================
class _Tee:
    """File-like object that writes to several streams at once."""

    def __init__(self, primary, *others):
        self._primary = primary
        self._streams = (primary,) + others

    def write(self, text):
        for s in self._streams:
            s.write(text)
        return len(text)

    def flush(self):
        for s in self._streams:
            s.flush()

    def __getattr__(self, name):
        return getattr(self._primary, name)


def start_log(script_path: str, out_dir: str) -> str:
    """Copy everything printed to stdout/stderr into ``<out_dir>/<script>.log``.

    The log opens with the script name, start time, command line, data folder
    and package versions, and closes with the end time and total runtime.
    Returns the log-file path.
    """
    import scipy
    import sklearn
    import statsmodels

    stem = os.path.splitext(os.path.basename(script_path))[0]
    log_path = os.path.join(out_dir, f"{stem}.log")
    fh = open(log_path, "w", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.__stdout__, fh)
    sys.stderr = _Tee(sys.__stderr__, fh)

    t0 = time.time()
    print("#" * 79)
    print(f"# Script     : {os.path.basename(script_path)}")
    print(f"# Started    : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"# Command    : {' '.join(sys.argv)}")
    print(f"# Data dir   : {shown_path(DATA_DIR)}")
    print(f"# Output dir : {shown_path(out_dir)}")
    print(f"# Python {platform.python_version()} | numpy {np.__version__} | "
          f"pandas {pd.__version__} | scipy {scipy.__version__} | "
          f"scikit-learn {sklearn.__version__} | "
          f"statsmodels {statsmodels.__version__}")
    print("#" * 79)

    def _close():
        print("#" * 79)
        print(f"# Finished   : {time.strftime('%Y-%m-%d %H:%M:%S')}  "
              f"(runtime {(time.time() - t0) / 60:.1f} min)")
        print("#" * 79)
        sys.stdout.flush()
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        fh.close()

    atexit.register(_close)
    return log_path


# =============================================================================
# 3. DATA PREPARATION
# =============================================================================
def fit_pscore_logit(e_vals, X_mat, seed=RANDOM_SEED):
    """Person-level propensity-score logit; returns IPW weights.

    Replicates Kline and Tartari's ``logit e $pscorevars, asis``: Newton-Raphson
    from zero starting values (statsmodels), with zero-variance columns
    dropped.  Returns pscorewt = e/pscore + (1-e)/(1-pscore) per person.
    """
    col_mask = X_mat.std(axis=0) > 1e-10
    X_use = X_mat[:, col_mask]
    try:
        import statsmodels.api as sm
        X_sm = sm.add_constant(X_use, has_constant="add")
        model = sm.Logit(e_vals.astype(float), X_sm.astype(float))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = model.fit(method="newton", maxiter=200, tol=1e-8,
                               disp=False, warn_convergence=False,
                               start_params=np.zeros(X_sm.shape[1]))
        pscore = np.clip(result.predict(X_sm), 1e-6, 1 - 1e-6)
    except Exception as ex:
        print(f"  WARNING: statsmodels logit failed ({ex}); using sklearn "
              f"L-BFGS instead. Results may differ from the paper.")
        lr = LogisticRegression(penalty="l2", C=1e6, solver="lbfgs",
                                max_iter=3000, random_state=seed, tol=1e-6)
        lr.fit(X_use, e_vals)
        pscore = np.clip(lr.predict_proba(X_use)[:, 1], 1e-6, 1 - 1e-6)
    return e_vals / pscore + (1 - e_vals) / (1 - pscore)


# Earnings sub-bins as fractions of the quarterly FPL threshold Cbin:
#   0 : earnq == 0
#   1..5 : (0, .2], (.2, .4], (.4, .6], (.6, .8], (.8, 1.0]   below FPL
#   6..8 : (1.0, 1.2], (1.2, 1.4], > 1.4                      above FPL
EBIN_THRESHOLDS = [0.0, 0.20, 0.40, 0.60, 0.80, 1.00, 1.20, 1.40]

# Row index of each (ebin, partic) cell in the 13-row granular layout.
# b1p..b5p are the omitted reference states.
STATE_ROWS = {
    (0, 0): 0, (1, 0): 1, (2, 0): 2, (3, 0): 3, (4, 0): 4,
    (5, 0): 5, (6, 0): 6, (7, 0): 7, (8, 0): 8,
    (0, 1): 9, (6, 1): 10, (7, 1): 11, (8, 1): 12,
}


def prepare_jf_data_granular(cfg=None, jf_path=None, rules_path=None):
    """Build the Jobs First person-quarter panel.

    Ports Kline and Tartari's DistributionOverStates.do with nine earnings
    sub-bins instead of three:
      1. keep outcome quarters 1-7 with non-missing kidcount;
      2. assistance-unit size = kidcount + 1 (size 2 when kidcount = 0);
      3. merge PolicyRules.dta, Cbin = 3 x monthly FPL (next size up),
         rounded to $100;
      4. earnings bin ebin in 0..8 (see EBIN_THRESHOLDS);
      5. keep person-quarters that are always off (afdcon_nminq = 0) or
         always on (= 3) welfare within the quarter, partic = 0/1;
      6. keep the first month of each person-quarter;
      7. refit the propensity-score logit on the filtered person sample
         with the full $pscorevars list.

    Returns
    -------
    D          : (N,) int    treatment (1 = Jobs First, 0 = AFDC)
    ebin_arr   : (N,) int    earnings bin 0..8
    partic_arr : (N,) int    welfare participation 0/1
    state_row  : (N,) int    row in the 13-row granular layout (-1 = b1p..b5p)
    df_incl    : DataFrame   included person-quarters with raw columns
    person_id  : (N,)        person identifier
    pscorewt   : (N,) float  IPW weight from the refitted logit
    """
    cfg = cfg or JF_CONFIG
    jf_path = jf_path or JF_DTA_PATH
    rules_path = rules_path or POLICY_RULES_PATH
    fq, lq = cfg["first_quarter"], cfg["last_quarter"]

    print(f"\n[JF DATA]  Loading policy rules from {shown_path(rules_path)}")
    rules = pd.read_stata(rules_path)[["year", "size", "F3"]].copy()
    rules["year"] = rules["year"].astype(int)
    rules["size"] = rules["size"].astype(int)
    f3_map = {(r["year"], r["size"]): r["F3"] for _, r in rules.iterrows()}
    print(f"  Policy rules: {len(rules)} rows, years {rules['year'].min()}-"
          f"{rules['year'].max()}, sizes {rules['size'].min()}-{rules['size'].max()}")

    print(f"[JF DATA]  Loading {shown_path(jf_path)}")
    df = pd.read_stata(jf_path)
    print(f"  Loaded: {len(df):,} rows x {df.shape[1]} columns")

    df = df[(df["quarter"] >= fq) & (df["quarter"] <= lq)].copy()
    df = df[df["kidcount"].notna()].copy()
    print(f"  After filter Q{fq}-Q{lq} & kidcount not missing: {len(df):,} rows")

    df["size"] = np.nan
    mask_123 = df["kidcount"].isin([1, 2, 3])
    df.loc[mask_123, "size"] = df.loc[mask_123, "kidcount"] + 1
    df.loc[df["kidcount"] == 0, "size"] = 2
    df = df[df["size"].notna()].copy()
    df["size"] = df["size"].astype(int)

    if cfg["which_fpl"] == "nextsizeup":
        df["lookup_size"] = df["size"] + 1
    elif cfg["which_fpl"] == "twosizesup":
        df["lookup_size"] = df["size"] + 2
    else:
        df["lookup_size"] = df["size"]

    df["year_int"] = df["year"].astype(int)
    df["F3_nextsizeup"] = df.apply(
        lambda r: f3_map.get((r["year_int"], r["lookup_size"]), np.nan), axis=1)
    n_before = len(df)
    df = df[df["F3_nextsizeup"].notna()].copy()
    if n_before > len(df):
        print(f"  Dropped {n_before - len(df)} rows with no matching policy rule")
    print(f"  After merge with policy rules: {len(df):,} rows")

    df["Cbin"] = np.round(3.0 * df["F3_nextsizeup"] / 100.0) * 100.0

    df["ebin"] = np.nan
    df.loc[df["earnq"] == 0, "ebin"] = 0
    for k, (lo_frac, hi_frac) in enumerate(
            zip(EBIN_THRESHOLDS, EBIN_THRESHOLDS[1:]), start=1):
        lo = lo_frac * df["Cbin"]
        hi = hi_frac * df["Cbin"]
        mask = (df["earnq"] > lo) & (df["earnq"] <= hi) & df["earnq"].notna()
        df.loc[mask, "ebin"] = k
    mask_b8 = (df["earnq"] > 1.40 * df["Cbin"]) & df["earnq"].notna()
    df.loc[mask_b8, "ebin"] = 8

    anq = df["afdcon_nminq"]
    if anq.dtype.name == "category" or anq.dtype == object:
        anq_str = anq.astype(str).str.lower()
        is_always_off = anq_str.str.contains("always off|always_off") | (anq_str == "0")
        is_always_on = anq_str.str.contains("always on|always_on") | (anq_str == "3")
    else:
        is_always_off = (anq == 0)
        is_always_on = (anq == 3)
    df["included"] = (is_always_off | is_always_on).astype(int)
    df["partic"] = np.nan
    df.loc[is_always_on, "partic"] = 1.0
    df.loc[is_always_off, "partic"] = 0.0

    df = df.sort_values(["id", "year", "quarter", "month"])
    df["nn"] = df.groupby(["id", "quarter"]).cumcount() + 1
    df = df[df["nn"] == 1].copy()
    n_incl = df["included"].sum()
    n_excl = (df["included"] == 0).sum()
    print(f"  After keeping 1 month/quarter: {len(df):,} person-quarters")
    print(f"  Included (consistent welfare status): {n_incl:,}  "
          f"Excluded (mixed): {n_excl:,}  P(included) = {n_incl / len(df):.3f}")

    avail_psc = [v for v in PSCORE_VARS if v in df.columns]
    missing_psc = [v for v in PSCORE_VARS if v not in df.columns]
    if missing_psc:
        print(f"  [pscore] {len(missing_psc)} variables absent, skipped: "
              f"{missing_psc[:5]}{'...' if len(missing_psc) > 5 else ''}")
    person_df = df.drop_duplicates(subset=["id"]).copy()
    person_ids = person_df["id"].to_numpy()
    person_e = person_df["e"].to_numpy(dtype=int)
    person_X = person_df[avail_psc].fillna(0).to_numpy(dtype=float)
    print(f"  Fitting propensity-score logit on {len(person_ids):,} persons "
          f"({len(avail_psc)} variables)")
    pscorewt_person = fit_pscore_logit(person_e, person_X)
    df["pscorewt"] = df["id"].map(dict(zip(person_ids, pscorewt_person)))
    print(f"  pscorewt range: [{pscorewt_person.min():.4f}, "
          f"{pscorewt_person.max():.4f}]")

    df_incl = df[(df["included"] == 1) & df["ebin"].notna()].copy()
    df_incl["ebin"] = df_incl["ebin"].astype(int)
    df_incl["partic"] = df_incl["partic"].astype(int)
    df_incl["state_row"] = df_incl.apply(
        lambda r: STATE_ROWS.get((int(r["ebin"]), int(r["partic"])), -1), axis=1)

    print(f"\n  Final sample: {len(df_incl):,} person-quarters from "
          f"{df_incl['id'].nunique():,} persons")
    print(f"  Jobs First: {(df_incl['e'] == 1).sum():,} person-quarters   "
          f"AFDC: {(df_incl['e'] == 0).sum():,} person-quarters")
    print("  Person-quarters per granular state:")
    for (eb, pa), row_idx in sorted(STATE_ROWS.items()):
        n = int(((df_incl["ebin"] == eb) & (df_incl["partic"] == pa)).sum())
        print(f"    Row {row_idx:2d} ({_cell_label(eb, pa):4s}): {n:6,}")
    print(f"    Reference (b1p..b5p): {int((df_incl['state_row'] == -1).sum()):6,}")

    D = df_incl["e"].to_numpy(dtype=int)
    ebin_arr = df_incl["ebin"].to_numpy(dtype=int)
    partic_arr = df_incl["partic"].to_numpy(dtype=int)
    state_row = df_incl["state_row"].to_numpy(dtype=int)
    person_id = df_incl["id"].to_numpy()
    pscorewt = df_incl["pscorewt"].to_numpy(dtype=float)

    print("  IPW-weighted granular state shares:")
    for label, gmask in [("JF", D == 1), ("AFDC", D == 0)]:
        w = pscorewt[gmask]
        eb_g, pa_g = ebin_arr[gmask], partic_arr[gmask]
        w_sum = w.sum() if w.sum() > 0 else 1.0
        parts = []
        for (eb, pa) in sorted(STATE_ROWS):
            freq = float(np.sum(((eb_g == eb) & (pa_g == pa)) * w) / w_sum)
            if freq > 0.005:
                parts.append(f"{_cell_label(eb, pa)}={freq:.4f}")
        print(f"    {label:5s} (N={gmask.sum():,}):  " + "  ".join(parts))
    print()
    return D, ebin_arr, partic_arr, state_row, df_incl, person_id, pscorewt


def _cell_label(eb, pa):
    """Label of an (earnings bin, on assistance) cell, for example b6n or 0p."""
    return f"b{eb}{'p' if pa else 'n'}" if eb > 0 else f"0{'p' if pa else 'n'}"


def propensity_from_pscorewt(D, pscorewt):
    """Recover pi(X) = Pr(D = 1 | X) from the IPW weights.

    pscorewt equals 1/pi for treated and 1/(1 - pi) for controls; the result
    is clipped to [0.02, 0.98].
    """
    pi = np.where(D == 1, 1.0 / pscorewt, 1.0 - 1.0 / pscorewt)
    return np.clip(pi, 0.02, 0.98)



# =============================================================================
# 4. COVARIATES
# =============================================================================
def engineer_features_econ(df_incl, cov_vars=COV_VARS, verbose=True):
    """Extended covariate set: 28 base covariates plus 227 constructed terms.

    Added terms (unscaled; scaling happens inside each cross-fitting fold):
      squares   ernpq1..8, kidcount, yremp, and adcpq1..8
      T1a-T1d   earnings x earnings, AFDC x AFDC, earnings x AFDC (same and
                cross quarter)
      T1e-T1h   kidcount x earnings, kidcount x AFDC, yngchtru x earnings,
                applcant x earnings
      T2a-T2h   age2534 / hsged / nohsged x earnings, hsged / nohsged x AFDC,
                yremp x earnings, yremp x AFDC, kidcount x yngchtru

    Returns (X_base_raw, X_extra_raw, feature_names).
    """
    df = df_incl.reset_index(drop=True)
    avail = [v for v in cov_vars if v in df.columns]
    X_base_raw = df[avail].fillna(0).to_numpy(float)

    def _col(name):
        return (df[name].fillna(0).to_numpy(float) if name in df.columns
                else np.zeros(len(df)))

    ern_cols = [c for c in [f"ernpq{k}" for k in range(1, 9)] if c in df.columns]
    adc_cols = [c for c in [f"adcpq{k}" for k in range(1, 9)] if c in df.columns]
    n_q = len(ern_cols)
    ern = df[ern_cols].fillna(0).to_numpy(float)
    adc = df[adc_cols].fillna(0).to_numpy(float)

    kidcount, yngchtru = _col("kidcount"), _col("yngchtru")
    applcant, age2534 = _col("applcant"), _col("age2534")
    hsged, nohsged, yremp = _col("hsged"), _col("nohsged"), _col("yremp")

    blocks, names = [], []

    def _add(block_arr, block_names):
        blocks.append(block_arr)
        names.extend(block_names)

    # Squares of continuous variables
    _add(ern ** 2, [f"ernpq{k+1}^2" for k in range(n_q)])
    _add(kidcount[:, None] ** 2, ["kidcount^2"])
    _add(yremp[:, None] ** 2, ["yremp^2"])
    # The published full sample has all eight nonbinary AFDC amounts. Fix the
    # dictionary before splitting, even if a small subsample has a constant term.
    _add(adc ** 2, [f"adcpq{k+1}^2" for k in range(n_q)])

    # T1a-T1d
    pairs = list(combinations(range(n_q), 2))
    _add(np.column_stack([ern[:, k] * ern[:, l] for k, l in pairs]),
         [f"ernpq{k+1}xernpq{l+1}" for k, l in pairs])
    _add(np.column_stack([adc[:, k] * adc[:, l] for k, l in pairs]),
         [f"adcpq{k+1}xadcpq{l+1}" for k, l in pairs])
    _add(np.column_stack([ern[:, k] * adc[:, k] for k in range(n_q)]),
         [f"ernpq{k+1}xadcpq{k+1}" for k in range(n_q)])
    cross = [(k, l) for k in range(n_q) for l in range(n_q) if k != l]
    _add(np.column_stack([ern[:, k] * adc[:, l] for k, l in cross]),
         [f"ernpq{k+1}xadcpq{l+1}" for k, l in cross])

    # T1e-T1h and T2a-T2g: scalar covariate x earnings / AFDC history
    for scalar, sname, hist, hname in [
            (kidcount, "kidcount", ern, "ernpq"), (kidcount, "kidcount", adc, "adcpq"),
            (yngchtru, "yngchtru", ern, "ernpq"), (applcant, "applcant", ern, "ernpq"),
            (age2534, "age2534", ern, "ernpq"), (hsged, "hsged", ern, "ernpq"),
            (nohsged, "nohsged", ern, "ernpq"), (hsged, "hsged", adc, "adcpq"),
            (nohsged, "nohsged", adc, "adcpq"), (yremp, "yremp", ern, "ernpq"),
            (yremp, "yremp", adc, "adcpq")]:
        _add(hist * scalar[:, None], [f"{sname}x{hname}{k+1}" for k in range(n_q)])
    # T2h
    _add((kidcount * yngchtru)[:, None], ["kidcountxyngchtru"])

    X_extra_raw = np.column_stack(blocks)
    if verbose:
        print(f"    Extended covariates: {X_base_raw.shape[1]} base + "
              f"{X_extra_raw.shape[1]} constructed = "
              f"{X_base_raw.shape[1] + X_extra_raw.shape[1]}")
    return X_base_raw, X_extra_raw, avail + names


def build_X(feature_set, df_incl):
    """Covariate matrix for feature_set 'base' (28) or 'econ' (extended, 255)."""
    if feature_set == "base":
        cols = [v for v in COV_VARS if v in df_incl.columns]
        return df_incl[cols].fillna(0).to_numpy(float)
    if feature_set == "econ":
        X_b, X_e, _ = engineer_features_econ(df_incl, cov_vars=COV_VARS)
        return np.hstack([X_b, X_e]) if X_e.size else X_b
    raise ValueError(f"Unknown feature set: {feature_set!r}")


# =============================================================================
# 5. COARSE 5x9 DESIGN (vertex enumeration)
# =============================================================================
# Observable state codes; 1p (code 4) is the omitted reference state.
# Latent 0r shares cells with 0p, latent 2u with 2p.
S_0N, S_1N, S_2N, S_0P, S_1P, S_2P = 0, 1, 2, 3, 4, 5

# Columns of the coarse design.
BETA_LABELS = [
    "beta(0n,1r)", "beta(0r,0n)", "beta(2n,1r)", "beta(0r,2n)",
    "beta(0r,1r)", "beta(0r,1n)", "beta(1n,1r)", "beta(0r,2u)",
    "beta(2u,1r)",
]
PI_NAMES = [
    "pi(0n->1r)", "pi(0r->0n)", "pi(2n->1r)", "pi(0r->2n)", "pi(0r->1r)",
    "pi(0r->1n)", "pi(1n->1r)", "pi(0r->2u)", "pi(2u->1r)",
]
# Source state of each column, used to convert beta to pi = beta / P^A(src).
COL_SOURCE_STATE = [S_0N, S_0P, S_2N, S_0P, S_0P, S_0P, S_1N, S_0P, S_2P]

# Composite margins of Tables 1, 2 and B.2: (positions of q, source states of
# the denominator).
#   TUW    Not working -> Working       pi_{0,1+}   G1, G4, G5, G6, G8
#   TUWelf Off welfare -> On welfare    pi_{n,p}    G1, G3, G7
#   Exit 0r On welfare, not working ->
#          Off welfare                  pi_{0r,n}   G2, G4, G6
COMPOSITE_POSITIONS = {
    "TUW": (0, 3, 4, 5, 7),
    "TUWelf": (0, 2, 6),
    "Exit 0r": (1, 3, 5),
}
COMPOSITE_DENOM_STATES = {
    "TUW": (S_0N, S_0P),
    "TUWelf": (S_0N, S_1N, S_2N),
    "Exit 0r": (S_0P,),
}


def coarse_state_codes(ebin_arr, partic_arr):
    """Map the nine earnings bins to the coarse states 0n, 1n, 2n, 0p, 1p, 2p."""
    earn = np.where(ebin_arr == 0, 0, np.where(ebin_arr <= 5, 1, 2))
    return np.where(partic_arr == 0, earn, 3 + earn).astype(int)


def build_A_coarse():
    """Coarse 5x9 flow-balance matrix A.

    Rows are the observable AFDC-arm states {0n, 1n, 2n, 0p, 2p}; columns follow
    BETA_LABELS.  Equals build_A(SPECS['coarse']).
    """
    #               b0n1r b0r0n b2n1r b0r2n b0r1r b0r1n b1n1r b0r2u b2u1r
    return np.array([
        [-1,    1,    0,    0,    0,    0,    0,    0,    0],   # 0n
        [ 0,    0,    0,    0,    0,    1,   -1,    0,    0],   # 1n
        [ 0,    0,   -1,    1,    0,    0,    0,    0,    0],   # 2n
        [ 0,   -1,    0,   -1,   -1,   -1,    0,   -1,    0],   # 0p
        [ 0,    0,    0,    0,    0,    0,    0,    1,   -1],   # 2p
    ], dtype=float)


def compute_B_coarse(D, state_obs, pscorewt):
    """B[i, r] = (2 D_i - 1) pscorewt_i 1{state_i = r}, r in {0n,1n,2n,0p,2p}."""
    w = (2.0 * D - 1.0) * pscorewt
    B = np.zeros((len(D), 5))
    for j, s in enumerate([S_0N, S_1N, S_2N, S_0P, S_2P]):
        B[:, j] = (state_obs == s).astype(float) * w
    return B


def enumerate_dual_vertices(A, q):
    """All vertices of T_q = {nu : A'nu >= q}.

    For every set J of k = rows(A) columns, solve A[:, J]' nu = q[J] and keep the solution if it
    is dual feasible.  Vertices are returned in the lexicographic order of the column sets.
    """
    k, d = A.shape
    AT = A.T
    q = np.asarray(q, dtype=float)
    vertices, seen = [], set()
    for J in combinations(range(d), k):
        M = A[:, list(J)].T
        if abs(np.linalg.det(M)) < 1e-10:
            continue
        try:
            nu = np.linalg.solve(M, q[list(J)])
        except np.linalg.LinAlgError:
            continue
        if np.all(AT @ nu >= q - 1e-8):
            key = tuple(np.round(nu, 8))
            if key not in seen:
                seen.add(key)
                vertices.append(nu)
    return np.asarray(vertices)




# =============================================================================
# 6. GRANULAR DESIGNS
# =============================================================================
# Each state label maps to the set of (ebin, partic) cells it covers.
#   n  off welfare; r on welfare, truthful; u on welfare, underreporting;
#   p  on welfare irrespective of reporting (observable).
#   0r = 0p; 1r = 1p = b1r..b5r; 2u = 2p = b6u..b8u; bku = bkp.
#   low_b1*, low_b2*, low_b3* are the restricted sub-bins l1, l2, l3 of the
#   paper: (0, .2], (.2, .4] and (.4, 1.0] x FPL.
def _fc(*pairs):
    """Frozen set of (earnings bin, on assistance) cells."""
    return frozenset(pairs)


STATE_DEF: Dict[str, FrozenSet[Tuple[int, int]]] = {
    "0n": _fc((0, 0)),
    "b1n": _fc((1, 0)), "b2n": _fc((2, 0)), "b3n": _fc((3, 0)),
    "b4n": _fc((4, 0)), "b5n": _fc((5, 0)),
    "b6n": _fc((6, 0)), "b7n": _fc((7, 0)), "b8n": _fc((8, 0)),
    "0p": _fc((0, 1)), "0r": _fc((0, 1)),
    "b1r": _fc((1, 1)), "b2r": _fc((2, 1)), "b3r": _fc((3, 1)),
    "b4r": _fc((4, 1)), "b5r": _fc((5, 1)),
    "b6u": _fc((6, 1)), "b7u": _fc((7, 1)), "b8u": _fc((8, 1)),
    "b6p": _fc((6, 1)), "b7p": _fc((7, 1)), "b8p": _fc((8, 1)),
    "1n": _fc((1, 0), (2, 0), (3, 0), (4, 0), (5, 0)),
    "2n": _fc((6, 0), (7, 0), (8, 0)),
    "1r": _fc((1, 1), (2, 1), (3, 1), (4, 1), (5, 1)),
    "1p": _fc((1, 1), (2, 1), (3, 1), (4, 1), (5, 1)),
    "2u": _fc((6, 1), (7, 1), (8, 1)),
    "2p": _fc((6, 1), (7, 1), (8, 1)),
    "low_b1n": _fc((1, 0)), "low_b2n": _fc((2, 0)),
    "low_b3n": _fc((3, 0), (4, 0), (5, 0)),
    "low_b1r": _fc((1, 1)), "low_b2r": _fc((2, 1)),
    "low_b3r": _fc((3, 1), (4, 1), (5, 1)),
    "low_b1p": _fc((1, 1)), "low_b2p": _fc((2, 1)),
}

# Additional flow-attribution equalities maintained in Specification 2.
# These assign the complete net change in each of the two low bins to its
# dedicated 2n inflow. Absence of low-bin underreporting alone does not
# imply this attribution. Capacities are added to these flow restrictions.
SUBBIN_CONSTRAINT_ROWS = {"low_b1p", "low_b2p"}


def is_not_working(s):
    """True if every cell of state s has zero earnings."""
    return all(eb == 0 for (eb, _) in STATE_DEF[s])


def is_working(s):
    """True if every cell of state s has positive earnings."""
    return all(eb >= 1 for (eb, _) in STATE_DEF[s])


def is_off_welfare(s):
    """True if every cell of state s is off assistance."""
    return all(pa == 0 for (_, pa) in STATE_DEF[s])


def is_on_welfare(s):
    """True if every cell of state s is on assistance."""
    return all(pa == 1 for (_, pa) in STATE_DEF[s])


def is_subset_of(s_label, target_label):
    """True if the cells of state s_label lie inside those of target_label."""
    return STATE_DEF[s_label] <= STATE_DEF[target_label]


def _g1_dest_split():   # G1: 0n -> b1r..b5r
    return [("0n", f"b{j}r") for j in range(1, 6)]


def _g5_dest_split():   # G5: 0r -> b1r..b5r
    return [("0r", f"b{j}r") for j in range(1, 6)]


def _g3_full_split():   # G3: b6n..b8n -> b1r..b5r
    return [(f"b{k}n", f"b{i}r") for k in range(6, 9) for i in range(1, 6)]


def _g4_src_split():    # G4: 0r -> b6n..b8n
    return [("0r", f"b{j}n") for j in range(6, 9)]


# Specification dictionaries.  'rows' are the observable states (rows of A),
# 'cols' the (source, destination) transitions (columns of A).  Keys and
# numbering follow Table B.3 of the paper; 'coarse' is the
# 5x9 design of Tables 1 and 2.  Column order is part of the specification.
SPECS = {
    "coarse": dict(
        name="Coarse design (5 x 9)",
        rows=["0n", "1n", "2n", "0p", "2p"],
        cols=[("0n", "1r"), ("0r", "0n"), ("2n", "1r"), ("0r", "2n"),
              ("0r", "1r"), ("0r", "1n"), ("1n", "1r"), ("0r", "2u"),
              ("2u", "1r")],
        expected_shape=(5, 9),
    ),
    "spec1": dict(
        name="Specification 1 (5 x 13): destination 1r of 1n->1r split "
             "into b1r-b5r",
        rows=["0n", "1n", "2n", "0p", "2p"],
        cols=([("0n", "1r"), ("0r", "0n"), ("2n", "1r"), ("0r", "2n"),
               ("0r", "1r"), ("0r", "1n")]
              + [("1n", f"b{i}r") for i in range(1, 6)]
              + [("0r", "2u"), ("2u", "1r")]),
        expected_shape=(5, 13),
    ),
    "spec2": dict(
        name="Specification 2 (7 x 11): the first two low-bin net changes "
             "are attributed to the dedicated 2n inflows",
        rows=["0n", "1n", "2n", "0p", "2p", "low_b1p", "low_b2p"],
        cols=([("0n", "1r"), ("0r", "0n"),
               ("2n", "low_b1r"), ("2n", "low_b2r"), ("2n", "low_b3r"),
               ("0r", "2n"), ("0r", "1r"), ("0r", "1n"), ("1n", "1r"),
               ("0r", "2u"), ("2u", "1r")]),
        expected_shape=(7, 11),
    ),
    "spec3": dict(
        name="Specification 3 (7 x 25): 2n->1r split by source b6n-b8n "
             "and destination b1r-b5r",
        rows=["0n", "1n", "b6n", "b7n", "b8n", "0p", "2p"],
        cols=([("0n", "1r"), ("0r", "0n")]
              + _g3_full_split() + _g4_src_split()
              + [("0r", "1r"), ("0r", "1n"), ("1n", "1r"),
                 ("0r", "2u"), ("2u", "1r")]),
        expected_shape=(7, 25),
    ),
    "spec4": dict(
        name="Specification 4 (9 x 25): 2n split into b6n-b8n, 1n into "
             "l1n-l3n",
        rows=["0n", "low_b1n", "low_b2n", "low_b3n",
              "b6n", "b7n", "b8n", "0p", "2p"],
        cols=(_g1_dest_split() + [("0r", "0n")]
              + [(f"b{j}n", "1r") for j in range(6, 9)]
              + _g4_src_split() + _g5_dest_split()
              + [("0r", "low_b1n"), ("0r", "low_b2n"), ("0r", "low_b3n")]
              + [("low_b1n", "1r"), ("low_b2n", "1r"), ("low_b3n", "1r")]
              + [("0r", "2u"), ("2u", "1r")]),
        expected_shape=(9, 25),
    ),
    "spec5": dict(
        name="Specification 5 (11 x 29): 2n split into b6n-b8n, 1n into "
             "b1n-b5n",
        rows=["0n", "b1n", "b2n", "b3n", "b4n", "b5n",
              "b6n", "b7n", "b8n", "0p", "2p"],
        cols=(_g1_dest_split() + [("0r", "0n")]
              + [(f"b{j}n", "1r") for j in range(6, 9)]
              + _g4_src_split() + _g5_dest_split()
              + [("0r", f"b{j}n") for j in range(1, 6)]
              + [(f"b{j}n", "1r") for j in range(1, 6)]
              + [("0r", "2u"), ("2u", "1r")]),
        expected_shape=(11, 29),
    ),
    "spec6": dict(
        name="Specification 6 (11 x 29): 1n split into l1n-l3n, 2n into "
             "b6n-b8n, 2u into b6u-b8u",
        rows=["0n", "low_b1n", "low_b2n", "low_b3n",
              "b6n", "b7n", "b8n", "0p", "b6p", "b7p", "b8p"],
        cols=(_g1_dest_split() + [("0r", "0n")]
              + [(f"b{j}n", "1r") for j in range(6, 9)]
              + _g4_src_split() + _g5_dest_split()
              + [("0r", "low_b1n"), ("0r", "low_b2n"), ("0r", "low_b3n")]
              + [("low_b1n", "1r"), ("low_b2n", "1r"), ("low_b3n", "1r")]
              + [("0r", f"b{j}u") for j in range(6, 9)]
              + [(f"b{j}u", "1r") for j in range(6, 9)]),
        expected_shape=(11, 29),
    ),
    "spec7": dict(
        name="Specification 7 (11 x 53): 1n and 2n split into b1n-b8n, "
             "destination 1r split into b1r-b5r",
        rows=["0n", "b1n", "b2n", "b3n", "b4n", "b5n",
              "b6n", "b7n", "b8n", "0p", "2p"],
        cols=([("0n", "1r"), ("0r", "0n")]
              + _g3_full_split() + _g4_src_split()
              + [("0r", "1r")]
              + [("0r", f"b{j}n") for j in range(1, 6)]
              + [(f"b{j}n", f"b{i}r") for j in range(1, 6) for i in range(1, 6)]
              + [("0r", "2u"), ("2u", "1r")]),
        expected_shape=(11, 53),
    ),
    "spec8": dict(
        name="Specification 8 (13 x 33): 1n and 2n split into b1n-b8n "
             "(Table 3)",
        rows=["0n", "b1n", "b2n", "b3n", "b4n", "b5n",
              "b6n", "b7n", "b8n", "0p", "b6p", "b7p", "b8p"],
        cols=(_g1_dest_split() + [("0r", "0n")]
              + [(f"b{j}n", "1r") for j in range(6, 9)]
              + _g4_src_split() + _g5_dest_split()
              + [("0r", f"b{j}n") for j in range(1, 6)]
              + [(f"b{j}n", "1r") for j in range(1, 6)]
              + [("0r", f"b{j}u") for j in range(6, 9)]
              + [(f"b{j}u", "1r") for j in range(6, 9)]),
        expected_shape=(13, 33),
    ),
}


def build_A(spec) -> np.ndarray:
    """Coefficient matrix A for a specification (cell-overlap rule).

    For row r and column (src, dst): +1 if dst's cells overlap r's cells and
    src's do not (inflow), -1 if src's overlap and dst's do not (outflow),
    0 otherwise.  Rows in SUBBIN_CONSTRAINT_ROWS use exact cell equality.
    """
    rows, cols = spec["rows"], spec["cols"]
    A = np.zeros((len(rows), len(cols)), dtype=float)
    for r_idx, r_label in enumerate(rows):
        r_cells = STATE_DEF[r_label]
        is_subbin = r_label in SUBBIN_CONSTRAINT_ROWS
        for c_idx, (src, dst) in enumerate(cols):
            src_cells, dst_cells = STATE_DEF[src], STATE_DEF[dst]
            if is_subbin:
                src_in = (src_cells == r_cells)
                dst_in = (dst_cells == r_cells)
            else:
                src_in = bool(src_cells & r_cells)
                dst_in = bool(dst_cells & r_cells)
            if dst_in and not src_in:
                A[r_idx, c_idx] = +1.0
            elif src_in and not dst_in:
                A[r_idx, c_idx] = -1.0
    return A



def compute_B(spec, D, ebin_arr, partic_arr, pscorewt) -> np.ndarray:
    """B[i, r] = 1{S_i in cells of row r} (2 D_i - 1) pscorewt_i."""
    rows = spec["rows"]
    N = len(D)
    w = (2.0 * D - 1.0) * pscorewt
    B = np.zeros((N, len(rows)), dtype=float)
    for r_idx, r_label in enumerate(rows):
        mask = np.zeros(N, dtype=bool)
        for (eb, pa) in STATE_DEF[r_label]:
            mask |= (ebin_arr == eb) & (partic_arr == pa)
        B[:, r_idx] = mask.astype(float) * w
    return B


def coarse_flow_cols(spec, src_target, dest_target="1r"):
    """Columns whose source lies in src_target and destination in dest_target."""
    return [j for j, (s, d) in enumerate(spec["cols"])
            if is_subset_of(s, src_target) and is_subset_of(d, dest_target)]


def source_subbin_cols(spec, src_target, dest_target="1r"):
    """{source sub-bin: [columns]} within the flow src_target -> dest_target."""
    out = {}
    for j, (s, d) in enumerate(spec["cols"]):
        if is_subset_of(s, src_target) and is_subset_of(d, dest_target):
            out.setdefault(s, []).append(j)
    return out


def dest_subbin_cols(spec, src_target, dest_target="1r"):
    """{destination sub-bin: [columns]} within the flow src_target -> dest_target."""
    out = {}
    for j, (s, d) in enumerate(spec["cols"]):
        if is_subset_of(s, src_target) and is_subset_of(d, dest_target):
            out.setdefault(d, []).append(j)
    return out



# =============================================================================
# 7. FIRST STAGE
# =============================================================================
def _array_digest(values):
    """Stable content key for design, identifiers and observed signal columns."""
    a = np.asarray(values)
    data = (pd.util.hash_array(a).tobytes() if a.dtype.hasobject
            else np.ascontiguousarray(a).view(np.uint8))
    key = hashlib.sha256(str((a.shape, a.dtype)).encode())
    key.update(data)
    return key.hexdigest()


def woman_folds(person_id, K=K_FOLDS, seed=RANDOM_SEED):
    """Random partition of the women into K folds of (nearly) equal size.

    The sorted woman identifiers are permuted with numpy's RandomState(seed), whose stream is
    frozen across numpy versions and platforms, and dealt round-robin into K folds, so the
    assignment depends only on the set of identifiers, K and the seed.  Returns
    (train_index, test_index) pairs of woman-quarters, like scikit-learn splitters.
    """
    person_id = np.asarray(person_id)
    ids = np.unique(person_id)
    if ids.size < K:
        raise ValueError(f"Cross-fitting needs at least {K} different women.")
    fold_of_woman = np.empty(ids.size, dtype=int)
    fold_of_woman[np.random.RandomState(seed).permutation(ids.size)] = np.arange(ids.size) % K
    fold = fold_of_woman[np.searchsorted(ids, person_id)]
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(K)]


def _outer_predict(X_train, Y_train, X_test, method, seed):
    """Fit every column of Y_train on X_train (LASSO or OLS on standardized covariates) and
    predict at X_test."""
    if method == "LASSO":
        # Covariates are standardized on the training folds.  The penalty is chosen by LassoCV
        # with five consecutive blocks of the training rows as validation folds.
        scaler = StandardScaler()
        x = scaler.fit_transform(X_train)
        v = scaler.transform(X_test)
        columns = []
        for y in Y_train.T:
            if y.std() < 1e-10:
                columns.append(np.full(len(v), y.mean()))
                continue
            learner = LassoCV(alphas=np.logspace(-4, 1, 30), cv=5, eps=1e-4,
                              max_iter=4000, random_state=seed, n_jobs=1)
            columns.append(learner.fit(x, y).predict(v))
        return np.column_stack(columns)
    scaler = StandardScaler().fit(X_train)
    x = np.asfortranarray(scaler.transform(X_train))
    v = scaler.transform(X_test)
    # Per-response fitting preserves the coarse selector's tie convention.
    return np.column_stack([LinearRegression(n_jobs=1).fit(x, y).predict(v)
                            if y.std() >= 1e-10 else np.full(len(v), y.mean())
                            for y in Y_train.T])


LAST_FIT_WARNINGS = 0     # convergence warnings of the most recent estimate_b0 call


def estimate_b0(B_obs, X_raw, person_id, estimator, mode="groupkfold",
                K=K_FOLDS, fold_seed=RANDOM_SEED, verbose=True):
    """Out-of-fold predictions of every signal (column of B_obs), one regression per column.

    mode 'groupkfold' holds out whole women (woman_folds with seed `fold_seed`); mode 'kfold'
    holds out woman-quarters (scikit-learn KFold, shuffled with `fold_seed`), so that quarters
    of one woman fall in both training and held-out folds.  estimator is 'LASSO' or 'OLS'.
    Identical columns are fitted once.  The propensity weights entering the signals are taken
    as given.
    The number of scikit-learn convergence warnings of the call is left in LAST_FIT_WARNINGS.
    """
    split = mode.lower()
    if split == "cv":
        split = "groupkfold"
    if split not in ("groupkfold", "kfold"):
        raise ValueError(f"Unknown splitting scheme: {mode!r}")
    method = estimator.upper()
    if method not in ("OLS", "LASSO"):
        raise ValueError(f"Unknown estimator {estimator!r}.")
    X = np.asarray(X_raw, dtype=float)
    Y = np.asarray(B_obs, dtype=float)
    ids = np.asarray(person_id)
    if X.ndim != 2 or Y.ndim != 2 or len(X) != len(Y) or len(ids) != len(Y):
        raise ValueError("X, the signal matrix and person IDs must have matching rows.")
    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise ValueError("First-stage data contain nonfinite values.")
    keys = [_array_digest(y) for y in Y.T]
    first = {}
    for j, key in enumerate(keys):
        first.setdefault(key, j)
    columns = list(first.values())
    if verbose:
        print(f'  {method} {split} K={K}, fold seed {fold_seed}: {len(X):,} quarters, '
              f'{np.unique(ids).size:,} women, {X.shape[1]} covariates, {len(keys)} signals, '
              f'{len(columns)} distinct.')
    global LAST_FIT_WARNINGS
    result = np.empty_like(Y)
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        if split == "groupkfold":
            folds = woman_folds(ids, K, fold_seed)
        else:
            folds = KFold(n_splits=K, shuffle=True, random_state=fold_seed).split(X)
        for tr, te in folds:
            result[np.ix_(te, columns)] = _outer_predict(X[tr], Y[np.ix_(tr, columns)], X[te], method, RANDOM_SEED)
    # scikit-learn warns when coordinate descent stops at max_iter for a penalty on the grid
    LAST_FIT_WARNINGS = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    if verbose and LAST_FIT_WARNINGS:
        print(f'  {LAST_FIT_WARNINGS} LASSO path fits stopped at the iteration limit.')
    for j, key in enumerate(keys):
        if first[key] != j:
            result[:, j] = result[:, first[key]]
    return result



# =============================================================================
# 8. WELFARE SCHEDULE
# =============================================================================
# Maximum monthly grant by size of the assistance unit: the schedule of Kline and Tartari's
# PolicyRules.dta (variable b0_nhs, no housing subsidy), the same in every year of the sample.
# AFDC earnings disregard and benefit-reduction rate follow Kline and Tartari.
GRANT_BY_SIZE: Dict[int, float] = {2: 443.0, 3: 543.0, 4: 639.0, 5: 731.0}
AFDC_DELTA = 90.0
AFDC_TAU = 0.73


def get_latent_type(label: str) -> str:
    """Welfare participation/reporting class for a source or destination state."""
    if is_off_welfare(label):
        return "n"
    if all(eb >= 6 and pa == 1 for eb, pa in STATE_DEF[label]):
        return "u"
    return "r"


def compute_pool_mean(df_incl, D, ebin_arr, partic_arr, pscorewt, pool_cells, arm):
    """IPW-weighted mean of earnq / Cbin over pool_cells in arm 'c' (AFDC) or
    't' (Jobs First); NaN if the pool is empty."""
    ratio = (df_incl["earnq"].to_numpy(float)
             / np.maximum(df_incl["Cbin"].to_numpy(float), 1e-12))
    pool_mask = np.zeros(len(D), dtype=bool)
    for (eb, pa) in pool_cells:
        pool_mask |= (ebin_arr == eb) & (partic_arr == pa)
    mask = pool_mask & ((D == 0) if arm == "c" else (D == 1))
    if mask.sum() == 0:
        return float("nan")
    w = pscorewt[mask]
    if w.sum() < 1e-9:
        return float("nan")
    return float((ratio[mask] * w).sum() / w.sum())


def afdc_grant(e_monthly, g_bar, delta=AFDC_DELTA, tau=AFDC_TAU):
    """AFDC grant: max(0, G_bar - tau max(0, e - delta)), zero above the
    eligibility cutoff G_bar / tau + delta."""
    if e_monthly > g_bar / tau + delta:
        return 0.0
    return max(0.0, g_bar - max(0.0, (e_monthly - delta) * tau))


def transfer(latent_type, regime, earnings_monthly, g_bar):
    """Monthly transfer of a latent type under 'AFDC' or 'JF'.

    Off welfare: 0.  Jobs First: G_bar for every on-welfare type (reported
    earnings at or below the FPL).  AFDC: G_bar for underreporters and zero
    earners, the phased-out grant otherwise.
    """
    if latent_type == "n":
        return 0.0
    if regime == "JF":
        return g_bar
    if regime == "AFDC":
        if latent_type == "u" or earnings_monthly <= 0:
            return g_bar
        return afdc_grant(earnings_monthly, g_bar)
    raise ValueError(f"Unknown regime: {regime}")


def compute_delta_table(spec, df_incl, D, ebin_arr, partic_arr, pscorewt,
                        fpl_monthly, g_bar, verbose=True):
    """Welfare change Delta_m (dollars per month) for each column (src, dst).

    Delta_m = [earn_dst + T_JF(dst)] - [earn_src + T_AFDC(src)], where
    earnings are FPL_monthly times the IPW-weighted mean of earnq / Cbin over
    the source cells (AFDC arm) or destination cells (Jobs First arm; AFDC
    arm if the destination is empty under Jobs First).
    Returns (delta, rows) with rows holding the per-column breakdown.
    """
    cols = spec["cols"]
    delta = np.zeros(len(cols))
    rows = []
    for j, (src, dst) in enumerate(cols):
        src_lat, dst_lat = get_latent_type(src), get_latent_type(dst)
        src_frac = compute_pool_mean(df_incl, D, ebin_arr, partic_arr, pscorewt,
                                     STATE_DEF[src], arm="c")
        dst_frac = compute_pool_mean(df_incl, D, ebin_arr, partic_arr, pscorewt,
                                     STATE_DEF[dst], arm="t")
        if np.isnan(src_frac):
            src_frac = 0.0
        if np.isnan(dst_frac):
            dst_frac = compute_pool_mean(df_incl, D, ebin_arr, partic_arr,
                                         pscorewt, STATE_DEF[dst], arm="c")
            if np.isnan(dst_frac):
                dst_frac = 0.0
        src_earn, dst_earn = src_frac * fpl_monthly, dst_frac * fpl_monthly
        src_total = src_earn + transfer(src_lat, "AFDC", src_earn, g_bar)
        dst_total = dst_earn + transfer(dst_lat, "JF", dst_earn, g_bar)
        delta[j] = dst_total - src_total
        rows.append(dict(j=j, src=src, dst=dst, src_frac=src_frac,
                         dst_frac=dst_frac, src_total=src_total,
                         dst_total=dst_total, delta=delta[j]))
    if verbose:
        print(f"\n  Delta_m per transition ($/month):")
        print(f"  {'j':>3}  {'src':>7} -> {'dst':<7}  {'src_frac':>9} "
              f"{'dst_frac':>9}  {'src_tot':>8} {'dst_tot':>8}  {'Delta':>8}")
        for r in rows:
            print(f"  {r['j']:>3}  {r['src']:>7} -> {r['dst']:<7}  "
                  f"{r['src_frac']:>9.4f} {r['dst_frac']:>9.4f}  "
                  f"{r['src_total']:>8.2f} {r['dst_total']:>8.2f}  "
                  f"{r['delta']:+8.2f}")
    return delta, rows


def composite_questions(spec):
    """Composite welfare targets {name: [columns]} for a specification."""
    cols = spec["cols"]
    return {
        "Take-Up Work": [j for j, (s, d) in enumerate(cols)
                         if is_not_working(s) and is_working(d)],
        "Take-Up Welfare": [j for j, (s, d) in enumerate(cols)
                            if is_off_welfare(s) and is_on_welfare(d)],
        "Exit 0r": [j for j, (s, d) in enumerate(cols)
                    if STATE_DEF[s] == STATE_DEF["0r"] and is_off_welfare(d)],
        "Underreporting (any leg touches u)": [
            j for j, (s, d) in enumerate(cols)
            if get_latent_type(s) == "u" or get_latent_type(d) == "u"],
        "Coarse 2n -> 1r": coarse_flow_cols(spec, "2n"),
        "Coarse 1n -> 1r": coarse_flow_cols(spec, "1n"),
        "Coarse 0n -> 1r": coarse_flow_cols(spec, "0n"),
    }


def build_q_dollars(spec, active_cols: List[int], delta: np.ndarray) -> np.ndarray:
    """q in $/month: delta[j] on the active columns, zero elsewhere."""
    q = np.zeros(len(spec["cols"]))
    for j in active_cols:
        q[j] = delta[j]
    return q



OPT_INS = {f"Coarse {src} -> 1r": src for src in ("2n", "1n", "0n")}


def welfare_targets(spec, delta):
    """Monetary directions of a specification: (kind, name, source, q_lower, q_upper), before
    padding with zeros on the capacity slacks.  'composite' rows sum the transitions of a flow,
    'per_transition' rows hold one transition."""
    composite = composite_questions(spec)
    for target, cells in composite.items():
        if cells:
            q = build_q_dollars(spec, cells, delta)
            yield "composite", target, OPT_INS.get(target), q, q
    for j, ((src, dst), amount) in enumerate(zip(spec["cols"], delta)):
        q = np.zeros(len(delta))
        q[j] = amount
        yield "per_transition", f"beta({src},{dst})", None, q, q


def population_calibration(data):
    """Weighted mean monthly poverty line and mean maximum grant of the sample (dollars)."""
    _, _, _, _, df, _, w = data
    g = np.array([GRANT_BY_SIZE[int(size)] for size in df["size"]])
    fpl = np.average(df["F3_nextsizeup"].to_numpy(float), weights=w)
    grant = np.average(g, weights=w)
    return fpl, grant


def pooled_endpoint(A, b, q):
    """Value of the program max q'beta s.t. A beta = b, beta >= 0 at pooled moments b."""
    res = linprog(-q, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    if res.success:
        return -res.fun, "optimal"
    if res.status == 2:
        return np.nan, "infeasible pooled moments"
    raise RuntimeError(res.message)


# =============================================================================
# 9. COMPLETED PROGRAMS
# =============================================================================
# Completed matrix, dual scores and normalized woman-level multiplier bootstrap.
SOURCE_STATES = [S_0N, S_1N, S_2N, S_0P, S_2P]
FULL_1P = frozenset((k, 1) for k in range(1, 6))
SMOKE_EVERY = int(os.environ.get("CLP_SMOKE_EVERY", "30"))


def load_granular():
    """The estimation sample (prepare_jf_data_granular).  With CLP_SMOKE=1 every
    CLP_SMOKE_EVERY-th woman is kept, for quick test runs only."""
    data = prepare_jf_data_granular()
    if not SMOKE:
        return data
    D, ebin, part, states, df, pid, w = data
    selected = np.isin(pid, np.unique(pid)[::SMOKE_EVERY])
    print(f"  [SMOKE] retaining {selected.sum():,} quarters after propensity estimation")
    return (D[selected], ebin[selected], part[selected], states[selected],
            df[selected].reset_index(drop=True), pid[selected], w[selected])






# =============================================================================
# CAPACITY BLOCKS
# =============================================================================
def cells_mask(cells, ebin, partic):
    """Indicator of the woman-quarters whose (earnings bin, on assistance) cell lies in `cells`."""
    m = np.zeros(len(ebin), dtype=bool)
    for eb, pa in cells:
        m |= (ebin == eb) & (partic == pa)
    return m


def _covered_by_rows(T, row_sets):
    """True if every cell of T lies in a flow row whose cells are all inside T."""
    return all(any((c in R) and (R <= T) for R in row_sets) for c in T)


def capacity_blocks(spec, state_def, dest_capacity=True):
    """Source- and destination-capacity rows for a spec with 'rows' and 'cols'.

    Returns (Gs, src_sets, Gd, dst_sets).  Row i of Gs has a 1 in every column
    whose source cells lie inside src_sets[i]; likewise Gd for destinations.
    """
    cols, rows = spec["cols"], spec["rows"]
    n_cols = len(cols)
    row_sets = [state_def[r] for r in rows]
    src_sets = sorted({state_def[s] for s, _ in cols}, key=sorted)
    Gs = np.array([[1.0 if state_def[s] <= S else 0.0 for s, _ in cols] for S in src_sets])
    dst_sets = []
    if dest_capacity:
        for T in sorted({state_def[d] for _, d in cols}, key=sorted):
            if T == FULL_1P or _covered_by_rows(T, row_sets):
                continue                      # implied by flow balance + source capacity
            dst_sets.append(T)
    Gd = np.array([[1.0 if state_def[d] <= T else 0.0 for _, d in cols]
                   for T in dst_sets]).reshape(len(dst_sets), n_cols)
    return Gs, src_sets, Gd, dst_sets


def augment_matrix(A, Gs, Gd=None):
    """Standard-form matrix [[A,0,0],[Gs,I,0],[Gd,0,I]]."""
    R, d = A.shape
    if Gd is None:
        Gd = np.zeros((0, d))
    m, l = Gs.shape[0], Gd.shape[0]
    top = np.hstack([A, np.zeros((R, m + l))])
    mid = np.hstack([Gs, np.eye(m), np.zeros((m, l))])
    bot = np.hstack([Gd, np.zeros((l, m)), np.eye(l)])
    return np.vstack([top, mid, bot])


def level_signals(sets, D, ebin, partic, pscorewt, arm):
    """N x len(sets) matrix of 1{obs in set} * 1{D == arm} * pscorewt.
    Its mean estimates the share of that arm in each set, on the same scale as
    the flow signal B = 1{state} * (2D-1) * pscorewt."""
    w = np.where(D == arm, pscorewt, 0.0)
    if not sets:
        return np.zeros((len(D), 0))
    return np.column_stack([cells_mask(S, ebin, partic) * w for S in sets])


class Completed:
    """Augmented system for one spec: matrix, signals, and bookkeeping."""

    def __init__(self, A, B, n_cols, n_flow, src_sets, dst_sets):
        self.A, self.B = A, B
        self.n_cols, self.n_flow = n_cols, n_flow
        self.src_sets, self.dst_sets = src_sets, dst_sets
        self.n_slack = A.shape[1] - n_cols

    def pad(self, q):
        """Direction q extended by zeros on the capacity slacks."""
        return np.concatenate([np.asarray(q, float), np.zeros(self.n_slack)])


def completed_system(spec, state_def, A_flow, B_flow, D, ebin, partic, pscorewt,
                     dest_capacity=True):
    """Completed program for a STATE_DEF-based spec (the finer partitions)."""
    Gs, src_sets, Gd, dst_sets = capacity_blocks(spec, state_def, dest_capacity)
    A = augment_matrix(A_flow, Gs, Gd)
    B = np.hstack([B_flow,
                   level_signals(src_sets, D, ebin, partic, pscorewt, arm=0),
                   level_signals(dst_sets, D, ebin, partic, pscorewt, arm=1)])
    return Completed(A, B, A_flow.shape[1], A_flow.shape[0], src_sets, dst_sets)


def completed_coarse(A_flow, col_source_state, source_states):
    """Coarse 5x9 program completed with the five source-capacity rows.
    Returns the 10x14 matrix; the caller stacks the AFDC level signals for
    `source_states`, in that order, after the five flow signals."""
    Gs = np.array([[1.0 if col_source_state[j] == s else 0.0
                    for j in range(A_flow.shape[1])] for s in source_states])
    return augment_matrix(A_flow, Gs)


def pad_q(q, A_aug):
    """Direction q extended by zeros on the capacity slacks of the completed matrix."""
    return np.concatenate([np.asarray(q, float), np.zeros(A_aug.shape[1] - len(q))])


# =============================================================================
# PROJECTION ONTO THE FEASIBLE CONE
# =============================================================================
def projection_step(n_independent):
    """Interior displacement per generator for N independent sampling units."""
    if n_independent < 1:
        raise ValueError("The projection requires at least one sampling unit.")
    return min(1e-6, 1.0 / n_independent)


def project_rows(A_aug, b_hat, eps=None, tol=1e-9):
    """Closest point of {A_aug z : z >= 0} to each row of b_hat, nudged into
    the interior of the cone.

    A row outside the cone (residual > tol) is replaced by A_aug (z* + eps),
    where z* solves the non-negative least squares problem.  A row already in
    the cone keeps its value, plus the same nudge A_aug (eps * 1).

    Why the nudge, and why for every row: at a boundary point, optimal dual solutions can span
    an unbounded face, and a boxed solver can select its artificial edge.
    Adding eps times every generating column places all RHSs in the relative
    interior. It need not resolve ties between vertices. The nudge is tiny;
    the NNLS projection of an infeasible prediction can be much larger.
    Returns (projected, moved_mask); moved_mask marks the rows that were
    outside the cone.
    """
    out = np.array(b_hat, dtype=float, copy=True)
    moved = np.zeros(len(out), dtype=bool)
    if eps is None:
        eps = projection_step(len(out))
    shift = eps * (A_aug @ np.ones(A_aug.shape[1]))
    for i in range(len(out)):
        z, rnorm = nnls(A_aug, out[i])
        if rnorm > tol:
            out[i] = A_aug @ z
            moved[i] = True
    return out + shift, moved



# =============================================================================
# POOLED SUPPORT FUNCTION
# =============================================================================

def nocov_value(q_aug, A_aug, b_bar, V=None):
    """Pooled support for a feasible aggregate moment. Return NaN for an infeasible LP."""
    q = np.zeros(A_aug.shape[1]) if q_aug is None else np.asarray(q_aug, float)
    res = linprog(-q, A_eq=A_aug, b_eq=b_bar, bounds=(0, None), method="highs")
    if not res.success:
        return float("nan")
    if q_aug is None and V is not None:
        return float(np.min(np.asarray(V) @ b_bar))
    return -float(res.fun)


# =============================================================================
# NORMALIZED (HAJEK) MULTIPLIER BOOTSTRAP, ONE Exp(1) WEIGHT PER WOMAN
# =============================================================================
def person_index(person_id):
    """(number of women, index of the woman of every woman-quarter)."""
    ids, inv = np.unique(person_id, return_inverse=True)
    return len(ids), inv


def exp_weights(n_bs, n_pers, seed):
    """Exp(1) multipliers, one row per draw and one column per woman."""
    return np.random.default_rng(seed).exponential(1.0, size=(n_bs, n_pers))


def hajek_draws(E, inv, v, keep=None):
    """Draws of the weighted mean  sum_i e_p(i) v_i / sum_i e_p(i).
    A constant v has zero bootstrap spread."""
    n_pers = E.shape[1]
    if keep is None:
        S = np.bincount(inv, weights=v, minlength=n_pers)
        m = np.bincount(inv, minlength=n_pers).astype(float)
    else:
        S = np.bincount(inv[keep], weights=v[keep], minlength=n_pers)
        m = np.bincount(inv[keep], minlength=n_pers).astype(float)
    return (E @ S) / np.maximum(E @ m, 1e-12)


def basic_ci(point, draws, alpha=0.05):
    """Equal-tailed basic (reverse-percentile) interval."""
    q_lo, q_hi = np.quantile(draws - point, [alpha / 2, 1 - alpha / 2])
    return point - q_hi, point - q_lo



# =============================================================================
# FULL-SAMPLE OLS FIRST STAGE (Table 1)
# =============================================================================
def ols_full(Y, X_raw):
    """In-sample OLS fit of every signal on standardized covariates (no cross-fitting)."""
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    Xs = StandardScaler().fit_transform(X_raw)
    out = np.zeros_like(Y, dtype=float)
    for j in range(Y.shape[1]):
        y = Y[:, j]
        if y.std() < 1e-10:
            out[:, j] = y.mean()
            continue
        out[:, j] = LinearRegression(n_jobs=1).fit(Xs, y).predict(Xs)
    return out


# =============================================================================
# 10. COARSE ESTIMATORS (Tables 1, 2 and B.2)
# =============================================================================

def kt_published_coarse():
    """Kline and Tartari (AER 2016), Table 5, Panel A, p. 1008.

    Published, rounded benchmarks for the 12 matching rows in the CLP paper.
    KT also report all on-welfare to off-welfare transitions; that separate
    composite has no matching row in the CLP exhibit.
    """
    rows = [
        ("pi(0n->1r)", "0n", "1r", .055, .620),
        ("pi(1n->1r)", "1n", "1r", .382, .987),
        ("pi(2n->1r)", "2n", "1r", .280, 1.000),
        ("pi(0r->0n)", "0r", "0n", .000, .170),
        ("pi(0r->1n)", "0r", "1n", .000, .170),
        ("pi(0r->2n)", "0r", "2n", .000, .154),
        ("pi(0r->1r)", "0r", "1r", .000, .170),
        ("pi(0r->2u)", "0r", "2u", .031, .051),
        ("pi(2u->1r)", "2u", "1r", .000, 1.000),
        ("TUW", "Not working", "Working", .167, .167),
        ("TUWelf", "Off welfare", "On welfare", .231, .445),
        ("Exit 0r", "On welfare, not working", "Off welfare", .000, .170),
    ]
    return pd.DataFrame(rows, columns=["target", "afdc_state", "jf_state",
                                       "kt_lb_published", "kt_ub_published"])


def coarse_target_definitions():
    """Transitions plus the three KT composites; counts enter in joint-mass units."""
    for j, name in enumerate(PI_NAMES):
        yield name, (j,), (COL_SOURCE_STATE[j],)
    for name, positions in COMPOSITE_POSITIONS.items():
        yield name, positions, COMPOSITE_DENOM_STATES[name]


def coarse_signals(data):
    """Signals and matrix of the completed coarse program (10 x 14).

    Columns 0-4: flow signals of the states 0n, 1n, 2n, 0p, 2p; columns 5-9: AFDC level signals
    of the same states (the capacities), on the same Horvitz-Thompson scale.
    """
    D, ebin, part, _, _, _, weight = data
    state = coarse_state_codes(ebin, part)
    propensity = propensity_from_pscorewt(D, weight)
    levels = np.column_stack([np.where(D == 0, (state == s) / (1.0 - propensity), 0.0)
                              for s in SOURCE_STATES])
    signals = np.column_stack([compute_B_coarse(D, state, weight), levels])
    A = completed_coarse(build_A_coarse(), COL_SOURCE_STATE, SOURCE_STATES)
    return signals, A


def completed_coarse_bounds(A, signals, fit, person_id, draws=N_DRAWS, seed=RANDOM_SEED):
    """Bounds on the twelve coarse response probabilities in the completed 10 x 14 program.

    The fit is projected onto the cone {A z : z >= 0} and shifted by eps * A 1 (project_rows).
    For each direction all dual vertices are enumerated and every woman-quarter gets the first
    minimiser of vertex' projected fit; the score is that vertex times the original signals.
    Response probability = score mean / mean AFDC level signal of the source states.
    Each endpoint has an equal-tailed basic bootstrap interval from Exp(1) multipliers by woman
    that reweight numerator and denominator jointly, with the selected vertices held fixed.
    Returns one row per target.
    """
    eps = projection_step(np.unique(person_id).size)
    tolerance = 1e-9
    projected, outside = project_rows(A, fit, eps=eps, tol=tolerance)
    n_people, inv = person_index(person_id)
    E = exp_weights(draws, n_people, seed)
    b_pool = signals.mean(axis=0)
    probe = linprog(np.zeros(A.shape[1]), A_eq=A, b_eq=b_pool, bounds=(0, None),
                    method="highs")
    if not probe.success:
        raise ValueError("The pooled completed program is infeasible: " + probe.message)
    rows = []
    for name, positions, sources in coarse_target_definitions():
        q9 = np.zeros(len(PI_NAMES))
        q9[list(positions)] = 1.0
        den_cols = [5 + list(SOURCE_STATES).index(s) for s in sources]
        denom = signals[:, den_cols].sum(axis=1)
        den_hat = denom.mean()
        den_boot = hajek_draws(E, inv, denom)
        if den_hat <= 0 or np.any(den_boot <= 0):
            raise ValueError(f"Undefined source denominator for {name}")
        result = dict(target=name, kind="beta" if len(positions) == 1 else "composite",
                      source_share=den_hat, n_outside_cone=int(outside.sum()),
                      n_women_outside_cone=len(np.unique(person_id[outside])))
        for side, sign in (("lb", -1.), ("ub", 1.)):
            q = pad_q(sign * q9, A)
            V = np.asarray(enumerate_dual_vertices(A, q))
            if not len(V):
                raise ValueError(f"Missing dual vertices for {name} {side}")
            projected_vals = projected @ V.T
            index = projected_vals.argmin(axis=1)
            selected = np.einsum("ij,ij->i", V[index], signals)
            beta = sign * selected.mean()
            ratio = beta / den_hat
            draws_beta = sign * hajek_draws(E, inv, selected)
            l_ci, u_ci = basic_ci(ratio, draws_beta / den_boot)
            pooled_ratio = sign * np.min(V @ b_pool) / den_hat
            result.update({side: ratio, side + "_ci_lo": l_ci, side + "_ci_hi": u_ci,
                           "pooled_lp_" + side: pooled_ratio,
                           "n_vertices_" + side: int(len(np.unique(index)))})
        rows.append(result)
    return pd.DataFrame(rows)


def flow_only_bounds(A, signals, fit, source_signals, person_id, draws=N_DRAWS, seed=RANDOM_SEED):
    """Bounds on the twelve coarse response probabilities in the flow-only 5 x 9 program (Table 1).

    For each direction all dual vertices are enumerated and every woman-quarter gets the first
    minimiser of vertex' fit (no projection: the feasible set of the flow-only dual does not
    depend on the fit).  Scores, ratio and intervals are as in completed_coarse_bounds.
    `source_signals` holds the AFDC level signals of SOURCE_STATES, in that order.
    """
    n_people, inv = person_index(person_id)
    E = exp_weights(draws, n_people, seed)
    rows = []
    for name, positions, sources in coarse_target_definitions():
        q = np.zeros(A.shape[1])
        q[list(positions)] = 1.0
        denom = np.sum([source_signals[:, list(SOURCE_STATES).index(s)] for s in sources], axis=0)
        den_hat = denom.mean()
        den_boot = hajek_draws(E, inv, denom)
        result = dict(target=name, kind="beta" if len(positions) == 1 else "composite", source_share=den_hat)
        for side, sign in (("lb", -1.), ("ub", 1.)):
            vertices = enumerate_dual_vertices(A, sign * q)
            selected = np.empty(len(fit))
            index = np.empty(len(fit), dtype=int)
            for i in range(len(fit)):
                # one dot product per vertex, in enumeration order: ties go to the first vertex
                values = np.array([v @ fit[i] for v in vertices])
                index[i] = int(np.argmin(values))
                selected[i] = vertices[index[i]] @ signals[i]
            ratio = sign * selected.mean() / den_hat
            l_ci, u_ci = basic_ci(ratio, sign * hajek_draws(E, inv, selected) / den_boot)
            result.update({side: ratio, side + "_ci_lo": l_ci, side + "_ci_hi": u_ci,
                           "n_vertices_" + side: int(len(np.unique(index)))})
        rows.append(result)
    return pd.DataFrame(rows)


# =============================================================================
# 11. GRANULAR ESTIMATOR: BATCHED DUAL SIMPLEX AND TARGETS
# =============================================================================
def _anchor_basis(A, q):
    """Optimal basis of the program at an interior reference right-hand side: the common
    starting basis of the dual simplex for direction q."""
    # Generic strictly positive coefficients give an interior reference RHS.
    # With full row rank its optimal basic feasible solution is nondegenerate
    # almost surely, even if the target has alternate optimal solutions.
    rhs = A @ np.random.default_rng(4163).uniform(0.25, 1.75, A.shape[1])
    result = linprog(-q, A_eq=A, b_eq=rhs, bounds=(0, None), method="highs-ds",
                     options={"presolve": False})
    if not result.success:
        raise ValueError(f"Reference LP has no finite optimal basis: {result.message}")
    basis = np.flatnonzero(result.x > 1e-9)
    if len(basis) != A.shape[0]:
        raise ValueError("Expected a full-rank nondegenerate reference basis")
    return tuple(basis)


def _single_dual(A, q, b):
    """Optimal dual of one program, from the HiGHS dual simplex (fallback of optimal_duals)."""
    result = linprog(-q, A_eq=A, b_eq=b, bounds=(0, None), method="highs-ds",
                     options={"presolve": False})
    if not result.success:
        raise ValueError(f"Optimal dual requires a feasible, bounded primal: {result.message}")
    return -result.eqlin.marginals


def optimal_duals(A, q, b_values):
    """Return one maximizing-primal LP's optimal dual for every feasible RHS.

    Solves min b'v subject to A'v >= q. Uses a common anchor basis and Bland
    pivots on each RHS. Disjoint tie choices can give different observed scores
    even at the same fitted optimum. Callers project first for primary results.
    """
    A = np.asarray(A, dtype=float)
    q = np.asarray(q, dtype=float)
    B = np.asarray(b_values, dtype=float)
    if A.ndim != 2 or q.shape != (A.shape[1],) or B.ndim != 2 or B.shape[1] != A.shape[0]:
        raise ValueError("Incompatible dimensions for A, q and RHS")
    if not (np.isfinite(A).all() and np.isfinite(q).all() and np.isfinite(B).all()):
        raise ValueError("LP inputs must be finite")
    out = np.empty_like(B)
    if not len(B):
        return out
    anchor = _anchor_basis(A, q)
    n_rows = A.shape[0]
    # One RHS follows the same Bland sequence whether solved by itself or in
    # a batch. Scaled roundoff is used only to classify feasibility and ties.
    toler = 1e-10
    pending = [(anchor, np.arange(len(B)), 0)]
    cached = {}
    while pending:
        basis, which, depth = pending.pop()
        if depth > 400 or len(cached) > 120_000:
            for i in which:
                out[i] = _single_dual(A, q, B[i])
            continue
        if basis not in cached:
            indices = np.asarray(basis)
            inv = np.linalg.inv(A[:, indices])
            v = q[indices] @ inv
            reduced = v @ A - q
            if reduced.min() < -1e-8:
                raise ArithmeticError("Dual-simplex basis lost dual feasibility")
            reduced = np.maximum(reduced, 0)
            cached[basis] = (inv, v, reduced, {})
        inv, v, reduced, pivots = cached[basis]
        basic = B[which] @ inv.T
        negative = basic < -toler
        feasible = ~np.any(negative, axis=1)
        out[which[feasible]] = v
        if feasible.all():
            continue
        unresolved = which[~feasible]
        # Basis indices are sorted, so the first negative basic variable is
        # also the smallest indexed eligible leaving variable.
        leaving = np.argmax(negative[~feasible], axis=1)
        for i in np.unique(leaving):
            subset = unresolved[leaving == i]
            if i not in pivots:
                row = inv[i] @ A
                eligible = np.flatnonzero(row < -toler)
                if not len(eligible):
                    raise ValueError("Primal RHS is outside the feasible cone; project before solving")
                ratios = reduced[eligible] / -row[eligible]
                rmin = ratios.min()
                tied = eligible[ratios <= rmin + 1e-12 * max(1, abs(rmin))]
                new = list(basis)
                new[i] = int(tied[0])
                pivots[i] = tuple(sorted(new))
            pending.append((pivots[i], subset, depth + 1))
    return out


class FineSolver:
    """Select the same deterministic dual vertex for identical fitted RHS values.

    A common anchor and Bland pivots determine the direction-specific selector.
    Selection uses only the fitted RHS. Scores use the original observed signal.
    """
    def __init__(self, matrix, fitted, signals):
        self.A = np.asarray(matrix, float)
        self.B = np.asarray(signals, float)
        self.fitted, self.inverse = np.unique(fitted, axis=0, return_inverse=True)
        self.inverse = self.inverse.reshape(-1)
        if self.B.shape != (len(self.inverse), self.A.shape[0]):
            raise ValueError("signal dimensions do not match the completed LP")

    def solve(self, q):
        """Return scores, distinct selected duals and each observation's dual index."""
        q = np.asarray(q, float)
        if q.shape != (self.A.shape[1],):
            raise ValueError("q must include zeros on the capacity slacks")
        if not np.any(q):
            return (np.zeros(len(self.B)), np.zeros((1, self.A.shape[0])),
                    np.zeros(len(self.B), dtype=int))
        selected = optimal_duals(self.A, q, self.fitted)
        vertices, index = np.unique(selected, axis=0, return_inverse=True)
        if (vertices @ self.A - q).min() < -1e-7:
            raise ArithmeticError("fine LP failed the dual feasibility check")
        obs_index = index.reshape(-1)[self.inverse]
        scores = np.einsum("ij,ij->i", vertices[obs_index], self.B)
        return scores, vertices, obs_index

    def score(self, q):
        """Scores of direction q (first element of solve)."""
        return self.solve(q)[0]


@dataclass(frozen=True)
class Target:
    """A direction of interest: label, kind, flow (parent), source state and columns set to one."""
    label: str
    kind: str
    parent: str
    source: str
    lower_columns: tuple
    upper_columns: tuple


def _column_target(label, kind, parent, source, cols):
    """Target whose direction is one on the columns `cols`."""
    indices = tuple(cols)
    return Target(label, kind, parent, source, indices, indices)


def fine_targets(spec):
    """Directions of the opt-in flows 2n -> 1r and 1n -> 1r: single transitions, subtotals by
    source or destination sub-bin, and the whole flow (Tables 3, B.3 and B.5)."""
    targets = []
    for source in ('2n', '1n'):
        flow = f'{source}->1r'
        fine = coarse_flow_cols(spec, source)
        for j in fine:
            s, d = spec['cols'][j]
            targets.append(_column_target(f'beta({s},{d})', 'granular_cell', flow, s, [j]))
        for s, cols in sorted(source_subbin_cols(spec, source).items()):
            targets.append(_column_target(f'beta({s},->1r)', 'src_subbin_composite', flow, s, cols))
        dests = dest_subbin_cols(spec, source)
        if len(dests) > 1:
            for d, cols in sorted(dests.items()):
                targets.append(_column_target(f'beta({source},{d})', 'dest_subbin_composite',
                                               flow, source, cols))
        targets.append(_column_target(f'Coarse {source} -> 1r', 'coarse_composite', flow, source, fine))

    return targets


# =============================================================================
# 12. APPLICATION: THE SAMPLE AND THE CELLS OF ONE FOLD ASSIGNMENT
# =============================================================================
FEATURE_SETS = (("LASSO core", "base"), ("LASSO expanded", "econ"))
PROBABILITY_SPECS = tuple(f"spec{k}" for k in range(1, 9))      # Tables 3 and B.3
MONETARY_SPECS = ("coarse", "spec2", "spec8", "spec7")          # Tables 4 and B.4
GRANULAR_KEYS = tuple(sorted(set(PROBABILITY_SPECS + MONETARY_SPECS)))
CELL_KEYS = ["block", "spec", "scheme", "target", "column"]


def check_grant_schedule(rules_path=None):
    """Stop if GRANT_BY_SIZE differs from the schedule b0_nhs of PolicyRules.dta."""
    rules = pd.read_stata(rules_path or POLICY_RULES_PATH)
    by_size = rules.groupby(rules["size"].astype(int)).b0_nhs.agg(["min", "max"])
    for size, grant in GRANT_BY_SIZE.items():
        if not (by_size.loc[size, "min"] == by_size.loc[size, "max"] == grant):
            raise ValueError(f"GRANT_BY_SIZE[{size}] = {grant} differs from b0_nhs in PolicyRules.dta")


class JobsFirst:
    """The estimation sample and everything the table scripts derive from it once.

    Attributes: D (1 = Jobs First), ebin (earnings bin 0..8), partic (on assistance), frame
    (one row per woman-quarter), pid (woman identifier), w (inverse-probability weight),
    n_quarters, n_women, inv (woman index of each quarter), E (Exp(1) multipliers, draws x
    women), eps (interior shift of the projection), signals_c and A_c (completed coarse
    program), fpl and grant (mean monthly poverty line and mean maximum grant).
    """

    def __init__(self, draws=N_DRAWS, boot_seed=RANDOM_SEED, verbose=False):
        with contextlib.ExitStack() as stack:
            if not verbose:
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.data = load_granular()
            self._X = {fs: build_X(fs, self.data[4]) for _, fs in FEATURE_SETS}
        self.D, self.ebin, self.partic, _, self.frame, self.pid, self.w = self.data
        self.n_quarters = len(self.pid)
        self.n_women, self.inv = person_index(self.pid)
        self.draws, self.boot_seed = draws, boot_seed
        self.E = exp_weights(draws, self.n_women, boot_seed)
        self.eps = projection_step(self.n_women)
        self.signals_c, self.A_c = coarse_signals(self.data)
        check_grant_schedule()
        self.fpl, self.grant = population_calibration(self.data)
        self._systems, self._money, self._source = {}, {}, {}

    # ------------------------------------------------------------------ inputs
    def X(self, features):
        """Covariate matrix: 'base' (28 core covariates) or 'econ' (255 expanded)."""
        return self._X[features]

    def system(self, key):
        """(specification, completed program) for 'coarse' or 'spec1' ... 'spec8'."""
        if key not in self._systems:
            spec = SPECS[key]
            self._systems[key] = (spec, completed_system(
                spec, STATE_DEF, build_A(spec), compute_B(spec, self.D, self.ebin, self.partic, self.w),
                self.D, self.ebin, self.partic, self.w))
        return self._systems[key]

    def source_signal(self, label):
        """AFDC level signal of a source state; its mean is the Horvitz-Thompson source share."""
        if label not in self._source:
            self._source[label] = self.w * (self.D == 0) * cells_mask(STATE_DEF[label], self.ebin, self.partic)
        return self._source[label]

    def probability_targets(self, key):
        """Rows of Tables 3 and B.3: subtotals by source or destination sub-bin and the two flows."""
        keep = []
        for t in fine_targets(self.system(key)[0]):
            if (t.kind == "src_subbin_composite" and t.source not in ("1n", "2n")) or \
                    t.kind in ("dest_subbin_composite", "coarse_composite"):
                keep.append(t)
        return keep

    def monetary_targets(self, key):
        """Rows of Tables 4 and B.4: every transition of the flows 2n -> 1r and 1n -> 1r and the
        two flow totals, as (flow, kind, name, q_lower, q_upper) in dollars per month."""
        if key not in self._money:
            spec = self.system(key)[0]
            delta, _ = compute_delta_table(spec, self.frame, self.D, self.ebin, self.partic, self.w,
                                           self.fpl, self.grant, verbose=False)
            tg = {(kind, name): (ql, qu) for kind, name, source, ql, qu in welfare_targets(spec, delta)}
            rows = []
            for source in ("2n", "1n"):
                cols = coarse_flow_cols(spec, source)
                if len(cols) > 1:
                    for j in cols:
                        s, d = spec["cols"][j]
                        rows.append((f"{source}->1r", "per_transition", f"beta({s},{d})"))
                rows.append((f"{source}->1r", "composite", f"Coarse {source} -> 1r"))
            self._money[key] = [(flow, kind, name, *tg[(kind, name)]) for flow, kind, name in rows]
        return self._money[key]

    # ------------------------------------------------------------------ first stage
    def lasso(self, signals, features, fold_seed, scheme="groupkfold"):
        """Cross-fitted LASSO fit of the signals; scheme 'groupkfold' (by woman) or 'kfold'."""
        return estimate_b0(signals, self.X(features), self.pid, "LASSO", mode=scheme,
                           fold_seed=fold_seed, verbose=False)

    def constant(self, signals):
        """Constant first stage (the pooled moments): the estimator without covariates."""
        return np.tile(signals.mean(axis=0), (self.n_quarters, 1))

    # ------------------------------------------------------------------ cells
    def coarse_cells(self, fit, column, scheme):
        """Twelve coarse response probabilities of the completed 10 x 14 program for one fit."""
        res = completed_coarse_bounds(self.A_c, self.signals_c, fit, self.pid, self.draws, self.boot_seed)
        return res.assign(block="coarse", spec="coarse", scheme=scheme, flow="", column=column,
                          unit="probability").to_dict("records")

    def solver(self, key, raw):
        """Project the fit of one specification and prepare the dual solver.
        Returns (solver, number of quarters whose fit lies outside the cone)."""
        _, model = self.system(key)
        fit, moved = project_rows(model.A, raw, eps=self.eps)
        return FineSolver(model.A, fit, model.B), int(moved.sum())

    def granular_cells(self, key, raw, column, scheme):
        """Probability and monetary cells of one specification for one first-stage fit.
        Returns (cells, solver, quarters outside the cone)."""
        _, model = self.system(key)
        solver, n_out = self.solver(key, raw)
        bbar = model.B.mean(axis=0)
        cells = []
        for t in (self.probability_targets(key) if key in PROBABILITY_SPECS else []):
            den = self.source_signal(t.source)
            share = float(den.mean())
            den_draws = hajek_draws(self.E, self.inv, den)
            c = dict(block="probability", spec=key, scheme=scheme, flow=t.parent, kind=t.kind, target=t.label,
                     column=column, unit="probability", source_share=share, n_outside_cone=n_out)
            for side, sign in (("lb", -1.0), ("ub", 1.0)):
                q = np.zeros(model.A.shape[1])
                q[list(t.lower_columns)] = sign
                score = sign * solver.solve(q)[0]
                value = float(score.mean() / share)
                lo, hi = basic_ci(value, hajek_draws(self.E, self.inv, score) / den_draws)
                c[side], c[side + "_ci_lo"], c[side + "_ci_hi"] = value, float(lo), float(hi)
                c["pooled_lp_" + side] = float(sign * nocov_value(q, model.A, bbar) / share)
            cells.append(c)
        for flow, kind, name, ql, qu in (self.monetary_targets(key) if key in MONETARY_SPECS else []):
            c = dict(block="monetary", spec=key, scheme=scheme, flow=flow, kind=kind, target=name,
                     column=column, unit="dollars per month", n_outside_cone=n_out)
            for side, sign, q in (("lb", -1.0, ql), ("ub", 1.0, qu)):
                scale = max(1.0, float(np.max(np.abs(q))))
                signed = sign * model.pad(q) / scale
                score = (sign * scale) * solver.solve(signed)[0]
                value = float(score.mean())
                lo, hi = basic_ci(value, hajek_draws(self.E, self.inv, score))
                c[side], c[side + "_ci_lo"], c[side + "_ci_hi"] = value, float(lo), float(hi)
                c["pooled_lp_" + side] = float(sign * scale * pooled_endpoint(model.A, bbar, signed)[0])
            cells.append(c)
        return cells, solver, n_out


def coarse_assignment(ctx, seed):
    """Completed coarse program for one fold assignment: core and expanded LASSO, cross-fitted
    by woman ('groupkfold') and by woman-quarter ('kfold').  Tables 2 and B.2."""
    cells = []
    for column, fs in FEATURE_SETS:
        for scheme in ("groupkfold", "kfold"):
            fit = ctx.lasso(ctx.signals_c, fs, seed, scheme)
            new = ctx.coarse_cells(fit, column, scheme)
            for c in new:
                c["lasso_convergence_warnings"] = LAST_FIT_WARNINGS
            cells += new
    return {"cells": pd.DataFrame(cells).assign(fold_seed=seed)}


def granular_assignment(ctx, seed):
    """Completed coarse program (monetary) and Specifications 1 to 8 for one assignment of the
    women to folds: probability cells (Tables 3, B.3), monetary cells (Tables 4, B.4) and the
    uniform bands of Specification 8 (Table B.5).  Every distinct signal is fitted once."""
    blocks = [ctx.system(key)[1].B for key in GRANULAR_KEYS]
    stops = np.cumsum([b.shape[1] for b in blocks])
    signals = np.hstack(blocks)
    cells, solvers = [], {}
    for column, fs in FEATURE_SETS:
        fitted = ctx.lasso(signals, fs, seed)
        n_warnings = LAST_FIT_WARNINGS          # over the signals of all specifications
        for key, stop, block in zip(GRANULAR_KEYS, stops, blocks):
            c, solver, n_out = ctx.granular_cells(key, fitted[:, stop - block.shape[1]:stop], column, "groupkfold")
            for cell in c:
                cell["lasso_convergence_warnings"] = n_warnings
            cells += c
            if key == "spec8":
                solvers[fs] = (solver, n_out)
    bands, tests = uniform_bands(ctx, solvers)
    return {"cells": pd.DataFrame(cells).assign(fold_seed=seed),
            "bands": bands.assign(fold_seed=seed), "tests": tests.assign(fold_seed=seed)}


def no_covariate_cells(ctx):
    """Every cell of Tables 2-4 and B.2-B.4 with a constant first stage (no folds).  The
    estimates must equal the completed programs solved at the pooled moments."""
    cells = ctx.coarse_cells(ctx.constant(ctx.signals_c), "No covariates", "none")
    for key in GRANULAR_KEYS:
        cells += ctx.granular_cells(key, ctx.constant(ctx.system(key)[1].B), "No covariates", "none")[0]
    res = pd.DataFrame(cells)
    gap = float(np.nanmax(np.abs(np.r_[res.lb - res.pooled_lp_lb, res.ub - res.pooled_lp_ub])))
    if not gap < 1e-6:
        raise ArithmeticError(f"the constant first stage does not reproduce the pooled program (gap {gap:.2e})")
    return res


# =============================================================================
# 13. FOLD ASSIGNMENTS: RUNNER AND MEDIAN OVER ASSIGNMENTS
# =============================================================================
ASSIGNMENT_PARTS = {"coarse": (coarse_assignment, ("cells",)),
                    "granular": (granular_assignment, ("cells", "bands", "tests"))}
_CONTEXT = None


def context(verbose=False):
    """The JobsFirst object of this process (built on first use)."""
    global _CONTEXT
    if _CONTEXT is None:
        _CONTEXT = JobsFirst(verbose=verbose)
    return _CONTEXT


def no_covariates():
    """Cells without covariates (no_covariate_cells), computed once and kept in
    output/fold_assignments/no_covariates.csv."""
    path = Path(output_dir("fold_assignments")) / "no_covariates.csv"
    if not path.exists():
        no_covariate_cells(context()).to_csv(path, index=False)
    res = pd.read_csv(path, keep_default_na=False, na_values=[""])
    for col in ("flow", "kind"):
        res[col] = res[col].fillna("")
    return res


def _assignment_files(part, seed):
    """Paths of the files of one fold assignment: {name: path}."""
    folder = Path(output_dir("fold_assignments")) / part
    folder.mkdir(parents=True, exist_ok=True)
    return {name: folder / f"seed_{seed:03d}_{name}.csv" for name in ASSIGNMENT_PARTS[part][1]}


def _assignment_job(job):
    """Compute one fold assignment and write its files (runs in a worker process)."""
    part, seed = job
    started = time.time()
    frames = ASSIGNMENT_PARTS[part][0](context(), seed)
    for name, path in _assignment_files(part, seed).items():
        tmp = path.with_suffix(".tmp")
        frames[name].to_csv(tmp, index=False)
        os.replace(tmp, path)
    return seed, (time.time() - started) / 60


def fold_assignments(part, seeds=FOLD_SEEDS, workers=1):
    """Results of the fold assignments `seeds` for part 'coarse' or 'granular'.

    Each assignment is computed once and stored as aggregate cells in
    output/fold_assignments/<part>/seed_<s>_<name>.csv (no woman-level data); assignments that
    are already on disk are read back.  With workers > 1 the missing ones run in parallel.
    Returns {name: DataFrame over all seeds}.
    """
    jobs = [(part, s) for s in seeds if not all(p.exists() for p in _assignment_files(part, s).values())]
    if jobs:
        print(f"  {part}: computing {len(jobs)} fold assignment(s) with {min(workers, len(jobs))} process(es)", flush=True)
        if workers > 1 and len(jobs) > 1:
            with multiprocessing.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
                for seed, minutes in pool.imap_unordered(_assignment_job, jobs):
                    print(f"    fold seed {seed} done ({minutes:.1f} min)", flush=True)
        else:
            for job in jobs:
                seed, minutes = _assignment_job(job)
                print(f"    fold seed {seed} done ({minutes:.1f} min)", flush=True)
    out = {}
    for name in ASSIGNMENT_PARTS[part][1]:
        out[name] = pd.concat([pd.read_csv(_assignment_files(part, s)[name], keep_default_na=False, na_values=[""])
                               for s in seeds], ignore_index=True)
        for col in ("flow", "kind"):
            if col in out[name]:
                out[name][col] = out[name][col].fillna("")
    return out


def median_interval(lb, ub, lo, hi):
    """Estimate and interval limits over fold assignments (axis 0 of every array).

    lb, ub: estimated lower and upper endpoint of each assignment; lo: lower bootstrap limit of
    the lower endpoint; hi: upper bootstrap limit of the upper endpoint.  The estimate is the
    median over assignments of each endpoint.  The limits are the median estimate minus (plus)
    the median over assignments of sqrt(radius_s^2 + (z_0.975 (estimate_s - median))^2), where
    radius_s is the distance from the estimate of assignment s to its bootstrap limit.  This is
    the median method of Chernozhukov et al. (2018) for repeated cross-fitting with the
    bootstrap radius in place of 1.96 standard errors.  Returns (lb, ub, lo, hi).
    """
    lb, ub, lo, hi = (np.asarray(a, dtype=float) for a in (lb, ub, lo, hi))
    m_lb, m_ub = np.median(lb, axis=0), np.median(ub, axis=0)
    r_lo, r_hi = np.maximum(lb - lo, 0.0), np.maximum(hi - ub, 0.0)
    return (m_lb, m_ub, m_lb - np.median(np.hypot(r_lo, Z975 * (lb - m_lb)), axis=0),
            m_ub + np.median(np.hypot(r_hi, Z975 * (ub - m_ub)), axis=0))


def median_over_assignments(per, keys=CELL_KEYS):
    """Median over fold assignments of every cross-fitted cell, with its interval limits
    (median_interval), in the layout of the results files."""
    n = int(per.fold_seed.nunique())
    rows = []
    for key, g in per.groupby(keys, sort=False):
        lb, ub = g.lb.to_numpy(float), g.ub.to_numpy(float)
        m_lb, m_ub, lo, hi = (float(v) for v in median_interval(lb, ub, g.lb_ci_lo, g.ub_ci_hi))
        rows.append(dict(zip(keys, key), unit=g.unit.iloc[0], flow=g.flow.iloc[0], kind=g.kind.iloc[0],
                         lb_raw=m_lb, ub_raw=m_ub, ci_lo_raw=lo, ci_hi_raw=hi,
                         aggregation=f"median over {n} fold assignments", n_assignments=n,
                         lb_min=float(lb.min()), lb_max=float(lb.max()), ub_min=float(ub.min()), ub_max=float(ub.max()),
                         n_outside_cone_median=float(g.n_outside_cone.median()),
                         pooled_lp_lb=float(g.pooled_lp_lb.iloc[0]), pooled_lp_ub=float(g.pooled_lp_ub.iloc[0])))
    return pd.DataFrame(rows)


def single_fit_cells(res, keys=CELL_KEYS):
    """Cells of one fit (no folds) in the layout of median_over_assignments."""
    out = res[keys + ["unit", "flow", "kind", "pooled_lp_lb", "pooled_lp_ub"]].copy()
    out["lb_raw"], out["ub_raw"] = res.lb, res.ub
    out["ci_lo_raw"], out["ci_hi_raw"] = res.lb_ci_lo, res.ub_ci_hi
    out["aggregation"], out["n_assignments"] = "single fit", np.nan
    out["n_outside_cone_median"] = res.n_outside_cone.astype(float)
    return out


def displayed(src):
    """Add the printed values: probabilities are clipped to [0, 1], dollars are not."""
    src = src.copy()
    prob = src.unit.eq("probability")
    for c in ("lb", "ub", "ci_lo", "ci_hi"):
        src[c] = np.where(prob, src[c + "_raw"].clip(0, 1), src[c + "_raw"])
    src["crossed"] = src.lb_raw > src.ub_raw + 1e-9
    return src


def table_cells(part, block, seeds=FOLD_SEEDS, workers=1):
    """Source of one group of tables: cells without covariates (one fit) and cross-fitted cells
    (medians over the fold assignments `seeds`).  part is 'coarse' or 'granular'; block is
    'coarse', 'probability' or 'monetary'.  Returns (source, per-assignment cells)."""
    nocov = no_covariates()
    per = fold_assignments(part, seeds, workers)["cells"]
    per = per[per.block.eq(block)]
    src = pd.concat([single_fit_cells(nocov[nocov.block.eq(block)]), median_over_assignments(per)], ignore_index=True)
    return displayed(src), per


def seed_arguments(description):
    """Command line of the cross-fitted table scripts: --seeds FIRST LAST (half-open range of
    fold seeds, default 0 51) and --workers N (processes for missing fold assignments)."""
    import argparse
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs=2, default=(FOLD_SEEDS[0], FOLD_SEEDS[-1] + 1), metavar=("FIRST", "LAST"),
                    help="half-open range of fold seeds (default: 0 51, the 51 assignments of the paper)")
    ap.add_argument("--workers", type=int, default=1, help="processes used for fold assignments not yet on disk")
    args = ap.parse_args()
    return tuple(range(*args.seeds)), args.workers


# =============================================================================
# 14. UNIFORM BANDS (Table B.5)
# =============================================================================
BAND_DRAWS = 999
BAND_ALPHA = 0.05


def _deviations(draws, point):
    """Standard deviation of the draws and studentized centered draws."""
    residual = draws - point
    sd = float(np.std(draws, ddof=1))
    if sd <= 1e-12:
        if np.max(np.abs(residual)) > 1e-10:
            raise ArithmeticError('zero multiplier SD with nonconstant deviations')
        return sd, np.zeros(len(draws))
    return sd, residual / sd


def uniform_bands(ctx, solvers, draws=BAND_DRAWS, seed=RANDOM_SEED, alpha=BAND_ALPHA):
    """Pointwise and uniform critical values for the opt-in bounds of Specification 8, and the
    tests for a peak of the lower bound at bin 7, for one fold assignment.

    solvers: {feature set: (solver of Specification 8, quarters outside the cone)}.  One Exp(1)
    weight per woman and draw is shared by all endpoints and covariate sets and reweights the
    score means and the source shares jointly; selected vertices are held fixed.  The standard
    error of an endpoint is the standard deviation of its draws; the pointwise critical value is
    the (1 - alpha) quantile of its absolute studentized deviation; the uniform critical value
    is the (1 - alpha) quantile of the maximum absolute studentized deviation over the endpoints
    of one covariate set (critical_design) or of all covariate sets (critical_all).
    Returns (bands, tests).
    """
    spec, model = ctx.system("spec8")
    multipliers = np.random.default_rng(seed).exponential(size=(draws, ctx.n_women))
    group_sums = lambda values: np.bincount(ctx.inv, weights=values, minlength=ctx.n_women)
    weighted_quarters = multipliers @ group_sums(np.ones(ctx.n_quarters))
    if np.any(weighted_quarters <= 0):
        raise ArithmeticError('nonpositive multiplier normalizer')
    bbar = model.B.mean(axis=0)
    targets = [t for t in fine_targets(spec) if t.kind in ('src_subbin_composite', 'coarse_composite')]
    rows, tests, combined = [], [], []
    for design, (solver, n_out) in solvers.items():
        points, lower_draws, z_columns, records = {}, {}, [], []
        for t in targets:
            den = ctx.source_signal(t.source)
            share = den.mean()
            bootstrap_den = (multipliers @ group_sums(den)) / weighted_quarters
            if np.any(bootstrap_den <= 0):
                raise ArithmeticError(f'nonpositive source denominator: {t.source}')
            record = dict(feature_set=design, target=t.label, kind=t.kind, source=t.source,
                          n_outside_cone=n_out, source_share=share)
            for endpoint, sign in (('lb', -1), ('ub', 1)):
                q = np.zeros(model.A.shape[1])
                q[list(t.lower_columns)] = sign
                scores = sign * solver.score(q)
                value = scores.mean() / share
                boot = ((multipliers @ group_sums(scores)) / weighted_quarters) / bootstrap_den
                se, z = _deviations(boot, value)
                z_columns.append(z)
                record[endpoint] = value
                record['se_' + endpoint] = se
                record['critical_pointwise_' + endpoint] = float(np.quantile(np.abs(z), 1 - alpha))
                record['pooled_lp_' + endpoint] = sign * nocov_value(q, model.A, bbar) / share
                if endpoint == 'lb':
                    points[t.source], lower_draws[t.source] = value, boot
            records.append(record)
        z_design = np.column_stack(z_columns)
        c_design = float(np.quantile(np.max(np.abs(z_design), axis=1), 1 - alpha))
        for record in records:
            record['critical_design'] = c_design
        rows.extend(records)
        combined.append(z_design)
        # The lower bound of bin 7 exceeds those of BOTH neighbours (intersection-union test).
        pvals = []
        for other in ('b6n', 'b8n'):
            delta = points['b7n'] - points[other]
            draw_delta = lower_draws['b7n'] - lower_draws[other]
            se, _ = _deviations(draw_delta, delta)
            p = (1 + np.sum(draw_delta - delta >= delta)) / (draws + 1)
            pvals.append(p)
            tests.append(dict(feature_set=design, test=f'LB(b7n) > LB({other})', difference=delta,
                              bootstrap_se=se, p_value=p, draws=draws))
        tests.append(dict(feature_set=design, test='LB(b7n) exceeds both neighbors (IUT)',
                          difference=np.nan, bootstrap_se=np.nan, p_value=max(pvals), draws=draws))
    z_all = np.column_stack(combined)
    critical = float(np.quantile(np.max(np.abs(z_all), axis=1), 1 - alpha))
    for row in rows:
        row['critical_all'] = critical
        row['family_endpoints_all'] = z_all.shape[1]
    return pd.DataFrame(rows), pd.DataFrame(tests)


# =============================================================================
# 15. LaTeX: NUMBER FORMATS AND THE COMMON TABLE FRAME
# =============================================================================
def p3(v):
    """Probability with three decimals (never '-0.000')."""
    s = f"{v:.3f}"
    return "0.000" if s == "-0.000" else s


def d2(v):
    """Dollars with two decimals; the minus sign is written as a unary minus."""
    s = f"{abs(v):.2f}"
    return ("{-}" + s) if (v < 0 and s != "0.00") else s


def tex_state(label):
    """State label in math mode: b6n -> $b_{6}n$, low_b1r -> $l_{1}r$, 1r -> $1r$."""
    m = re.fullmatch(r"(low_)?b(\d)([nrup])", label)
    return rf"${'l' if m.group(1) else 'b'}_{{{m.group(2)}}}{m.group(3)}$" if m else f"${label}$"


def tex_symbol(a, b):
    """Response probability pi_{a,b} for states a and b."""
    return rf"$\pi_{{{tex_state(a)[1:-1]},{tex_state(b)[1:-1]}}}$"


def tex_int(n):
    """Integer with a thousands separator that is safe in math mode: 11109 -> 11{,}109."""
    return f"{int(n):,}".replace(",", "{,}")


def tex_bounds(r, money=False):
    """Estimated bounds [lower, upper] of a source row."""
    f = d2 if money else p3
    return rf"$[{f(r.lb)},\,{f(r.ub)}]$"


def tex_interval(r, money=False):
    """95 percent confidence interval (lower, upper) of a source row."""
    f = d2 if money else p3
    return rf"$({f(r.ci_lo)},\,{f(r.ci_hi)})$"


GAP, BLOCK_GAP = r"\addlinespace[0.55em]", r"\addlinespace[1.1em]"
GAP_ROWS = 0.55 * 8.0 / (1.10 * 9.5)   # \addlinespace[0.55em] in table rows (\scriptsize 8pt/9.5pt, \arraystretch 1.10)


def tex_span(p):
    r"""Height, in table rows, of a group of p parameters (two rows each) with the gaps between
    them.  \multirow and \ldelim count rows and ignore \addlinespace; non-integer counts need
    multirow 2.0 or later."""
    return f"{2 * p + (p - 1) * GAP_ROWS:.2f}"


def tex_table(caption, label, colspec, header, body, notes, note_size=r"\footnotesize", colsep="5.5pt",
              continued=False, spread=False, midrule=True):
    r"""The common frame of every table: full line width, estimates on the row of the labels,
    confidence intervals beneath, notes in a \parbox of the table's width.  By default the
    tabular is scaled to the line width (adjustbox); with spread=True the columns are spread out
    at the natural font size instead (tabular*).  continued=True writes a continuation page;
    midrule=False leaves the rule under the header to the caller."""
    if spread:
        opening = [rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{colspec}}}"]
        closing = [r"\end{tabular*}"]
    else:
        opening = [r"\begin{adjustbox}{width=\linewidth,center}", rf"\begin{{tabular}}{{{colspec}}}"]
        closing = [r"\end{tabular}", r"\end{adjustbox}"]
    return "\n".join([
        r"\begin{table}[p]", *([r"\ContinuedFloat"] if continued else []), r"\centering",
        rf"\caption{{\textsc{{{caption}}}}}", *([] if continued else [rf"\label{{{label}}}"]), "",
        r"\begin{minipage}{0.98\linewidth}", r"\scriptsize", rf"\setlength{{\tabcolsep}}{{{colsep}}}",
        r"\renewcommand{\arraystretch}{1.10}", "",
        *opening, r"\toprule", r"\toprule", *header, *([r"\midrule"] if midrule else []), *body, r"\bottomrule",
        *closing, "",
        r"\vspace{0.45em}", "", r"\noindent", r"\parbox{\linewidth}{%", note_size,
        r"\textit{Notes:} " + (notes if not continued else "Notes as on the first page of this table."), "}",
        r"\end{minipage}", r"\end{table}"])


def write_outputs(folder, name, source, tex):
    """Write <name>_results.csv and the LaTeX file(s) of a table script; returns the paths."""
    folder = Path(folder)
    paths = [folder / f"{name}_results.csv"]
    source.to_csv(paths[0], index=False)
    for stem, text in tex.items():
        paths.append(folder / f"{stem}.tex")
        paths[-1].write_text(text + ("" if text.endswith("\n") else "\n"), encoding="utf-8")
    for p in paths:
        print(f"  wrote {shown_path(p)}")
    return paths
