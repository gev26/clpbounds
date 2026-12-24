"""
tableB1_coverage_sim.py
=======================
Table B.1: Monte Carlo coverage of the 95 percent confidence sets in a design calibrated to
the Jobs First sample, completed coarse program (10 x 14), cross-fitted LASSO first stage
against an oracle.

Design (calibrate)
------------------
  * Covariates and panel structure are those of the sample (4,641 women, their 28 core
    covariates and their numbers of retained quarters).
  * Cell probabilities by arm come from multinomial logits of the observed coarse state on
    the covariates.  Structural shares beta0(x) >= 0 are the non-negative least-squares
    solution of A beta = b(x) with a small ridge term (RIDGE), which makes the solution
    unique, scaled down where a source capacity would bind.  The conditional moments are then
    defined as b0(x) = A beta0(x), so the program holds exactly at every x and the true bounds
    are known: they are the completed program solved at b0(x), averaged over the sample.
  * Latent response types follow a first-order Markov chain within woman whose persistence
    matches the share of successive retained quarters spent in the same state in the data
    (PERSIST_TARGET).

One replication (simulate)
--------------------------
  * 4,641 women are drawn with replacement, treatment is re-randomized, and the quarterly
    states are simulated.
  * Arm 'lasso': the assignment probability is re-estimated by a logit; the ten flow and
    capacity signals are fitted by LASSO on the 28 covariates, cross-fitted by woman with the
    tuning of helper.estimate_b0; fits are projected onto the feasible cone; vertices are
    selected by enumeration (first minimiser) and evaluated at the original signals; response
    probabilities divide by the source share.  This is the estimator of Table 2
    (helper.completed_coarse_bounds), computed on sufficient statistics by woman.
  * Each fold assignment has the interval of the application: the lower limit of the basic
    bootstrap interval of the lower endpoint and the upper limit of that of the upper endpoint
    (helper.basic_ci), from Exp(1) multipliers by woman.  With --assignments K > 1 the
    estimate and its limits are the median over K fold assignments (helper.median_interval),
    as in Tables 2 to 4.
  * Arm 'oracle': the true conditional moments and the true assignment probability; no folds.

Outputs (output/tableB1/)
-------------------------
  tableB1_results.csv            the rows of the table: true bounds, bias and coverage
  tableB1_coverage_summary.csv   the same for both arms, with Wilson intervals
  tableB1_coverage_<arm>.npz     replication-level endpoints and limits
  tableB1.tex                    the table as printed
  tableB1_coverage_sim.log
Runs with other settings than the defaults go to output/tableB1/runs/<settings>/.

Usage
-----
    python tableB1_coverage_sim.py [--reps 1000] [--bootstrap 200] [--assignments 51] [--workers 4]
Replications are computed in blocks of BLOCK with one random stream per arm and block, so the
results do not depend on the number of processes.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression, lasso_path
from joblib import Parallel, delayed, parallel_config

import helper as h

PERSIST_TARGET = 0.761             # share of successive retained quarters in the same coarse state
RIDGE = 1e-6                       # ridge term of the calibration (makes beta0 unique)
ALPHA = 0.05
BLOCK = 25                         # replications per random stream
ARMS = {'oracle': 101, 'lasso': 109}          # arm: seed
SRC_STATES = [0, 1, 2, 3, 5]       # cells with outflows: 0n, 1n, 2n, 0p, 2p
BETA_LAB = ['b(0n,1r)', 'b(0r,0n)', 'b(2n,1r)', 'b(0r,2n)', 'b(0r,1r)',
            'b(0r,1n)', 'b(1n,1r)', 'b(0r,2u)', 'b(2u,1r)']
COMP_LAB = ['TUW', 'TUWelf', 'Exit']
TARGETS = BETA_LAB + COMP_LAB
SRC_CELL = np.array([0, 3, 2, 3, 3, 3, 1, 3, 5])
DEST_CELL = np.array([4, 0, 4, 2, 4, 1, 4, 5, 4])
COMP_POS = {'TUW': (0, 3, 4, 5, 7), 'TUWelf': (0, 2, 6), 'Exit': (1, 3, 5)}
COMP_DEN = {'TUW': (0, 3), 'TUWelf': (0, 1, 2), 'Exit': (3,)}
PRINTED = [("b(0n,1r)", r"\pi_{0n,1r}"), ("b(1n,1r)", r"\pi_{1n,1r}"), ("b(2n,1r)", r"\pi_{2n,1r}"),
           ("b(0r,0n)", r"\pi_{0r,0n}"), ("b(0r,1n)", r"\pi_{0r,1n}"), ("b(0r,2n)", r"\pi_{0r,2n}"),
           ("b(0r,1r)", r"\pi_{0r,1r}"), ("b(0r,2u)", r"\pi_{0r,2u}"), ("b(2u,1r)", r"\pi_{2u,1r}"),
           ("TUW", r"\pi_{0,1+}"), ("TUWelf", r"\pi_{n,p}"), ("Exit", r"\pi_{0r,n}")]


def calibrate():
    """Calibrated population: covariates, structural shares, conditional moments, true bounds."""
    D, ebin, partic, _sr, df, person_id, _ = h.prepare_jf_data_granular()
    ebin = ebin.astype(int)
    partic = partic.astype(int)
    n = len(D)
    cell = np.full(n, -1, int)
    off, on = partic == 0, partic == 1
    cell[off & (ebin == 0)] = 0
    cell[off & (ebin >= 1) & (ebin <= 5)] = 1
    cell[off & (ebin >= 6)] = 2
    cell[on & (ebin == 0)] = 3
    cell[on & (ebin >= 1) & (ebin <= 5)] = 4
    cell[on & (ebin >= 6)] = 5

    cols = [v for v in h.COV_VARS if v in df.columns]
    X28 = df[cols].fillna(0).to_numpy(float)
    mu, sd = X28.mean(0), X28.std(0)
    sd[sd < 1e-10] = 1.0
    Z = (X28 - mu) / sd

    P = {}
    for d in (0, 1):
        m = LogisticRegression(max_iter=4000, C=1.0)
        m.fit(Z[D == d], cell[D == d])
        pr = np.zeros((n, 6))
        pr[:, m.classes_.astype(int)] = m.predict_proba(Z)
        P[d] = pr
    P0 = P[0]

    A = h.build_A_coarse()
    b_raw = (P[1] - P0)[:, [0, 1, 2, 3, 5]]
    beta0 = np.zeros((n, 9))
    # beta0 = argmin ||A beta - b||^2 + RIDGE ||beta||^2 over beta >= 0.  Without the ridge term
    # the minimiser is not unique and depends on the least-squares routine.
    A_ridge = np.vstack([A, np.sqrt(RIDGE) * np.eye(A.shape[1])])
    for i in range(n):
        beta0[i], _ = nnls(A_ridge, np.concatenate([b_raw[i], np.zeros(A.shape[1])]))

    cap_hit = 0
    for s in np.unique(SRC_CELL):
        members = np.where(SRC_CELL == s)[0]
        m_s = beta0[:, members].sum(1)
        cap_s = 0.999 * P0[:, s]
        bad = m_s > cap_s
        cap_hit += int(bad.sum())
        scale = np.ones(n)
        scale[bad] = cap_s[bad] / m_s[bad]
        beta0[:, members] *= scale[:, None]
    b0 = beta0 @ A.T

    stay = P0.copy()
    for j in range(9):
        stay[:, SRC_CELL[j]] -= beta0[:, j]
    stay = np.maximum(stay, 0.0)
    tau = np.hstack([beta0, stay])
    tau /= tau.sum(1, keepdims=True)
    TYPE_SRC = np.concatenate([SRC_CELL, np.arange(6)])
    TYPE_DEST = np.concatenate([DEST_CELL, np.arange(6)])

    order = np.argsort(person_id, kind='stable')
    pid_s = person_id[order]
    uniq, start = np.unique(pid_s, return_index=True)
    cnt = np.diff(np.append(start, n))
    n_pers = len(uniq)
    first_rows = order[start]
    if not np.array_equal(X28[order], np.repeat(X28[first_rows], cnt, axis=0)):
        raise ValueError("The simulation requires covariates that are constant within woman.")
    p_treat = float(np.array([D[order[start[k]]] for k in range(n_pers)]).mean())

    Pd_cells = np.where((D == 1)[:, None],
                        _cells_from_types(tau, TYPE_DEST),
                        _cells_from_types(tau, TYPE_SRC))
    chance = float((Pd_cells ** 2).sum(1).mean())
    rho = float(np.clip((PERSIST_TARGET - chance) / (1 - chance), 0.0, 0.99))

    # completed program: flow rows and source capacities
    A = h.completed_coarse(A, list(SRC_CELL), SRC_STATES)
    pa_x = _cells_from_types(tau, TYPE_SRC)[:, SRC_STATES]     # AFDC shares given x
    b0 = np.hstack([b0, pa_x])

    dirs, verts = [], {}
    for j in range(9):
        e = np.zeros(9)
        e[j] = 1.0
        dirs += [(BETA_LAB[j] + '+', e.copy()), (BETA_LAB[j] + '-', -e.copy())]
    for nm in COMP_LAB:
        q = np.zeros(9)
        q[list(COMP_POS[nm])] = 1.0
        dirs += [(nm + '+', q.copy()), (nm + '-', -q.copy())]
    for nm, q in dirs:
        verts[nm] = h.enumerate_dual_vertices(A, h.pad_q(q, A))
    sig_true = {nm: float(np.min(b0 @ V.T, axis=1).mean())
                for nm, V in verts.items()}
    pA_true = P0.mean(0)

    truth, beta_bar = {}, beta0.mean(0)
    for j, t in enumerate(BETA_LAB):
        den = pA_true[SRC_CELL[j]]
        truth[t] = (-sig_true[t + '-'] / den, sig_true[t + '+'] / den,
                    beta_bar[j] / den)
    for nm in COMP_LAB:
        den = pA_true[list(COMP_DEN[nm])].sum()
        pt = beta_bar[list(COMP_POS[nm])].sum() / den
        truth[nm] = (-sig_true[nm + '-'] / den, sig_true[nm + '+'] / den, pt)

    return dict(X28=X28, Z=Z, b0=b0, beta0=beta0, tau=tau,
                TYPE_SRC=TYPE_SRC, TYPE_DEST=TYPE_DEST,
                rows_sorted=order, start=start, cnt=cnt, n_pers=n_pers,
                p_treat=p_treat, rho=rho, chance=chance,
                verts=verts, truth=truth, pA_true=pA_true, cap_hit=cap_hit, A=A)


def _cells_from_types(tau, type_cell):
    """Cell probabilities implied by type probabilities."""
    out = np.zeros((len(tau), 6))
    for t in range(tau.shape[1]):
        out[:, type_cell[t]] += tau[:, t]
    return out


def prepared_design():
    """The calibrated population with the arrays that every replication uses."""
    C = calibrate()
    C['oracle_bhat'] = C['b0'] + h.projection_step(C['n_pers']) * (C['A'] @ np.ones(C['A'].shape[1]))
    C['cum_tau'] = np.cumsum(C['tau'], axis=1)[:, :-1]
    C['vertex_sets'] = [(C['verts'][t + suffix], sgn) for t in TARGETS for suffix, sgn in [('-', -1), ('+', 1)]]
    C['den_mat'] = np.column_stack([np.isin(SRC_STATES, [SRC_CELL[j]] if j < 9 else COMP_DEN[t])
                                    for j, t in enumerate(TARGETS)]).astype(float)
    for t, (lb, ub, pt) in C['truth'].items():
        if not (-1e-9 <= lb <= pt + 1e-9 and pt <= ub + 1e-9 and ub <= 1 + 1e-9):
            raise ValueError(f'infeasible calibration truth for {t}')
    return C


# ===========================================================================
# First stage on sufficient statistics by woman
# ===========================================================================
def _woman_fold(n_women, seed):
    """Fold of each simulated woman (helper.woman_folds, the rule of the application)."""
    fold = np.empty(n_women, dtype=np.int8)
    for k, (_, test) in enumerate(h.woman_folds(np.arange(n_women), K=5, seed=seed)):
        fold[test] = k
    return fold


def _lasso_path_stats(X, Ysum, Y2sum, w, scale, alphas, selected=None):
    """LASSO paths of all ten signals from the Gram matrix, the predictor-response products and
    the residual sums of squares of a quarter-level regression.  The scale is fixed at its
    value on the outer training sample; each path has its own intercept."""
    n = w.sum()
    xbar = np.average(X, weights=w, axis=0)
    ybar = Ysum.sum(axis=0) / n
    xc = X - xbar
    z = xc / scale
    gram = (z.T * w) @ z / n
    corr = z.T @ (Ysum - w[:, None]*ybar) / n
    yvar = np.maximum(Y2sum.sum(axis=0)/n - ybar**2, 0.)
    eig, U = np.linalg.eigh(gram)
    relevant = eig > np.finfo(float).eps * max(eig[-1],1.) * len(eig)
    roots = np.sqrt(eig[relevant])
    short_x = roots[:, None] * U[:,relevant].T
    short_y = (U[:,relevant].T @ corr) / roots[:,None]
    short_x = np.vstack((short_x, np.zeros(X.shape[1])))
    short_y = np.vstack((short_y, np.sqrt(np.maximum(yvar - (short_y**2).sum(axis=0),0.))))
    m = len(short_x)
    short_x = np.asfortranarray(short_x * np.sqrt(m))
    short_y = np.asfortranarray(short_y * np.sqrt(m))
    gram = np.ascontiguousarray(gram * m)
    all_coef = []
    for j in range(Ysum.shape[1]):
        penalties = alphas if selected is None else alphas[selected[j]:selected[j]+1]
        _, coef, _ = lasso_path(short_x, short_y[:, j], alphas=penalties,
                                precompute=gram, Xy=np.ascontiguousarray(m * corr[:, j]),
                                check_input=False, tol=1e-4, max_iter=4_000)
        all_coef.append(coef)
    slope = np.asarray(all_coef) / scale[None,:,None]
    intercept = ybar[:,None] - np.einsum('p,jpa->ja',xbar,slope)
    return slope, intercept


def _lasso_fit(X, quarter_y, counts, fold):
    """Cross-fitted LASSO as in helper.estimate_b0, on the simulated quarter panel.

    Outer folds hold out women.  The penalty is chosen on five consecutive blocks of the
    outer-training quarters; a woman's quarters can straddle the edge of a block, and prefix
    sums allocate her outcomes to each side.  Returns one prediction per woman.
    """
    alphas = np.logspace(-4, 1, 30)[::-1]
    predictions = np.empty((len(X), quarter_y.shape[1]))
    for k in range(5):
        train = fold != k
        x = X[train]
        w = counts[train]
        y = quarter_y[np.repeat(train, counts)]
        offsets = np.r_[0, np.cumsum(w)]
        sizes = np.full(5, len(y) // 5)
        sizes[:len(y) % 5] += 1
        boundaries = np.r_[0, np.cumsum(sizes)]
        scale = np.sqrt(np.average((x - np.average(x, weights=w, axis=0))**2,
                                   weights=w, axis=0))
        scale[scale < 1e-12] = 1.
        summed = np.vstack([np.zeros(y.shape[1]), np.cumsum(y, axis=0)])
        squared = np.vstack([np.zeros(y.shape[1]), np.cumsum(y**2, axis=0)])
        total = np.diff(summed[offsets], axis=0)
        total_sq = np.diff(squared[offsets], axis=0)
        design = np.column_stack([np.ones(len(x)), x])
        loss = np.zeros((y.shape[1], len(alphas)))
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            edges = np.clip(offsets, lo, hi)
            nval = np.diff(edges)
            valid_y = np.diff(summed[edges], axis=0)
            valid_sq = np.diff(squared[edges], axis=0)
            coef, intercept = _lasso_path_stats(
                x, total - valid_y, total_sq - valid_sq, w - nval, scale, alphas)
            # The validation Y'Y term is the same for every penalty.
            gram = (design.T * nval) @ design
            corr = design.T @ valid_y
            for j, beta in enumerate(np.concatenate([intercept[:, None, :], coef], axis=1)):
                loss[j] += ((beta * (gram @ beta)).sum(axis=0) - 2 * (corr[:, j] @ beta)) / (hi - lo)
        coef, intercept = _lasso_path_stats(
            x, total, total_sq, w, scale, alphas, selected=np.argmin(loss, axis=1))
        predictions[~train] = X[~train] @ coef[:, :, 0].T + intercept[:, 0]
    return predictions


# ===========================================================================
# One replication
# ===========================================================================
def simulate(C, stage, rng, nboot, fold_seeds):
    """One simulated sample and its estimates.

    stage is 'oracle' or 'lasso'; fold_seeds are the fold assignments of the LASSO arm (one
    estimate per seed, combined by helper.median_interval).  Returns (endpoints, diagnostics):
    endpoints has one row per target with the estimated lower and upper bound and the lower and
    upper confidence limit; diagnostics holds the achieved persistence, the mean number of
    quarters whose fit lies outside the cone, the number of quarters and the mean share of
    women outside the cone.
    """
    n = C['n_pers']
    ids = rng.integers(0, n, size=n)
    counts = C['cnt'][ids]
    first = C['rows_sorted'][C['start'][ids]]
    starts = np.r_[0,np.cumsum(counts)[:-1]]
    person = np.repeat(np.arange(n), counts)
    nr = len(person)
    Z = C['Z'][first]
    D = rng.random(n) < C['p_treat']
    cum = C['cum_tau'][first]
    u = rng.random(nr)
    refresh = rng.random(nr) >= C['rho']
    refresh[starts] = True
    idx = np.maximum.accumulate(np.where(refresh,np.arange(nr),0))
    u = u[idx]
    types = (u[:,None] > cum[person]).sum(axis=1)
    cell = np.where(D[person], C['TYPE_DEST'][types], C['TYPE_SRC'][types])
    if stage == 'oracle':
        pi = np.full(n, C['p_treat'])
    else:
        model = LogisticRegression(C=1e6,max_iter=300).fit(Z,D)
        pi = np.clip(model.predict_proba(Z)[:,1],.02,.98)
    Ysum = np.zeros((n,10))
    ycnt = np.bincount(6*person+cell, minlength=n*6).reshape(n,6)[:,SRC_STATES]
    weights = np.where(D,1/pi,-1/(1-pi))
    Ysum[:,:5] = ycnt * weights[:,None]
    Ysum[:,5:] = ycnt * np.where(D,0.,-weights)[:,None]
    if stage == 'oracle':
        fits = [(C['oracle_bhat'][first], np.zeros(n,dtype=bool))]
    elif stage == 'lasso':
        state = cell[:, None] == np.asarray(SRC_STATES)
        quarter_y = np.column_stack([state * weights[person, None],
                                     state * np.where(D, 0., -weights)[person, None]])
        x = C['X28'][first]
        fits = [h.project_rows(C['A'], _lasso_fit(x, quarter_y, counts, _woman_fold(n, seed)),
                               eps=h.projection_step(n)) for seed in fold_seeds]
    else:
        raise ValueError(stage)
    E = rng.exponential(1.,(nboot,n))
    estimates = []
    for bhat, moved in fits:
        # Covariates are constant within woman, so one vertex is selected per woman; summing her
        # signals before multiplying by it is exact and keeps all quarters.
        scores = np.empty((n,2 * len(TARGETS)))
        for j,(V,sign) in enumerate(C['vertex_sets']):
            chosen = V[np.argmin(bhat @ V.T,axis=1)]
            scores[:,j] = sign * np.einsum('ij,ij->i',chosen,Ysum)
        # The common normalization by the sum of the multipliers cancels in each ratio.
        by_person = np.column_stack([scores,Ysum[:,5:]])
        totals = by_person.sum(axis=0)
        boot = E @ by_person
        d = totals[-5:] @ C['den_mat']
        dboot = boot[:,-5:] @ C['den_mat']
        if np.min(d) <= 0 or np.min(dboot) <= 0:
            raise ArithmeticError('A simulated ratio denominator is nonpositive')
        points = totals[:-5].reshape(-1,2) / d[:,None]
        draws = boot[:,:-5].reshape(nboot,-1,2) / dboot[:,:,None]
        lo = np.array([h.basic_ci(points[t,0],draws[:,t,0],ALPHA)[0] for t in range(len(TARGETS))])
        hi = np.array([h.basic_ci(points[t,1],draws[:,t,1],ALPHA)[1] for t in range(len(TARGETS))])
        estimates.append((points[:,0], points[:,1], lo, hi))
    if len(estimates) == 1:
        lb, ub, lo, hi = estimates[0]
    else:
        lb, ub, lo, hi = h.median_interval(*(np.array(a) for a in zip(*estimates)))
    same = person[1:] == person[:-1]
    moved_quarters = np.mean([counts[moved].sum() for _, moved in fits])
    moved_women = np.mean([moved.mean() for _, moved in fits])
    return np.column_stack([lb, ub, lo, hi]), np.array([
        (cell[1:][same] == cell[:-1][same]).mean(), moved_quarters, nr, moved_women])


def run_block(design, arm, block, reps, nboot, fold_seeds):
    """Replications of one block of one arm, from the random stream of (arm seed, block)."""
    rng = np.random.default_rng([ARMS[arm], block])
    endpoints = np.empty((reps, len(TARGETS), 4))
    diagnostics = np.empty((reps, 4))
    for i in range(reps):
        endpoints[i], diagnostics[i] = simulate(design, arm, rng, nboot, fold_seeds)
    return arm, block, endpoints, diagnostics


# ===========================================================================
# Summary and table
# ===========================================================================
def wilson(p, n):
    """95 percent Wilson interval of a proportion p estimated from n replications."""
    z = h.Z975
    center = (p+z*z/(2*n))/(1+z*z/n)
    radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return center-radius,center+radius


def summarize(C, arm, arr, diagn, nboot, n_assign):
    """Bias and coverage of one arm, one row per target."""
    nrep = len(arr)
    rows=[]
    for j,t in enumerate(TARGETS):
        lb,ub,point = C['truth'][t]
        low,high,lo,hi = arr[:,j,:].T
        cs = np.mean((lo<=lb)&(hi>=ub))
        wlo,whi = wilson(cs,nrep)
        rows.append(dict(arm=arm, seed=ARMS[arm], target=t, truth_lb=lb, truth_ub=ub, truth_point=point,
            bias_lb=low.mean()-lb, bias_ub=high.mean()-ub, cov_lb=np.mean(lo<=lb), cov_ub=np.mean(hi>=ub),
            cov_set=cs, cov_set_wilson_lo=wlo, cov_set_wilson_hi=whi,
            cov_point=np.mean((lo<=point)&(hi>=point)),
            achieved_persistence=diagn[:,0].mean(),
            mean_share_quarters_outside_cone=diagn[:,1].sum()/diagn[:,2].sum(),
            mean_share_women_outside_cone=diagn[:,3].mean(),
            replications=nrep, n_boot=nboot, fold_assignments=n_assign if arm == 'lasso' else 0, alpha=ALPHA))
    return rows


def latex(summary):
    """Table B.1: cross-fitted LASSO beside the oracle."""
    lasso = summary[summary.arm == 'lasso'].set_index('target')
    oracle = summary[summary.arm == 'oracle'].set_index('target')
    reps, draws, k = int(lasso.replications.iloc[0]), int(lasso.n_boot.iloc[0]), int(lasso.fold_assignments.iloc[0])
    span = lambda x: f"{100 * x.min():.1f}--{100 * x.max():.1f}"
    body = []
    for i, (t, sym) in enumerate(PRINTED):
        r, o = lasso.loc[t], oracle.loc[t]
        if i:
            body.append(h.BLOCK_GAP if i == 9 else h.GAP)
        vals = [r.truth_lb, r.truth_ub, r.bias_lb, r.bias_ub, r.cov_lb, r.cov_ub, r.cov_set, o.cov_set]
        body.append(" & ".join([f"${sym}$"] + [f"${h.p3(v)}$" for v in vals]) + r" \\")
        body.append(" & " * 7 + rf"$({r.cov_set_wilson_lo:.3f},\,{r.cov_set_wilson_hi:.3f})$ & "
                    rf"$({o.cov_set_wilson_lo:.3f},\,{o.cov_set_wilson_hi:.3f})$ \\")
    folds = ("a random assignment of the women to five folds" if k == 1 else
             rf"the median over ${k}$ random assignments of the women to five folds, with the confidence limits of "
             r"Tables~\ref{tab:main_completed_lasso} to \ref{tab:welfare_main}")
    notes = (
        rf"Each arm uses {reps:,} replications, 4,641 women drawn with replacement with their retained quarters, and "
        rf"{draws} woman-level exponential multipliers. The first stage is LASSO on the 28 core covariates, cross-fitted "
        r"by woman, with the penalty chosen by five-fold cross-validation within each training sample; each estimate "
        rf"uses {folds}. The assignment probability is re-estimated by a logit in every replication. Fitted moments are "
        r"projected onto the feasible cone before the dual vertices are selected (on average "
        rf"{100 * lasso.mean_share_women_outside_cone.iloc[0]:.0f} percent of women per replication have a fitted vector "
        r"outside the cone). Bias is the mean of the estimated endpoint minus the true endpoint. Coverage refers to the "
        r"lower limit, upper limit, and entire identified set (Set); the limits are the lower limit of the equal-tailed "
        r"95 percent basic bootstrap interval of the lower endpoint and the upper limit of that of the upper endpoint. "
        r"Parentheses below set coverage give 95 percent Wilson intervals for Monte Carlo precision. The oracle uses the "
        r"true conditional moments and the true assignment probability. Endpoints and limits are not censored to $[0,1]$. "
        rf"Oracle whole-set coverage is {span(oracle.cov_set)}\%. Cross-fitted LASSO yields {span(lasso.cov_set)}\% "
        r"coverage.")
    header = [r" & \multicolumn{2}{c}{True bounds} & \multicolumn{2}{c}{LASSO bias} & \multicolumn{3}{c}{LASSO coverage} "
              r"& Oracle coverage \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-9}",
              r"Symbol & LB & UB & LB & UB & LB & UB & Set & Set \\"]
    caption = (r"Monte Carlo coverage of the 95\% confidence sets: Jobs First calibrated coarse design, "
               r"cross-fitted LASSO")
    return h.tex_table(caption, "tab:mc_coverage", "lcccccccc@{}", header, body, notes, spread=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reps', type=int, default=1000, help='replications per arm')
    ap.add_argument('--bootstrap', type=int, default=h.N_DRAWS, help='multiplier draws per replication')
    ap.add_argument('--assignments', type=int, default=len(h.FOLD_SEEDS),
                    help='fold assignments per replication of the LASSO arm (fold seeds 0, 1, ...)')
    ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 4))
    args = ap.parse_args()
    if min(args.reps, args.bootstrap, args.assignments, args.workers) < 1:
        ap.error('reps, bootstrap, assignments and workers must be positive')
    out = Path(h.output_dir('tableB1'))
    default = (args.reps, args.bootstrap, args.assignments) == (1000, h.N_DRAWS, len(h.FOLD_SEEDS))
    if not default:
        out = out / 'runs' / f'M{args.reps}_B{args.bootstrap}_K{args.assignments}'
        out.mkdir(parents=True, exist_ok=True)
    h.start_log(__file__, str(out))
    fold_seeds = list(h.FOLD_SEEDS[:args.assignments]) if args.assignments <= len(h.FOLD_SEEDS) else list(range(args.assignments))
    print(f'{args.reps} replications, {args.bootstrap} multiplier draws, {args.assignments} fold assignment(s) per '
          f'replication of the LASSO arm, {args.workers} process(es).')
    C = prepared_design()
    print(f"Calibration: {C['n_pers']} women, {len(C['b0'])} quarters, share assigned to Jobs First {C['p_treat']:.6f}, "
          f"Markov persistence parameter {C['rho']:.6f}; {C['cap_hit']} woman-quarter source capacities scaled.")
    print(f"Dual vertices by direction: {[(k, len(v)) for k, v in C['verts'].items()]}")
    blocks = [(b, min(BLOCK, args.reps - b * BLOCK)) for b in range((args.reps + BLOCK - 1) // BLOCK)]
    tasks = [delayed(run_block)(C, arm, b, size, args.bootstrap, fold_seeds) for arm in ('lasso', 'oracle') for b, size in blocks]
    results, start = {}, time.monotonic()
    with parallel_config(backend='loky', inner_max_num_threads=1):
        for arm, block, arr, diag in Parallel(n_jobs=min(args.workers, len(tasks)), return_as='generator_unordered')(tasks):
            results[(arm, block)] = (arr, diag)
            done = sum(1 for a, _ in results if a == arm)
            if done % 8 == 0 or done == len(blocks):
                print(f'  {arm}: {done}/{len(blocks)} blocks, elapsed {time.monotonic() - start:.0f}s', flush=True)
    rows = []
    for arm in ARMS:
        arr = np.concatenate([results[(arm, b)][0] for b, _ in blocks])
        diag = np.concatenate([results[(arm, b)][1] for b, _ in blocks])
        np.savez_compressed(out / f'tableB1_coverage_{arm}.npz', LB=arr[:, :, 0], UB=arr[:, :, 1], LO=arr[:, :, 2],
                            HI=arr[:, :, 3], truth=np.array([C['truth'][t] for t in TARGETS]), targets=TARGETS,
                            achieved_persistence=diag[:, 0], quarters_outside_cone=diag[:, 1], n_quarters=diag[:, 2].astype(int),
                            share_women_outside_cone=diag[:, 3], n_boot=args.bootstrap, replications=args.reps,
                            seed=ARMS[arm], block=BLOCK, fold_seeds=np.array(fold_seeds if arm == 'lasso' else []))
        rows += summarize(C, arm, arr, diag, args.bootstrap, args.assignments)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / 'tableB1_coverage_summary.csv', index=False)
    lasso, oracle = (summary[summary.arm == a].set_index('target') for a in ('lasso', 'oracle'))
    order = [t for t, _ in PRINTED]
    table = lasso.loc[order, ['truth_lb', 'truth_ub', 'bias_lb', 'bias_ub', 'cov_lb', 'cov_ub', 'cov_set',
                              'cov_set_wilson_lo', 'cov_set_wilson_hi']].add_prefix('lasso_')
    table = table.rename(columns={'lasso_truth_lb': 'truth_lb', 'lasso_truth_ub': 'truth_ub'})
    for field in ('cov_set', 'cov_set_wilson_lo', 'cov_set_wilson_hi'):
        table['oracle_' + field] = oracle.loc[order, field]
    table.insert(0, 'target', [t.replace('b(', 'pi(') for t in order])
    pd.set_option('display.width', 220)
    print(table.round(3).to_string(index=False))
    below = [(arm, t) for arm, d in (('lasso', lasso), ('oracle', oracle)) for t in order if d.loc[t, 'cov_set_wilson_hi'] < 0.95]
    print('Rows whose Wilson interval for set coverage lies entirely below 0.95:', below or 'none')
    h.write_outputs(out, 'tableB1', table, {'tableB1': latex(summary)})


if __name__ == '__main__':
    main()
