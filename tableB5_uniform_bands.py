"""
tableB5_uniform_bands.py
========================
Table B.5: pointwise and uniform confidence bands for the opt-in lower bounds of Specification
8 (completed 31 x 51 program), and tests for a local peak of the lower bound at bin 7.

For one assignment of the women to folds (helper.uniform_bands)
---------------------------------------------------------------
  * Estimates: the lower and upper bounds of the ten opt-in responses of Table 3, with 28 core
    and with 255 expanded covariates.
  * 999 multiplier draws, seed 42: one Exp(1) weight per woman, shared by all endpoints and
    both covariate sets, reweighting the score means and the source shares jointly; selected
    dual vertices and propensity weights are held fixed.
  * Standard error: standard deviation of the bootstrap estimates.  Pointwise critical value:
    95th percentile of the absolute studentized deviation of the endpoint.  Uniform critical
    value: 95th percentile of the maximum absolute studentized deviation over all 40 endpoints
    (ten responses, two endpoints, two covariate sets).
  * Tests: Delta_7j = L_7 - L_j for j = 6, 8, where L_j is the lower bound of bin j; one-sided
    p-value of the null Delta_7j <= 0 from the draws; the joint null "Delta_76 <= 0 or
    Delta_78 <= 0" has the larger of the two p-values (intersection-union test).

Over the fold assignments --seeds (51 in the paper)
----------------------------------------------------
  estimate        median over assignments of the lower bound
  standard error  sqrt( median_s { se_s^2 + (estimate_s - median estimate)^2 } )
  band            median estimate -/+ median_s { c_s sqrt(se_s^2 + (estimate_s - median estimate)^2) },
                  c_s the pointwise or uniform critical value of assignment s
  contrasts       median over assignments of the difference computed within an assignment
  p-values        twice the median over assignments of the p-value, at most one.  A median of
                  p-values is not itself a p-value; twice the median is valid whatever the
                  dependence between assignments (Meinshausen, Meier and Buehlmann 2009).  The
                  median, minimum, maximum and the share below 0.05 are kept in the tests file

Outputs (output/tableB5/)
-------------------------
  tableB5_results.csv   bands for all ten responses and both covariate sets
  tableB5_tests.csv     the three tests for each covariate set
  tableB5.tex           the table as printed (the three bins above the poverty cutoff)
  tableB5_uniform_bands.log
Per-assignment bands and tests are read from output/fold_assignments/granular/ (shared with
table3_B3_clp_granular.py and table4_B4_welfare.py).

Usage
-----
    python tableB5_uniform_bands.py [--seeds 0 51] [--workers 4]
"""
import numpy as np
import pandas as pd

import helper as h

PRINTED = ["b6n", "b7n", "b8n"]
NAMES = {"base": "core", "econ": "expanded"}


def aggregate(bands, tests):
    """Median over fold assignments of the lower bounds, their standard errors and bands, and of the p-values."""
    n = int(bands.fold_seed.nunique())
    out = []
    for (fs, source), g in bands.groupby(["feature_set", "source"], sort=False):
        est, se = g.lb.to_numpy(float), g.se_lb.to_numpy(float)
        med = float(np.median(est))
        spread = np.sqrt(se ** 2 + (est - med) ** 2)
        r_pt = float(np.median(g.critical_pointwise_lb.to_numpy(float) * spread))
        r_un = float(np.median(g.critical_all.to_numpy(float) * spread))
        out.append(dict(feature_set=fs, source=source, target=g.target.iloc[0], lb_raw=med,
                        se=float(np.sqrt(np.median(spread ** 2))),
                        pointwise_lo_raw=med - r_pt, pointwise_hi_raw=med + r_pt,
                        uniform_lo_raw=med - r_un, uniform_hi_raw=med + r_un,
                        lb_min=est.min(), lb_max=est.max(), se_median_single=float(np.median(se)),
                        n_outside_cone_median=float(g.n_outside_cone.median()), n_assignments=n))
    src = pd.DataFrame(out)
    for c in ("lb", "pointwise_lo", "pointwise_hi", "uniform_lo", "uniform_hi"):
        src[c] = src[c + "_raw"].clip(0, 1)
    crit = bands.groupby("fold_seed").critical_all.first()
    src["critical_uniform_median"], src["critical_uniform_min"], src["critical_uniform_max"] = \
        crit.median(), crit.min(), crit.max()
    tout = []
    for (fs, test), g in tests.groupby(["feature_set", "test"], sort=False):
        d, se = g.difference.to_numpy(float), g.bootstrap_se.to_numpy(float)
        med = float(np.median(d)) if np.isfinite(d).all() else np.nan
        tout.append(dict(feature_set=fs, test=test, difference=med,
                         se=float(np.sqrt(np.median(se ** 2 + (d - med) ** 2))) if np.isfinite(med) else np.nan,
                         p_value=float(min(1.0, 2 * g.p_value.median())), p_median=float(g.p_value.median()),
                         p_min=float(g.p_value.min()), p_max=float(g.p_value.max()),
                         share_p_below_05=float((g.p_value < 0.05).mean()), n_assignments=n))
    return src, pd.DataFrame(tout), crit


def latex(src, tsrc, crit):
    by = {fs: src[src.feature_set == fs].set_index("source") for fs in ("base", "econ")}
    n = int(src.n_assignments.iloc[0])
    body, marked = [], []
    for k, s in enumerate(PRINTED):
        cells = []
        for fs in ("base", "econ"):
            r = by[fs].loc[s]
            flag = r.lb_raw < -0.0005            # negative before clipping
            if flag:
                marked.append((fs, r.lb_raw))
            cells += [f"{h.p3(r.lb)}{'$^{\\dagger}$' if flag else ''} ({h.p3(r.se)})",
                      rf"$[{h.p3(r.pointwise_lo)},\,{h.p3(r.pointwise_hi)}]$",
                      rf"$[{h.p3(r.uniform_lo)},\,{h.p3(r.uniform_hi)}]$"]
        if k:
            body.append(h.GAP)
        body.append(" & ".join([h.tex_symbol(s, "1r")] + cells) + r" \\")
    t = {fs: tsrc[tsrc.feature_set == fs].reset_index(drop=True) for fs in ("base", "econ")}
    panel_b = [r"\addlinespace[0.5em]", r"\midrule",
               r"\multicolumn{7}{@{}l}{\textit{Panel B. Tests for a local peak in the opt-in lower bound at bin 7}} \\",
               r"\addlinespace[0.25em]",
               r"Contrast & Estimate (SE) & \multicolumn{2}{c}{One-sided $p$-value} & Estimate (SE) & "
               r"\multicolumn{2}{c}{One-sided $p$-value} \\", h.GAP]
    for i, name in enumerate((r"$\Delta_{76}$", r"$\Delta_{78}$")):
        panel_b.append(" & ".join([name] + [x for fs in ("base", "econ") for x in
                       (f"{h.p3(t[fs].difference[i])} ({h.p3(t[fs].se[i])})",
                        rf"\multicolumn{{2}}{{c}}{{{h.p3(t[fs].p_value[i])}}}")]) + r" \\")
        panel_b.append(h.GAP)
    panel_b.append("Joint peak test & " + " & ".join(
        rf"\multicolumn{{3}}{{c}}{{Intersection--union $p={h.p3(t[fs].p_value[2])}$}}" for fs in ("base", "econ")) + r" \\")
    dagger = "; ".join(f"{v:.3f} with {NAMES[fs]} covariates" for fs, v in marked)
    outside = {fs: int(round(by[fs].n_outside_cone_median.iloc[0])) for fs in by}
    notes = (
        r"State labels follow \citet{KT}. Panel~A reports lower bounds on the probability of entering assistance under "
        r"Jobs First, conditional on the woman's earnings category off assistance under AFDC, in the completed "
        r"$31\times51$ design (Table~\ref{tab:granular-lasso-bounds}; Specification~8, Panel~H of "
        r"Table~\ref{tab:pi_bounds_modeD}). The $1n$ and $2n$ rows of that table pool the five positive-earnings bins at "
        r"or below the poverty cutoff and the three bins above it; this table prints the three bins above the cutoff, and "
        r"the bands for all ten transitions are in the replication package. The LASSO first stage uses 28 core or 255 "
        r"expanded covariates and five-fold cross-fitting by woman. Dual vertices are selected at fitted moments projected "
        r"onto the feasible cone of the completed program and are evaluated at the original signals of all 29,662 "
        r"quarters; across fold assignments, the median number of quarters whose fit lies outside the cone is "
        + rf"${h.tex_int(outside['base'])}$ with core and ${h.tex_int(outside['econ'])}$ with expanded covariates."
        + r" All ratios use the observed Horvitz--Thompson source share. For each assignment of the women to five folds, "
        r"inference uses 999 exponential multiplier draws: each draw assigns one $\operatorname{Exp}(1)$ weight to each "
        r"woman and applies it to all her quarters, endpoints and covariate sets, reweighting the score means and the "
        r"source shares jointly and holding the selected vertices and the propensity weights fixed; the standard error is "
        r"the standard deviation of the bootstrap estimates, the pointwise critical value is the 95th percentile of the "
        r"absolute standardized deviation of the endpoint, and the uniform critical value is the 95th percentile of the "
        r"maximum absolute standardized deviation across all 40 endpoints (ten transitions, two endpoints, two covariate "
        rf"sets). Each estimate is the median over ${n}$ random assignments; its standard error and bands add the "
        r"variation of the estimate across assignments to the bootstrap variance, adapting the median method of "
        r"\citet{chernozhukov2016double}. The median uniform critical value is "
        rf"{crit.median():.3f} (range {crit.min():.3f} to {crit.max():.3f}). Estimates and band limits are clipped to "
        r"$[0,1]$ after inference"
        + (rf"; $\dagger$ marks an estimate that is negative before clipping ({dagger})" if marked else "") + ". "
        r"In Panel~B, $L_j$ denotes the lower bound on $\pi_{b_{j}n,1r}$ and $\Delta_{7j}=L_7-L_j$ for $j\in\{6,8\}$. "
        r"Each one-sided test has null $\Delta_{7j}\le 0$; the joint test has null $\Delta_{76}\le 0$ or "
        r"$\Delta_{78}\le 0$ and its $p$-value is the larger of the two. Each contrast is the median over the fold "
        r"assignments of the difference computed within an assignment, so it need not equal the difference of the medians "
        r"in Panel~A. A median of $p$-values is not itself a $p$-value; the reported $p$-value is twice the median over the "
        r"fold assignments (at most one), which is valid whatever the dependence between assignments.")
    header = [r" & \multicolumn{3}{c}{Core LASSO} & \multicolumn{3}{c}{Expanded LASSO} \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
              r"Symbol & Lower bound (SE) & Pointwise & Uniform & Lower bound (SE) & Pointwise & Uniform \\"]
    panel_a = [r"\multicolumn{7}{@{}l}{\textit{Panel A. Estimated lower bounds and 95 percent confidence bands}} \\",
               r"\addlinespace[0.25em]"]
    return h.tex_table("Pointwise and uniform confidence bands for opt-in lower bounds in Jobs First",
                       "tab:uniform_bands", "@{}lcccccc@{}", header, panel_a + body + panel_b, notes)


def main():
    seeds, workers = h.seed_arguments(__doc__)
    out = h.output_dir("tableB5")
    h.start_log(__file__, out)
    h.context(verbose=True)
    frames = h.fold_assignments("granular", seeds, workers)
    src, tsrc, crit = aggregate(frames["bands"], frames["tests"])
    pd.set_option("display.width", 200)
    print(src[["feature_set", "source", "lb", "se", "pointwise_lo", "pointwise_hi", "uniform_lo", "uniform_hi"]]
          .round(3).to_string(index=False))
    print(tsrc.round(3).to_string(index=False))
    print(f"uniform critical value over {len(crit)} fold assignments: median {crit.median():.3f}, "
          f"range {crit.min():.3f} to {crit.max():.3f}")
    tsrc.to_csv(f"{out}/tableB5_tests.csv", index=False)
    h.write_outputs(out, "tableB5", src, {"tableB5": latex(src, tsrc, crit)})


if __name__ == "__main__":
    main()
