"""
table1_clp_ols.py
=================
Table 1: bounds on response probabilities, Jobs First, coarse 5 x 9 program (flow balance
only), full-sample OLS first stage.

Estimator
---------
  * Sample: 29,662 woman-quarters of 4,641 women (Kline and Tartari 2016 sample, quarters 1-7).
  * First stage: OLS of each of the five flow signals on the 28 core covariates, fitted on the
    full panel without cross-fitting (helper.ols_full).
  * For each direction q all vertices of {nu : A'nu >= q} are enumerated and every
    woman-quarter gets the first minimiser of nu' b_hat(X_i); the score is nu' B_i
    (helper.flow_only_bounds).
  * Targets: the nine transitions and the three composite margins of Kline and Tartari.  Each
    bound is a response probability: score mean / Horvitz-Thompson AFDC share of the source
    state(s).
  * Confidence intervals: Exp(1) multipliers by woman, 200 draws, seed 42, shared by all
    targets and applied jointly to numerator and denominator; equal-tailed basic bootstrap
    interval of each endpoint; the interval of the identified set runs from the lower limit of
    the lower endpoint to the upper limit of the upper endpoint.

Outputs (output/table1/)
------------------------
  table1_results.csv   one row per target and column (estimate; Kline and Tartari's Table 5)
  table1.tex           the table as printed (eight rows)
  table1_clp_ols.log   console output

Usage
-----
    python table1_clp_ols.py            (about one minute)
"""
import numpy as np
import pandas as pd

import helper as h

PRINTED = [  # target, cells "AFDC state & JF state & symbol"
    ("pi(0n->1r)", r"$0n$ & $1r$ & $\pi_{0n,1r}$"), ("pi(1n->1r)", r"$1n$ & $1r$ & $\pi_{1n,1r}$"),
    ("pi(2n->1r)", r"$2n$ & $1r$ & $\pi_{2n,1r}$"), ("pi(0r->2u)", r"$0r$ & $2u$ & $\pi_{0r,2u}$"),
    ("pi(2u->1r)", r"$2u$ & $1r$ & $\pi_{2u,1r}$"),
    ("TUW", r"\makecell[l]{Not working} & \makecell[l]{Working} & $\pi_{0,1+}$"),
    ("TUWelf", r"\makecell[l]{Off welfare} & \makecell[l]{On welfare} & $\pi_{n,p}$"),
    ("Exit 0r", r"\makecell[l]{On welfare,\\not working} & \makecell[l]{Off welfare} & $\pi_{0r,n}$"),
]
CAPTION = r"Bounds on response probabilities: original earnings partition ($5 \times 9$ linear program), full-sample OLS"
NOTES = (
    r"Number of state refers to earnings level, with $0$ indicating no earnings, $1$ indicating earnings below three "
    r"times the monthly FPL, $2$ indicating earnings above three times the monthly FPL, and $1+$ indicating positive "
    r"earnings. $n$ indicates welfare nonparticipation, $r$ indicates welfare participation with truthful reporting of "
    r"earnings, $u$ indicates welfare participation with underreporting of earnings, and $p$ indicates welfare "
    r"participation irrespective of reporting. Numbers in braces are estimated lower and upper bounds and clipped to "
    r"$[0,1]$ when needed. Kline \& Tartari reported bounds column reproduces the corresponding estimates from their "
    r"Table 5. For set-identified rows, the reported 95 percent confidence interval is the union of the lower- and "
    r"upper-bound confidence intervals, each following the conservative multiplier-bootstrap procedure described in "
    r"Section~\ref{sec:overview}, via the person-clustered \(\operatorname{Exp}(1)\) multiplier bootstrap with 200 draws. "
    r"The results report the full-panel, no-split estimates with OLS first-stage. Each composite bound is obtained by "
    r"setting the vector $q$ to one on the coordinates of the sub-bins that compose the coarse bin and to zero elsewhere "
    r"(see Appendix~\ref{subsec:blocks}).")


def source_table(ctx):
    """Estimates of the flow-only program with a full-sample OLS first stage, and the published benchmark."""
    flow, levels = ctx.signals_c[:, :5], ctx.signals_c[:, 5:]
    fit = h.ols_full(flow, ctx.X("base"))
    res = h.flow_only_bounds(h.build_A_coarse(), flow, fit, levels, ctx.pid, ctx.draws, ctx.boot_seed)
    est = pd.DataFrame(dict(
        table="1", target=res.target, column="OLS full sample", unit="probability",
        lb_raw=res.lb, ub_raw=res.ub, ci_lo_raw=res.lb_ci_lo, ci_hi_raw=res.ub_ci_hi,
        lb_ci_lo=res.lb_ci_lo, lb_ci_hi=res.lb_ci_hi, ub_ci_lo=res.ub_ci_lo, ub_ci_hi=res.ub_ci_hi,
        source_share=res.source_share, n_vertices_lb=res.n_vertices_lb, n_vertices_ub=res.n_vertices_ub))
    kt = h.kt_published_coarse()
    pub = pd.DataFrame(dict(table="1", target=kt.target, column="Kline-Tartari Table 5", unit="probability",
                            lb_raw=kt.kt_lb_published, ub_raw=kt.kt_ub_published, ci_lo_raw=np.nan, ci_hi_raw=np.nan))
    return h.displayed(pd.concat([est, pub], ignore_index=True))


def latex(src):
    cell = src.set_index(["target", "column"])
    lines = [r"\begin{table}[p]", r"\centering", rf"\caption{{\textsc{{{CAPTION}}}}}", r"\label{tab:main}", "",
             r"\begin{minipage}{0.98\linewidth}", r"\scriptsize", r"\setlength{\tabcolsep}{5.5pt}",
             r"\renewcommand{\arraystretch}{1.10}", "", r"\begin{adjustbox}{width=\linewidth,center}",
             r"\begin{tabular}{@{}lc llcccc@{}}", r"\toprule", r"\toprule", r"\multicolumn{2}{c}{}",
             r"& \multicolumn{2}{c}{State occupied under}", r"& & & & \multicolumn{1}{c}{95 percent CI} \\",
             r"\cmidrule(lr){3-4}", r"\cmidrule(lr){8-8}", r"\multicolumn{2}{l}{Response type}", "& AFDC", "& JF",
             "& Symbol", r"& \makecell[c]{Kline \& Tartari\\reported bounds}", r"& \makecell[c]{Our\\estimate}", r"& \\",
             r"\midrule", "", r"\multicolumn{8}{@{}l}{\textit{}} \\[0.25em]", ""]
    for i, (target, states) in enumerate(PRINTED):
        r, k = cell.loc[(target, "OLS full sample")], cell.loc[(target, "Kline-Tartari Table 5")]
        if i == 0:
            lead = "\\multirow{5}{*}{Detailed}\n& \\ldelim\\{{5}{*}"
        elif i == 5:
            # the last composite row has a two-line label, so the group is four rows high
            lead = "\\addlinespace[0.9em]\n\n\\multirow{4}{*}{Composite}\n& \\ldelim\\{{4}{*}"
        else:
            lead = "&"
        point = target == "TUW"                  # point identified: one number in each column
        published = rf"${h.p3(k.lb)}$" if point else rf"$\{{{h.p3(k.lb)},\,{h.p3(k.ub)}\}}$"
        estimate = rf"${h.p3(r.lb)}$" if point else rf"$\{{{h.p3(r.lb)},\,{h.p3(r.ub)}\}}$"
        interval = rf"$[{h.p3(r.ci_lo)},\,{h.p3(r.ci_hi)}]$"
        lines += [lead, "& " + states, "& " + published, "& " + estimate, "& " + interval + r" \\", ""]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", "", r"\vspace{0.45em}", "", r"\noindent",
              r"\parbox{\linewidth}{%", r"\footnotesize", r"\textit{Notes:} " + NOTES, "}", r"\end{minipage}", r"\end{table}"]
    return "\n".join(lines)


def main():
    out = h.output_dir("table1")
    h.start_log(__file__, out)
    ctx = h.context(verbose=True)
    print(f"Table 1: flow-only 5 x 9 program, full-sample OLS on {ctx.X('base').shape[1]} covariates; "
          f"{ctx.n_quarters:,} woman-quarters, {ctx.n_women:,} women; {ctx.draws} multiplier draws, seed {ctx.boot_seed}")
    src = source_table(ctx)
    est = src[src.column == "OLS full sample"]
    print(est[["target", "lb_raw", "ub_raw", "ci_lo_raw", "ci_hi_raw", "n_vertices_lb", "n_vertices_ub"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    h.write_outputs(out, "table1", src, {"table1": latex(src)})


if __name__ == "__main__":
    main()
