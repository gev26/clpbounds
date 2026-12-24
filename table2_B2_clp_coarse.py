"""
table2_B2_clp_coarse.py
=======================
Table 2 and Table B.2: bounds on response probabilities, Jobs First, completed coarse program
(10 x 14: the five flow-balance rows of Table 1 plus one capacity row per source state),
cross-fitted LASSO first stage.

Estimator (helper.completed_coarse_bounds)
------------------------------------------
  * First stage: LASSO of each of the ten signals on the 28 core or 255 expanded covariates,
    five-fold cross-fitting by woman (Table 2; "GroupKFold" columns of Table B.2) or by
    woman-quarter ("KFold" columns of Table B.2).
  * The fitted moments are projected onto the feasible cone {A z : z >= 0} and shifted by
    eps * A 1; the dual vertex optimal at that point is evaluated at the original signals.
  * "Without covariates": the same estimator with a constant first stage; it equals the
    completed program solved at the pooled moments.
  * Every cross-fitted cell is the median over the fold assignments --seeds (51 in the paper),
    with the interval rule of helper.median_over_assignments.

Outputs (output/table2_B2/)
---------------------------
  table2_B2_results.csv    every cell: raw and printed endpoints and interval limits
  table2.tex, tableB2.tex  the tables as printed
  table2_B2_clp_coarse.log console output
Per-assignment cells are kept in output/fold_assignments/coarse/.

Usage
-----
    python table2_B2_clp_coarse.py [--seeds 0 51] [--workers 4]
About 2 minutes per fold assignment and process.
"""
import pandas as pd

import helper as h

TABLE2_ROWS = [  # target, "AFDC state & JF state & symbol", second line of the state text
    ("pi(0n->1r)", r"$0n$ & $1r$ & $\pi_{0n,1r}$", " &  & "), ("pi(1n->1r)", r"$1n$ & $1r$ & $\pi_{1n,1r}$", " &  & "),
    ("pi(2n->1r)", r"$2n$ & $1r$ & $\pi_{2n,1r}$", " &  & "), ("pi(0r->2u)", r"$0r$ & $2u$ & $\pi_{0r,2u}$", " &  & "),
    ("pi(2u->1r)", r"$2u$ & $1r$ & $\pi_{2u,1r}$", " &  & "),
    ("TUW", r"Not working & Working & $\pi_{0,1+}$", " &  & "), ("TUWelf", r"Off welfare & On welfare & $\pi_{n,p}$", " &  & "),
    ("Exit 0r", r"On welfare, & Off welfare & $\pi_{0r,n}$", "not working &  & "),
]
TABLEB2_ROWS = [("pi(0n->1r)", r"\pi_{0n,1r}"), ("pi(1n->1r)", r"\pi_{1n,1r}"), ("pi(2n->1r)", r"\pi_{2n,1r}"),
                ("pi(0r->0n)", r"\pi_{0r,0n}"), ("pi(0r->1n)", r"\pi_{0r,1n}"), ("pi(0r->2n)", r"\pi_{0r,2n}"),
                ("pi(0r->1r)", r"\pi_{0r,1r}"), ("pi(0r->2u)", r"\pi_{0r,2u}"), ("pi(2u->1r)", r"\pi_{2u,1r}"),
                ("TUW", r"\pi_{0,1+}"), ("TUWelf", r"\pi_{n,p}"), ("Exit 0r", r"\pi_{0r,n}")]
TABLEB2_COLUMNS = [("none", "No covariates"), ("groupkfold", "LASSO core"), ("kfold", "LASSO core"),
                   ("groupkfold", "LASSO expanded"), ("kfold", "LASSO expanded")]
STATES = (r"Earnings codes $0,1,2$ denote zero, positive earnings at or below the quarterly poverty cutoff, and earnings "
          r"above the cutoff; $1+$ denotes positive earnings. $n,r,u,p$ denote nonparticipation, truthful participation, "
          r"participation with underreporting, and participation irrespective of reporting")


def latex_table2(src, n, n_outside):
    cell = src.set_index(["scheme", "target", "column"])
    kt = h.kt_published_coarse().set_index("target")
    header = [r"\multicolumn{2}{c}{} & \multicolumn{2}{c}{State occupied under} & & & \multicolumn{2}{c}{Completed LP} \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){7-8}",
              r"\multicolumn{2}{l}{Response type} & AFDC & JF & Symbol & \makecell[c]{Kline \& Tartari\\reported bounds} & "
              r"\makecell[c]{Without\\covariates} & \makecell[c]{LASSO\\(core)} \\"]
    body = []
    for i, (target, states, second) in enumerate(TABLE2_ROWS):
        lead = (rf"\multirow{{{h.tex_span(5)}}}{{*}}{{Detailed}} & \ldelim\{{{{{h.tex_span(5)}}}{{*}}" if i == 0 else
                rf"\multirow{{{h.tex_span(3)}}}{{*}}{{Composite}} & \ldelim\{{{{{h.tex_span(3)}}}{{*}}" if i == 5 else " & ")
        published = rf"$[{h.p3(kt.kt_lb_published[target])},\,{h.p3(kt.kt_ub_published[target])}]$"
        cells = [cell.loc[("none", target, "No covariates")], cell.loc[("groupkfold", target, "LASSO core")]]
        body.append(f"{lead} & {states} & " + " & ".join([published] + [h.tex_bounds(c) for c in cells]) + r" \\")
        body.append(" &  & " + second + " & " + " & ".join([""] + [h.tex_interval(c) for c in cells]) + r" \\")
        body += [h.BLOCK_GAP] if i == 4 else [h.GAP] if i < len(TABLE2_ROWS) - 1 else []
    notes = (
        STATES + r". Square brackets give estimated lower and upper bounds; parentheses give 95\% confidence intervals; "
        r"both are clipped to $[0,1]$ when needed. The published benchmarks reproduce Table~5 of \citet{KT}; no intervals "
        r"are constructed for that external column. The estimates are for the completed program, which adds to the "
        r"$5 \times 9$ flow-balance equations of Table~\ref{tab:main} one capacity constraint for each of the five source "
        r"states; the completed program and the source-share denominator are the same in the two estimated columns. The "
        r"estimates without covariates use the same estimator with a constant first stage and equal the bounds of the "
        r"completed linear program at the pooled moments; where such a bound equals zero or one, the confidence limit "
        r"equals the estimate. The LASSO estimates use the core (28) covariates and five-fold cross-fitting by woman; each "
        rf"estimate is the median over ${n}$ random assignments of the women to five folds, and its confidence limits add "
        r"to the bootstrap radius the variation of the estimate across fold assignments, adapting the median method of "
        r"\citet{chernozhukov2016double}. For set-identified rows, the 95\% confidence interval is the union of the lower- "
        r"and upper-bound confidence intervals, each from the person-clustered \(\operatorname{Exp}(1)\) multiplier "
        r"bootstrap with 200 draws. The fitted moment vector of a quarter can lie outside the feasible cone "
        r"$\{A z : z \geq 0\}$ of the completed program, in which case the linear program at the fitted moments is "
        r"infeasible and no dual vertex is optimal; across fold assignments, the median number of such quarters is "
        rf"${h.tex_int(n_outside)}$ of 29,662. We replace each such vector by its Euclidean projection onto the cone, add the "
        r"displacement $\epsilon A \mathbf{1}$ with $\epsilon = 10^{-6}$ to every fitted vector, select the dual vertex "
        r"that is optimal at the resulting vector, and evaluate it at the original signals of all quarters. Ties among "
        r"optimal dual vertices are broken by a fixed rule that does not depend on the outcomes. The projection affects "
        r"only the selection. Every selected vertex is feasible for the dual program, so by weak duality it bounds the "
        r"value of the linear program from the correct side at every feasible moment vector; and because the cone is "
        r"convex and contains the true conditional moments, the projection does not increase the Euclidean distance "
        r"between the fitted and the true conditional moments.")
    caption = (r"Bounds on response probabilities: original earnings partition ($10\times14$ linear program), "
               r"cross-fitted LASSO")
    return h.tex_table(caption, "tab:main_completed_lasso", "@{}lc llcccc@{}", header, body, notes, note_size=r"\scriptsize")


def latex_tableB2(src, n):
    cell = src.set_index(["scheme", "target", "column"])
    body = []
    for k, (target, symbol) in enumerate(TABLEB2_ROWS):
        if k:
            body.append(h.BLOCK_GAP if k == 9 else h.GAP)
        cells = [cell.loc[(scheme, target, column)] for scheme, column in TABLEB2_COLUMNS]
        body.append(" & ".join([f"${symbol}$"] + [h.tex_bounds(c) for c in cells]) + r" \\")
        body.append(" & ".join([""] + [h.tex_interval(c) for c in cells]) + r" \\")
    header = [r" & \multicolumn{5}{c}{Estimated bounds} \\", r"\cmidrule(lr){2-6}",
              r" & & \multicolumn{2}{c}{Core LASSO} & \multicolumn{2}{c}{Expanded LASSO} \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
              r"Symbol & Without covariates & GroupKFold & KFold & GroupKFold & KFold \\"]
    notes = (
        STATES + r"; in each symbol the first state is the one occupied under AFDC and the second the one occupied under "
        r"Jobs First. The last three rows are composites: $\pi_{0,1+}$ from not working to working, $\pi_{n,p}$ from off "
        r"welfare to on welfare, and $\pi_{0r,n}$ from on welfare and not working to off welfare. Square brackets give "
        r"estimated lower and upper bounds; parentheses give 95\% confidence intervals; both are clipped to $[0,1]$ when "
        r"needed. The estimates without covariates use the same estimator with a constant first stage and equal the bounds "
        r"of the completed linear program at the pooled moments; they involve no folds, and where such a bound equals zero "
        r"or one, the confidence limit equals the estimate. The LASSO estimates use 28 core or 255 expanded covariates and "
        r"five-fold cross-fitting. GroupKFold assigns all quarters of a woman to one fold. KFold assigns the 29,662 "
        r"person-quarters to folds individually, so that quarters of the same woman enter both the training and the "
        rf"held-out folds. Each estimate is the median over ${n}$ random assignments to five folds, and its confidence "
        r"limits add to the bootstrap radius the variation of the estimate across fold assignments, adapting the median "
        r"method of \citet{chernozhukov2016double}. An estimate with covariates can lie outside the bounds without "
        r"covariates, because the dual vertices are selected on the training folds. The 95\% confidence interval is the "
        r"union of the lower- and upper-bound confidence intervals, each from the person-clustered "
        r"\(\operatorname{Exp}(1)\) multiplier bootstrap with 200 draws. Dual vertices are selected at fitted moments "
        r"projected onto the feasible cone of the completed program and are evaluated at the original signals of all "
        r"29,662 quarters. All ratios use the observed Horvitz--Thompson source share.")
    caption = r"Set-identified response probabilities: Jobs First, $10\times14$ coarse design, LASSO by cross-fitting scheme"
    return h.tex_table(caption, "tab:kt_lasso_appendix", "lccccc@{}", header, body, notes, spread=True)


def main():
    seeds, workers = h.seed_arguments(__doc__)
    out = h.output_dir("table2_B2")
    h.start_log(__file__, out)
    h.context(verbose=True)
    src, per = h.table_cells("coarse", "coarse", seeds, workers)
    n = int(per.fold_seed.nunique())
    core = per[(per.column == "LASSO core") & (per.scheme == "groupkfold")]
    n_outside = int(round(core.groupby("fold_seed").n_outside_cone.first().median()))
    pd.set_option("display.width", 200)
    print(f"\nCompleted coarse program, {n} fold assignments; median quarters outside the cone (core, by woman): {n_outside:,}")
    print(src[["scheme", "target", "column", "lb_raw", "ub_raw", "ci_lo_raw", "ci_hi_raw"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    h.write_outputs(out, "table2_B2", src, {"table2": latex_table2(src, n, n_outside), "tableB2": latex_tableB2(src, n)})


if __name__ == "__main__":
    main()
