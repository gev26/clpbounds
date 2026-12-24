"""
table3_B3_clp_granular.py
=========================
Table 3 and Table B.3: bounds on opt-in response probabilities by earnings sub-bin, Jobs
First, completed granular programs, cross-fitted LASSO first stage.

Table 3 is Specification 8 (completed 31 x 51 program; 13 x 33 flow block), in which the
off-assistance earnings states are split into eight bins.  Table B.3 reports Specifications 1
to 8 (helper.SPECS).  Specification 2 adds two flow-attribution equalities for its two lowest
earnings bins (helper.SUBBIN_CONSTRAINT_ROWS); the note of Table B.3 says so.

Estimator (helper.JobsFirst.granular_cells)
-------------------------------------------
  * First stage: LASSO of every flow and capacity signal on the 28 core or 255 expanded
    covariates, five-fold cross-fitting by woman.
  * The fitted moments are projected onto the feasible cone of the completed program and
    shifted into its interior; a dual vertex optimal at that point is found by a dual simplex
    with a fixed pivoting rule (helper.FineSolver) and evaluated at the original signals.
  * Response probability = score mean / Horvitz-Thompson AFDC share of the source bin(s).
  * "Without covariates": the same estimator with a constant first stage.
  * Every cross-fitted cell is the median over the fold assignments --seeds (51 in the paper).

Outputs (output/table3_B3/)
---------------------------
  table3_B3_results.csv    every cell of Specifications 1 to 8
  table3.tex, tableB3.tex  the tables as printed
  table3_B3_clp_granular.log
Per-assignment cells are kept in output/fold_assignments/granular/ and are shared with
table4_B4_welfare.py and tableB5_uniform_bands.py.

Usage
-----
    python table3_B3_clp_granular.py [--seeds 0 51] [--workers 4]
About 8 minutes per fold assignment and process.
"""
import re

import pandas as pd

import helper as h

COLUMNS = ["No covariates", "LASSO core", "LASSO expanded"]
B3_PAGES = [(["spec1", "spec2"], ["spec3"]), (["spec4", "spec5"], ["spec6"]), (["spec7"], ["spec8"])]
COMMON = (
    r"The estimates without covariates use the same estimator with a constant first stage and equal the bounds of the "
    r"completed linear program at the pooled moments; where such a bound equals zero or one, the confidence limit equals "
    r"the estimate. The LASSO estimates use 28 core or 255 expanded covariates and five-fold cross-fitting by woman; each "
    r"estimate is the median over ${n}$ random assignments of the women to five folds, and its confidence limits add to "
    r"the bootstrap radius the variation of the estimate across fold assignments, adapting the median method of "
    r"\citet{{chernozhukov2016double}}. An estimate with covariates can lie outside the bounds without covariates, because "
    r"the dual vertices are selected on the training folds. The 95\% confidence interval is the union of the lower- and "
    r"upper-bound confidence intervals, each from the person-clustered \(\operatorname{{Exp}}(1)\) multiplier bootstrap "
    r"with 200 draws.")

SPEC2_NOTE = (
    r" Specification~2 also imposes two equalities (the net change of the shares on assistance in bins $l_{1}$ and "
    r"$l_{2}$ is attributed to the inflows from $2n$), so its bounds are not comparable with those of the other panels.")


def symbol(target):
    """pi_{source,destination} of a probability target."""
    m = re.fullmatch(r"beta\((\w+),(?:->)?(\w+)\)", target) or re.fullmatch(r"Coarse (\w+) -> (\w+)", target)
    return h.tex_symbol(m.group(1), m.group(2))


def latex_table3(src, n, outside):
    cell = src[src.spec == "spec8"].set_index(["target", "column"])
    header = [r"\multicolumn{2}{c}{} & \multicolumn{2}{c}{State occupied under} & & \multicolumn{3}{c}{Estimated bounds} \\",
              r"\cmidrule(lr){3-4}\cmidrule(lr){6-8}",
              r"\multicolumn{2}{l}{Response type} & AFDC & JF & Symbol & Without covariates & Core LASSO & Expanded LASSO \\"]
    bins = lambda js: [(f"beta(b{j}n,->1r)", rf"$b_{{{j}}}n$ & $1r$ & $\pi_{{b_{{{j}}}n,1r}}$") for j in js]
    groups = [(r"$\pi_{2n,1r}$", bins((6, 7, 8))), (r"$\pi_{1n,1r}$", bins((1, 2, 3, 4, 5))),
              ("Composite", [("Coarse 2n -> 1r", r"$2n$ & $1r$ & $\pi_{2n,1r}$"),
                             ("Coarse 1n -> 1r", r"$1n$ & $1r$ & $\pi_{1n,1r}$")])]
    body = []
    for gi, (name, rows) in enumerate(groups):
        for i, (target, states) in enumerate(rows):
            span = h.tex_span(len(rows))
            lead = rf"\multirow{{{span}}}{{*}}{{{name}}} & \ldelim\{{{{{span}}}{{*}}" if i == 0 else " & "
            cells = [cell.loc[(target, c)] for c in COLUMNS]
            body.append(f"{lead} & {states} & " + " & ".join(h.tex_bounds(c) for c in cells) + r" \\")
            body.append(" &  &  &  &  & " + " & ".join(h.tex_interval(c) for c in cells) + r" \\")
            if i < len(rows) - 1:
                body.append(h.GAP)
        if gi < len(groups) - 1:
            body.append(h.BLOCK_GAP)
    notes = (
        r"Specification~8 in Appendix~\ref{subsec:specs}. Earnings bins $b_1$--$b_8$ correspond to 0--20, 20--40, 40--60, "
        r"60--80, 80--100, 100--120, 120--140, and above 140 percent of the quarterly poverty cutoff, respectively. Origins "
        r"are off assistance and the destination is eligible assistance. The two composite rows aggregate the above- and "
        r"below-cutoff source bins using a common direction $q$; they are computed in the $31\times51$ program and need not "
        r"coincide with the corresponding rows of Table~\ref{tab:main_completed_lasso}. Square brackets give estimated "
        r"lower and upper bounds; parentheses give 95\% confidence intervals; both are clipped to $[0,1]$ when needed. "
        + COMMON.format(n=n) +
        r" Dual vertices are selected at fitted moments projected onto the feasible cone, as described in the notes to "
        r"Table~\ref{tab:main_completed_lasso}, and are evaluated at the original signals of all 29,662 quarters; across "
        r"fold assignments, the median number of quarters whose fit lies outside the cone is "
        rf"${h.tex_int(outside['LASSO core'])}$ with core and ${h.tex_int(outside['LASSO expanded'])}$ with expanded "
        r"covariates. All ratios "
        r"use the observed Horvitz--Thompson source share.")
    caption = r"Set-identified response probabilities: Jobs First, $31\times51$ granular design"
    return h.tex_table(caption, "tab:granular-lasso-bounds", "@{}lc llcccc@{}", header, body, notes)


def latex_tableB3(src, n, dims):
    cell = src.set_index(["spec", "target", "column"])
    order = src[src.column == "No covariates"]
    empty = " &  &  & "

    def panel(key):
        """Title and entries (two lines each) of one specification: sub-bin rows, then the two flows."""
        g = order[order.spec == key]
        targets = list(g[~g.kind.eq("coarse_composite")].target) + ["Coarse 2n -> 1r", "Coarse 1n -> 1r"]
        k = int(key[-1])
        rows, cols = dims[key]
        title = (rf"\multicolumn{{4}}{{@{{}}l}}{{\textit{{Panel {'ABCDEFGH'[k - 1]}. Specification~{k}}} "
                 rf"(${rows}\times{cols}$)}}")
        entries = []
        for t in targets:
            cells = [cell.loc[(key, t, c)] for c in COLUMNS]
            entries.append((" & ".join([symbol(t)] + [h.tex_bounds(c) for c in cells]),
                            " & ".join([""] + [h.tex_interval(c) for c in cells])))
        return title, entries

    def side(keys):
        """First title, then slots of two lines: an entry, or a blank line and the next panel's title."""
        first, slots = None, []
        for i, key in enumerate(keys):
            title, entries = panel(key)
            if i == 0:
                first = title
            else:
                slots.append((empty, title))
            slots += entries
        return first, slots

    head = r"Symbol & \makecell{Without\\covariates} & \makecell{Core\\LASSO} & \makecell{Expanded\\LASSO}"
    notes = (
        r"Each panel corresponds to one specification of Appendix~\ref{subsec:specs}; the heading gives the dimensions of "
        r"the completed constraint matrix. In each symbol the first state is the one occupied under AFDC and the second "
        r"the one occupied under Jobs First; state labels follow Table~\ref{tab:main}. Within a coarse state, $b_{k}n$ and "
        r"$b_{k}r$ denote earnings sub-bins and $l_{k}n$, $l_{k}r$ the restricted lower sub-bins. The rows above the last "
        r"two of a panel split $\pi_{2n,1r}$ or $\pi_{1n,1r}$ by source or by destination sub-bin; the last two rows of "
        r"each panel are composites, the response for the whole coarse bin under the same specification, with the vector "
        r"$q$ equal to one on the coordinates of its sub-bins and to zero elsewhere. Square brackets give estimated lower "
        r"and upper bounds; parentheses give 95\% confidence intervals; both are clipped to $[0,1]$ when needed. "
        + COMMON.format(n=n) +
        r" Dual vertices are selected at fitted moments projected onto the feasible cone of the completed program and are "
        r"evaluated at the original signals of all 29,662 quarters. All ratios use the observed Horvitz--Thompson source "
        r"share." + SPEC2_NOTE)
    pages = []
    for i, (left, right) in enumerate(B3_PAGES):
        (lt, ls), (rt, rs) = side(left), side(right)
        body = [f"{lt} & & {rt} " + r"\\", r"\addlinespace[0.25em]"]
        for j in range(max(len(ls), len(rs))):
            a = ls[j] if j < len(ls) else (empty, empty)
            b = rs[j] if j < len(rs) else (empty, empty)
            if j:
                body.append(h.GAP)
            body += [f"{a[0]} & & {b[0]} " + r"\\", f"{a[1]} & & {b[1]} " + r"\\"]
        header = [f"{head} & & {head} " + r"\\", r"\cmidrule{1-4}\cmidrule{6-9}"]
        pages.append(h.tex_table("Set-identified response probabilities: Jobs First, all specifications",
                                 "tab:pi_bounds_modeD", "lccc c lccc@{}", header, body, notes, colsep="3pt",
                                 continued=i > 0, spread=True, midrule=False))
    return "\n".join(pages)


def main():
    seeds, workers = h.seed_arguments(__doc__)
    out = h.output_dir("table3_B3")
    h.start_log(__file__, out)
    ctx = h.context(verbose=True)
    src, per = h.table_cells("granular", "probability", seeds, workers)
    n = int(per.fold_seed.nunique())
    spec8 = per[per.spec == "spec8"]
    outside = {c: int(round(spec8[spec8.column == c].groupby("fold_seed").n_outside_cone.first().median()))
               for c in COLUMNS[1:]}
    dims = {key: ctx.system(key)[1].A.shape for key in h.PROBABILITY_SPECS}
    pd.set_option("display.width", 200)
    print(f"\nCompleted granular programs, {n} fold assignments; Specification 8, median quarters outside the cone: {outside}")
    print("Completed matrices:", {k: f"{r}x{c}" for k, (r, c) in dims.items()})
    print(src[src.spec == "spec8"][["target", "column", "lb_raw", "ub_raw", "ci_lo_raw", "ci_hi_raw"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    h.write_outputs(out, "table3_B3", src, {"table3": latex_table3(src, n, outside), "tableB3": latex_tableB3(src, n, dims)})


if __name__ == "__main__":
    main()
