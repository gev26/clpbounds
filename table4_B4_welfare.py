"""
table4_B4_welfare.py
====================
Table 4 and Table B.4: bounds on the contribution of the opt-in flows to mean monthly earnings
plus cash transfers (dollars per member of the analysis population), Jobs First, completed
programs, cross-fitted LASSO first stage.

Table 4: Panel A is the completed coarse program (10 x 14), Panel B Specification 8 (31 x 51).
Table B.4: the coarse program and Specifications 2, 8 and 7.

Estimator (helper.JobsFirst.granular_cells)
-------------------------------------------
  * Direction: the monetary weight of every transition of the flow, zero elsewhere.  The weight
    of a transition is the change in monthly earnings plus transfers of a representative
    household that moves from the source state under AFDC to the destination state under Jobs
    First (helper.compute_delta_table): earnings are the mean monthly poverty line times the
    mean earnings-to-cutoff ratio of the state; transfers follow the AFDC and Jobs First rules
    with the mean maximum grant of the sample (helper.GRANT_BY_SIZE).
  * First stage, projection, selection of the dual vertex, bootstrap and the median over fold
    assignments are as in table3_B3_clp_granular.py.  Intervals condition on the monetary
    weights.
  * In all four programs the dual vertex is found by the dual simplex of helper.FineSolver.
    Table 2 breaks ties among optimal vertices of the same coarse program by enumeration order,
    so Panel A of Table 4 is not an exact multiple of Table 2.

Outputs (output/table4_B4/)
---------------------------
  table4_B4_results.csv        every cell of the four programs
  table4_B4_weights.csv        monetary weight of every transition, with its components
  table4.tex, tableB4.tex      the tables as printed
  table4_B4_welfare.log
Per-assignment cells are read from output/fold_assignments/granular/ (shared with
table3_B3_clp_granular.py and tableB5_uniform_bands.py).

Usage
-----
    python table4_B4_welfare.py [--seeds 0 51] [--workers 4]
"""
import re

import pandas as pd

import helper as h

COLUMNS = ["No covariates", "LASSO core", "LASSO expanded"]
HEADER = [r"\multicolumn{2}{c}{} & \multicolumn{2}{c}{State occupied under} & \multicolumn{3}{c}{Dollars per month} \\",
          r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
          r"\multicolumn{2}{l}{Response type} & AFDC & JF & Without covariates & Core LASSO & Expanded LASSO \\"]
COMMON = (
    r"The estimates without covariates use the same estimator with a constant first stage and equal the bounds of the "
    r"completed linear program at the pooled moments; where such a bound equals zero, the confidence limit equals the "
    r"estimate. The LASSO estimates use 28 core or 255 expanded covariates and five-fold cross-fitting by woman; each "
    r"estimate is the median over ${n}$ random assignments of the women to five folds, and its confidence limits add to "
    r"the bootstrap radius the variation of the estimate across fold assignments, adapting the median method of "
    r"\citet{{chernozhukov2016double}}. An estimate with covariates can lie outside the bounds without covariates, because "
    r"the dual vertices are selected on the training folds. The 95\% confidence interval is the union of the lower- and "
    r"upper-bound confidence intervals, each from the person-clustered \(\operatorname{{Exp}}(1)\) multiplier bootstrap "
    r"with 200 draws.")

SPEC2_NOTE = (
    r" Specification~2 also imposes two equalities (the net change of the shares on assistance in bins $l_{1}$ and "
    r"$l_{2}$ is attributed to the inflows from $2n$), so its bounds are not comparable with those of the other panels.")


def group(cell, key, name, rows):
    """Lines of one group of rows: (target, 'AFDC state & JF state') pairs under a common label,
    with a brace when the group has more than one row."""
    span, out = h.tex_span(len(rows)), []
    for i, (target, states) in enumerate(rows):
        lead = (rf"\multirow{{{span}}}{{*}}{{{name}}} & " + (rf"\ldelim\{{{{{span}}}{{*}}" if len(rows) > 1 else "")
                if i == 0 else " & ")
        cells = [cell.loc[(key, target, c)] for c in COLUMNS]
        out.append(f"{lead} & {states} & " + " & ".join(h.tex_bounds(c, money=True) for c in cells) + r" \\")
        out.append(" &  &  &  & " + " & ".join(h.tex_interval(c, money=True) for c in cells) + r" \\")
        if i < len(rows) - 1:
            out.append(h.GAP)
    return out


def latex_table4(src, n):
    cell = src.set_index(["spec", "target", "column"])
    flows = [("Coarse 2n -> 1r", "$2n$ & $1r$"), ("Coarse 1n -> 1r", "$1n$ & $1r$")]
    bins = lambda js: [(f"beta(b{j}n,1r)", rf"$b_{{{j}}}n$ & $1r$") for j in js]
    body = [r"\multicolumn{7}{@{}l}{\textit{Panel A. Coarse partition} ($10\times14$)} \\", r"\addlinespace[0.25em]"]
    body += group(cell, "coarse", "Welfare entry", flows)
    body += [r"\addlinespace[0.5em]", r"\midrule",
             r"\multicolumn{7}{@{}l}{\textit{Panel B. Granular partition} ($31\times51$)} \\", r"\addlinespace[0.25em]"]
    body += group(cell, "spec8", r"$2n\to1r$", bins((6, 7, 8))) + [h.BLOCK_GAP]
    body += group(cell, "spec8", r"$1n\to1r$", bins((1, 2, 3, 4, 5))) + [h.BLOCK_GAP]
    body += group(cell, "spec8", "Composite", flows)
    notes = (
        r"State labels follow Table~\ref{tab:main}. Composite directions use the transition-specific monetary weights and "
        r"zeros on other coordinates. Square brackets give estimated lower and upper bounds on the contribution to mean "
        r"monthly earnings plus cash transfers, in dollars per member of the analysis population; parentheses give 95\% "
        r"confidence intervals, conditional on the fixed monetary weights. The fixed-weight calibration is illustrative; "
        r"see Appendix~\ref{sec:figsrobust}. " + COMMON.format(n=n) +
        r" Dual vertices are selected at fitted moments projected onto the feasible cone, as described in the notes to "
        r"Table~\ref{tab:main_completed_lasso}, and are evaluated at the original signals of all 29,662 quarters. Panel A "
        r"and Table~\ref{tab:main_completed_lasso} solve the same program up to a scalar but break ties among optimal dual "
        r"vertices by different fixed rules, so the estimates of Panel A are not exact multiples of those of "
        r"Table~\ref{tab:main_completed_lasso}.")
    return h.tex_table("Set-identified monetary bounds: Jobs First case study", "tab:welfare_main", "@{}lc llccc@{}",
                       HEADER, body, notes, note_size=r"\scriptsize", colsep="8pt")


def latex_tableB4(src, n, dims):
    cell = src.set_index(["spec", "target", "column"])
    order = src[src.column == "No covariates"]

    def flow_rows(key, source):
        rows = []
        for t in order[(order.spec == key) & (order.flow == f"{source}->1r")].target:
            m = re.fullmatch(r"beta\((\w+),(\w+)\)", t)
            a, b = (m.group(1), m.group(2)) if m else (source, "1r")
            rows.append((a, (t, f"{h.tex_state(a)} & {h.tex_state(b)}")))
        return rows

    def title(letter, k, key, cont=""):
        rows, cols = dims[key]
        name = "Coarse program" if key == "coarse" else f"Specification~{k}"
        return [rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{Panel {letter}. {name}{cont}}} "
                rf"(design matrix ${rows}\times{cols}$)}} \\", r"\addlinespace[0.25em]"]

    def label(source, cont=""):
        return rf"$\,{source}\!\to\!1r${cont}"

    def simple(letter, k, key):
        lines = title(letter, k, key)
        for i, source in enumerate(("2n", "1n")):
            if i:
                lines.append(h.BLOCK_GAP)
            lines += group(cell, key, label(source), [r for _, r in flow_rows(key, source)])
        return lines

    seven_2n, seven_1n = flow_rows("spec7", "2n"), flow_rows("spec7", "1n")
    first = [r for a, r in seven_1n if a in ("b1n", "b2n", "b3n")]
    rest = [r for a, r in seven_1n if a not in ("b1n", "b2n", "b3n")]
    pages = [
        simple("A", 0, "coarse") + [r"\addlinespace[0.5em]", r"\midrule"] + simple("B", 2, "spec2"),
        simple("C", 8, "spec8"),
        title("D", 7, "spec7") + group(cell, "spec7", label("2n"), [r for _, r in seven_2n]),
        title("D", 7, "spec7", " (continued)") + group(cell, "spec7", label("1n"), first),
        title("D", 7, "spec7", " (continued)") + group(cell, "spec7", label("1n", " (cont.)"), rest)]
    notes = (
        r"State labels follow Table~\ref{tab:main}; see Appendix~\ref{subsec:specs} for the specifications, and the panel "
        r"headings for the dimensions of the completed constraint matrix. Each row gives the contribution of one "
        r"transition to mean monthly earnings plus cash transfers, in dollars per member of the analysis population; the "
        r"last row of each flow, from $2n$ or $1n$ to $1r$, gives the contribution of the whole flow. Directions use the "
        r"transition-specific monetary weights and zeros on other coordinates; the fixed-weight calibration is "
        r"illustrative, see Table~\ref{tab:welfare_main}. Square brackets give estimated lower and upper bounds; "
        r"parentheses give 95\% confidence intervals, conditional on the fixed monetary weights. " + COMMON.format(n=n) +
        r" Dual vertices are selected at fitted moments projected onto the feasible cone of the completed program and are "
        r"evaluated at the original signals of all 29,662 quarters." + SPEC2_NOTE)
    return "\n".join(h.tex_table("Set-identified monetary bounds: Jobs First, selected specifications",
                                 "tab:welfare_bounds", "@{}lc llccc@{}", HEADER, body, notes, colsep="8pt",
                                 continued=i > 0)
                     for i, body in enumerate(pages))


def weights_table(ctx):
    """Monetary weight of every transition of the four programs, with its components."""
    rows = []
    for key in h.MONETARY_SPECS:
        spec = ctx.system(key)[0]
        _, parts = h.compute_delta_table(spec, ctx.frame, ctx.D, ctx.ebin, ctx.partic, ctx.w, ctx.fpl, ctx.grant,
                                         verbose=False)
        rows += [dict(spec=key, transition=f"beta({r['src']},{r['dst']})", source=r["src"], destination=r["dst"],
                      source_earnings_share_of_cutoff=r["src_frac"], destination_earnings_share_of_cutoff=r["dst_frac"],
                      source_earnings_plus_transfer_afdc=r["src_total"],
                      destination_earnings_plus_transfer_jobs_first=r["dst_total"], weight_dollars_per_month=r["delta"],
                      mean_monthly_poverty_line=ctx.fpl, mean_maximum_grant=ctx.grant) for r in parts]
    return pd.DataFrame(rows)


def main():
    seeds, workers = h.seed_arguments(__doc__)
    out = h.output_dir("table4_B4")
    h.start_log(__file__, out)
    ctx = h.context(verbose=True)
    print(f"Mean monthly poverty line {ctx.fpl:.2f}, mean maximum grant {ctx.grant:.2f}; grant by size {h.GRANT_BY_SIZE}")
    src, per = h.table_cells("granular", "monetary", seeds, workers)
    n = int(per.fold_seed.nunique())
    dims = {key: ctx.system(key)[1].A.shape for key in h.MONETARY_SPECS}
    weights_table(ctx).to_csv(f"{out}/table4_B4_weights.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\nMonetary bounds, {n} fold assignments; completed matrices:", {k: f"{r}x{c}" for k, (r, c) in dims.items()})
    main_rows = src[src.spec.isin(["coarse", "spec8"])]
    print(main_rows[["spec", "target", "column", "lb_raw", "ub_raw", "ci_lo_raw", "ci_hi_raw"]]
          .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    h.write_outputs(out, "table4_B4", src, {"table4": latex_table4(src, n), "tableB4": latex_tableB4(src, n, dims)})


if __name__ == "__main__":
    main()
