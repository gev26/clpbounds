# Adaptive Estimation of Aggregated Values of Conditional Linear Programs

Replication package: code guide (December 2026)

## 1 Overview

The code computes the empirical results of the paper: bounds on response probabilities and on
monetary outcomes in the Jobs First welfare experiment (Kline and Tartari 2016), and the Monte
Carlo coverage exercise. The estimand is the aggregated value of a conditional linear program,

    sigma(q) = E[ max { q'beta : A beta = b0(X), beta >= 0 } ],

estimated through the dual: for every woman-quarter a dual vertex is selected at a first-stage
fit of `b0(X)`, and the estimate averages that vertex times the observed signals (Section 5 of
the paper). Inference uses a multiplier bootstrap clustered by woman.

The scripts fall into two categories:

1. **Library** (`helper.py`): data preparation, the coefficient matrices of all programs, the
   first stage, the selection of dual vertices, inference, the median over fold assignments,
   the uniform bands and the LaTeX frame of the tables. No estimation code lives elsewhere.
2. **Table scripts** (`table*.py`): each script calls the library, prints its table, and
   stores the numbers as CSV and the table as LaTeX.

| Script | Output | Output files (in `output/`) | Paper reference |
|---|---|---|---|
| `table1_clp_ols.py` | Bounds on the coarse response probabilities, flow-only 5×9 program, full-sample OLS | `table1/table1_results.csv`, `table1/table1.tex` | Table 1 (Section 6) |
| `table2_B2_clp_coarse.py` | Bounds on the coarse response probabilities, completed 10×14 program: without covariates, LASSO with core and expanded covariates, cross-fitted by woman and by woman-quarter | `table2_B2/table2_B2_results.csv`, `table2.tex`, `tableB2.tex` | Tables 2 and B.2 |
| `table3_B3_clp_granular.py` | Bounds on opt-in response probabilities by earnings sub-bin, completed Specifications 1 to 8 | `table3_B3/table3_B3_results.csv`, `table3.tex`, `tableB3.tex` | Tables 3 and B.3 |
| `table4_B4_welfare.py` | Bounds on the contribution of the opt-in flows to mean monthly earnings plus transfers; monetary weights | `table4_B4/table4_B4_results.csv`, `table4_B4_weights.csv`, `table4.tex`, `tableB4.tex` | Tables 4 and B.4 |
| `tableB1_coverage_sim.py` | Monte Carlo coverage of the confidence sets in a design calibrated to the Jobs First sample, completed 10×14 program, cross-fitted LASSO (median over 51 fold assignments) against the oracle | `tableB1/tableB1_results.csv`, `tableB1_coverage_summary.csv`, `tableB1.tex`, replication-level `.npz` files | Table B.1 |
| `tableB5_uniform_bands.py` | Pointwise and uniform bands for the opt-in lower bounds of Specification 8; tests for a peak at bin 7 | `tableB5/tableB5_results.csv`, `tableB5_tests.csv`, `tableB5.tex` | Table B.5 |

**How to run the code.** Put the two data files in `data/` (Section 2), install the packages of
`requirements.txt` (Python 3.13), and start each script from the folder that contains it:

```bash
python table1_clp_ols.py
python table3_B3_clp_granular.py --workers 4
python table4_B4_welfare.py
python tableB5_uniform_bands.py
python table2_B2_clp_coarse.py --workers 4
python tableB1_coverage_sim.py --workers 4
```

All scripts write to `output/`, next to the scripts; the package ships the `output/` of the
run reported in the paper. `CLP_DATA_DIR` and `CLP_OUTPUT_DIR` point to other data and output
folders. Every script copies its console
output to a `.log` file in its output folder; the log opens with the command line and the
package versions.

**Fold assignments.** Every cell with a cross-fitted first stage is the median over 51 random
assignments of the women to five folds (fold seeds 0 to 50; Section 3, `woman_folds` and
`median_over_assignments`). An assignment depends only on the set of woman identifiers and
its seed, so it is the same on every machine. The cells of one assignment are
computed once and kept, as estimates and interval limits only, in
`output/fold_assignments/<part>/seed_<s>_*.csv`, where `<part>` is `coarse` (Tables 2, B.2)
or `granular` (Tables 3, 4, B.3, B.4, B.5). A script computes the assignments that are not
yet on disk, `--workers N` of them at a time, and then assembles its tables; the three
granular scripts share one set of files, so only the first of them does the computation.
`--seeds FIRST LAST` selects another half-open range of fold seeds (for a quick look,
`--seeds 0 2`; the tables are then written for those assignments only, so use another
`CLP_OUTPUT_DIR`); the paper uses the default `0 51`. Because the shipped `output/` already holds
the 51 assignments, the scripts as shipped only assemble the tables; to recompute everything
from the data, delete `output/fold_assignments/` or point `CLP_OUTPUT_DIR` to an empty folder.

**Approximate running times** on an Apple M-series laptop, per process: `table1_clp_ols.py`
under one minute; one coarse fold assignment about 2 minutes; one granular fold assignment
about 5 to 8 minutes; assembling a table from stored assignments under one minute. With four
processes the 51 coarse assignments take about half an hour and the 51 granular assignments
about an hour and a half. `tableB1_coverage_sim.py` with its defaults (1,000 replications
per arm, 51 fold assignments each) takes about 45 minutes with five processes;
`--assignments 1` evaluates one fold assignment per replication and takes about 3 minutes.
`CLP_SMOKE=1` keeps every thirtieth woman, for a test of the installation only (output goes
to `output_smoke/`).

**First-stage warnings.** scikit-learn's coordinate descent reaches its iteration limit for
some penalties on the cross-validation path of the expanded covariate set. These penalties
are not the ones selected: with the limit raised until no warning remains, the selected
penalties, the fitted values and the table cells are unchanged. The scripts count the
warnings (column `lasso_convergence_warnings` of the per-assignment files) and do not print
them.

## 2 Data source

**Jobs First** (`JF.dta`, `PolicyRules.dta`; folder `data/` or `CLP_DATA_DIR`). Both files are
produced by the Stata code of Kline and Tartari (2016) (folder `DerivedData` of their
replication package) from MDRC's Jobs First public-use file, which requires an application
to MDRC (<http://www.mdrc.org/available-public-use-files#bookmark4>). The data are not
distributed with this package, and `.gitignore` excludes `data/*.dta`. No output file
contains records of individual women.

`JF.dta` has one row per woman and month (129,681 rows, 225 columns). The code keeps quarters
1 to 7 after random assignment and women with a recorded number of children, takes one row
per woman-quarter (32,494), and keeps the quarters in which the woman is on assistance in all
three months or in none: 29,662 woman-quarters of 4,641 women, 2,317 assigned to Jobs First
(14,878 quarters) and 2,324 to AFDC (14,784 quarters). The variables are:

- `id`: woman identifier, the sampling and clustering unit; `e`: random assignment
  (1 = Jobs First, 0 = AFDC); `quarter`, `year`, `month`: time since assignment and calendar
  time;
- `earnq`: quarterly earnings; `afdcon_nminq`: number of months of the quarter on assistance
  (0 or 3 in the estimation sample); `kidcount`: number of children, which sets the size of
  the assistance unit (`kidcount + 1`, and 2 when `kidcount = 0`);
- earnings state: `earnq` relative to the quarterly poverty cutoff, three times the monthly
  federal poverty line of the next larger assistance unit (`F3` of `PolicyRules.dta`)
  rounded to 100 dollars; bin 0 is zero earnings, bins 1 to 5 are (0, 0.2], …, (0.8, 1.0]
  times the cutoff, bins 6 to 8 are (1.0, 1.2], (1.2, 1.4] and above 1.4 times the cutoff
  (`EBIN_THRESHOLDS`); the coarse states 0, 1, 2 are bin 0, bins 1 to 5 and bins 6 to 8;
- propensity-score variables: the 60 variables of `PSCORE_VARS` (Kline and Tartari's
  `$pscorevars`); the code refits their logit of `e` on one row per woman (4,642 women with
  a recorded number of children) and uses the weights `e/p + (1-e)/(1-p)`, not normalized
  within arm;
- baseline covariates: the 28 variables of `COV_VARS` (age 25 to 34, race and ethnicity,
  marital status, schooling, age of the youngest child, number of children, earnings and
  AFDC payments in each of the eight quarters before assignment, applicant status, employment
  in the year before assignment); missing values of the age of the youngest child (women with
  no child recorded) and of the AFDC payment in the eighth quarter before assignment are set
  to zero. The expanded set adds 18 squares and 209 pairwise products (255 variables,
  `engineer_features_econ`).

`PolicyRules.dta` has one row per year (1996 to 2000) and size of the assistance unit:
`F3`, the monthly federal poverty line, and `b0_nhs`, the maximum monthly grant without
housing subsidy (443, 543, 639 and 731 dollars for units of two to five, the same in every
year). The grant schedule is stored in `GRANT_BY_SIZE` and checked against the file at every
run (`check_grant_schedule`).

## 3 Overview of scripts

The tables list the functions and class methods of each file in the order in which they
appear. Functions whose name starts with an underscore are internal.

### helper.py

| Function | Input | Output | Description |
|---|---|---|---|
| **Paths and logging** | | | |
| `output_dir` | folder name `name` | path | returns and creates `OUTPUT_ROOT/name` |
| `start_log` | script path; output folder | path of the log file | copies everything printed to `<script>.log`, with command line, data folder, package versions and running time |
| `shown_path` | path | string | the path as printed in the logs: relative to the package folder when it lies inside it |
| **Data preparation** | | | |
| `fit_pscore_logit` | assignment `e_vals`; matrix `X_mat` (one row per woman) | weight per woman | logit of assignment on the propensity-score variables (Newton steps from zero, as Stata's `logit`; constant columns dropped); returns `e/p + (1-e)/(1-p)` |
| `prepare_jf_data_granular` | none; reads `JF.dta` and `PolicyRules.dta` | tuple `(D, ebin, partic, state_row, frame, person_id, pscorewt)` | builds the estimation sample described in Section 2: assignment, earnings bin 0 to 8, assistance indicator, the data frame with one row per woman-quarter, woman identifier and weight |
| `load_granular` | none | same tuple | `prepare_jf_data_granular`; with `CLP_SMOKE=1` keeps every `CLP_SMOKE_EVERY`-th woman |
| `propensity_from_pscorewt` | `D`; `pscorewt` | probability per quarter | recovers Pr(Jobs First given covariates) from the weight, clipped to [0.02, 0.98] (the clipping does not bind in the sample) |
| `engineer_features_econ` | data frame | `(X_base, X_extra, names)` | the 28 core covariates and the 227 squares and products of the expanded set |
| `build_X` | `'base'` or `'econ'`; data frame | matrix with 28 or 255 columns | covariate matrix; missing values set to zero |
| **Coarse design** | | | |
| `coarse_state_codes` | `ebin`; `partic` | code 0 to 5 | maps the nine earnings bins to the coarse states 0n, 1n, 2n, 0p, 1p, 2p |
| `build_A_coarse` | none | 5×9 matrix | flow-balance matrix of the coarse program: rows 0n, 1n, 2n, 0p, 2p; columns as `BETA_LABELS` |
| `compute_B_coarse` | `D`; coarse state; weight | N×5 matrix | flow signals `(2D-1) × weight × 1{state}` |
| `enumerate_dual_vertices` | matrix `A`; direction `q` | array of vertices | all vertices of `{nu : A'nu >= q}`, by solving every square subsystem, in the lexicographic order of the column sets |
| `kt_published_coarse` | none | data frame | bounds of Kline and Tartari (2016), Table 5, for the twelve coarse targets |
| `coarse_target_definitions` | none | generator of `(name, columns, source states)` | the nine transitions and the three composite margins (`COMPOSITE_POSITIONS`) |
| `coarse_signals` | data tuple | `(signals, A)` | the ten signals (five flow, five AFDC level signals) and the 10×14 matrix of the completed coarse program |
| `flow_only_bounds` | 5×9 matrix; flow signals; fit; level signals; woman identifier; draws; seed | data frame, one row per target | Table 1: vertex selection at the fit by enumeration (first minimiser), scores at the signals, ratio to the source share, basic bootstrap interval of each endpoint |
| `completed_coarse_bounds` | 10×14 matrix; signals; fit; woman identifier; draws; seed | data frame, one row per target | Tables 2 and B.2: projects the fit onto the feasible cone, selects by enumeration at the projected fit (first minimiser), scores at the original signals; also the pooled bounds and the number of quarters outside the cone |
| **Granular designs** | | | |
| `is_not_working`, `is_working`, `is_off_welfare`, `is_on_welfare`, `is_subset_of` | state label(s) | bool | properties of a state from its cells (`STATE_DEF`) |
| `build_A` | specification (entry of `SPECS`) | matrix | flow-balance matrix: +1 for an inflow into the row's state, −1 for an outflow |
| `compute_B` | specification; `D`; `ebin`; `partic`; weight | N×rows matrix | flow signals of the specification |
| `coarse_flow_cols`, `source_subbin_cols`, `dest_subbin_cols` | specification; source; destination | column indices | columns of a flow, grouped by source or destination sub-bin |
| **First stage** | | | |
| `woman_folds` | woman identifier; `K` (5); `seed` | list of (train, test) index pairs | random partition of the women into `K` folds: the sorted identifiers are permuted with `numpy.random.RandomState(seed)` and dealt round-robin |
| `estimate_b0` | signals; covariates; woman identifier; `'LASSO'` or `'OLS'`; `mode` (`'groupkfold'` by woman, `'kfold'` by woman-quarter); `fold_seed` | matrix of out-of-fold fits | cross-fitted first stage, one regression per signal; covariates standardized on the training folds; LASSO penalty chosen by `LassoCV` over 30 values between 1e-4 and 10 with five consecutive blocks of the training rows as validation folds |
| `ols_full` | signals; covariates | matrix of in-sample fits | full-sample OLS on standardized covariates (Table 1) |
| **Welfare schedule** | | | |
| `get_latent_type` | state label | `'n'`, `'r'` or `'u'` | off assistance, on assistance reporting truthfully, on assistance underreporting |
| `compute_pool_mean` | data; cells; arm | scalar | weighted mean of earnings relative to the cutoff in a state and arm |
| `afdc_grant`, `transfer` | monthly earnings; maximum grant; type; regime | dollars | AFDC grant with the 90-dollar disregard and the 73 percent reduction rate; transfer of a type under AFDC or Jobs First |
| `compute_delta_table` | specification; data; mean poverty line; mean grant | `(delta, rows)` | monetary weight of every transition: earnings plus transfer in the destination state under Jobs First minus earnings plus transfer in the source state under AFDC |
| `composite_questions`, `build_q_dollars`, `welfare_targets` | specification; `delta` | directions | monetary directions: one transition, or all transitions of a flow |
| `population_calibration` | data tuple | `(fpl, grant)` | weighted mean monthly poverty line and mean maximum grant |
| `check_grant_schedule` | none | none | stops if `GRANT_BY_SIZE` differs from `b0_nhs` of `PolicyRules.dta` |
| `pooled_endpoint` | matrix; pooled moments; direction | `(value, status)` | the program solved at pooled moments (HiGHS) |
| **Completed programs** | | | |
| `cells_mask` | cells; `ebin`; `partic` | bool array | quarters whose cell lies in a set of cells |
| `capacity_blocks` | specification; `STATE_DEF` | `(Gs, src_sets, Gd, dst_sets)` | capacity rows: the transitions out of a source state sum to at most its AFDC share, and likewise for destinations not implied by the flow rows |
| `augment_matrix` | `A`; `Gs`; `Gd` | matrix | completed matrix `[[A,0,0],[Gs,I,0],[Gd,0,I]]` with slack columns |
| `level_signals` | sets; data; arm | matrix | level signals `weight × 1{arm} × 1{state in set}` |
| `completed_system` | specification; flow matrix and signals; data | `Completed` object (`A`, `B`, `pad`) | completed program of a specification |
| `completed_coarse` | 5×9 matrix; source states | 10×14 matrix | completed coarse program (source capacities) |
| `pad_q` | direction; completed matrix | direction | the direction with zeros on the slack columns |
| `projection_step` | number of women | scalar | interior shift `eps = min(1e-6, 1/n)` |
| `project_rows` | completed matrix; fits | `(projected, moved)` | Euclidean projection of every fit onto `{A z : z >= 0}` (non-negative least squares) when it lies outside, plus the shift `eps × A 1` for every row |
| `nocov_value` | direction; matrix; pooled moments | scalar | value of the program at pooled moments |
| `person_index`, `exp_weights`, `hajek_draws` | woman identifier; draws; seed; a signal | arrays | Exp(1) multipliers by woman and the draws of a weighted mean |
| `basic_ci` | estimate; draws | `(lower, upper)` | equal-tailed basic bootstrap interval, 95 percent |
| **Granular estimator** | | | |
| `optimal_duals` | matrix; direction; fits | one dual vertex per fit | dual simplex from a common starting basis with smallest-index pivoting, run for all fits together; the same fit always gets the same vertex |
| `FineSolver.solve`, `.score` | direction (with zeros on the slacks) | scores, vertices, index | selects the vertices at the projected fits and evaluates them at the original signals |
| `fine_targets` | specification | list of `Target` | directions of the opt-in flows 2n→1r and 1n→1r: single transitions, subtotals by sub-bin, whole flow |
| **Application** | | | |
| `JobsFirst` | draws (200); bootstrap seed (42) | object | loads the sample once; holds the multipliers, the completed coarse program, the mean poverty line and grant |
| `JobsFirst.X`, `.system`, `.source_signal`, `.probability_targets`, `.monetary_targets` | covariate set or specification key | arrays, programs, targets | inputs derived from the sample, built on first use |
| `JobsFirst.lasso`, `.constant` | signals; covariate set; fold seed; scheme | fits | cross-fitted LASSO fit; constant fit (no covariates) |
| `JobsFirst.coarse_cells` | fit; column label; scheme | list of cells | the twelve coarse targets for one fit |
| `JobsFirst.granular_cells` | specification key; fit; column label; scheme | cells, solver, quarters outside the cone | probability and monetary cells of one specification for one fit |
| `coarse_assignment` | context; fold seed | `{'cells'}` | one fold assignment of the coarse program: core and expanded covariates, by woman and by woman-quarter |
| `granular_assignment` | context; fold seed | `{'cells', 'bands', 'tests'}` | one fold assignment of Specifications 1 to 8 and the monetary programs, with the uniform bands of Specification 8; every distinct signal is fitted once |
| `no_covariate_cells`, `no_covariates` | context | data frame | all cells with a constant first stage; stops if they differ from the pooled programs; the second form keeps them on disk |
| **Fold assignments** | | | |
| `context` | none | `JobsFirst` | the object of the current process |
| `fold_assignments` | part; seeds; workers | `{name: data frame}` | computes the assignments not yet on disk (in parallel if `workers > 1`) and reads all of them |
| `median_interval` | arrays of lower and upper estimates and of their bootstrap limits, one row per assignment | `(lb, ub, lo, hi)` | median of each endpoint over the assignments; limits = median estimate −/+ the median over assignments of `sqrt(radius² + (1.96 (estimate − median))²)`, the radius being the distance from the estimate to its bootstrap limit (median method of Chernozhukov et al. 2018 with the bootstrap radius in place of 1.96 standard errors) |
| `median_over_assignments` | per-assignment cells | data frame | `median_interval` for every cell, in the layout of the results files |
| `single_fit_cells`, `displayed`, `table_cells` | cells | source table | cells of one fit in the same layout; printed values (probabilities clipped to [0, 1]); the source of a group of tables |
| `seed_arguments` | script description | `(seeds, workers)` | command line of the cross-fitted scripts |
| **Uniform bands** | | | |
| `uniform_bands` | context; solvers of Specification 8; draws (999); seed | `(bands, tests)` | standard errors, pointwise and uniform critical values of the opt-in bounds and the tests for a peak at bin 7, for one fold assignment |
| **LaTeX** | | | |
| `p3`, `d2`, `tex_int`, `tex_state`, `tex_symbol`, `tex_bounds`, `tex_interval`, `tex_span` | numbers, labels, source rows | strings | number formats and symbols |
| `tex_table` | caption; label; columns; header; body; notes | string | the common table frame |
| `write_outputs` | folder; name; source; LaTeX | paths | writes the results file and the LaTeX file(s) |

### Table scripts

| Function | Input | Output | Description |
|---|---|---|---|
| **table1_clp_ols.py** | | | |
| `source_table` | context | data frame | full-sample OLS fit of the five flow signals, `flow_only_bounds`, and the published benchmark |
| `latex`, `main` | source | LaTeX; files | Table 1 |
| **table2_B2_clp_coarse.py** | | | |
| `latex_table2`, `latex_tableB2` | source; number of assignments | LaTeX | Table 2 (Kline and Tartari; without covariates; core LASSO by woman) and Table B.2 (both covariate sets and both cross-fitting schemes) |
| `main` | `--seeds`, `--workers` | files | `table_cells('coarse', 'coarse')`, the median number of quarters outside the cone, both tables |
| **table3_B3_clp_granular.py** | | | |
| `symbol` | target name | string | the LaTeX symbol of a response probability |
| `latex_table3`, `latex_tableB3` | source; number of assignments; matrix dimensions | LaTeX | Table 3 (Specification 8) and Table B.3 (Specifications 1 to 8, three pages) |
| `main` | `--seeds`, `--workers` | files | `table_cells('granular', 'probability')` |
| **table4_B4_welfare.py** | | | |
| `latex_table4`, `latex_tableB4` | source; number of assignments; matrix dimensions | LaTeX | Table 4 (coarse program and Specification 8) and Table B.4 (coarse program and Specifications 2, 8, 7; five pages) |
| `weights_table` | context | data frame | monetary weight of every transition with its components |
| `main` | `--seeds`, `--workers` | files | `table_cells('granular', 'monetary')` |
| **tableB5_uniform_bands.py** | | | |
| `aggregate` | per-assignment bands and tests | source, tests, critical values | medians over the assignments; standard errors and bands add the variation of the estimate across assignments; the reported p-value is twice the median p-value (at most one), which is a valid p-value whatever the dependence between assignments (Meinshausen, Meier and Bühlmann 2009) |
| `latex`, `main` | source | LaTeX; files | Table B.5 |
| **tableB1_coverage_sim.py** | | | |
| `calibrate`, `prepared_design` | none; reads the data | dictionary | the calibrated population: covariates and quarters of the sample, cell probabilities from multinomial logits, structural shares `beta0(x) >= 0` (ridge-regularized non-negative least squares, which has a unique solution), conditional moments `b0(x) = A beta0(x)`, Markov persistence, dual vertices and true bounds |
| `_woman_fold`, `_lasso_path_stats`, `_lasso_fit` | simulated panel; fold seed | fits by woman | the cross-fitted LASSO of `estimate_b0` computed from sufficient statistics by woman (same folds rule, penalty grid, tuning blocks and tolerance) |
| `simulate` | design; arm (`'oracle'` or `'lasso'`); random stream; draws; fold seeds | endpoints and limits per target; diagnostics | one replication: resampled women, re-randomized treatment, simulated states, re-estimated assignment probability, estimator and intervals of Table 2; with several fold seeds the estimate and limits are `median_interval` over the assignments |
| `run_block` | design; arm; block; replications; draws; fold seeds | arrays | the replications of one block, from the random stream of (arm seed, block) |
| `wilson`, `summarize` | coverage; replications | interval; rows | Wilson interval for a coverage frequency; bias and coverage of the lower limit, the upper limit and the set, by target |
| `latex`, `main` | summary; `--reps`, `--bootstrap`, `--assignments`, `--workers` | LaTeX; files | Table B.1 |

### 3.1 Module-level constants

| Constant | File | Content |
|---|---|---|
| `DATA_DIR`, `OUTPUT_ROOT` | `helper.py` | data and output folders (`CLP_DATA_DIR`, `CLP_OUTPUT_DIR`) |
| `K_FOLDS`, `FOLD_SEEDS` | `helper.py` | five folds; fold seeds 0 to 50 |
| `RANDOM_SEED`, `N_DRAWS` | `helper.py` | seed 42 and 200 draws of the multiplier bootstrap |
| `BAND_DRAWS`, `BAND_ALPHA` | `helper.py` | 999 draws and level 0.05 of the uniform bands |
| `PERSIST_TARGET`, `RIDGE`, `BLOCK`, `ARMS` | `tableB1_coverage_sim.py` | persistence 0.761 of the coarse state over successive retained quarters; ridge term 1e-6 of the calibration; 25 replications per random stream; seeds 101 (oracle) and 109 (LASSO) |
| `PSCORE_VARS`, `COV_VARS` | `helper.py` | the 60 propensity-score variables and the 28 core covariates |
| `EBIN_THRESHOLDS`, `STATE_DEF` | `helper.py` | earnings bins as shares of the poverty cutoff; cells of every state label |
| `PI_NAMES`, `BETA_LABELS`, `COL_SOURCE_STATE`, `COMPOSITE_POSITIONS`, `COMPOSITE_DENOM_STATES` | `helper.py` | columns of the coarse program, their source states, and the three composite margins |
| `SPECS` | `helper.py` | rows and columns of the coarse program and of Specifications 1 to 8 |
| `GRANT_BY_SIZE`, `AFDC_DELTA`, `AFDC_TAU` | `helper.py` | maximum grant by size of the assistance unit; AFDC earnings disregard (90 dollars) and benefit-reduction rate (0.73) |
| `FEATURE_SETS`, `PROBABILITY_SPECS`, `MONETARY_SPECS` | `helper.py` | covariate sets; specifications of Tables 3 and B.3; programs of Tables 4 and B.4 |

## 4 Conventions shared by the tables

- **Programs.** The flow-only program has the flow-balance rows only (Table 1). The completed
  programs add capacity rows: the transitions out of a state cannot exceed its AFDC share
  (Tables 2 to 4 and the appendix).
- **Selection and scores.** In the completed programs the fit of a quarter can lie outside the
  feasible cone, where the program is infeasible. Fits are projected onto the cone and shifted
  into its interior; the dual vertex optimal there is evaluated at the original signals of all
  quarters. Every selected vertex is dual feasible, so it bounds the value from the correct
  side. Ties among optimal vertices are broken by fixed rules that do not depend on the
  outcomes: enumeration order in the coarse tables, the pivoting rule of `optimal_duals`
  elsewhere.
- **Response probabilities** divide the score mean by the Horvitz-Thompson AFDC share of the
  source state. The weights are not normalized within arm, which is why the point-identified
  probability of Table 1 is 0.160 where Kline and Tartari report 0.167.
- **Without covariates** is the same estimator with a constant first stage; it equals the
  program solved at the pooled moments, and the scripts stop if it does not.
- **Intervals.** 200 Exp(1) multipliers by woman, seed 42, shared by all targets; the equal-tailed
  basic bootstrap interval of each endpoint, with selected vertices and propensity weights
  held fixed; the interval of a set runs from the lower limit of its lower endpoint to the
  upper limit of its upper endpoint.
- **Printed values.** Probabilities and their limits are clipped to [0, 1] in the tables; the
  results files hold both raw (`*_raw`) and printed values.
- **Specification 2** adds two equalities to its flow rows: the whole net change of the
  assistance shares in its two lowest earnings bins is attributed to the inflows from the
  state above the poverty cutoff (`SUBBIN_CONSTRAINT_ROWS`). Its bounds are not comparable
  with those of the other specifications; the notes of Tables B.3 and B.4 say so.
- **Simulation.** Table B.1 evaluates the estimator and the interval of Table 2, including
  the median over 51 fold assignments. Its confidence sets hold the propensity weights and
  the selected vertices fixed, as in the application; the simulation re-estimates the
  assignment probability in every replication, so its coverage includes that source of
  variation.

## References

Chernozhukov, V., D. Chetverikov, M. Demirer, E. Duflo, C. Hansen, W. Newey, and J. Robins
(2018). Double/debiased machine learning for treatment and structural parameters.
*The Econometrics Journal* 21(1), C1–C68.

Kline, P., and M. Tartari (2016). Bounding the labor supply responses to a randomized welfare
experiment: A revealed preference approach. *American Economic Review* 106(4), 972–1014.

Meinshausen, N., L. Meier, and P. Bühlmann (2009). p-values for high-dimensional regression.
*Journal of the American Statistical Association* 104(488), 1671–1681.
