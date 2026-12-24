# clpbounds

This repository contains the replication package for the paper "Adaptive Estimation of Aggregated Values of Conditional Linear Programs". It covers the empirical application to the Jobs First welfare experiment (Kline and Tartari, 2016) and the Monte Carlo coverage exercise. More detailed instructions, including a description of every function, are available in the file `clpbounds_codeguide.pdf`.

## Overview

We separate the scripts into two categories:

1. Library (`helper.py`): data preparation, the coefficient matrices of all programs, the cross-fitted first stage, the selection of dual vertices, inference, the median over fold assignments and the uniform bands.
2. Table scripts, denoted `table*.py`, create and store the results from the paper, as CSV and LaTeX files. The following table is a short summary.

| Script | Output | Output files (in `output/`) | Paper references |
|---|---|---|---|
| `table1_clp_ols.py` | Bounds on the coarse response probabilities, full-sample OLS | `table1/table1_results.csv` | Table 1 (Section 6) |
| `table2_B2_clp_coarse.py` | Bounds on the coarse response probabilities, without covariates and with cross-fitted LASSO | `table2_B2/table2_B2_results.csv` | Tables 2, B.2 |
| `table3_B3_clp_granular.py` | Bounds on opt-in response probabilities by earnings sub-bin, Specifications 1 to 8 | `table3_B3/table3_B3_results.csv` | Tables 3, B.3 |
| `table4_B4_welfare.py` | Bounds on the contribution of the opt-in flows to mean monthly earnings plus transfers | `table4_B4/table4_B4_results.csv`, `table4_B4/table4_B4_weights.csv` | Tables 4, B.4 |
| `tableB1_coverage_sim.py` | Monte Carlo coverage of the confidence sets | `tableB1/tableB1_results.csv`, `tableB1/tableB1_coverage_summary.csv` | Table B.1 |
| `tableB5_uniform_bands.py` | Pointwise and uniform bands for the opt-in lower bounds of Specification 8 | `tableB5/tableB5_results.csv`, `tableB5/tableB5_tests.csv` | Table B.5 |

## Data

The scripts need `JF.dta` and `PolicyRules.dta` in the folder `data/`. Both are produced by the Stata code of Kline and Tartari (2016) from MDRC's Jobs First public-use file, which requires an [application to MDRC](http://www.mdrc.org/available-public-use-files#bookmark4). We cannot distribute the data; the files in `output/` contain no records of individual women.

## How to run the code

Install the packages with `pip install -r requirements.txt` (Python 3.13) and start each script from the folder that contains it:

```bash
python table1_clp_ols.py
python table2_B2_clp_coarse.py --workers 4
python table3_B3_clp_granular.py --workers 4
python table4_B4_welfare.py
python tableB5_uniform_bands.py
python tableB1_coverage_sim.py --workers 4
```

All scripts write to `output/`, which already holds the results reported in the paper, including the 51 fold assignments behind the cross-fitted estimates. As shipped, the scripts for Tables 2 to 4 and B.2 to B.5 therefore only assemble the tables from the stored assignments, in under one minute each. To recompute everything from the data, delete `output/fold_assignments/`.

Approximate running times on an Apple M-series laptop, when recomputing: Table 1 under one minute; Tables 2 and B.2 about half an hour with four processes; Tables 3, 4, B.3, B.4 and B.5 together about an hour and a half with four processes; Table B.1 about 45 minutes with five processes.

## Contact

Gevorg Khandamiryan (gevorgkh@berkeley.edu) is responsible for the repository maintenance.

## References

Patrick Kline and Melissa Tartari. Bounding the labor supply responses to a randomized welfare experiment: A revealed preference approach. American Economic Review, 106(4):972–1014, 2016.
