# Input data

Place these two files in this folder, or set the environment variable `CLP_DATA_DIR` to the
folder that holds them:

| File              | Source |
|-------------------|--------|
| `JF.dta`          | `DerivedData/` of the Kline and Tartari (2016) replication code |
| `PolicyRules.dta` | `DerivedData/` of the Kline and Tartari (2016) replication code |

The Stata code of Kline and Tartari builds both files from MDRC's Jobs First public-use file
`ctadmrec.dta`, which requires an application to MDRC
(<http://www.mdrc.org/available-public-use-files#bookmark4>). The data are not redistributed
with this package, and no file written by the scripts contains records of individual women:
the outputs hold estimates, interval limits and counts only.
