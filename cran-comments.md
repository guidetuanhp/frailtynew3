## Dev-Comparison Mirror Release (frailtynew3 3.0.0)

Synchronized dev-comparison mirror of `frailtyHL` 3.0.0 (`Package: frailtynew3`, generated deterministically for side-by-side co-loading with `frailtyHL` 2.3):

* **C++17 & RcppEigen infrastructure (Phase 0):**
  Migrates package compilation to C++17 (`Depends: R (>= 4.3.0)`,
  `LinkingTo: RcppEigen`, no runtime `Imports: Rcpp`) over a pure `.Call` ABI
  with OpenMP optional fallback, adds `S3method(print, frailtyHL)`, and preserves
  `exact.deriv = getOption("frailtyHL.exact.deriv", FALSE)` defaulting to
  `FALSE` for backward compatibility with `v2.3`--`v2.5.0` monograph estimates.
* **Validation and numerical robustness improvements:**
  Enforces `RespDist = "FM"` in `jmfit()`, sequential `1..m` causes in
  `CmpRsk()`, binary `Z` checks for Gamma `dord = 0 | 2`, centered/scaled rank
  checks across all estimators, nested `(1 | g1/g2)` random effects, `ISS-M1-002`
  `Hinv_u` correction, Normal/AR(1) `se_core` resynchronization, AR(1) Wick
  `dord = 2`, Riemannian Fisher-metric LM in `hlike.frailty()`, 2-level Schur
  `HL(1,1)` AFT solver, exact HL `wl_diag` and 2-RE SPD backtracking in
  `frailty.vs()`, `M_PI` precision across C files, and OpenMP thread-count
  determinism across all 11 sub-engines (`<= 2` threads when `OMP_NUM_THREADS`
  is unset).
* **Documentation and errata:**
  Updates `man/*.Rd` documentation (all `codoc` checks pass) and adds
  `inst/ERRATA.md` summarizing verified monograph and literature errata.

## Test environments

* Local Windows 10 x86_64, R 4.5.0 (Rtools45 GCC 14.3.0, `--as-cran`)

## R CMD check results

0 errors | 0 warnings | 3 notes (locally under `R CMD check --as-cran`):

* `checking CRAN incoming feasibility ... NOTE`: `New submission` (expected
  for the `frailtynew3` dev-comparison package name).
* `checking for future file timestamps ... NOTE`: `unable to verify current time`
  (local build environment runs offline without external time-server access).
* `checking HTML version of manual ... NOTE`: `Skipping checking math rendering:
  package 'V8' unavailable` (`V8` is not installed locally).

## Reverse dependencies

None (`frailtynew3` is a local dev-comparison mirror of `frailtyHL` 3.0.0;
`extrafrail`, which has `Suggests: frailtyHL`, was not re-checked offline in
this release cycle).
