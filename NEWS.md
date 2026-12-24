# frailtynew3 3.0.0 (2026-11-27)

## Infrastructure and API updates

* Added `failcode = 1` (and integer `subHazard` event selection, e.g.,
  `subHazard = TRUE, failcode = 2` or `subHazard = 2`) to `hlike.frailty()` so
  Fine-Gray subdistribution hazard frailty models can be fitted directly for any
  competing event cause `k in 1..m` without manual status recoding, while
  displaying the selected event type `k` (e.g., `Type = 2`) in `beta` and
  `lambda.0` outputs.
* Migrated build configuration to C++17 (`Depends: R (>= 4.3.0)`,
  `LinkingTo: RcppEigen`) over a pure `.Call` ABI (`<R.h>`, `<Rinternals.h>`,
  no runtime `Imports: Rcpp`, and safe non-OpenMP fallback).
* Added concise S3 `print.frailtyHL()` method (registered in `NAMESPACE`) so
  printing a `"frailtyHL"` object avoids dumping large `Hinv` matrices.
* Kept `exact.deriv = getOption("frailtyHL.exact.deriv", FALSE)` defaulting to
  `FALSE` for backward compatibility with `v2.3`--`v2.5.0` monograph estimates.

# frailtynew3 2.5.0 (2026-11-26)

## Breaking and validation changes

* `jmfit()` now strictly enforces `RespDist = "FM"` (`Link = "log"`) on Cox
  survival submodels and rejects `RespDist = "AFT"` with an explicit error
  (use `mlmfit()` for AFT frailty models).
* `frailtyHL(..., RandDist = "Gamma", dord = 0 | 2)` rejects non-binary
  random-effect design matrices `Z` (such as continuous random slopes), and
  emits a warning for `dord = 1`; the Stirling correction in `fhl_cox_gamma.cpp`
  also guards against `1 + alpha * (Z^T delta) <= 0`.
* `CmpRsk()` now requires positive event cause codes to be sequential `1..m`
  starting at `1`.
* Centered and column-scaled rank checks (`fhl_check_cox_design_rank()`,
  `fhl_check_lmm_design_rank()`) now catch rank-deficient designs spanning the
  constant vector `1_n` across `frailtyHL()`, `hlike.frailty()`, `jmfit()`, and
  `frailty.vs()` (unless `allow_rank_def = TRUE` under positive penalties),
  while avoiding false positives on large-mean covariates (`1e8 + rnorm()`).
* Nested slash random-effect terms `(1 | g1/g2)` are now accepted across
  `HGLMFactorList()`, `frailtyHL()`, `mlmfit()`, and `jmfit()`.

## Opt-in exact derivatives and tie-handling flags

* Added `exact.deriv = getOption("frailtyHL.exact.deriv", FALSE)` to
  `frailtyHL()`, `hlike.frailty()`, and `jmfit()`:
  - `FALSE` (default) preserves `v2.3`/`v2.4.0` monograph point estimates
    (including `renal` `jmfit2` fixed-`tau` PREML updates at `|grad| = 4.04145`).
  - `TRUE` activates exact implicit dispersion/PREML derivatives (`dQ/dbeta` in
    Gamma `mord = 1`, `dbeta/dtheta` and `dA_j/dtheta` in `hlike.frailty()`,
    and `dW_surv^*/dgamma_k` + `dtau/dpsi` in `jmfit()`), achieving `0/126`
    convergence failures in competing-risks stress suites and `|grad| < 4e-7`
    (`renal` `jmfit2` converges in 25 iterations instead of 97).
  - Defaults to `FALSE` to preserve backward compatibility with published
    monograph estimates (opt-in via `exact.deriv = TRUE` or
    `options(frailtyHL.exact.deriv = TRUE)`).
* Added `ipcw.left = FALSE` to `hlike.frailty()`: `FALSE` (default) preserves
  right-continuous `G(t)` IPCW weights (Ha, Jeong & Lee 2017, Eq. 6.41), while
  `TRUE` selects left-continuous `G(t-)` for exact tie parity with `cmprsk::crr`.

## Numerical, correctness, and performance fixes

* **Cox Gamma (`frailtyHL`):** Fixed `Hinv_u` (`ISS-M1-002`) unconditionally,
  switched `mord = 0, dord = 2` `pAIC`/`rAIC` to `p4`/`p3` (`ISS-M1-005`),
  fixed boundary `alpha_fin` synchronization and scaled LU fallback
  (`ISS-M1-006`), added a diagnostic warning recommending `dord = 1` on
  non-concave Gamma `dord = 2` boundaries (`ISS-M3-007`), and ensured iteration
  1 always executes when `convergence > 1.0`.
* **Cox Normal and AR(1) (`frailtyHL`):** Resynchronized post-fit `se_core`
  (`clam0_se`, `H0_se`, `Hinv_se`), fixed multi-RE Normal `dord = 2`, added
  `is_cox_limit` masking and scaled Schur-Sylvester evaluation in AR(1),
  implemented exact tensor Wick fourth-order Laplace correction for AR(1)
  `dord = 2`, removed SVD eigenvalue clipping in AR(1) `logdet`, fixed fixed-alpha
  `rho` updates, and ensured `convergence > 1.0` executes iteration 1.
* **Competing risks (`hlike.frailty`):** Fixed `theta.pvalue` LRT scaling with
  Breslow null Laplace correction and native `O(N + n_y)` `fhl_fit_subhazard_null`
  (6.67x speedup), fixed formula interactions/factors (`model.matrix()`), added
  Riemannian Fisher-metric Levenberg-Marquardt with SPD projection (`[1e-10, 1e4]`),
  improved `order = 2` `uniroot` tolerance (`1e-10`) and exported `s_bv`, `Fh`,
  and `rAIC.sbv`, validated `inits$theta` structure, and added a C `.Call` guard
  for `subhazard = 1` (`m == 1 && cov_type == 0`).
* **Multilevel AFT (`mlmfit`):** Added two-level Schur `fhl_aft_2re_cluster_hl11`
  solver (`71x` to `407.92x` speedup on 2-RE `HL(1,1)`), fixed Armijo stopping
  at `max_gpv <= tol_gpv`, and enforced unconditional `Model`/`RespDist`/`Link`/`RandDist`
  validation for `mord = 0` and `mlmfit1`/`mlmfit2`.
* **Joint models (`jmfit`):** Fixed `jmfit_FM` post-loop synchronization and
  returned `h.like` and `aic`, fused `dpotrf` + Schur inverse in
  `fhl_c_lognormal_inverse_logdet` (`1.50x` to `1.75x` speedup), and clamped
  `sqrt(hinv)` against negative rounding noise.
* **Variable selection (`frailty.vs`):** Fixed HL penalty `wl_diag` at
  `B[j] == 0` and `tau = 2`, synchronized `(beta, v, alpha)` convergence and
  post-fit `G_mat`, retained `hlike2 + hlike3 + adj2` in `BIC` when
  `varfixed = TRUE` with `alpha > 0`, removed unscaled `logdet_H22 < log(1e-7)`,
  preserved vector `varinit`, added 2-RE SPD backtracking and `Rf_fround` SPD
  preservation, and fixed overflow/underflow in `fhl_vs_check_2re_corr`.
* **Shared C/OpenMP infrastructure:** Fixed `long double` risk-sweep cancellation,
  checked risk-set unpacking and `gesv` finiteness, hoisted loop `R_alloc`
  buffers (`2.10x` to `2.19x` LTRC Cox speedup), replaced all 12-digit
  `3.14159*` literals with `M_PI` across native source files, and expanded `tests/test_omp_determinism.R`
  to verify `0.0` ULP `%a` hex equality across all 11 sub-engines (`12` fits).

## Documentation and errata

* Updated `man/frailtyHL.Rd`, `man/hlike.frailty.Rd`, `man/jmfit.Rd`,
  `man/mlmfit.Rd`, `man/frailty.vs.Rd`, `man/test.Rd`, `man/frailtyHL-package.Rd`,
  and `inst/architecture.md` (12 registered `.Call` routines).
* Added `inst/ERRATA.md` covering all verified monograph, competing-risks,
  literature, and `.Rd` errata (`ISS-M21-016`..`ISS-M3-006`, `E-CR-01`..`13`,
  `ERR-E-01`..`09`, `ERR-CH8-01`..`08`, `ERR-JM-001`..`005`, `ERR-VS-01`..`08`,
  and Wu, Feng & Li 2025 Eq. 17).

# frailtynew3 2.4.0 (2026-11-23)

* Native C and OpenMP estimation engine across all six hierarchical-likelihood
  survival model families:
  - Cox proportional-hazards frailty models (`frailtyHL`) with Gamma, Normal
    (log-normal), and AR(1) random effects, supporting single and multiple
    random-effect components, right-censored data, and left-truncated counting
    processes (`Surv(entry, exit, status)`).
  - Competing-risks frailty models (`CmpRsk`, `hlike.frailty`) for cause-specific
    hazards and Fine-Gray IPCW subdistribution hazards under univariate,
    independent, exchangeable, and unstructured frailty covariances, including
    second-order Laplace approximation (`order = 2`) for univariate frailty.
  - Multilevel log-normal accelerated failure time (AFT) mixed models (`mlmfit`)
    for one and two random-effect components under both `HL(0,1)` (`mord = 0`)
    and first-order Laplace `HL(1,1)` (`mord = 1`) approximations.
  - Joint longitudinal and time-to-event models (`jointmodeling`, `jmfit`) for
    Gaussian-Cox, Gaussian-bivariate Cox, and bivariate frailty formulations.
  - Penalized variable selection (`frailty.vs`) with LASSO, SCAD, and HL
    penalties for uncorrelated and correlated random-effect Cox frailty models
    using native grid evaluation and BIC/GCV tuning selection.
* Numerical linear algebra and OpenMP runtime:
  - Compressed `O(n + m)` survival risk-set sweeps and sparse CSR/CSC `[X, Z]`
    Gram and direct-trace operators with deterministic strip-parallel OpenMP
    and runtime-dispatched AVX2+FMA / generic blocked Cholesky kernels.
  - Strict positive-definite Cholesky verification on symmetric h-likelihood
    Hessians and Schur complements, cancellation-free small-variance expansions
    for Gamma and AR(1) Laplace objectives, and 60-stage continued-fraction
    Mills-ratio evaluation in right-censored AFT models.
