# frailtynew3
Hierarchical-likelihood (`h`-likelihood) estimation for survival frailty models
with a unified C++17/OpenMP numerical backend:

- **Cox Frailty Models (`frailtyHL`)**:
  - Gamma frailty (single & multiple random effects, right-censored, left-truncated & stratified): `fhl_fit_cox_gamma`
  - Log-normal frailty (single & multiple random effects, right-censored, left-truncated & stratified): `fhl_fit_cox_normal`
  - AR(1) frailty (tridiagonal precision, including stratified baseline hazards): `fhl_fit_cox_ar1`
- **Competing Risks (`CmpRsk`, `hlike.frailty`)**: `fhl_fit_competing_risks`
- **Multilevel AFT Mixed Models (`mlmfit`, `HL(0,1)` & `HL(1,1)`)**: `fhl_fit_aft_1re`, `fhl_fit_aft_2re`
- **Joint Longitudinal-Survival & Bivariate Frailty Models (`jointmodeling`, `jmfit`)**: `fhl_fit_jm_cox1`, `fhl_fit_jm_cox2`, `fhl_fit_jm_frailty`
- **Penalized Variable Selection (`frailty.vs` -- LASSO, SCAD, HL)**: `fhl_fit_vs_1re`, `fhl_fit_vs_2re`

See [`inst/architecture.md`](inst/architecture.md) for mathematical formulations,
linear-algebra invariants, and native module organization.

## Installation

Install the precompiled binary from R-Universe (recommended, no compiler required):

```r
install.packages(
  "frailtynew3",
  repos = c("https://guidetuanhp.r-universe.dev", "https://cloud.r-project.org")
)
```

Or install the latest development version directly from GitHub (requires R >= 4.3.0,
`RcppEigen`, and a C++17 compiler / Rtools):

```r
if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes")
remotes::install_github("guidetuanhp/frailtynew3", force = TRUE)
```

## Quick Start

```r
library(frailtynew3)
data(kidney, package = "frailtynew3")

fit <- frailtyHL(
  Surv(time, status) ~ sex + age + (1 | id),
  data = kidney,
  RandDist = "Normal",
  mord = 0,
  dord = 1
)
summary(fit)
```

### Stratified Cox Frailty Models (`strata()`)

Stratified baseline hazards $\lambda_{0j}(t)$ follow the standard `survival::coxph`
`strata()` formula syntax across `"Normal"`, `"Gamma"`, and `"AR1"` frailty models.
For recurrent-event data (such as `kidney`, with 1st and 2nd infections per patient `id`),
create an explicit event-order factor first. Default `Maxiter` and `convergence`
tolerances can be tightened (e.g., `Maxiter = 500, convergence = 1e-8`) if stricter
precision is needed:

```r
library(frailtynew3)
data(kidney, package = "frailtynew3")

dat <- kidney
dat$event <- factor(ave(seq_len(nrow(dat)), dat$id, FUN = seq_along))

# 1. Standard (unstratified) log-normal shared frailty, HL(0,1)
fit_ln <- frailtyHL(
  Surv(time, status) ~ age + sex + (1 | id),
  data = dat, RandDist = "Normal", mord = 0, dord = 1
)
summary(fit_ln)

# 2. Stratified log-normal frailty (stratum-specific baseline hazards, common beta)
fit_common_01 <- frailtyHL(
  Surv(time, status) ~ age + sex + strata(event) + (1 | id),
  data = dat, RandDist = "Normal", mord = 0, dord = 1
)
summary(fit_common_01)
head(fit_common_01$baseline)

fit_common_11 <- frailtyHL(
  Surv(time, status) ~ age + sex + strata(event) + (1 | id),
  data = dat, RandDist = "Normal", mord = 1, dord = 1
)
summary(fit_common_11)

# 3. Stratified log-normal frailty (stratum-specific baseline hazards and beta_j)
# Note: `event` must be a factor (or use `(age + sex):strata(event)`).
fit_specific_01 <- frailtyHL(
  Surv(time, status) ~ age:event + sex:event + strata(event) + (1 | id),
  data = dat, RandDist = "Normal", mord = 0, dord = 1
)
s_spec <- summary(fit_specific_01)
s_spec
s_spec$conf.int
head(s_spec$frailty)
head(fit_specific_01$baseline)

# 4. Stratified Gamma frailty (stratum-specific baseline hazards and beta_j)
fit_specific_gamma <- frailtyHL(
  Surv(time, status) ~ age:event + sex:event + strata(event) + (1 | id),
  data = dat, RandDist = "Gamma", mord = 0, dord = 1
)
summary(fit_specific_gamma)
```

For datasets with sparse higher-order recurrences (e.g., `cgd`), cap the event-order
stratum explicitly before fitting:
`dat$event <- factor(pmin(ave(seq_len(nrow(dat)), dat$id, FUN = seq_along), 2L), labels = c("1", "2+"))`.

### Subhazard Competing-Risks Frailty Models (`failcode = 1` / `failcode = 2`)

For Fine-Gray subdistribution hazard frailty models (`subHazard = TRUE`), specify
`failcode = 1` (default) for Type 1 or `failcode = 2` (or `subHazard = 2`) for
Type 2 directly without manual status recoding:

```r
data(test, package = "frailtynew3")
q <- length(unique(test$id))
inits_sh <- list(beta = c(0, 0), theta = 0.05, v = rep(0, q))

# Subhazard Frailty (Type 1)
SHFM1 <- hlike.frailty(
  CmpRsk(time, status) ~ x1 + x2 + cluster(id),
  data = test, inits = inits_sh,
  order = 1, frailty.cov = "none", subHazard = TRUE, failcode = 1, MAX.ITER = 300
)

# Subhazard Frailty (Type 2 -- outputs Type = 2 directly)
SHFM2 <- hlike.frailty(
  CmpRsk(time, status) ~ x1 + x2 + cluster(id),
  data = test, inits = inits_sh,
  order = 1, frailty.cov = "none", subHazard = TRUE, failcode = 2, MAX.ITER = 500
)
```
