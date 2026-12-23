# frailtynew3
Hierarchical-likelihood (`h`-likelihood) estimation for survival frailty models
with a unified C/OpenMP numerical backend:

- **Cox Frailty Models (`frailtyHL`)**:
  - Gamma frailty (single & multiple random effects, right-censored, left-truncated & stratified): `fhl_fit_cox_gamma`
  - Log-normal frailty (single & multiple random effects, right-censored, left-truncated & stratified): `fhl_fit_cox_normal`
  - AR(1) frailty (tridiagonal precision, including stratified baseline hazards): `fhl_fit_cox_ar1`
- **Competing Risks (`CmpRsk`, `hlike.frailty`)**: `fhl_fit_competing_risks`
- **Multilevel AFT Mixed Models (`mlmfit`, `HL(0,1)` & `HL(1,1)`)**: `fhl_fit_aft_1re`, `fhl_fit_aft_2re`
- **Joint Longitudinal-Survival & Bivariate Frailty Models (`jointmodeling`, `jmfit`)**: `fhl_fit_jm_cox1`, `fhl_fit_jm_cox2`, `fhl_fit_jm_frailty`
- **Penalized Variable Selection (`frailty.vs` — LASSO, SCAD, HL)**: `fhl_fit_vs_1re`, `fhl_fit_vs_2re`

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

### Stratified & Event-Order-Specific Cox Frailty Models (`strata.event = "specific"`)

For recurrent-event data (such as `kidney`, with 1st and 2nd infections per patient `id`),
setting `strata.event = "specific"` automatically stratifies baseline hazards by within-cluster
event order (`Event 1`, `Event 2`, ...) and estimates separate regression coefficients
$\beta_j$ for all covariates across each recurrence without manually creating indicator columns:

```r
library(frailtynew3)
data(kidney, package = "frailtynew3")

# Automatic Event 1 & Event 2 baseline hazards + separate (sex, age) effects (Log-Normal HL(0,1))
fit_ev_norm <- frailtyHL(
  Surv(time, status) ~ sex + age + (1 | id),
  data = kidney,
  RandDist = "Normal",
  mord = 0,
  dord = 1,
  strata.event = "specific"
)
print(fit_ev_norm)

# Same event-specific model with Gamma frailty HL(1,2)
fit_ev_gam <- frailtyHL(
  Surv(time, status) ~ sex + age + (1 | id),
  data = kidney,
  RandDist = "Gamma",
  mord = 1,
  dord = 2,
  strata.event = "specific"
)
print(fit_ev_gam)

# Automatic event-order baseline hazards with shared beta (strata.event = "common")
fit_ev_common <- frailtyHL(
  Surv(time, status) ~ sex + age + (1 | id),
  data = kidney,
  RandDist = "Normal",
  mord = 0,
  dord = 1,
  strata.event = "common"
)

# Explicit strata() and stratum-covariate interactions are also supported
fit_str_sex <- frailtyHL(
  Surv(time, status) ~ age + strata(sex) + (1 | id),
  data = kidney, RandDist = "Normal", mord = 0, dord = 1
)
fit_int_age <- frailtyHL(
  Surv(time, status) ~ age:strata(sex) + (1 | id),
  data = kidney, RandDist = "Normal", mord = 0, dord = 1
)
```

For datasets with many recurrences (e.g., `cgd`), pass `max.strata = 2` (or `3`) with
`strata.event = "specific"` / `"common"` to pool sparse high-order recurrences into
`"Event 2+"` / `"Event 3+"`.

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
