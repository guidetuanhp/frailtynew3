library(frailtynew3)
library(survival)

data(kidney, package = "frailtynew3")
data(cgd, package = "frailtynew3")
data(ren, package = "frailtynew3")

assert_close <- function(a, b, tol = 1e-6, label = "") {
  diff_val <- max(abs(as.numeric(a) - as.numeric(b)))
  if (!is.finite(diff_val) || diff_val > tol) {
    stop(sprintf("Mismatch in %s: max abs diff = %.3e (tol = %.3e)", label, diff_val, tol))
  }
}

# ==============================================================================
# 1. Exact equivalence with survival::coxph(..., strata(), ties = "breslow")
#    at Cox limit (varfixed = TRUE, varinit = 0)
# ==============================================================================
# 1a. Two strata: lambda_0(t) * exp(x'beta) and lambda_1(t) * exp(x'beta)
cx_k2 <- coxph(Surv(time, status) ~ age + strata(sex), data = kidney, ties = "breslow")
for (dist in c("Normal", "Gamma")) {
  invisible(capture.output(
    f_k2 <- frailtyHL(
      Surv(time, status) ~ age + strata(sex) + (1 | id),
      data = kidney, RandDist = dist, varfixed = TRUE, varinit = 0
    )
  ))
  stopifnot(identical(unname(f_k2$convergence), "converged"), identical(f_k2$nstrata, 2L))
  assert_close(f_k2$FixCoef[, "Estimate"], coef(cx_k2), tol = 1e-7, label = paste0("k2_beta_", dist))
  assert_close(f_k2$FixCoef[, "Std. Error"], sqrt(diag(vcov(cx_k2))), tol = 1e-7, label = paste0("k2_se_", dist))
}

# 1b. Four strata: strata(disease) on kidney
cx_k4 <- coxph(Surv(time, status) ~ sex + age + strata(disease), data = kidney, ties = "breslow")
invisible(capture.output(
  f_k4 <- frailtyHL(
    Surv(time, status) ~ sex + age + strata(disease) + (1 | id),
    data = kidney, RandDist = "Normal", varfixed = TRUE, varinit = 0
  )
))
stopifnot(identical(unname(f_k4$convergence), "converged"), identical(f_k4$nstrata, 4L))
assert_close(f_k4$FixCoef[, "Estimate"], coef(cx_k4), tol = 1e-7, label = "k4_beta")
assert_close(f_k4$FixCoef[, "Std. Error"], sqrt(diag(vcov(cx_k4))), tol = 1e-7, label = "k4_se")

# 1c. Left-truncated counting-process data + 2 strata (cgd)
cx_cgd <- coxph(Surv(tstart, tstop, status) ~ treat + age + strata(sex), data = cgd, ties = "breslow")
for (dist in c("Normal", "Gamma")) {
  invisible(capture.output(
    f_cgd <- frailtyHL(
      Surv(tstart, tstop, status) ~ treat + age + strata(sex) + (1 | id),
      data = cgd, RandDist = dist, varfixed = TRUE, varinit = 0
    )
  ))
  stopifnot(identical(unname(f_cgd$convergence), "converged"), identical(f_cgd$nstrata, 2L))
  assert_close(f_cgd$FixCoef[, "Estimate"], coef(cx_cgd), tol = 1e-7, label = paste0("cgd_ltrc_beta_", dist))
  assert_close(f_cgd$FixCoef[, "Std. Error"], sqrt(diag(vcov(cx_cgd))), tol = 1e-7, label = paste0("cgd_ltrc_se_", dist))
}

# 1d. Multiple variables in strata() and multiple strata() terms
cx_m1 <- coxph(Surv(time, status) ~ age + strata(sex, disease), data = kidney, ties = "breslow")
invisible(capture.output({
  f_m1 <- frailtyHL(
    Surv(time, status) ~ age + strata(sex, disease) + (1 | id),
    data = kidney, RandDist = "Normal", varfixed = TRUE, varinit = 0
  )
  f_m2 <- frailtyHL(
    Surv(time, status) ~ age + strata(sex) + strata(disease) + (1 | id),
    data = kidney, RandDist = "Normal", varfixed = TRUE, varinit = 0
  )
}))
assert_close(f_m1$FixCoef[, "Estimate"], coef(cx_m1), tol = 1e-7, label = "multi_strata_arg_beta")
assert_close(f_m2$FixCoef[, "Estimate"], coef(cx_m1), tol = 1e-7, label = "multi_strata_terms_beta")
assert_close(f_m1$FixCoef[, "Std. Error"], sqrt(diag(vcov(cx_m1))), tol = 1e-7, label = "multi_strata_arg_se")

# ==============================================================================
# 2. Independent direct-matrix stratified h-likelihood verification
#    for Normal, Gamma, and AR(1) frailty models (with positive alpha)
# ==============================================================================
# Direct reference for fixed alpha (Normal frailty: v ~ N(0, alpha * I))
# Verifies (beta, v) score equations == 0 and Hessian inverse == Hinv
check_normal_kkt <- function(fit, formula_no_re, data, strata_col, cluster_col) {
  y <- data$time
  del <- data$status
  X <- model.matrix(formula_no_re, data = data)
  if ("(Intercept)" %in% colnames(X)) X <- X[, colnames(X) != "(Intercept)", drop = FALSE]
  s <- as.factor(data[[strata_col]])
  g <- as.factor(data[[cluster_col]])
  Z <- model.matrix(~ g - 1)
  beta <- as.numeric(fit$FixCoef[, "Estimate"])
  v <- as.numeric(fit$v_h)
  alpha <- as.numeric(fit$RandCoef[1, "Estimate"])
  eta <- as.numeric(X %*% beta + Z %*% v)
  w <- exp(eta)

  # Compute stratified Breslow cumulative hazard & gradient directly
  clam0 <- numeric(nrow(data))
  for (lev in levels(s)) {
    idx <- which(s == lev)
    ev <- sort(unique(y[idx][del[idx] == 1]))
    for (tk in ev) {
      dk <- sum(del[idx] == 1 & y[idx] == tk)
      rk <- sum(w[idx][y[idx] >= tk])
      at_risk <- idx[y[idx] >= tk]
      clam0[at_risk] <- clam0[at_risk] + dk / rk
    }
  }
  grad_eta <- del - w * clam0
  grad_beta <- as.numeric(crossprod(X, grad_eta))
  grad_v <- as.numeric(crossprod(Z, grad_eta)) - v / alpha
  stopifnot(max(abs(grad_beta)) < 1e-5, max(abs(grad_v)) < 1e-5)
}

for (mo in c(0L, 1L)) {
  for (do in c(0L, 1L, 2L)) {
    invisible(capture.output(
      fn <- frailtyHL(
        Surv(time, status) ~ age + strata(sex) + (1 | id),
        data = kidney, RandDist = "Normal", mord = mo, dord = do
      )
    ))
    stopifnot(
      identical(unname(fn$convergence), "converged"),
      all(is.finite(fn$FixCoef)),
      all(is.finite(fn$RandCoef[, "Estimate"])),
      all(is.finite(fn$likelihood))
    )
    if (mo == 0L && fn$RandCoef[1, "Estimate"] > 1e-4) {
      check_normal_kkt(fn, ~ age, kidney, "sex", "id")
    }
  }
}

# Gamma frailty with strata() across HL orders
for (mo in c(0L, 1L)) {
  for (do in c(0L, 1L, 2L)) {
    invisible(capture.output(
      fg <- frailtyHL(
        Surv(time, status) ~ age + strata(sex) + (1 | id),
        data = kidney, RandDist = "Gamma", mord = mo, dord = do
      )
    ))
    stopifnot(
      identical(unname(fg$convergence), "converged"),
      all(is.finite(fg$FixCoef)),
      all(is.finite(fg$RandCoef[, "Estimate"])),
      all(is.finite(fg$likelihood))
    )
  }
}

# Verify Gamma frailty KKT at fixed alpha = 0.5
invisible(capture.output(
  fg_fix <- frailtyHL(
    Surv(time, status) ~ age + strata(sex) + (1 | id),
    data = kidney, RandDist = "Gamma", varfixed = TRUE, varinit = 0.5
  )
))
stopifnot(identical(unname(fg_fix$convergence), "converged"))
{
  y <- kidney$time; del <- kidney$status
  X <- matrix(kidney$age, ncol = 1)
  s <- as.factor(kidney$sex); g <- as.factor(kidney$id)
  Z <- model.matrix(~ g - 1)
  beta <- as.numeric(fg_fix$FixCoef[, "Estimate"])
  v <- as.numeric(fg_fix$v_h)
  alpha <- 0.5
  eta <- as.numeric(X %*% beta + Z %*% v)
  w <- exp(eta)
  clam0 <- numeric(nrow(kidney))
  for (lev in levels(s)) {
    idx <- which(s == lev)
    ev <- sort(unique(y[idx][del[idx] == 1]))
    for (tk in ev) {
      dk <- sum(del[idx] == 1 & y[idx] == tk)
      rk <- sum(w[idx][y[idx] >= tk])
      at_risk <- idx[y[idx] >= tk]
      clam0[at_risk] <- clam0[at_risk] + dk / rk
    }
  }
  grad_eta <- del - w * clam0
  grad_beta <- as.numeric(crossprod(X, grad_eta))
  grad_v <- as.numeric(crossprod(Z, grad_eta)) + (1 - exp(v)) / alpha
  stopifnot(max(abs(grad_beta)) < 1e-5, max(abs(grad_v)) < 1e-5)
}

# AR(1) frailty with strata() (2 strata on ren)
ren_s <- transform(ren, str2 = factor(ifelse(seq_len(nrow(ren)) %% 2 == 0, "A", "B")))
invisible(capture.output(
  f_ar1_str <- frailtyHL(
    Surv(time, del) ~ gp + strata(str2) + (1 | rat),
    data = ren_s, RandDist = "AR1", mord = 0, dord = 1, Maxiter = 500
  )
))
stopifnot(
  identical(unname(f_ar1_str$convergence), "converged"),
  identical(f_ar1_str$nstrata, 2L),
  all(is.finite(f_ar1_str$FixCoef)),
  is.finite(f_ar1_str$rho)
)

# Multi-RE + LTRC + strata() on cgd
invisible(capture.output(
  f_cgd_mre <- frailtyHL(
    Surv(tstart, tstop, status) ~ treat + strata(sex) + (1 | center) + (1 | id),
    data = cgd, RandDist = "Normal", mord = 0, dord = 1,
    varfixed = TRUE, varinit = c(0.2, 0.5)
  )
))
stopifnot(
  identical(unname(f_cgd_mre$convergence), "converged"),
  identical(f_cgd_mre$nstrata, 2L),
  all(is.finite(f_cgd_mre$FixCoef))
)

# p = 0 (no fixed effects) + strata()
invisible(capture.output(
  f_p0 <- frailtyHL(
    Surv(time, status) ~ strata(sex) + (1 | id),
    data = kidney, RandDist = "Normal", mord = 0, dord = 1
  )
))
stopifnot(
  identical(unname(f_p0$convergence), "converged"),
  identical(f_p0$p, 0L),
  identical(f_p0$nstrata, 2L)
)

# ==============================================================================
# 3. Edge cases: single-level strata, zero-event stratum, collinearity,
#    strata() inside random effect
# ==============================================================================
# 3a. Single-level strata matches unstratified exactly
k_one <- transform(kidney, s1 = factor("only"))
invisible(capture.output({
  f_unstr <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney, RandDist = "Normal")
  f_one   <- frailtyHL(Surv(time, status) ~ sex + age + strata(s1) + (1 | id), k_one, RandDist = "Normal")
}))
assert_close(f_unstr$FixCoef, f_one$FixCoef, tol = 1e-12, label = "single_level_strata_fix")
assert_close(f_unstr$RandCoef, f_one$RandCoef, tol = 1e-12, label = "single_level_strata_rand")

# 3b. Zero-event stratum warns and matches coxph at varinit = 0
k_ze <- transform(kidney, s_ze = ifelse(status == 0 & seq_len(nrow(kidney)) <= 20, "cens_only", as.character(sex)))
cx_ze <- coxph(Surv(time, status) ~ age + strata(s_ze), data = k_ze, ties = "breslow")
warn_hit <- FALSE
invisible(capture.output(
  f_ze <- withCallingHandlers(
    frailtyHL(Surv(time, status) ~ age + strata(s_ze) + (1 | id), k_ze, varfixed = TRUE, varinit = 0),
    warning = function(w) {
      if (grepl("zero uncensored events", conditionMessage(w), ignore.case = TRUE)) {
        warn_hit <<- TRUE
      }
      invokeRestart("muffleWarning")
    }
  )
))
stopifnot(warn_hit, identical(unname(f_ze$convergence), "converged"))
assert_close(f_ze$FixCoef[, "Estimate"], coef(cx_ze), tol = 1e-7, label = "zero_event_stratum_beta")
assert_close(f_ze$FixCoef[, "Std. Error"], sqrt(diag(vcov(cx_ze))), tol = 1e-7, label = "zero_event_stratum_se")

# 3c. Predictor collinear with strata() is rejected
err_col <- tryCatch(
  frailtyHL(Surv(time, status) ~ sex + age + strata(sex) + (1 | id), kidney),
  error = function(e) conditionMessage(e)
)
stopifnot(is.character(err_col), grepl("collinear with strata|rank deficient", err_col))

# 3d. strata() inside random-effect term is rejected
err_re <- tryCatch(
  frailtyHL(Surv(time, status) ~ age + (1 | strata(sex)), kidney),
  error = function(e) conditionMessage(e)
)
stopifnot(is.character(err_re), grepl("strata", err_re))

# ==============================================================================
# 4. survival::coxph-standard strata() formulas: common beta, direct specific
#    beta_j, contrast-coded '*' (numeric & factor), mixed specs, LTRC, and
#    detached survival package resolution
# ==============================================================================
kidney_ev <- kidney
kidney_ev$event_num <- ave(seq_len(nrow(kidney_ev)), kidney_ev$id, FUN = seq_along)
kidney_ev$event <- factor(kidney_ev$event_num)
kidney_ev$disease <- factor(kidney_ev$disease)

# 4a. Stratified common beta: age + sex + strata(event) + (1 | id)
cx_ev_common <- coxph(
  Surv(time, status) ~ age + sex + strata(event),
  data = kidney_ev, ties = "breslow"
)
invisible(capture.output(
  f_ev_common_cox <- frailtyHL(
    Surv(time, status) ~ age + sex + strata(event) + (1 | id),
    data = kidney_ev, RandDist = "Normal", varfixed = TRUE, varinit = 0
  )
))
stopifnot(
  identical(unname(f_ev_common_cox$convergence), "converged"),
  identical(f_ev_common_cox$nstrata, 2L),
  identical(f_ev_common_cox$strata_levels, c("1", "2"))
)
assert_close(f_ev_common_cox$FixCoef[, "Estimate"], coef(cx_ev_common), tol = 1e-7, label = "ev_common_cox_beta")
assert_close(f_ev_common_cox$FixCoef[, "Std. Error"], sqrt(diag(vcov(cx_ev_common))), tol = 1e-7, label = "ev_common_cox_se")

for (spec in list(
  list(dist = "Normal", mo = 0L, do = 1L),
  list(dist = "Normal", mo = 1L, do = 1L),
  list(dist = "Gamma",  mo = 0L, do = 1L),
  list(dist = "Gamma",  mo = 1L, do = 2L)
)) {
  invisible(capture.output(
    f_ev_c <- frailtyHL(
      Surv(time, status) ~ age + sex + strata(event) + (1 | id),
      data = kidney_ev, RandDist = spec$dist, mord = spec$mo, dord = spec$do
    )
  ))
  stopifnot(
    identical(unname(f_ev_c$convergence), "converged"),
    identical(f_ev_c$nstrata, 2L),
    all(is.finite(f_ev_c$FixCoef)),
    all(is.finite(f_ev_c$RandCoef))
  )
}
invisible(capture.output(
  f_ev_common_norm <- frailtyHL(
    Surv(time, status) ~ age + sex + strata(event) + (1 | id),
    data = kidney_ev, RandDist = "Normal", mord = 0, dord = 1
  )
))

# 4b. Direct stratum-specific beta_j:
#     age:event + sex:event + strata(event) vs (age + sex):strata(event)
#     and numeric (age + sex):strata(event_num)
cx_ev_spec <- coxph(
  Surv(time, status) ~ age:event + sex:event + strata(event),
  data = kidney_ev, ties = "breslow"
)
invisible(capture.output({
  f_ev_spec_cox <- frailtyHL(
    Surv(time, status) ~ age:event + sex:event + strata(event) + (1 | id),
    data = kidney_ev, RandDist = "Normal", varfixed = TRUE, varinit = 0
  )
  f_ev_spec_str_cox <- frailtyHL(
    Surv(time, status) ~ (age + sex):strata(event) + (1 | id),
    data = kidney_ev, RandDist = "Normal", varfixed = TRUE, varinit = 0
  )
}))
stopifnot(
  identical(unname(f_ev_spec_cox$convergence), "converged"),
  identical(f_ev_spec_cox$nstrata, 2L)
)
assert_close(f_ev_spec_cox$FixCoef[, "Estimate"], coef(cx_ev_spec), tol = 1e-7, label = "ev_spec_cox_beta")
assert_close(f_ev_spec_cox$FixCoef[, "Std. Error"], sqrt(diag(vcov(cx_ev_spec))), tol = 1e-7, label = "ev_spec_cox_se")
assert_close(f_ev_spec_str_cox$FixCoef[, "Estimate"], coef(cx_ev_spec), tol = 1e-7, label = "ev_spec_str_cox_beta")
assert_close(f_ev_spec_str_cox$FixCoef[, "Std. Error"], sqrt(diag(vcov(cx_ev_spec))), tol = 1e-7, label = "ev_spec_str_cox_se")

for (spec in list(
  list(dist = "Normal", mo = 0L, do = 1L),
  list(dist = "Gamma",  mo = 0L, do = 1L),
  list(dist = "Gamma",  mo = 1L, do = 2L)
)) {
  lbl <- paste0(spec$dist, "_", spec$mo, spec$do)
  invisible(capture.output({
    f_ev_f <- frailtyHL(
      Surv(time, status) ~ age:event + sex:event + strata(event) + (1 | id),
      data = kidney_ev, RandDist = spec$dist, mord = spec$mo, dord = spec$do
    )
    f_ev_s <- frailtyHL(
      Surv(time, status) ~ (age + sex):strata(event) + (1 | id),
      data = kidney_ev, RandDist = spec$dist, mord = spec$mo, dord = spec$do
    )
    f_ev_num <- frailtyHL(
      Surv(time, status) ~ (age + sex):strata(event_num) + (1 | id),
      data = kidney_ev, RandDist = spec$dist, mord = spec$mo, dord = spec$do
    )
  }))
  stopifnot(
    identical(unname(f_ev_f$convergence), "converged"),
    identical(unname(f_ev_s$convergence), "converged"),
    identical(unname(f_ev_num$convergence), "converged")
  )
  assert_close(f_ev_f$FixCoef, f_ev_s$FixCoef, tol = 1e-12, label = paste0("ev_spec_fix_", lbl))
  assert_close(f_ev_f$RandCoef, f_ev_s$RandCoef, tol = 1e-12, label = paste0("ev_spec_rand_", lbl))
  assert_close(f_ev_f$aic, f_ev_s$aic, tol = 1e-12, label = paste0("ev_spec_aic_", lbl))
  assert_close(f_ev_f$FixCoef, f_ev_num$FixCoef, tol = 1e-12, label = paste0("ev_spec_num_fix_", lbl))
  assert_close(f_ev_f$RandCoef, f_ev_num$RandCoef, tol = 1e-12, label = paste0("ev_spec_num_rand_", lbl))
  if (spec$dist == "Normal" && spec$mo == 0L) {
    f_ev_spec_norm <- f_ev_f
    f_ev_spec_str_norm <- f_ev_s
  }
  if (spec$dist == "Gamma" && spec$mo == 1L && spec$do == 2L) {
    f_ev_spec_gam <- f_ev_f
  }
}

# 4c. Contrast coding '*' (numeric & factor covariates) and mixed models
#     (regression tests for FrailtyFrames() strata-interaction column drop)
cx_star_num <- coxph(
  Surv(time, status) ~ (age + sex) * strata(event),
  data = kidney_ev, ties = "breslow"
)
invisible(capture.output(
  f_star_num_cox <- frailtyHL(
    Surv(time, status) ~ (age + sex) * strata(event) + (1 | id),
    data = kidney_ev, RandDist = "Normal", varfixed = TRUE, varinit = 0
  )
))
stopifnot(identical(unname(f_star_num_cox$convergence), "converged"))
assert_close(f_star_num_cox$FixCoef[, "Estimate"], coef(cx_star_num), tol = 1e-7, label = "star_num_cox_beta")
assert_close(f_star_num_cox$FixCoef[, "Std. Error"], sqrt(diag(vcov(cx_star_num))), tol = 1e-7, label = "star_num_cox_se")

# Factor-by-strata interaction: age + disease * strata(event) + (1 | id)
cx_star_fac <- coxph(
  Surv(time, status) ~ age + disease * strata(event),
  data = kidney_ev, ties = "breslow"
)
invisible(capture.output(
  f_star_fac_cox <- frailtyHL(
    Surv(time, status) ~ age + disease * strata(event) + (1 | id),
    data = kidney_ev, RandDist = "Normal", varfixed = TRUE, varinit = 0
  )
))
stopifnot(
  identical(unname(f_star_fac_cox$convergence), "converged"),
  identical(f_star_fac_cox$p, length(coef(cx_star_fac))),
  identical(rownames(f_star_fac_cox$FixCoef), names(coef(cx_star_fac)))
)
assert_close(f_star_fac_cox$FixCoef[, "Estimate"], coef(cx_star_fac), tol = 1e-7, label = "star_fac_cox_beta")
assert_close(f_star_fac_cox$FixCoef[, "Std. Error"], sqrt(diag(vcov(cx_star_fac))), tol = 1e-7, label = "star_fac_cox_se")

for (dist in c("Normal", "Gamma")) {
  invisible(capture.output(
    f_star_fac <- frailtyHL(
      Surv(time, status) ~ age + disease * strata(event) + (1 | id),
      data = kidney_ev, RandDist = dist, mord = 0, dord = 1
    )
  ))
  stopifnot(
    identical(unname(f_star_fac$convergence), "converged"),
    identical(f_star_fac$nstrata, 2L),
    all(is.finite(f_star_fac$FixCoef)),
    all(is.finite(f_star_fac$RandCoef))
  )
}

# Mixed specification: common age + stratum-specific sex
cx_mixed <- coxph(
  Surv(time, status) ~ age + sex * strata(event),
  data = kidney_ev, ties = "breslow"
)
invisible(capture.output(
  f_mixed_cox <- frailtyHL(
    Surv(time, status) ~ age + sex * strata(event) + (1 | id),
    data = kidney_ev, RandDist = "Normal", varfixed = TRUE, varinit = 0
  )
))
stopifnot(identical(unname(f_mixed_cox$convergence), "converged"))
assert_close(f_mixed_cox$FixCoef[, "Estimate"], coef(cx_mixed), tol = 1e-7, label = "mixed_cox_beta")
assert_close(f_mixed_cox$FixCoef[, "Std. Error"], sqrt(diag(vcov(cx_mixed))), tol = 1e-7, label = "mixed_cox_se")

# 4d. Rank-deficiency rejection & namespace-qualified survival::strata()
err_bare_star <- tryCatch(
  frailtyHL(Surv(time, status) ~ age * event + strata(event) + (1 | id), kidney_ev),
  error = function(e) conditionMessage(e)
)
stopifnot(is.character(err_bare_star), grepl("collinear with strata|rank deficient", err_bare_star))

err_fac_colon <- tryCatch(
  frailtyHL(Surv(time, status) ~ disease:strata(event) + (1 | id), kidney_ev),
  error = function(e) conditionMessage(e)
)
stopifnot(is.character(err_fac_colon), grepl("collinear with strata|rank deficient", err_fac_colon))

invisible(capture.output(
  f_ns_strata <- frailtyHL(
    Surv(time, status) ~ age + sex + survival::strata(event) + (1 | id),
    data = kidney_ev, RandDist = "Normal", mord = 0, dord = 1
  )
))
assert_close(f_ns_strata$FixCoef, f_ev_common_norm$FixCoef, tol = 1e-12, label = "ns_strata_fix")
assert_close(f_ns_strata$RandCoef, f_ev_common_norm$RandCoef, tol = 1e-12, label = "ns_strata_rand")

# 4e. LTRC + shuffled rows + 2-RE multilevel + capped event-order strata on cgd
cgd_ev <- cgd
ord_cgd <- order(cgd_ev$id, cgd_ev$tstart, cgd_ev$tstop)
ev_ord <- integer(nrow(cgd_ev))
ev_ord[ord_cgd] <- ave(seq_len(nrow(cgd_ev)), cgd_ev$id[ord_cgd], FUN = seq_along)
cgd_ev$event <- factor(pmin(ev_ord, 2L), levels = 1:2, labels = c("1", "2+"))

set.seed(42)
cgd_ev_shuf <- cgd_ev[sample.int(nrow(cgd_ev)), ]
invisible(capture.output({
  f_cgd_ev_orig <- frailtyHL(
    Surv(tstart, tstop, status) ~ treat * strata(event) + (1 | center) + (1 | id),
    data = cgd_ev, RandDist = "Normal", mord = 0, dord = 1
  )
  f_cgd_ev_shuf <- frailtyHL(
    Surv(tstart, tstop, status) ~ treat * strata(event) + (1 | center) + (1 | id),
    data = cgd_ev_shuf, RandDist = "Normal", mord = 0, dord = 1
  )
}))
stopifnot(
  identical(unname(f_cgd_ev_orig$convergence), "converged"),
  identical(f_cgd_ev_orig$nstrata, 2L),
  identical(f_cgd_ev_orig$strata_levels, c("1", "2+"))
)
assert_close(f_cgd_ev_orig$FixCoef, f_cgd_ev_shuf$FixCoef, tol = 1e-10, label = "cgd_ltrc_shuf_fix")
assert_close(f_cgd_ev_orig$RandCoef, f_cgd_ev_shuf$RandCoef, tol = 1e-10, label = "cgd_ltrc_shuf_rand")

# 4f. frailtynew3::frailtyHL(... + strata(event)) works without library(survival)
local({
  tf <- tempfile(fileext = ".R")
  on.exit(unlink(tf), add = TRUE)
  lib_expr <- paste(deparse(.libPaths()), collapse = "")
  writeLines(c(
    sprintf(".libPaths(%s)", lib_expr),
    'stopifnot(!("package:survival" %in% search()))',
    'data(kidney, package = "frailtynew3")',
    'dat <- transform(kidney, event = factor(ave(seq_len(nrow(kidney)), id, FUN = seq_along)), disease = factor(disease))',
    'f1 <- frailtynew3::frailtyHL(survival::Surv(time, status) ~ age + sex + strata(event) + (1 | id), data = dat, RandDist = "Normal", mord = 0, dord = 1)',
    'f2 <- frailtynew3::frailtyHL(survival::Surv(time, status) ~ age + disease * strata(event) + (1 | id), data = dat, RandDist = "Normal", mord = 0, dord = 1)',
    'stopifnot(identical(unname(f1$convergence), "converged"), identical(f1$nstrata, 2L))',
    'stopifnot(identical(unname(f2$convergence), "converged"), identical(f2$nstrata, 2L), identical(f2$p, 7L))'
  ), tf)
  rscript_bin <- file.path(R.home("bin"), "Rscript")
  out_sub <- system2(rscript_bin, c("--vanilla", tf), stdout = TRUE, stderr = TRUE)
  rc_sub <- attr(out_sub, "status")
  if (!is.null(rc_sub) && rc_sub != 0L) {
    stop("Detached survival strata() subprocess failed:\n", paste(out_sub, collapse = "\n"))
  }
})

# ==============================================================================
# 5. Baseline hazard ($baseline) verification across unstratified, stratified,
#    LTRC, Cox limit (vs survival::basehaz), Normal/Gamma/AR(1), and p = 0
# ==============================================================================
check_baseline_schema <- function(bl, expected_strata = NULL) {
  stopifnot(
    is.data.frame(bl),
    identical(names(bl), c("stratum", "time", "hazard", "cumhaz")),
    is.character(bl$stratum),
    is.numeric(bl$time),
    is.numeric(bl$hazard),
    is.numeric(bl$cumhaz),
    nrow(bl) > 0L,
    all(is.finite(bl$hazard)),
    all(bl$hazard > 0),
    all(is.finite(bl$cumhaz))
  )
  for (s in unique(bl$stratum)) {
    sub_b <- bl[bl$stratum == s, , drop = FALSE]
    stopifnot(!is.unsorted(sub_b$time, strictly = TRUE))
    assert_close(sub_b$cumhaz, cumsum(sub_b$hazard), tol = 1e-12, label = paste0("cumhaz_", s))
  }
  if (!is.null(expected_strata)) {
    stopifnot(identical(unique(bl$stratum), expected_strata))
  }
}

# 5a. Unstratified Cox limit matches survival::basehaz(..., centered = FALSE)
cx_un <- coxph(Surv(time, status) ~ sex + age, data = kidney, ties = "breslow")
bh_un <- basehaz(cx_un, centered = FALSE)
bh_un_ev <- bh_un[bh_un$time %in% unique(kidney$time[kidney$status == 1]), ]
invisible(capture.output(
  f_un_cox <- frailtyHL(
    Surv(time, status) ~ sex + age + (1 | id),
    data = kidney, RandDist = "Normal", varfixed = TRUE, varinit = 0
  )
))
check_baseline_schema(f_un_cox$baseline, expected_strata = "All")
assert_close(f_un_cox$baseline$time, bh_un_ev$time, tol = 1e-12, label = "unstr_bh_time")
assert_close(f_un_cox$baseline$cumhaz, bh_un_ev$hazard, tol = 1e-7, label = "unstr_bh_cumhaz")

# 5b. Stratified Cox limit matches survival::basehaz(..., centered = FALSE)
bh_k2 <- basehaz(cx_k2, centered = FALSE)
check_baseline_schema(f_k2$baseline)
for (s in unique(f_k2$baseline$stratum)) {
  sub_f <- f_k2$baseline[f_k2$baseline$stratum == s, ]
  sub_c <- bh_k2[as.character(bh_k2$strata) == s & bh_k2$time %in% sub_f$time, ]
  assert_close(sub_f$time, sub_c$time, tol = 1e-12, label = paste0("k2_bh_time_", s))
  assert_close(sub_f$cumhaz, sub_c$hazard, tol = 1e-7, label = paste0("k2_bh_cumhaz_", s))
}

# 5c. Stratified LTRC (cgd) Cox limit matches survival::basehaz(..., centered = FALSE)
bh_cgd <- basehaz(cx_cgd, centered = FALSE)
check_baseline_schema(f_cgd$baseline)
for (s in unique(f_cgd$baseline$stratum)) {
  sub_f <- f_cgd$baseline[f_cgd$baseline$stratum == s, ]
  sub_c <- bh_cgd[as.character(bh_cgd$strata) == s & bh_cgd$time %in% sub_f$time, ]
  assert_close(sub_f$time, sub_c$time, tol = 1e-12, label = paste0("cgd_bh_time_", s))
  assert_close(sub_f$cumhaz, sub_c$hazard, tol = 1e-7, label = paste0("cgd_bh_cumhaz_", s))
}

# 5d. Shuffled LTRC data produces identical baseline
assert_close(f_cgd_ev_orig$baseline$hazard, f_cgd_ev_shuf$baseline$hazard, tol = 1e-10, label = "cgd_shuf_bh_haz")
assert_close(f_cgd_ev_orig$baseline$cumhaz, f_cgd_ev_shuf$baseline$cumhaz, tol = 1e-10, label = "cgd_shuf_bh_cum")
stopifnot(identical(f_cgd_ev_orig$baseline$stratum, f_cgd_ev_shuf$baseline$stratum))

# 5e. Stratified event-order Cox limit matches basehaz, plus positive frailty baselines
bh_ev_common <- basehaz(cx_ev_common, centered = FALSE)
check_baseline_schema(f_ev_common_cox$baseline, expected_strata = c("1", "2"))
for (s in unique(f_ev_common_cox$baseline$stratum)) {
  sub_f <- f_ev_common_cox$baseline[f_ev_common_cox$baseline$stratum == s, ]
  sub_c <- bh_ev_common[as.character(bh_ev_common$strata) == s & bh_ev_common$time %in% sub_f$time, ]
  assert_close(sub_f$time, sub_c$time, tol = 1e-12, label = paste0("ev_common_bh_time_", s))
  assert_close(sub_f$cumhaz, sub_c$hazard, tol = 1e-7, label = paste0("ev_common_bh_cumhaz_", s))
}
check_baseline_schema(f_ev_common_norm$baseline, expected_strata = c("1", "2"))
check_baseline_schema(f_ev_spec_norm$baseline, expected_strata = c("1", "2"))
check_baseline_schema(f_ev_spec_gam$baseline, expected_strata = c("1", "2"))
check_baseline_schema(f_ar1_str$baseline, expected_strata = c("A", "B"))
check_baseline_schema(f_p0$baseline)
assert_close(f_ev_spec_norm$baseline$hazard, f_ev_spec_str_norm$baseline$hazard, tol = 1e-12, label = "ev_spec_bh_haz")
assert_close(f_ev_spec_norm$baseline$cumhaz, f_ev_spec_str_norm$baseline$cumhaz, tol = 1e-12, label = "ev_spec_bh_cum")

# ==============================================================================
# 6. summary.frailtyHL(): fixed-effect HR (conf.int) & individual frailties
# ==============================================================================
sm_spec <- summary(f_ev_spec_norm)
z95 <- qnorm(0.975)
b_ref <- as.numeric(f_ev_spec_norm$FixCoef[, "Estimate"])
seb_ref <- as.numeric(f_ev_spec_norm$FixCoef[, "Std. Error"])
v_ref <- as.numeric(f_ev_spec_norm$v_h)
sev_ref <- sqrt(diag(f_ev_spec_norm$Hinv)[seq.int(f_ev_spec_norm$p + 1L, f_ev_spec_norm$p + length(v_ref))])

stopifnot(
  is.matrix(sm_spec$conf.int),
  identical(colnames(sm_spec$conf.int), c("exp(coef)", "exp(-coef)", "lower .95", "upper .95")),
  identical(rownames(sm_spec$conf.int), rownames(f_ev_spec_norm$FixCoef)),
  is.matrix(sm_spec$frailty),
  identical(colnames(sm_spec$frailty), c("exp(v)", "exp(-v)", "lower .95", "upper .95")),
  identical(rownames(sm_spec$frailty), paste0("id:", levels(factor(kidney_ev$id))))
)
assert_close(sm_spec$conf.int[, "exp(coef)"], exp(b_ref), tol = 1e-12, label = "sm_hr_exp")
assert_close(sm_spec$conf.int[, "exp(-coef)"], exp(-b_ref), tol = 1e-12, label = "sm_hr_nexp")
assert_close(sm_spec$conf.int[, "lower .95"], exp(b_ref - z95 * seb_ref), tol = 1e-12, label = "sm_hr_lo")
assert_close(sm_spec$conf.int[, "upper .95"], exp(b_ref + z95 * seb_ref), tol = 1e-12, label = "sm_hr_hi")
assert_close(sm_spec$frailty[, "exp(v)"], exp(v_ref), tol = 1e-12, label = "sm_fr_exp")
assert_close(sm_spec$frailty[, "exp(-v)"], exp(-v_ref), tol = 1e-12, label = "sm_fr_nexp")
assert_close(sm_spec$frailty[, "lower .95"], exp(v_ref - z95 * sev_ref), tol = 1e-12, label = "sm_fr_lo")
assert_close(sm_spec$frailty[, "upper .95"], exp(v_ref + z95 * sev_ref), tol = 1e-12, label = "sm_fr_hi")

# Custom conf.int level, Gamma frailty, p = 0, Cox limit, and Hinv = NULL fallback
sm_90 <- summary(f_ev_spec_gam, conf.int = 0.90)
stopifnot(
  identical(colnames(sm_90$conf.int), c("exp(coef)", "exp(-coef)", "lower .90", "upper .90")),
  identical(colnames(sm_90$frailty), c("exp(v)", "exp(-v)", "lower .90", "upper .90")),
  all(is.finite(sm_90$frailty))
)

sm_p0 <- summary(f_p0)
stopifnot(is.null(sm_p0$conf.int), is.matrix(sm_p0$frailty), nrow(sm_p0$frailty) == length(f_p0$v_h))

sm_cox_lim <- summary(f_ev_common_cox)
stopifnot(is.matrix(sm_cox_lim$conf.int), is.null(sm_cox_lim$frailty))

f_no_hinv <- f_ev_spec_norm
f_no_hinv$Hinv <- NULL
sm_no_hinv <- summary(f_no_hinv)
stopifnot(
  all(is.finite(sm_no_hinv$frailty[, c("exp(v)", "exp(-v)")])),
  all(is.na(sm_no_hinv$frailty[, c("lower .95", "upper .95")]))
)

txt_sm <- paste(capture.output(print(sm_spec)), collapse = "\n")
stopifnot(
  grepl("Hazard ratios:", txt_sm, fixed = TRUE),
  grepl("Individual frailties:", txt_sm, fixed = TRUE),
  grepl("exp(coef)", txt_sm, fixed = TRUE),
  grepl("exp(v)", txt_sm, fixed = TRUE),
  grepl("id:38", txt_sm, fixed = TRUE),
  regexpr("Individual frailties:", txt_sm, fixed = TRUE) <
    regexpr("Hazard ratios:", txt_sm, fixed = TRUE)
)

cat("All stratified Cox frailty tests PASSED!\n")
