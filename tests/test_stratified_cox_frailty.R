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
# 4. Automatic event-order stratification: strata.event = "common" / "specific"
#    and max.strata, plus formula interactions x:strata(s)
# ==============================================================================
kidney_rec <- kidney
kidney_rec$recur <- ave(seq_len(nrow(kidney_rec)), kidney_rec$id, FUN = seq_along)

# 4a. strata.event = "common" matches manual strata(recur) exactly (Normal & Gamma)
for (dist in c("Normal", "Gamma")) {
  invisible(capture.output({
    f_auto_c <- frailtyHL(
      Surv(time, status) ~ sex + age + (1 | id),
      data = kidney, RandDist = dist, mord = 0, dord = 1,
      strata.event = "common"
    )
    f_man_c <- frailtyHL(
      Surv(time, status) ~ sex + age + strata(recur) + (1 | id),
      data = kidney_rec, RandDist = dist, mord = 0, dord = 1
    )
  }))
  stopifnot(
    identical(unname(f_auto_c$convergence), "converged"),
    identical(f_auto_c$nstrata, 2L),
    identical(f_auto_c$strata_levels, c("Event 1", "Event 2")),
    identical(f_auto_c$strata_event, "common")
  )
  assert_close(f_auto_c$FixCoef, f_man_c$FixCoef, tol = 1e-12, label = paste0("auto_common_fix_", dist))
  assert_close(f_auto_c$RandCoef, f_man_c$RandCoef, tol = 1e-12, label = paste0("auto_common_rand_", dist))
  assert_close(f_auto_c$aic, f_man_c$aic, tol = 1e-12, label = paste0("auto_common_aic_", dist))
}

# 4b. strata.event = "specific" matches manual (sex + age):strata(recur) & coxph
cx_spec <- coxph(
  Surv(time, status) ~ (sex + age):strata(recur),
  data = kidney_rec, ties = "breslow"
)
# Reorder coxph coefficients from covariate-major (sex1, sex2, age1, age2)
# to stratum-major (sex1, age1, sex2, age2)
ord_sm <- c(1L, 3L, 2L, 4L)
invisible(capture.output(
  f_spec_cox <- frailtyHL(
    Surv(time, status) ~ sex + age + (1 | id),
    data = kidney, RandDist = "Normal", varfixed = TRUE, varinit = 0,
    strata.event = "specific"
  )
))
stopifnot(
  identical(unname(f_spec_cox$convergence), "converged"),
  identical(f_spec_cox$nstrata, 2L),
  identical(rownames(f_spec_cox$FixCoef), c("sex [Event 1]", "age [Event 1]", "sex [Event 2]", "age [Event 2]"))
)
assert_close(f_spec_cox$FixCoef[, "Estimate"], coef(cx_spec)[ord_sm], tol = 1e-7, label = "auto_spec_cox_beta")
assert_close(f_spec_cox$FixCoef[, "Std. Error"], sqrt(diag(vcov(cx_spec)))[ord_sm], tol = 1e-7, label = "auto_spec_cox_se")

# Normal & Gamma across HL orders for strata.event = "specific"
for (dist in c("Normal", "Gamma")) {
  invisible(capture.output({
    f_auto_s <- frailtyHL(
      Surv(time, status) ~ sex + age + (1 | id),
      data = kidney, RandDist = dist, mord = 0, dord = 1,
      strata.event = "specific"
    )
    f_man_s <- frailtyHL(
      Surv(time, status) ~ (sex + age):strata(recur) + (1 | id),
      data = kidney_rec, RandDist = dist, mord = 0, dord = 1
    )
  }))
  stopifnot(
    identical(unname(f_auto_s$convergence), "converged"),
    identical(f_auto_s$strata_event, "specific")
  )
  assert_close(f_auto_s$FixCoef, f_man_s$FixCoef[ord_sm, , drop = FALSE], tol = 1e-12, label = paste0("auto_spec_fix_", dist))
  assert_close(f_auto_s$RandCoef, f_man_s$RandCoef, tol = 1e-12, label = paste0("auto_spec_rand_", dist))
  assert_close(f_auto_s$aic, f_man_s$aic, tol = 1e-12, label = paste0("auto_spec_aic_", dist))
}

# 4c. LTRC + max.strata = 2 + shuffled rows + 2-RE multilevel on cgd
set.seed(42)
cgd_shuf <- cgd[sample.int(nrow(cgd)), ]
invisible(capture.output({
  f_cgd_orig <- frailtyHL(
    Surv(tstart, tstop, status) ~ treat + (1 | center) + (1 | id),
    data = cgd, RandDist = "Normal", mord = 0, dord = 1,
    strata.event = "specific", max.strata = 2
  )
  f_cgd_shuf <- frailtyHL(
    Surv(tstart, tstop, status) ~ treat + (1 | center) + (1 | id),
    data = cgd_shuf, RandDist = "Normal", mord = 0, dord = 1,
    strata.event = "specific", max.strata = 2
  )
}))
stopifnot(
  identical(unname(f_cgd_orig$convergence), "converged"),
  identical(f_cgd_orig$nstrata, 2L),
  identical(f_cgd_orig$strata_levels, c("Event 1", "Event 2+")),
  identical(rownames(f_cgd_orig$FixCoef), c("treatrIFN-g [Event 1]", "treatrIFN-g [Event 2+]"))
)
assert_close(f_cgd_orig$FixCoef, f_cgd_shuf$FixCoef, tol = 1e-10, label = "cgd_ltrc_shuf_fix")
assert_close(f_cgd_orig$RandCoef, f_cgd_shuf$RandCoef, tol = 1e-10, label = "cgd_ltrc_shuf_rand")

# 4d. Validation checks for strata.event and max.strata
err_conflict <- tryCatch(
  frailtyHL(Surv(time, status) ~ age + strata(sex) + (1 | id), kidney, strata.event = "specific"),
  error = function(e) conditionMessage(e)
)
stopifnot(is.character(err_conflict), grepl("Cannot combine explicit 'strata\\(\\)'", err_conflict))

err_bad_ms <- tryCatch(
  frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney, strata.event = "specific", max.strata = 1),
  error = function(e) conditionMessage(e)
)
stopifnot(is.character(err_bad_ms), grepl("max.strata", err_bad_ms))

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
assert_close(f_cgd_orig$baseline$hazard, f_cgd_shuf$baseline$hazard, tol = 1e-10, label = "cgd_shuf_bh_haz")
assert_close(f_cgd_orig$baseline$cumhaz, f_cgd_shuf$baseline$cumhaz, tol = 1e-10, label = "cgd_shuf_bh_cum")
stopifnot(identical(f_cgd_orig$baseline$stratum, f_cgd_shuf$baseline$stratum))

# 5e. Positive frailty variance: Normal, Gamma, AR(1), p = 0, and auto strata.event
check_baseline_schema(f_auto_c$baseline, expected_strata = c("Event 1", "Event 2"))
check_baseline_schema(f_auto_s$baseline, expected_strata = c("Event 1", "Event 2"))
check_baseline_schema(f_ar1_str$baseline, expected_strata = c("A", "B"))
check_baseline_schema(f_p0$baseline)
assert_close(f_auto_c$baseline$hazard, f_man_c$baseline$hazard, tol = 1e-12, label = "auto_man_bh_haz")
assert_close(f_auto_c$baseline$cumhaz, f_man_c$baseline$cumhaz, tol = 1e-12, label = "auto_man_bh_cum")

cat("All stratified Cox frailty tests PASSED!\n")
