# Tier-5 adversarial regression and edge-case tests for frailtyHL v2.5.0
library(frailtynew3)

assert_err_match <- function(expr, pattern, label) {
  caught <- tryCatch({
    suppressWarnings(invisible(capture.output(force(expr))))
    FALSE
  }, error = function(e) {
    if (!grepl(pattern, conditionMessage(e))) {
      stop(sprintf("Expected error matching '%s' for %s, got: %s", pattern, label, conditionMessage(e)))
    }
    TRUE
  })
  if (!isTRUE(caught)) {
    stop(sprintf("Expected error was not raised for: %s", label))
  }
}

data(kidney, package = "frailtynew3")
data(cgd, package = "frailtynew3")
data(ren, package = "frailtynew3")
data(test, package = "frailtynew3")
data(renal, package = "frailtynew3")

# ------------------------------------------------------------------------------
# BUG-2: Unsupported cluster() special rejected cleanly in frailtyHL();
#        strata() supported in frailtyHL() (collinear predictors rejected),
#        and strata() still rejected in hlike.frailty()
# ------------------------------------------------------------------------------
for (dist in c("Gamma", "Normal")) {
  invisible(capture.output(
    f_str <- frailtyHL(Surv(time, status) ~ sex + strata(disease) + (1 | id), kidney, RandDist = dist)
  ))
  stopifnot(identical(unname(f_str$convergence), "converged"), identical(f_str$nstrata, 4L))
  assert_err_match(
    frailtyHL(Surv(time, status) ~ sex + cluster(disease) + (1 | id), kidney, RandDist = dist),
    "cluster\\(\\).*not supported",
    paste0("frailtyHL_cluster_", dist)
  )
}
assert_err_match(
  frailtyHL(Surv(time, del) ~ gp + strata(gp) + (1 | rat), ren, RandDist = "AR1"),
  "collinear with strata|rank deficient",
  "frailtyHL_strata_collinear_AR1"
)
assert_err_match(
  frailtyHL(Surv(time, del) ~ gp + cluster(rat) + (1 | rat), ren, RandDist = "AR1"),
  "cluster\\(\\).*not supported",
  "frailtyHL_cluster_AR1"
)

inits_cr <- list(beta = matrix(0, 2, 2), theta = matrix(0.4, 1, 1), v = matrix(0, 50, 1))
test_str <- transform(test, z_str = factor(rep(1:5, length.out = nrow(test))))
assert_err_match(
  hlike.frailty(CmpRsk(time, status) ~ x1 + strata(z_str) + cluster(id), test_str, inits_cr),
  "strata\\(\\).*not supported",
  "hlike_frailty_strata"
)

# ------------------------------------------------------------------------------
# GAP-1: 2-RE varfixed = TRUE with mixed zero + positive varinit = c(0, 0.5)
# ------------------------------------------------------------------------------
cgd_m <- transform(cgd, gtime = pmax(tstop - tstart, 1e-4))
for (dist in c("Gamma", "Normal")) {
  for (mo in c(0L, 1L)) {
    for (do in c(1L, 2L)) {
      invisible(capture.output(f_mix <- frailtyHL(
        Surv(gtime, status) ~ treat + (1 | center) + (1 | id), cgd_m,
        RandDist = dist, mord = mo, dord = do,
        varfixed = TRUE, varinit = c(0, 0.5), Maxiter = 50
      )))
      stopifnot(
        identical(unname(f_mix$convergence), "converged"),
        f_mix$Model != "Cox model",
        identical(as.character(f_mix$RandCoef[, 1L]), c("0", "0.5")),
        all(is.finite(f_mix$FixCoef)),
        all(is.finite(f_mix$Hinv)),
        all(is.finite(f_mix$likelihood)),
        all(is.finite(f_mix$aic))
      )
      if (dist == "Gamma") stopifnot(all(is.finite(f_mix$Hinv_u)))
      invisible(capture.output(sm_mix <- summary(f_mix)))
      stopifnot(inherits(sm_mix, "summary.frailtyHL"))
    }
  }
}

# ------------------------------------------------------------------------------
# GAP-2: p = 0 under Cox0 limit, AR1, Normal HL(1,2), and ~1 / ~0 formulas
# ------------------------------------------------------------------------------
for (dist in c("Gamma", "Normal")) {
  invisible(capture.output(f_p0_c0 <- frailtyHL(
    Surv(time, status) ~ (1 | id), kidney,
    RandDist = dist, varfixed = TRUE, varinit = 0
  )))
  stopifnot(
    identical(f_p0_c0$Model, "Cox model"),
    identical(nrow(f_p0_c0$FixCoef), 0L),
    identical(f_p0_c0$p, 0L),
    all(is.finite(f_p0_c0$Hinv)),
    abs(f_p0_c0$aic[1L, "pAIC"] - f_p0_c0$likelihood[1L, "-2*hp"]) < 1e-12
  )
}
invisible(capture.output({
  f_n12_p0 <- frailtyHL(Surv(time, status) ~ (1 | id), kidney, RandDist = "Normal", mord = 1, dord = 2)
  f_1 <- frailtyHL(Surv(time, status) ~ 1 + (1 | id), kidney, RandDist = "Gamma")
  f_0 <- frailtyHL(Surv(time, status) ~ 0 + (1 | id), kidney, RandDist = "Gamma")
  f_ar_p0 <- frailtyHL(Surv(time, del) ~ (1 | rat), ren, RandDist = "AR1", Maxiter = 500)
  f_ar_c0 <- frailtyHL(Surv(time, del) ~ (1 | rat), ren, RandDist = "AR1", varfixed = TRUE, varinit = 0)
}))
stopifnot(
  identical(unname(f_n12_p0$convergence), "converged"),
  identical(f_n12_p0$p, 0L),
  identical(f_1$p, 0L), identical(f_0$p, 0L),
  identical(unname(f_ar_c0$convergence), "converged"),
  identical(f_ar_c0$Model, "Cox model"),
  is.finite(f_ar_p0$rho), is.finite(f_ar_p0$RandCoef[1L, 1L])
)

# ------------------------------------------------------------------------------
# GAP-3: Unused factor levels in grouping variables and na.action = na.exclude
# ------------------------------------------------------------------------------
kid_u <- kidney
kid_u$id <- factor(kid_u$id, levels = c(levels(factor(kid_u$id)), "UNUSED_LVL"))
test_u <- test
test_u$id <- factor(test_u$id, levels = c(as.character(unique(test_u$id)), "UNUSED_CL"))
kid_na <- kidney; kid_na$age[1L] <- NA
test_na <- test; test_na$x1[1L] <- NA

invisible(capture.output({
  fu_g <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kid_u, RandDist = "Gamma")
  fu_n <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kid_u, RandDist = "Normal")
  fu_a <- mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + age + (1 | id), "gaussian"), kid_u, mord = 1)
  fu_c <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), test_u, inits_cr)
  fu_v <- frailty.vs(Surv(time, status) ~ sex + age + (1 | id), model = "lognorm", penalty = "lasso", data = kid_u, tun1 = 0.03)
  fe_hl <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kid_na, na.action = na.exclude)
  old_na <- options(na.action = "na.exclude")
  on.exit(options(old_na), add = TRUE)
  fe_cr <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), test_na, inits_cr, MAX.ITER = 15)
  options(old_na)
}))
stopifnot(
  identical(fu_g$q, 38L), identical(fu_n$q, 38L),
  identical(length(fu_a$V.Est), 38L),
  identical(length(unique(rownames(fu_c$v))), 50L),
  identical(length(fu_v$v), 38L),
  identical(length(fe_hl$v_h), 38L),
  identical(nrow(fe_cr$v), nrow(test) - 1L),
  all(is.finite(fe_cr$beta$Estimate))
)

# ------------------------------------------------------------------------------
# GAP-4: hlike.frailty exact.deriv=T (indep, unstr, m=3 exch, interior SH ord=2)
# ------------------------------------------------------------------------------
in_m2 <- list(beta = matrix(0, 2, 2), theta = matrix(c(0.4, 0.1, 0.1, 0.4), 2, 2), v = matrix(0, 50, 2))
invisible(capture.output({
  f_ind <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), test,
                         list(beta = matrix(0, 2, 2), theta = diag(0.4, 2), v = matrix(0, 50, 2)),
                         order = 1, frailty.cov = "independent", exact.deriv = TRUE, TOL = 1e-10)
  f_unstr <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), test, in_m2,
                           order = 1, frailty.cov = "unstructured", exact.deriv = TRUE, TOL = 1e-10)
}))
stopifnot(
  f_ind$converge == 1L, f_unstr$converge == 1L,
  all(is.finite(f_ind$theta$Estimate)), all(is.finite(f_unstr$theta$Estimate))
)

set.seed(2026L)
q_sh <- 30L; ni_sh <- 4L; N_sh <- q_sh * ni_sh
cl_sh <- rep(seq_len(q_sh), each = ni_sh); v_sh <- rnorm(q_sh, 0, 0.7)
x1_sh <- rnorm(N_sh); x2_sh <- rbinom(N_sh, 1L, 0.5)
t1_sh <- rexp(N_sh, exp(0.4 * x1_sh - 0.3 * x2_sh + v_sh[cl_sh]))
t2_sh <- rexp(N_sh, exp(-0.2 * x1_sh + 0.3 * x2_sh))
tc_sh <- round(rexp(N_sh, 0.25), 1)
tm_sh <- round(pmin(t1_sh, t2_sh, tc_sh), 1) + 0.1
st_sh <- ifelse(pmin(t1_sh, t2_sh, tc_sh) == tc_sh, 0L, ifelse(t1_sh <= t2_sh, 1L, 2L))
df_sh <- data.frame(id = cl_sh, time = tm_sh, status = st_sh, x1 = x1_sh, x2 = x2_sh)
invisible(capture.output(f_sh2 <- hlike.frailty(
  CmpRsk(time, status) ~ x1 + x2 + cluster(id), df_sh,
  list(beta = matrix(0, 2, 1), theta = matrix(0.4, 1, 1), v = matrix(0, q_sh, 1)),
  order = 2, frailty.cov = "none", subHazard = TRUE, ipcw.left = TRUE, exact.deriv = TRUE, TOL = 1e-11
)))
stopifnot(f_sh2$converge == 1L, f_sh2$theta$Estimate[1L] > 0.1, is.finite(f_sh2$s_bv))

df_m3 <- transform(df_sh, status = ifelse(status == 0L, 0L, ((seq_len(N_sh) - 1L) %% 3L) + 1L))
in_m3 <- list(beta = matrix(0, 2, 3), theta = matrix(c(0.4, 0.05, 0.05, 0.05, 0.4, 0.05, 0.05, 0.05, 0.4), 3, 3),
              v = matrix(0, q_sh, 3))
invisible(capture.output(f_m3_ex <- suppressWarnings(hlike.frailty(
  CmpRsk(time, status) ~ x1 + x2 + cluster(id), df_m3, in_m3,
  order = 1, frailty.cov = "exchangeable", exact.deriv = TRUE, MAX.ITER = 20
))))
stopifnot(all(is.finite(f_m3_ex$theta$Estimate)), nrow(f_m3_ex$beta$Estimate) == 2L, ncol(f_m3_ex$beta$Estimate) == 3L)

# ------------------------------------------------------------------------------
# GAP-5: jmfit p1=0, Maxiter=1, jmfit3 LTRC+exact.deriv+cluster-perm, invalid calls
# ------------------------------------------------------------------------------
renal_s <- subset(renal, first == 1)
jm_l0 <- jointmodeling("mean", "gaussian", "identity", icr ~ -1 + (1 | id), "gaussian")
jm_s0 <- jointmodeling("mean", "FM", "log", Surv(sur_time, status) ~ sex + age + (1 | id), "gaussian")
jm_l1 <- jointmodeling("mean", "gaussian", "identity", icr ~ month + sex + (1 | id), "gaussian")
suppressWarnings(invisible(capture.output({
  f_p1z <- jmfit(list(jm_l0, jm_s0), list(renal, renal_s), Maxiter = 10)
  f_m1  <- jmfit(list(jm_l1, jm_s0), list(renal, renal_s), Maxiter = 1)
})))
stopifnot(all(is.finite(f_p1z$F.Est)), !isTRUE(f_m1$converged), all(is.finite(f_m1$D.Est)))

set.seed(1042L)
q_j <- 20L; id_jl <- rep(seq_len(q_j), each = 3L); v_j <- rnorm(q_j, 0, 0.35)
df_jl <- data.frame(id = paste0("ID", id_jl), t = rep(1:3, q_j), x1 = rnorm(3L * q_j),
                    y = 1 + 0.3 * rep(1:3, q_j) - 0.2 * rnorm(3L * q_j) + v_j[id_jl] + rnorm(3L * q_j, 0, 0.3))
t1_j <- pmax(rexp(q_j, 0.35), 1e-2); t2_j <- pmax(rexp(q_j, 0.30), 1e-2)
df_js <- data.frame(id = paste0("ID", seq_len(q_j)), x2 = rnorm(q_j), x3 = rbinom(q_j, 1L, 0.5),
                    L1 = t1_j * 0.2, time1 = t1_j, st1 = rep(c(1L, 1L, 0L, 1L), 5L),
                    L2 = t2_j * 0.2, time2 = t2_j, st2 = rep(c(1L, 0L, 1L, 1L), 5L))
df_js_rev <- df_js[rev(seq_len(nrow(df_js))), ]; df_js_rev$id <- factor(df_js_rev$id, levels = rev(df_js$id))
jm3_l  <- jointmodeling("mean", "gaussian", "identity", y ~ t + x1 + (1 | id), "gaussian")
jm3_s1 <- jointmodeling("mean", "FM", "log", Surv(L1, time1, st1) ~ x2 + x3 + (1 | id), "gaussian")
jm3_s2 <- jointmodeling("mean", "FM", "log", Surv(L2, time2, st2) ~ x2 + x3 + (1 | id), "gaussian")
invisible(capture.output({
  f3_a <- jmfit(list(jm3_l, jm3_s1, jm3_s2), list(df_jl, df_js), Maxiter = 100, exact.deriv = TRUE)
  f3_b <- jmfit(list(jm3_l, jm3_s1, jm3_s2), list(df_jl, df_js_rev), Maxiter = 100, exact.deriv = TRUE)
  ffm_a <- jmfit(jm3_s1, df_js, jm2 = jm3_s2, data2 = df_js, Maxiter = 100, exact.deriv = TRUE)
  ffm_b <- jmfit(jm3_s1, df_js_rev, jm2 = jm3_s2, data2 = df_js_rev, Maxiter = 100, exact.deriv = TRUE)
}))
stopifnot(
  isTRUE(f3_a$converged), max(abs(f3_a$F.Est - f3_b$F.Est)) < 1e-10, max(abs(f3_a$D.Est - f3_b$D.Est)) < 1e-10,
  isTRUE(ffm_a$converged), max(abs(ffm_a$F.Est - ffm_b$F.Est)) < 1e-10, max(abs(ffm_a$D.Est - ffm_b$D.Est)) < 1e-10
)

jm_off <- jointmodeling("mean", "gaussian", "identity", icr ~ month + offset(sex) + (1 | id), "gaussian")
assert_err_match(jmfit(list(jm_off, jm_s0), list(renal, renal_s)), "offset", "jmfit_offset")
assert_err_match(jmfit(list(jm_l1), list(renal)), "data_conti, data_surv", "jmfit_single_data")
assert_err_match(jmfit(list(jm_l1), list(renal, renal)), "Unsupported number of joint-modeling components", "jmfit_single_list")
assert_err_match(jmfit(list(jm_l1, jm_l1), list(renal, renal)), "RespDist", "jmfit_two_gaussian")

# ------------------------------------------------------------------------------
# GAP-6: mlmfit p=1, Maxiter=1, sum(delta)==1, 2-RE slope, uncensored REML parity
# ------------------------------------------------------------------------------
k2 <- transform(kidney, age_sc = as.numeric(scale(age)))
suppressWarnings(invisible(capture.output({
  fp1_0 <- mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ 1 + (1 | id), "gaussian"), k2, mord = 0)
  fp1_1 <- mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ 1 + (1 | id), "gaussian"), k2, mord = 1)
  fm1_0 <- mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + age + (1 | id), "gaussian"), k2, mord = 0, Maxiter = 1)
  fm1_1 <- mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + age + (1 | id), "gaussian"), k2, mord = 1, Maxiter = 1)
  f2s_0 <- mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + age_sc + (1 | disease) + (age_sc | id), "gaussian"), k2, mord = 0)
  f2s_1 <- mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + age_sc + (1 | disease) + (age_sc | id), "gaussian"), k2, mord = 1)
})))
stopifnot(
  isTRUE(fp1_0$converged), isTRUE(fp1_1$converged),
  !isTRUE(fm1_0$converged), !isTRUE(fm1_1$converged), identical(fm1_1$status, "NOT_CONVERGED"),
  isTRUE(f2s_0$converged), isTRUE(f2s_1$converged), all(f2s_1$D.Est > 0)
)

k_one <- transform(kidney, status = c(1L, rep(0L, nrow(kidney) - 1L)))
w_one <- character(0)
withCallingHandlers(
  invisible(capture.output(f_one <- mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + (1 | id), "gaussian"), k_one, mord = 1, Maxiter = 50))),
  warning = function(w) { w_one <<- c(w_one, conditionMessage(w)); invokeRestart("muffleWarning") }
)
stopifnot(any(grepl("Very few uncensored", w_one)), !isTRUE(f_one$converged))

# Uncensored random-slope (x | id) REML parity against direct base-R marginal REML optimum
set.seed(606L)
q_re <- 25L; m_re <- 4L; N_re <- q_re * m_re
id_re <- factor(rep(seq_len(q_re), each = m_re))
x_re <- rnorm(N_re)
u_re <- rnorm(q_re, 0, sqrt(0.35))
y_re <- exp(1.0 + 0.5 * x_re + x_re * u_re[id_re] + rnorm(N_re, 0, sqrt(0.20)))
df_re <- data.frame(time = y_re, status = rep(1L, N_re), x = x_re, id = id_re)
invisible(capture.output(
  f_re_sl <- mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ x + (x | id), "gaussian"), df_re, mord = 1, Maxiter = 200)
))
X_re <- cbind(1.0, x_re)
Z_re <- model.matrix(~ 0 + id_re:x_re)
ZZ_re <- tcrossprod(Z_re)
y_log <- log(y_re)
reml_neg2 <- function(par) {
  a <- exp(par[1L]); p <- exp(par[2L])
  V <- a * ZZ_re + diag(p, N_re)
  R <- chol(V)
  ViX <- backsolve(R, forwardsolve(t(R), X_re))
  XtViX <- crossprod(X_re, ViX)
  Rx <- chol(XtViX)
  beta <- solve(XtViX, crossprod(ViX, y_log))
  res <- y_log - X_re %*% beta
  Vires <- backsolve(R, forwardsolve(t(R), res))
  2.0 * sum(log(diag(R))) + 2.0 * sum(log(diag(Rx))) + sum(res * Vires)
}
opt_re <- optim(log(c(0.3, 0.2)), reml_neg2, method = "BFGS", control = list(reltol = 1e-13, abstol = 1e-13))
stopifnot(
  isTRUE(f_re_sl$converged),
  abs(f_re_sl$D.Est[1L, 1L] - exp(opt_re$par[1L])) < 1e-5,
  abs(f_re_sl$D.Est[1L, 2L] - exp(opt_re$par[2L])) < 1e-5
)

# ------------------------------------------------------------------------------
# GAP-7: frailty.vs p > n, p = 1, varfixed=T scad/2-RE, all-zero beta, tun1=1e-12
# ------------------------------------------------------------------------------
invisible(capture.output({
  fp1_l <- frailty.vs(Surv(time, status) ~ age + (1 | id), model = "lognorm", penalty = "lasso", data = kidney, tun1 = 0.05)
  fp1_s <- frailty.vs(Surv(time, status) ~ age + (1 | id), model = "lognorm", penalty = "scad", data = kidney, tun1 = 0.05, varfixed = TRUE, varinit = 0.3)
  fp1_h <- frailty.vs(Surv(time, status) ~ age + (1 | id), model = "lognorm", penalty = "hl", data = kidney, tun1 = 0.5, tun2 = 0.1)
  fp1_c <- frailty.vs(Surv(time, status) ~ sex + (1 | id) + (sex | id), model = "lognorm", penalty = "lasso", data = kidney, alpha = c(0.2, 0.2, 0.05), tun1 = 0.05)
  fall0 <- frailty.vs(Surv(time, status) ~ age + sex + (1 | id), model = "lognorm", penalty = "lasso", data = kidney, tun1 = 5.0)
  f2_vf <- frailty.vs(Surv(gtime, status) ~ treat + age + (1 | center) + (1 | id), model = "lognorm", penalty = "lasso", data = cgd_m, tun1 = 0.05, varfixed = TRUE, varinit = c(0.2, 0.3))
}))
stopifnot(
  all(is.finite(fp1_l$beta)), all(is.finite(fp1_s$beta)), all(is.finite(fp1_h$beta)), all(is.finite(fp1_c$beta)),
  all(fall0$beta == 0), is.finite(fall0$BIC),
  all(abs(f2_vf$alpha - c(0.2, 0.3)) < 1e-12)
)

kid_col <- transform(kidney, age2 = 2 * age)
assert_err_match(
  frailty.vs(Surv(time, status) ~ age + age2 + (1 | id), model = "lognorm", penalty = "lasso", data = kid_col, tun1 = 0),
  "rank deficient",
  "frailty_vs_tun1_0_rank_def"
)
invisible(capture.output(
  f_rd_tiny <- frailty.vs(Surv(time, status) ~ age + age2 + (1 | id), model = "lognorm", penalty = "lasso", data = kid_col, tun1 = 1e-12)
))
stopifnot(
  f_rd_tiny$convergence == 1L,
  all(is.finite(f_rd_tiny$beta)),
  is.finite(f_rd_tiny$BIC)
)
assert_err_match(
  frailty.vs(Surv(time, status) ~ age + offset(sex) + (1 | id), model = "lognorm", penalty = "lasso", data = kidney, tun1 = 0.05),
  "offset",
  "frailty_vs_offset"
)

set.seed(999L)
n_hd <- 40L; p_hd <- 60L
X_hd <- matrix(rnorm(n_hd * p_hd), n_hd, p_hd); colnames(X_hd) <- paste0("z", seq_len(p_hd))
df_hd <- cbind(data.frame(time = rexp(n_hd, 0.3), status = rbinom(n_hd, 1L, 0.8), id = factor(rep(1:10, each = 4L)), g2 = factor(rep(1:8, each = 5L))), as.data.frame(X_hd))
fm_hd <- as.formula(paste("Surv(time, status) ~", paste(colnames(X_hd), collapse = " + "), "+ (1 | id)"))
fm_hd2 <- as.formula(paste("Surv(time, status) ~", paste(colnames(X_hd), collapse = " + "), "+ (1 | id) + (1 | g2)"))
invisible(capture.output({
  hd_l <- frailty.vs(fm_hd, model = "lognorm", penalty = "lasso", data = df_hd, tun1 = 0.2)
  hd_s <- frailty.vs(fm_hd, model = "lognorm", penalty = "scad", data = df_hd, tun1 = 0.2)
  hd_h <- frailty.vs(fm_hd, model = "lognorm", penalty = "hl", data = df_hd, tun1 = 1.0, tun2 = 0.1)
  hd_2 <- frailty.vs(fm_hd2, model = "lognorm", penalty = "hl", data = df_hd, tun1 = 1.0, tun2 = 0.1)
}))
stopifnot(
  hd_l$convergence == 1L, hd_s$convergence == 1L, hd_h$convergence == 1L, hd_2$convergence == 1L,
  is.finite(hd_l$BIC), is.finite(hd_s$BIC), is.finite(hd_h$BIC), is.finite(hd_2$BIC)
)

# ------------------------------------------------------------------------------
# BUG-R2-3: survival::strata support in frailtyHL(), rejection elsewhere,
#           plain column non-regression, dot formulas
# ------------------------------------------------------------------------------
invisible(capture.output({
  f_ns_str1 <- frailtyHL(Surv(time, status) ~ sex + survival::strata(disease) + (1 | id), kidney)
  f_ns_str2 <- frailtyHL(Surv(time, status) ~ sex + survival:::strata(disease) + (1 | id), kidney)
}))
stopifnot(
  identical(unname(f_ns_str1$convergence), "converged"),
  identical(unname(f_ns_str2$convergence), "converged"),
  max(abs(f_ns_str1$FixCoef - f_ns_str2$FixCoef)) < 1e-12
)
assert_err_match(frailtyHL(Surv(time, status) ~ sex + survival::cluster(disease) + (1 | id), kidney), "cluster", "fhl_ns_cluster")
assert_err_match(frailtyHL(Surv(time, status) ~ sex + survival:::cluster(disease) + (1 | id), kidney), "cluster", "fhl_ns3_cluster")
assert_err_match(hlike.frailty(CmpRsk(time, status) ~ x1 + survival::strata(z_str) + cluster(id), test_str, inits_cr), "strata", "cr_ns_strata")
assert_err_match(hlike.frailty(CmpRsk(time, status) ~ x1 + survival:::strata(z_str) + cluster(id), test_str, inits_cr), "strata", "cr_ns3_strata")
assert_err_match(mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + survival::strata(disease) + (1 | id), "gaussian"), kidney), "strata", "mlm_ns_strata")
assert_err_match(mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + survival::cluster(disease) + (1 | id), "gaussian"), kidney), "cluster", "mlm_ns_cluster")
assert_err_match(frailty.vs(Surv(time, status) ~ sex + survival::strata(disease) + (1 | id), model = "lognorm", penalty = "lasso", data = kidney, tun1 = 0.05), "strata", "vs_ns_strata")
assert_err_match(frailty.vs(Surv(time, status) ~ sex + survival::cluster(disease) + (1 | id), model = "lognorm", penalty = "lasso", data = kidney, tun1 = 0.05), "cluster", "vs_ns_cluster")
assert_err_match(jmfit(list(jm_l1, jointmodeling("mean", "FM", "log", Surv(sur_time, status) ~ sex + survival::strata(age > 50) + (1 | id), "gaussian")), list(renal, renal_s), Maxiter = 5), "strata", "jm_ns_strata")
assert_err_match(jmfit(list(jm_l1, jointmodeling("mean", "FM", "log", Surv(sur_time, status) ~ sex + survival::cluster(age > 50) + (1 | id), "gaussian")), list(renal, renal_s), Maxiter = 5), "cluster", "jm_ns_cluster")
assert_err_match(jmfit(list(jointmodeling("mean", "gaussian", "identity", icr ~ month + survival::strata(sex) + (1 | id), "gaussian"), jm_s0), list(renal, renal_s), Maxiter = 5), "strata", "jm_l_ns_strata")

k_col_st <- transform(kidney, strata = sex, cluster = id)
invisible(capture.output({
  f_col_st <- frailtyHL(Surv(time, status) ~ strata + (1 | id), k_col_st)
  f_col_cl <- frailtyHL(Surv(time, status) ~ sex + (1 | cluster), k_col_st)
}))
stopifnot(identical(unname(f_col_st$convergence), "converged"), identical(unname(f_col_cl$convergence), "converged"))

k_dot <- kidney[, c("time", "status", "sex", "age", "id")]
rs_dot <- subset(renal, first == 1)[, c("id", "sur_time", "status", "sex", "age")]
rl_dot <- renal[, c("id", "icr", "month", "sex", "age")]
t_dot <- test[, c("time", "status", "x1", "x2", "id")]
invisible(capture.output({
  f_fhl_dot <- frailtyHL(Surv(time, status) ~ . - id + (1 | id), k_dot)
  f_cr_dot  <- hlike.frailty(CmpRsk(time, status) ~ . - id + cluster(id), t_dot, inits_cr)
  f_mlm_dot <- mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ . - id + (1 | id), "gaussian"), k_dot, Maxiter = 20)
  f_vs_dot  <- frailty.vs(Surv(time, status) ~ . - id + (1 | id), model = "lognorm", penalty = "lasso", data = k_dot, tun1 = 0.05)
  f_jm_dot  <- jmfit(list(jointmodeling("mean", "gaussian", "identity", icr ~ . - id + (1 | id), "gaussian"),
                          jointmodeling("mean", "FM", "log", Surv(sur_time, status) ~ . - id + (1 | id), "gaussian")),
                     list(rl_dot, rs_dot), Maxiter = 5)
}))
stopifnot(
  identical(unname(f_fhl_dot$convergence), "converged"),
  f_cr_dot$converge == 1L,
  all(is.finite(f_mlm_dot$F.Est)),
  all(is.finite(f_vs_dot$beta)),
  all(is.finite(f_jm_dot$F.Est))
)

# ==============================================================================
# Tier-5 Hardening Additions: Q > 2000 (gated for CRAN), ipcw.left, ABI & Edges
# ==============================================================================
old_full <- getOption("frailtyHL.full_matrix")
old_na_t5 <- getOption("na.action")

if (nzchar(Sys.getenv("FRAILTYHL_LONG_TESTS"))) {
  # --- Block 1: Cox Gamma / Normal / AR(1) Q > 2000, full_matrix = T/F, p = 0 ---
  set.seed(5001)
  n_cl <- 2001L
  id_g <- factor(rep(seq_len(n_cl), each = 2L))
  N_g <- length(id_g)
  x1 <- rnorm(N_g); x2 <- rbinom(N_g, 1L, 0.5)
  t0_g <- runif(N_g, 0, 0.25)
  t1_g <- t0_g + rexp(N_g, exp(0.35 * x1 - 0.25 * x2 + rnorm(n_cl, 0, 0.4)[as.integer(id_g)]))
  c_g <- t0_g + rexp(N_g, 0.25)
  df_g <- data.frame(t0 = t0_g, t1 = pmin(t1_g, c_g), status = as.integer(t1_g <= c_g), x1 = x1, x2 = x2, id = id_g)

  options(frailtyHL.full_matrix = FALSE)
  invisible(capture.output({
    # Cox Gamma Q>2000: LTRC + mord=1 + dord=2 + exact.deriv=T, varfixed=T, p=0, full_matrix parity
    fg_m1d2 <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ x1 + x2 + (1 | id), data = df_g,
                                          RandDist = "Gamma", mord = 1, dord = 2, exact.deriv = TRUE, Maxiter = 1))
    stopifnot(is.null(fg_m1d2$Hinv), is.null(fg_m1d2$Hinv_u),
              all(is.finite(fg_m1d2$FixCoef[, 1L])), all(is.finite(fg_m1d2$RandCoef[, 1L])))
    print(fg_m1d2); summary(fg_m1d2)

    fg_vf <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ x1 + x2 + (1 | id), data = df_g,
                                        RandDist = "Gamma", mord = 0, dord = 1, varfixed = TRUE, varinit = 0.4, Maxiter = 1))
    stopifnot(is.null(fg_vf$Hinv), abs(as.numeric(fg_vf$RandCoef[1L, 1L]) - 0.4) < 1e-12)

    fg_p0 <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ 1 + (1 | id), data = df_g,
                                        RandDist = "Gamma", mord = 0, dord = 1, Maxiter = 1))
    stopifnot(nrow(fg_p0$FixCoef) == 0L, is.finite(fg_p0$RandCoef[1L, 1L]))

    fg_c <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ x1 + x2 + (1 | id), data = df_g,
                                       RandDist = "Gamma", mord = 0, dord = 0, Maxiter = 1))
    options(frailtyHL.full_matrix = TRUE)
    fg_f <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ x1 + x2 + (1 | id), data = df_g,
                                       RandDist = "Gamma", mord = 0, dord = 0, Maxiter = 1))
    options(frailtyHL.full_matrix = FALSE)
    stopifnot(!is.null(fg_f$Hinv), !is.null(fg_f$Hinv_u),
              all(dim(fg_f$Hinv) == c(2L + n_cl, 2L + n_cl)),
              max(abs(fg_c$FixCoef[, 1L] - fg_f$FixCoef[, 1L])) < 1e-10,
              max(abs(fg_c$FixCoef[, 2L] - sqrt(diag(fg_f$Hinv)[1:2]))) < 1e-10,
              max(abs(fg_c$RandCoef[, 1L] - fg_f$RandCoef[, 1L])) < 1e-10,
              max(abs(fg_c$aic - fg_f$aic)) < 1e-8)

    # Cox Normal Q=550 (panel SE tier) + Q=2001 (mord=1, dord=2, p=0, full_matrix parity dord=0 & dord=1)
    df_n550 <- df_g[seq_len(550L * 2L), ]; df_n550$id <- droplevels(df_n550$id)
    fn_550 <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ x1 + x2 + (1 | id), data = df_n550,
                                         RandDist = "Normal", mord = 1, dord = 1, Maxiter = 5))
    stopifnot(all(is.finite(fn_550$FixCoef[, 1L])), all(is.finite(fn_550$RandCoef[, 1L])))

    fn_p0 <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ 1 + (1 | id), data = df_g,
                                        RandDist = "Normal", mord = 0, dord = 1, Maxiter = 1))
    stopifnot(nrow(fn_p0$FixCoef) == 0L, is.finite(fn_p0$RandCoef[1L, 1L]))

    for (dd in c(0L, 1L)) {
      options(frailtyHL.full_matrix = FALSE)
      fn_c <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ x1 + x2 + (1 | id), data = df_g,
                                         RandDist = "Normal", mord = 0, dord = dd, Maxiter = 1))
      options(frailtyHL.full_matrix = TRUE)
      fn_f <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ x1 + x2 + (1 | id), data = df_g,
                                         RandDist = "Normal", mord = 0, dord = dd, Maxiter = 1))
      options(frailtyHL.full_matrix = FALSE)
      stopifnot(is.null(fn_c$Hinv), !is.null(fn_f$Hinv),
                max(abs(fn_c$FixCoef[, 1L] - fn_f$FixCoef[, 1L])) < 1e-10,
                max(abs(fn_c$FixCoef[, 2L] - sqrt(diag(fn_f$Hinv)[1:2]))) < 1e-10,
                max(abs(fn_c$RandCoef[, 1L] - fn_f$RandCoef[, 1L])) < 1e-10,
                max(abs(fn_c$aic - fn_f$aic)) < 1e-8)
    }
    fn_m1d2 <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ x1 + x2 + (1 | id), data = df_g,
                                          RandDist = "Normal", mord = 1, dord = 2, Maxiter = 1))
    stopifnot(is.null(fn_m1d2$Hinv), all(is.finite(fn_m1d2$FixCoef[, 1L])))

    # Cox AR(1) n=1505 (Tier-L Lanczos uneven {1,2,3} LTRC dord=0,1,2) & n=2001 (p=0, varfixed, full_matrix)
    sz_1505 <- rep(c(1L, 2L, 3L, 2L), length.out = 1505L)
    id_a15 <- factor(rep(seq_len(1505L), times = sz_1505))
    N_a15 <- length(id_a15)
    df_a15 <- data.frame(t0 = runif(N_a15, 0, 0.2), status = rbinom(N_a15, 1L, 0.75),
                         x1 = rnorm(N_a15), x2 = rbinom(N_a15, 1L, 0.5), id = id_a15)
    df_a15$t1 <- df_a15$t0 + rexp(N_a15, exp(0.3 * df_a15$x1))
    for (dd in c(0L, 1L, 2L)) {
      fa15 <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ x1 + x2 + (1 | id), data = df_a15,
                                         RandDist = "AR1", mord = 0, dord = dd, Maxiter = 5))
      stopifnot(all(is.finite(fa15$FixCoef[, 1L])), is.finite(fa15$RandCoef[1L, 1L]), is.finite(fa15$rho))
    }
    sz_2001 <- rep(c(1L, 2L, 3L), length.out = 2001L)
    id_a20 <- factor(rep(seq_len(2001L), times = sz_2001))
    N_a20 <- length(id_a20)
    df_a20 <- data.frame(t0 = runif(N_a20, 0, 0.2), status = rbinom(N_a20, 1L, 0.75),
                         x1 = rnorm(N_a20), id = id_a20)
    df_a20$t1 <- df_a20$t0 + rexp(N_a20, exp(0.3 * df_a20$x1))
    fa_p0 <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ 1 + (1 | id), data = df_a20,
                                        RandDist = "AR1", mord = 0, dord = 1, Maxiter = 2))
    fa_vf <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ x1 + (1 | id), data = df_a20,
                                        RandDist = "AR1", mord = 0, dord = 1, varfixed = TRUE, varinit = 0.3, Maxiter = 2))
    stopifnot(nrow(fa_p0$FixCoef) == 0L, abs(fa_vf$RandCoef[1L, 1L] - 0.3) < 1e-12)
    options(frailtyHL.full_matrix = FALSE)
    fa_c <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ x1 + (1 | id), data = df_a20,
                                       RandDist = "AR1", mord = 0, dord = 1, Maxiter = 1))
    options(frailtyHL.full_matrix = TRUE)
    fa_f <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ x1 + (1 | id), data = df_a20,
                                       RandDist = "AR1", mord = 0, dord = 1, Maxiter = 1))
    options(frailtyHL.full_matrix = FALSE)
    stopifnot(is.null(fa_c$Hinv), !is.null(fa_f$Hinv),
              max(abs(fa_c$FixCoef[, 1L] - fa_f$FixCoef[, 1L])) < 1e-10,
              max(abs(fa_c$aic - fa_f$aic)) < 1e-8)
  }))

  # --- Block 2a: CR dim_Z > 2000, full_matrix = T/F ---
  set.seed(5002)
  n_cr0 <- 2001L
  df_cr0 <- data.frame(time = rexp(n_cr0 * 2L, 0.5) + 0.05,
                       status = sample(0:2, n_cr0 * 2L, replace = TRUE, prob = c(0.25, 0.4, 0.35)),
                       x1 = rnorm(n_cr0 * 2L), id = rep(seq_len(n_cr0), each = 2L))
  n_cr2 <- 1001L
  df_cr2 <- df_cr0[seq_len(n_cr2 * 2L), ]
  invisible(capture.output({
    options(frailtyHL.full_matrix = FALSE)
    f_cr_o2 <- suppressWarnings(hlike.frailty(CmpRsk(time, status) ~ x1 + cluster(id), data = df_cr0,
      inits = list(beta = c(0, 0), theta = matrix(0.2, 1, 1), v = matrix(0, n_cr0, 1)),
      order = 2, frailty.cov = "none", exact.deriv = TRUE, MAX.ITER = 1))
    stopifnot(is.null(f_cr_o2$H), is.null(f_cr_o2$H0), all(is.finite(f_cr_o2$beta$Estimate)))
    print(f_cr_o2); summary(f_cr_o2)

    f_cr_sh_c <- suppressWarnings(hlike.frailty(CmpRsk(time, status) ~ x1 + cluster(id), data = df_cr0,
      inits = list(beta = 0, theta = matrix(0.2, 1, 1), v = matrix(0, n_cr0, 1)),
      order = 1, frailty.cov = "none", subHazard = TRUE, MAX.ITER = 1))
    options(frailtyHL.full_matrix = TRUE)
    f_cr_sh_f <- suppressWarnings(hlike.frailty(CmpRsk(time, status) ~ x1 + cluster(id), data = df_cr0,
      inits = list(beta = 0, theta = matrix(0.2, 1, 1), v = matrix(0, n_cr0, 1)),
      order = 1, frailty.cov = "none", subHazard = TRUE, MAX.ITER = 1))
    options(frailtyHL.full_matrix = FALSE)
    stopifnot(is.null(f_cr_sh_c$H), !is.null(f_cr_sh_f$H), !is.null(f_cr_sh_f$H0),
              max(abs(f_cr_sh_c$beta$Estimate - f_cr_sh_f$beta$Estimate)) < 1e-9)

    for (ct in c("independent", "exchangeable")) {
      f_cr_ct <- suppressWarnings(hlike.frailty(CmpRsk(time, status) ~ x1 + cluster(id), data = df_cr2,
        inits = list(beta = c(0, 0), theta = diag(0.2, 2), v = matrix(0, n_cr2, 2)),
        order = 1, frailty.cov = ct, exact.deriv = TRUE, MAX.ITER = 1))
      stopifnot(is.null(f_cr_ct$H), all(is.finite(f_cr_ct$beta$Estimate)))
    }
  }))

  # --- Block 3a: JM q>2000, AFT Q>2000, VS q>2000 ---
  set.seed(5003)
  q_jm <- 2001L
  id_jm <- rep(seq_len(q_jm), each = 2L)
  v_jm <- rnorm(q_jm, 0, 0.4)
  df_jml <- data.frame(y = 1 + 0.5 * rnorm(2L * q_jm) + v_jm[id_jm] + rnorm(2L * q_jm, 0, 0.5),
                       x = rnorm(2L * q_jm), id = id_jm)
  df_jms <- data.frame(id = seq_len(q_jm),
                       t1 = rexp(q_jm, 0.5), d1 = rbinom(q_jm, 1L, 0.7),
                       t2 = rexp(q_jm, 0.5), d2 = rbinom(q_jm, 1L, 0.7),
                       xs = rnorm(q_jm))
  j1 <- jointmodeling(RespDist = "gaussian", LinPred = y ~ x + (1 | id), RandDist = "gaussian")
  j2 <- jointmodeling(RespDist = "FM", LinPred = Surv(t1, d1) ~ xs + (1 | id))
  j3 <- jointmodeling(RespDist = "FM", LinPred = Surv(t2, d2) ~ xs + (1 | id))
  invisible(capture.output({
    r_jm2 <- suppressWarnings(jmfit(list(j1, j2), list(df_jml, df_jms), Maxiter = 2, exact.deriv = TRUE))
    r_jm3 <- suppressWarnings(jmfit(list(j1, j2, j3), list(df_jml, df_jms), Maxiter = 2, exact.deriv = TRUE))
    r_jmfm <- suppressWarnings(jmfit(j2, df_jms, jm2 = j3, data2 = df_jms, Maxiter = 2, exact.deriv = TRUE))
    stopifnot(all(is.finite(r_jm2$F.Est)), all(is.finite(r_jm3$F.Est)), all(is.finite(r_jmfm$F.Est)))

    df_aft <- data.frame(y = exp(1 + 0.4 * df_g$x1 + rnorm(N_g, 0, 0.4)),
                         d = rbinom(N_g, 1L, 0.8), x1 = df_g$x1,
                         g1 = factor(rep(seq_len(1001L), length.out = N_g)),
                         g2 = factor(((seq_len(N_g) * 7L) %% 1001L) + 1L),
                         id = df_g$id)
    df_aft$d[1:2] <- 1L
    fa1_m0 <- mlmfit(jointmodeling(RespDist = "AFT", LinPred = Surv(y, d) ~ x1 + (1 | id), RandDist = "gaussian"), data = df_aft, mord = 0, Maxiter = 50)
    fa1_m1 <- mlmfit(jointmodeling(RespDist = "AFT", LinPred = Surv(y, d) ~ x1 + (1 | id), RandDist = "gaussian"), data = df_aft, mord = 1, Maxiter = 50)
    fa2_m1 <- mlmfit(jointmodeling(RespDist = "AFT", LinPred = Surv(y, d) ~ x1 + (1 | g1) + (1 | g2), RandDist = "gaussian"), data = df_aft, mord = 1, Maxiter = 50)
    stopifnot(all(is.finite(fa1_m0$F.Est[, 1L])), all(is.finite(fa1_m1$F.Est[, 1L])), all(is.finite(fa2_m1$F.Est[, 1L])))

    X_vs <- matrix(rnorm(N_g * 3L), ncol = 3L, dimnames = list(NULL, paste0("x", 1:3)))
    df_vs <- data.frame(time = df_g$t1, status = df_g$status, X_vs, id = df_g$id)
    f_vs <- frailty.vs(Surv(time, status) ~ x1 + x2 + x3 + (1 | id), data = df_vs, model = "lognorm",
                       penalty = "LASSO", tun1 = c(0.05, 0.1), B = c(0.3, 0, 0),
                       v = list(rep(0, n_cl)), alpha = 0.2, varfixed = TRUE)
    stopifnot(all(is.finite(f_vs$beta)), abs(f_vs$alpha[1L] - 0.2) < 1e-12)
  }))
}

# --- Block 2b & 3b: Fast ipcw.left, boundary theta, AFT sparse-Z & varnonneg ---
set.seed(5004)
invisible(capture.output({
  df_ipcw <- data.frame(
    time = c(rep(0.2, 15), round(seq(0.4, 4.0, length.out = 65), 1)),
    status = c(rep(0L, 15), sample(0:2, 65, replace = TRUE, prob = c(0.4, 0.3, 0.3))),
    x1 = c(NA_real_, rnorm(79)),
    id = factor(rep(1:20, each = 4L))
  )
  options(na.action = "na.exclude")
  f_ipcw <- suppressWarnings(hlike.frailty(CmpRsk(time, status) ~ x1 + cluster(id), data = df_ipcw,
    inits = list(beta = 0, theta = matrix(0.2, 1, 1), v = matrix(0, 20, 1)),
    order = 1, frailty.cov = "none", subHazard = TRUE, ipcw.left = TRUE, exact.deriv = TRUE, MAX.ITER = 25))
  options(na.action = old_na_t5)
  stopifnot(all(is.finite(f_ipcw$beta$Estimate)))

  f_bnd <- suppressWarnings(hlike.frailty(CmpRsk(time, status) ~ x1 + cluster(id), data = df_ipcw[-1, ],
    inits = list(beta = c(0, 0), theta = diag(1e-12, 2), v = matrix(0, 20, 2)),
    order = 1, frailty.cov = "independent", exact.deriv = TRUE, MAX.ITER = 15))
  stopifnot(f_bnd$theta$Estimate[1] >= 1e-10 - 1e-15, f_bnd$theta$Estimate[3] >= 1e-10 - 1e-15)

  nn_np <- 120L; q1_np <- 100L; q2_np <- 100L
  Z1_np <- Matrix::Matrix(rnorm(nn_np * q1_np, 0, 0.05), nrow = nn_np, ncol = q1_np, sparse = TRUE)
  Z2_np <- Matrix::Matrix(rnorm(nn_np * q2_np, 0, 0.05), nrow = nn_np, ncol = q2_np, sparse = TRUE)
  r_np <- .Call("fhl_fit_aft_2re", rnorm(nn_np), cbind(1, rnorm(nn_np)), Z1_np, q1_np, Z2_np, q2_np,
                c(rep(1, 100), rep(0, 20)), c(0, 0), rep(0, q1_np + q2_np), c(10L, 1L), PACKAGE = "frailtynew3")
  stopifnot(all(is.finite(r_np[[1L]])))

  id_sm <- factor(rep(seq_len(30L), each = 2L))
  t0_sm <- runif(60L, 0, 0.25)
  x1_sm <- rnorm(60L)
  t1_sm <- t0_sm + rexp(60L, exp(0.35 * x1_sm))
  c_sm <- t0_sm + rexp(60L, 0.25)
  df_sm <- data.frame(t0 = t0_sm, t1 = pmin(t1_sm, c_sm), status = as.integer(t1_sm <= c_sm), x1 = x1_sm, id = id_sm)
  fn_vnf <- suppressWarnings(frailtyHL(Surv(t0, t1, status) ~ x1 + (1 | id), data = df_sm,
                                       RandDist = "Normal", varinit = 0, varnonneg = FALSE, Maxiter = 15))
  stopifnot(all(is.finite(fn_vnf$RandCoef[, 1L])))

  Z_zero <- Matrix::Matrix(0, nrow = 20, ncol = 4, sparse = TRUE); Z_zero[1:15, 1:3] <- 1
  r_z0 <- .Call("fhl_fit_aft_1re", rnorm(20), cbind(1, rnorm(20)), Z_zero, 4L, rep(1, 20),
                c(0, 0), rep(0, 4), c(15L, 0L), PACKAGE = "frailtynew3")
  stopifnot(all(is.finite(r_z0[[1L]])))
}))

# --- Block 4: Bugs B1, B2, B3 adversarial regression checks ---
# B1: Monotone likelihood in subHazard = TRUE (both ipcw.left = FALSE and TRUE)
set.seed(705L)
df_b1 <- data.frame(
  time = c(1, 1, 2, 2, 3, 4, 5, 5, 6, 6, 7, 8),
  status = c(0L, 2L, 1L, 0L, 2L, 2L, 0L, 0L, 2L, 0L, 0L, 0L),
  x1 = rnorm(12L),
  id = factor(rep(1:4, each = 3L))
)
for (ip_l in c(FALSE, TRUE)) {
  w_b1 <- character(0)
  withCallingHandlers(
    invisible(capture.output(f_b1 <- hlike.frailty(
      CmpRsk(time, status) ~ x1 + cluster(id), data = df_b1,
      inits = list(beta = 0, theta = matrix(0.2, 1L, 1L), v = matrix(0, 4L, 1L)),
      order = 1L, frailty.cov = "none", subHazard = TRUE, ipcw.left = ip_l, MAX.ITER = 25L
    ))),
    warning = function(w) { w_b1 <<- c(w_b1, conditionMessage(w)); invokeRestart("muffleWarning") }
  )
  stopifnot(
    all(is.finite(f_b1$beta$Estimate)),
    all(is.finite(f_b1$theta$Estimate)),
    is.finite(f_b1$loglik.noFrailty),
    is.finite(f_b1$theta.pvalue),
    f_b1$theta.pvalue >= 0 && f_b1$theta.pvalue <= 1,
    any(grepl("did not converge", w_b1))
  )
}
ord_b1 <- order(df_b1$time)
t_b1 <- df_b1$time[ord_b1]
s_b1 <- df_b1$status[ord_b1]
X_b1 <- matrix(df_b1$x1[ord_b1], ncol = 1L)
y1_b1 <- unique(t_b1[s_b1 == 1L])
d1_b1 <- as.double(tabulate(match(t_b1[s_b1 == 1L], y1_b1), nbins = length(y1_b1)))
null_b1 <- .Call("fhl_fit_subhazard_null", X_b1, as.double(t_b1), as.integer(s_b1),
                 as.double(y1_b1), d1_b1, 1L, PACKAGE = "frailtynew3")
stopifnot(
  identical(null_b1[[5L]], 0L),
  all(is.finite(null_b1[[1L]])),
  is.finite(null_b1[[2L]]),
  all(is.finite(null_b1[[3L]])),
  is.finite(null_b1[[4L]])
)

# B2: Direct .Call("fhl_fit_competing_risks", ...) & .Call("fhl_fit_subhazard_null", ...) ABI validation
X_cr_ok <- matrix(c(0.1, -0.2, 0.3, -0.4), ncol = 1L)
g_cr_ok <- c(1L, 1L, 2L, 2L)
t_cr_ok <- c(1, 2, 3, 4)
idx_cr_ok <- c(1L, 0L, 1L, 0L)
y_cr_ok <- list(c(1, 3))
d_cr_ok <- list(c(1, 1))
b_cr_ok <- matrix(0, 1L, 1L)
th_cr_ok <- matrix(0.2, 1L, 1L)
v_cr_ok <- matrix(0, 2L, 1L)
assert_err_match(
  .Call("fhl_fit_competing_risks", X_cr_ok, g_cr_ok, 2L, c(4, 1, 3, 2), idx_cr_ok,
        y_cr_ok, d_cr_ok, b_cr_ok, th_cr_ok, v_cr_ok, 1L, 0L, 0L, 5L, 1e-4, 0L, 0L,
        PACKAGE = "frailtynew3"),
  "sorted", "CR_unsorted_time"
)
assert_err_match(
  .Call("fhl_fit_competing_risks", matrix(c(0.1, NaN, 0.3, -0.4), ncol = 1L), g_cr_ok, 2L,
        t_cr_ok, idx_cr_ok, y_cr_ok, d_cr_ok, b_cr_ok, th_cr_ok, v_cr_ok,
        1L, 0L, 0L, 5L, 1e-4, 0L, 0L, PACKAGE = "frailtynew3"),
  "non-finite", "CR_nan_X"
)
assert_err_match(
  .Call("fhl_fit_competing_risks", X_cr_ok, g_cr_ok, 2L, c(1, Inf, 3, 4), idx_cr_ok,
        y_cr_ok, d_cr_ok, b_cr_ok, th_cr_ok, v_cr_ok, 1L, 0L, 0L, 5L, 1e-4, 0L, 0L,
        PACKAGE = "frailtynew3"),
  "non-finite|invalid", "CR_inf_time"
)
assert_err_match(
  .Call("fhl_fit_competing_risks", X_cr_ok, g_cr_ok, 2L, t_cr_ok, c(1L, -1L, 1L, 0L),
        y_cr_ok, d_cr_ok, b_cr_ok, th_cr_ok, v_cr_ok, 1L, 0L, 0L, 5L, 1e-4, 0L, 0L,
        PACKAGE = "frailtynew3"),
  "negative|invalid", "CR_neg_index"
)
assert_err_match(
  .Call("fhl_fit_competing_risks", X_cr_ok, g_cr_ok, 2L, t_cr_ok, idx_cr_ok,
        list(c(1, NaN)), d_cr_ok, b_cr_ok, th_cr_ok, v_cr_ok, 1L, 0L, 0L, 5L, 1e-4, 0L, 0L,
        PACKAGE = "frailtynew3"),
  "Invalid event times", "CR_nan_y"
)
assert_err_match(
  .Call("fhl_fit_competing_risks", X_cr_ok, g_cr_ok, 2L, t_cr_ok, idx_cr_ok,
        y_cr_ok, d_cr_ok, matrix(NA_real_, 1L, 1L), th_cr_ok, v_cr_ok, 1L, 0L, 0L, 5L, 1e-4, 0L, 0L,
        PACKAGE = "frailtynew3"),
  "non-finite", "CR_na_beta_init"
)
assert_err_match(
  .Call("fhl_fit_subhazard_null", X_cr_ok, c(4, 1, 3, 2), idx_cr_ok,
        c(1, 3), c(1, 1), 0L, PACKAGE = "frailtynew3"),
  "sorted", "SHNull_unsorted_time"
)
assert_err_match(
  .Call("fhl_fit_subhazard_null", matrix(c(0.1, NA_real_, 0.3, -0.4), ncol = 1L),
        t_cr_ok, idx_cr_ok, c(1, 3), c(1, 1), 0L, PACKAGE = "frailtynew3"),
  "non-finite", "SHNull_na_X"
)

# B3: Zero-event cause after na.omit raises informative error (subHazard = TRUE & FALSE)
set.seed(706L)
df_b3 <- data.frame(
  time = seq(1, 40) * 0.5,
  status = c(rep(1L, 5L), rep(0L, 15L), rep(2L, 20L)),
  x1 = c(rep(NA_real_, 5L), rnorm(35L)),
  id = factor(rep(1:10, each = 4L))
)
assert_err_match(
  hlike.frailty(CmpRsk(time, status) ~ x1 + cluster(id), data = df_b3,
                inits = list(beta = 0, theta = matrix(0.2, 1L, 1L), v = matrix(0, 10L, 1L)),
                subHazard = TRUE),
  "at least one event after framing", "B3_zero_cause1_subhazard"
)
assert_err_match(
  hlike.frailty(CmpRsk(time, status) ~ x1 + cluster(id), data = df_b3,
                inits = list(beta = matrix(0, 1L, 2L), theta = matrix(0.2, 1L, 1L), v = matrix(0, 10L, 1L)),
                subHazard = FALSE),
  "at least one event after framing", "B3_zero_cause1_cause_specific"
)

options(frailtyHL.full_matrix = old_full, na.action = old_na_t5)
cat("TIER-5 ADVERSARIAL TESTS PASS\n")
