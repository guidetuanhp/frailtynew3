# Tests for v2.5.0 features (RespDist = "FM", exact.deriv, ipcw.left) and residual edges
library(survival)
library(cmprsk)
library(frailtynew3)

assert_err_pat <- function(expr, pattern) {
  ok <- tryCatch({
    suppressWarnings(invisible(capture.output(force(expr))))
    FALSE
  }, error = function(e) {
    if (!grepl(pattern, conditionMessage(e))) {
      stop(sprintf("Expected error matching '%s', got: %s", pattern, conditionMessage(e)))
    }
    TRUE
  })
  if (!isTRUE(ok)) stop(sprintf("Expected error matching '%s' was not raised", pattern))
}

assert_hex_same <- function(a, b, label) {
  stopifnot(identical(sprintf("%a", as.double(a)), sprintf("%a", as.double(b))))
}

data(kidney, package = "frailtynew3")
data(renal, package = "frailtynew3")
data(test, package = "frailtynew3")
data(bladder, package = "frailtynew3")
data(cgd, package = "frailtynew3")

# 1. RespDist = "FM" validation, Link default, mlmfit rejection, and jmfit_FM outputs
jm_fm <- jointmodeling(
  Model = "mean", RespDist = "FM",
  LinPred = Surv(time, status) ~ sex + age + (1 | id), RandDist = "gaussian"
)
stopifnot(identical(attr(jm_fm, "RespDist"), "FM"), identical(jm_fm[[2L]], "log"))
assert_err_pat(
  jointmodeling(Model = "mean", RespDist = "FM", Link = "identity",
                LinPred = Surv(time, status) ~ sex + age + (1 | id), RandDist = "gaussian"),
  "Link must be \"log\""
)
assert_err_pat(mlmfit(jm_fm, kidney, Maxiter = 5), "RespDist = 'AFT'")

set.seed(2501L)
q_fm <- 25L
df_fm <- data.frame(
  id = seq_len(q_fm),
  x1 = rnorm(q_fm),
  t1 = pmax(rexp(q_fm, 0.3), 1e-3), d1 = rbinom(q_fm, 1L, 0.75),
  t2 = pmax(rexp(q_fm, 0.3), 1e-3), d2 = rbinom(q_fm, 1L, 0.75)
)
fm1 <- jointmodeling(Model = "mean", RespDist = "FM", Link = "log", LinPred = Surv(t1, d1) ~ x1 + (1 | id), RandDist = "gaussian")
fm2 <- jointmodeling(Model = "mean", RespDist = "FM", Link = "log", LinPred = Surv(t2, d2) ~ x1 + (1 | id), RandDist = "gaussian")
invisible(capture.output(fit_fm_25 <- suppressWarnings(jmfit(fm1, df_fm, jm2 = fm2, data2 = df_fm, Maxiter = 15))))
stopifnot(
  is.matrix(fit_fm_25$h.like), all(is.finite(fit_fm_25$h.like)),
  is.matrix(fit_fm_25$aic), all(is.finite(fit_fm_25$aic))
)

# 2. exact.deriv = TRUE/FALSE + options(frailtyHL.exact.deriv = TRUE) across Cox, CR, and JM
old_opt <- getOption("frailtyHL.exact.deriv")
on.exit(options(frailtyHL.exact.deriv = old_opt), add = TRUE)
options(frailtyHL.exact.deriv = NULL)

invisible(capture.output({
  cg_f <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney, RandDist = "Gamma", mord = 1, dord = 2, exact.deriv = FALSE)
  cg_t <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney, RandDist = "Gamma", mord = 1, dord = 2, exact.deriv = TRUE)
  cg_m0_f <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney, RandDist = "Gamma", mord = 0, dord = 2, exact.deriv = FALSE)
  cg_m0_t <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney, RandDist = "Gamma", mord = 0, dord = 2, exact.deriv = TRUE)
}))
stopifnot(
  max(abs(cg_f$FixCoef[, 1L] - cg_t$FixCoef[, 1L])) > 1e-3,
  max(abs(cg_m0_f$FixCoef - cg_m0_t$FixCoef)) <= 1e-12
)

n_t <- length(unique(test$id))
inits_t <- list(beta = matrix(0, 2, 2), theta = matrix(0.5, 1, 1), v = matrix(0, n_t, 1))
invisible(capture.output({
  cr_o1_f <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = test, inits = inits_t, order = 1, frailty.cov = "none", exact.deriv = FALSE)
  cr_o1_t <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = test, inits = inits_t, order = 1, frailty.cov = "none", exact.deriv = TRUE)
  cr_o2_f <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = test, inits = inits_t, order = 2, frailty.cov = "none", exact.deriv = FALSE)
  cr_o2_t <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = test, inits = inits_t, order = 2, frailty.cov = "none", exact.deriv = TRUE)
}))
stopifnot(
  abs(cr_o1_f$theta$Estimate - cr_o1_t$theta$Estimate) > 1e-4,
  abs(cr_o2_f$rAIC - (-2 * cr_o2_f$Ahp + 2)) <= 1e-12,
  abs(cr_o2_t$rAIC - (-2 * cr_o2_t$s_bv + 2)) <= 1e-12
)

renal_s <- subset(renal, first == 1)
jm_l <- jointmodeling(Model = "mean", RespDist = "gaussian", Link = "identity", LinPred = icr ~ month + sex + age + (1 | id), RandDist = "gaussian")
jm_s <- jointmodeling(Model = "mean", RespDist = "FM", Link = "log", LinPred = Surv(sur_time, status) ~ sex + age + (1 | id), RandDist = "gaussian")
invisible(capture.output({
  jm2_f <- jmfit(list(jm_l, jm_s), list(renal, renal_s), Maxiter = 200, exact.deriv = FALSE)
  jm2_t <- jmfit(list(jm_l, jm_s), list(renal, renal_s), Maxiter = 200, exact.deriv = TRUE)
}))
stopifnot(
  abs(jm2_f$D.Est[1L, 3L] - (-14.95309)) < 1e-3,
  abs(jm2_t$D.Est[1L, 3L] - (-15.44665)) < 1e-3,
  abs(jm2_f$D.Est[1L, 3L] - jm2_t$D.Est[1L, 3L]) > 0.3,
  jm2_f$iter > 50L,
  jm2_t$iter < 40L
)

options(frailtyHL.exact.deriv = TRUE)
invisible(capture.output({
  cg_opt <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney, RandDist = "Gamma", mord = 1, dord = 2)
  cr_opt <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = test, inits = inits_t, order = 1, frailty.cov = "none")
  jm2_opt <- jmfit(list(jm_l, jm_s), list(renal, renal_s), Maxiter = 200)
  jmfm_t <- suppressWarnings(jmfit(fm1, df_fm, jm2 = fm2, data2 = df_fm, Maxiter = 15, exact.deriv = TRUE))
  jmfm_opt <- suppressWarnings(jmfit(fm1, df_fm, jm2 = fm2, data2 = df_fm, Maxiter = 15))
}))
assert_hex_same(cg_t$FixCoef, cg_opt$FixCoef, "frailtyHL option parity")
assert_hex_same(cr_o1_t$theta$Estimate, cr_opt$theta$Estimate, "hlike.frailty option parity")
assert_hex_same(jm2_t$D.Est, jm2_opt$D.Est, "jmfit2 option parity")
assert_hex_same(jmfm_t$D.Est, jmfm_opt$D.Est, "jmfit_FM option parity")
options(frailtyHL.exact.deriv = old_opt)

for (bad in list(NA, "yes", c(TRUE, FALSE))) {
  assert_err_pat(frailtyHL(Surv(time, status) ~ sex + (1 | id), kidney, exact.deriv = bad), "exact\\.deriv")
  assert_err_pat(hlike.frailty(CmpRsk(time, status) ~ x1 + cluster(id), test, inits_t, exact.deriv = bad), "exact\\.deriv")
  assert_err_pat(jmfit(list(jm_l, jm_s), list(renal, renal_s), exact.deriv = bad), "exact\\.deriv")
}

# 3. ipcw.left = TRUE/FALSE parity with cmprsk::crr on tied censoring/failure times (ISS-M22-006)
df_tie <- data.frame(
  id = rep(1:10, each = 3L),
  time = c(1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
  status = c(1, 0, 2, 1, 0, 1, 2, 0, 1, 1, 0, 1, 2, 1, 0, 1, 0, 2, 1, 0, 1, 1, 0, 2, 1, 0, 1, 2, 0, 1),
  x1 = sin(seq_len(30L)),
  x2 = cos(seq_len(30L))
)
inits_tie <- list(beta = matrix(0, 2, 1), theta = matrix(0.2, 1, 1), v = matrix(0, 10, 1))
invisible(capture.output({
  sh_f <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = df_tie, inits = inits_tie, subHazard = TRUE, ipcw.left = FALSE, MAX.ITER = 20)
  sh_t <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = df_tie, inits = inits_tie, subHazard = TRUE, ipcw.left = TRUE, MAX.ITER = 20)
}))
stopifnot(abs(sh_f$h1 - sh_t$h1) > 1e-3, abs(sh_f$loglik.noFrailty - sh_t$loglik.noFrailty) > 1e-3)

crr_ref <- cmprsk::crr(df_tie$time, df_tie$status, cbind(df_tie$x1, df_tie$x2), failcode = 1, cencode = 0, gtol = 1e-14)
ord_tie <- order(df_tie$time)
df_tie_ord <- df_tie[ord_tie, ]
y1_tie <- sort(unique(df_tie_ord$time[df_tie_ord$status == 1L]))
d1_tie <- as.double(tabulate(match(df_tie_ord$time[df_tie_ord$status == 1L], y1_tie), nbins = length(y1_tie)))
null_tie <- .Call(
  "fhl_fit_subhazard_null",
  cbind(df_tie_ord$x1, df_tie_ord$x2), as.double(df_tie_ord$time), as.integer(df_tie_ord$status),
  as.double(y1_tie), d1_tie, 1L,
  PACKAGE = "frailtynew3"
)
stopifnot(
  abs(as.numeric(null_tie[[2L]]) - as.numeric(crr_ref$loglik)) <= 1e-11,
  max(abs(as.numeric(null_tie[[1L]]) - as.numeric(crr_ref$coef))) <= 1e-9
)
assert_err_pat(hlike.frailty(CmpRsk(time, status) ~ x1 + cluster(id), df_tie, inits_tie, subHazard = TRUE, ipcw.left = NA), "ipcw\\.left")

# 3b. Subhazard failcode / integer subHazard Type 2 parity & validation
df_tie$status_2 <- ifelse(df_tie$status == 2L, 1L, 2L * df_tie$status)
invisible(capture.output({
  sh2_manual <- hlike.frailty(CmpRsk(time, status_2) ~ x1 + x2 + cluster(id), data = df_tie, inits = inits_tie, subHazard = TRUE, MAX.ITER = 30)
  sh2_fc <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = df_tie, inits = inits_tie, subHazard = TRUE, failcode = 2, MAX.ITER = 30)
  sh2_int <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = df_tie, inits = inits_tie, subHazard = 2, MAX.ITER = 30)
}))
stopifnot(
  all(sh2_fc$beta$Type == 2L),
  all(sh2_int$beta$Type == 2L),
  identical(colnames(sh2_fc$lambda.0[[1L]]), "2"),
  identical(colnames(sh2_int$lambda.0[[1L]]), "2"),
  identical(as.character(sh2_fc$theta$Var.Comp), "Sigma.11"),
  identical(sh2_fc$beta$Estimate, sh2_manual$beta$Estimate),
  identical(sh2_fc$beta$SE, sh2_manual$beta$SE),
  identical(sh2_fc$theta$Estimate, sh2_manual$theta$Estimate),
  identical(sh2_fc$theta.pvalue, sh2_manual$theta.pvalue),
  identical(sh2_int$beta, sh2_fc$beta),
  identical(sh2_int$theta, sh2_fc$theta)
)
assert_err_pat(hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), df_tie, inits_tie, subHazard = TRUE, failcode = 3), "exceeds maximum competing event cause")
assert_err_pat(hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), df_tie, inits_tie, subHazard = TRUE, failcode = 0), "failcode")
assert_err_pat(hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), df_tie, inits_tie, subHazard = 2, failcode = 1), "Conflicting")
assert_err_pat(hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), df_tie, list(beta = matrix(0, 2, 2), theta = matrix(0.2, 1, 1), v = matrix(0, 10, 1)), subHazard = FALSE, failcode = 2), "failcode")

# 4. ISS-M25-012: frailty.vs overflow-safe 2-RE SPD check and rounding SPD preservation
frailtynew3:::fhl_vs_check_2re_corr(c(1e155, 1e155, 0), list(c("1", "2"), c("1", "2")))
frailtynew3:::fhl_vs_check_2re_corr(c(1e155, 1e155, 0.5e155), list(c("1", "2"), c("1", "2")))
assert_err_pat(
  frailtynew3:::fhl_vs_check_2re_corr(c(1e155, 1e155, 1e155), list(c("1", "2"), c("1", "2"))),
  "positive definite"
)
bl_vs <- transform(bladder, ev1 = as.integer(status == 1L))
invisible(capture.output({
  vs_bl_l <- frailty.vs(Surv(surtime, ev1) ~ CHEMO + AGE + SEX + TLOCC + CIS + (1 | center) + (CHEMO | center),
                        model = "lognorm", penalty = "LASSO", data = bl_vs, B = NULL, alpha = c(0.1, 0.2, 0.05), tun1 = 0.01)
  vs_bl_s <- frailty.vs(Surv(surtime, ev1) ~ CHEMO + AGE + SEX + TLOCC + CIS + (1 | center) + (CHEMO | center),
                        model = "lognorm", penalty = "SCAD", data = bl_vs, B = NULL, alpha = c(0.1, 0.2, 0.05), tun1 = 0.05)
}))
for (a_mat in list(vs_bl_l$alpha, vs_bl_s$alpha)) {
  a <- as.numeric(a_mat)
  stopifnot(a[1L] > 0, a[2L] > 0, abs(a[3L]) / (sqrt(a[1L]) * sqrt(a[2L])) < 1.0)
  chol(matrix(c(a[1L], a[3L], a[3L], a[2L]), 2L, 2L))
}

# 5. ISS-M3-007: cgd gap-time Gamma dord = 2 emits diagnostic dord = 1 warning
cgd_gap <- transform(cgd, gtime = tstop - tstart)
w_cgd <- character(0)
withCallingHandlers(
  invisible(capture.output({
    fit_cgd_d2 <- frailtyHL(Surv(gtime, status) ~ treat + age + (1 | id), data = cgd_gap, RandDist = "Gamma", mord = 0, dord = 2)
    fit_cgd_d1 <- frailtyHL(Surv(gtime, status) ~ treat + age + (1 | id), data = cgd_gap, RandDist = "Gamma", mord = 0, dord = 1)
  })),
  warning = function(w) { w_cgd <<- c(w_cgd, conditionMessage(w)); invokeRestart("muffleWarning") }
)
stopifnot(
  identical(unname(fit_cgd_d2$convergence), "did not converge"),
  any(grepl("dord = 1", w_cgd, fixed = TRUE)),
  identical(unname(fit_cgd_d1$convergence), "converged")
)

# 6. mlmfit centered/scaled rank check and scale-invariant convergence (1e4 & 1e8 + rnorm)
df_mlm_col <- transform(kidney, sex2 = 2 * sex, c01 = 5.0)
assert_err_pat(
  mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + sex2 + (1 | id), "gaussian"), df_mlm_col, mord = 0),
  "rank-deficient"
)
assert_err_pat(
  mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + c01 + (1 | id), "gaussian"), df_mlm_col, mord = 0),
  "rank-deficient"
)
w_mlm_col <- character(0)
withCallingHandlers(
  invisible(capture.output(
    fit_mlm_col1 <- mlmfit(jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + sex2 + (1 | id), "gaussian"), df_mlm_col, mord = 1)
  )),
  warning = function(w) { w_mlm_col <<- c(w_mlm_col, conditionMessage(w)); invokeRestart("muffleWarning") }
)
stopifnot(
  !isTRUE(fit_mlm_col1$converged),
  identical(fit_mlm_col1$status, "NOT_CONVERGED"),
  any(grepl("rank-deficient", w_mlm_col))
)

set.seed(2602L)
z_mlm <- rnorm(nrow(kidney))
df_mlm_1e4 <- transform(kidney, x_huge = 1e4 + z_mlm)
df_mlm_1e8 <- transform(kidney, x_huge = 1e8 + z_mlm)
jm_mlm_1re <- jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + x_huge + (1 | id), "gaussian")
jm_mlm_2re <- jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + x_huge + (1 | disease) + (1 | id), "gaussian")
invisible(capture.output({
  m1_0_4 <- mlmfit(jm_mlm_1re, df_mlm_1e4, mord = 0, Maxiter = 500)
  m1_1_4 <- mlmfit(jm_mlm_1re, df_mlm_1e4, mord = 1, Maxiter = 500)
  m1_0_8 <- mlmfit(jm_mlm_1re, df_mlm_1e8, mord = 0, Maxiter = 500)
  m1_1_8 <- mlmfit(jm_mlm_1re, df_mlm_1e8, mord = 1, Maxiter = 500)
  m2_0_4 <- mlmfit(jm_mlm_2re, df_mlm_1e4, mord = 0, Maxiter = 500)
  m2_1_4 <- mlmfit(jm_mlm_2re, df_mlm_1e4, mord = 1, Maxiter = 500)
  m2_0_8 <- mlmfit(jm_mlm_2re, df_mlm_1e8, mord = 0, Maxiter = 500)
  m2_1_8 <- mlmfit(jm_mlm_2re, df_mlm_1e8, mord = 1, Maxiter = 500)
}))
for (fit_m in list(m1_0_4, m1_1_4, m1_0_8, m1_1_8, m2_0_4, m2_1_4, m2_0_8, m2_1_8)) {
  stopifnot(isTRUE(fit_m$converged), all(is.finite(fit_m$F.Est)), all(is.finite(fit_m$D.Est)))
}
stopifnot(
  identical(m1_1_4$status, "CONVERGED_INTERIOR"),
  identical(m1_1_8$status, "CONVERGED_INTERIOR"),
  identical(m2_1_4$status, "CONVERGED_INTERIOR"),
  identical(m2_1_8$status, "CONVERGED_INTERIOR"),
  abs(m1_1_4$F.Est[3L, 1L] - m1_1_8$F.Est[3L, 1L]) <= 1e-6,
  abs(m1_1_4$F.Est[3L, 2L] - m1_1_8$F.Est[3L, 2L]) <= 1e-6,
  abs(m2_1_4$F.Est[3L, 1L] - m2_1_8$F.Est[3L, 1L]) <= 1e-6,
  abs(m2_1_4$F.Est[3L, 2L] - m2_1_8$F.Est[3L, 2L]) <= 1e-6
)

# Competing risks Q = m_s * n > 2000 compact vs frailtyHL.full_matrix = TRUE parity
# (gated behind FRAILTYHL_LONG_TESTS to keep CRAN check runtime fast)
if (nzchar(Sys.getenv("FRAILTYHL_LONG_TESTS"))) {
  set.seed(2026)
  n_cl_cr <- 1005L
  m_obs_cr <- 2L
  N_cr <- n_cl_cr * m_obs_cr
  cl_cr <- factor(rep(seq_len(n_cl_cr), each = m_obs_cr))
  x_cr <- rnorm(N_cr)
  v1_cr <- rnorm(n_cl_cr, sd = 0.5)[cl_cr]
  v2_cr <- rnorm(n_cl_cr, sd = 0.4)[cl_cr]
  rate1_cr <- exp(0.4 * x_cr + v1_cr)
  rate2_cr <- exp(-0.3 * x_cr + v2_cr)
  t_cr <- rexp(N_cr, rate = rate1_cr + rate2_cr + 0.15)
  u_cr <- runif(N_cr)
  p1_cr <- rate1_cr / (rate1_cr + rate2_cr + 0.15)
  p2_cr <- rate2_cr / (rate1_cr + rate2_cr + 0.15)
  ev_cr <- ifelse(u_cr < p1_cr, 1L, ifelse(u_cr < p1_cr + p2_cr, 2L, 0L))
  df_cr_big <- data.frame(time = t_cr, status = ev_cr, x = x_cr, cluster = cl_cr)
  inits_cr <- list(beta = c(0, 0), theta = diag(2) * 0.5, v = matrix(0, n_cl_cr, 2L))
  invisible(capture.output({
    cr_compact <- hlike.frailty(CmpRsk(time, status) ~ x + cluster(cluster),
                                data = df_cr_big, inits = inits_cr,
                                frailty.cov = "unstructured",
                                order = 1, MAX.ITER = 20, TOL = 1e-4)
    op_fm <- options(frailtyHL.full_matrix = TRUE)
    cr_full <- tryCatch(
      hlike.frailty(CmpRsk(time, status) ~ x + cluster(cluster),
                    data = df_cr_big, inits = inits_cr,
                    frailty.cov = "unstructured",
                    order = 1, MAX.ITER = 20, TOL = 1e-4),
      finally = options(op_fm)
    )
  }))
  stopifnot(
    cr_compact$converge == 1,
    cr_full$converge == 1,
    is.null(cr_compact$H),
    is.null(cr_compact$H0),
    is.matrix(cr_full$H),
    is.matrix(cr_full$H0),
    nrow(cr_full$H) == 2L + 2L * n_cl_cr,
    all(is.finite(cr_full$H)),
    all(is.finite(cr_full$H0)),
    max(abs(cr_compact$beta$Estimate - cr_full$beta$Estimate)) <= 1e-7,
    max(abs(cr_compact$beta$SE - cr_full$beta$SE)) <= 1e-7,
    max(abs(cr_compact$theta$Estimate - cr_full$theta$Estimate)) <= 1e-7,
    abs(cr_compact$h1 - cr_full$h1) <= 1e-7,
    abs(cr_compact$hp - cr_full$hp) <= 1e-7,
    abs(cr_compact$Ahp - cr_full$Ahp) <= 1e-7,
    abs(cr_compact$rAIC - cr_full$rAIC) <= 1e-7,
    abs(cr_compact$cAIC - cr_full$cAIC) <= 1e-7
  )
}

cat("V2.5.0 FEATURES AND RESIDUAL EDGE TESTS PASS\n")
