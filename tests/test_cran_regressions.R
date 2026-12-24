# CRAN audit regression tests (R/, S3 methods, and native C++ safety fixes)
suppressPackageStartupMessages({
  library(frailtynew3)
  library(survival)
  library(Matrix)
})

assert_err <- function(expr, pattern = NULL, label = "expr") {
  caught <- tryCatch({
    suppressWarnings(invisible(capture.output(force(expr))))
    FALSE
  }, error = function(e) {
    if (!is.null(pattern) && !grepl(pattern, conditionMessage(e), ignore.case = TRUE)) {
      stop(sprintf("Expected error matching '%s' for %s, got: %s", pattern, label, conditionMessage(e)))
    }
    TRUE
  })
  if (!isTRUE(caught)) stop(sprintf("Expected error was not raised for: %s", label))
}

data(kidney, package = "frailtynew3")
data(ren, package = "frailtynew3")
data(renal, package = "frailtynew3")
data(test, package = "frailtynew3")
data(bladder, package = "frailtynew3")

# 1. frailtyHL(..., varfixed = TRUE) keeps RandCoef numeric double with NA SE
for (dist in c("Normal", "Gamma")) {
  out_vf <- capture.output(
    f_vf <- frailtyHL(
      Surv(time, status) ~ sex + age + (1 | id), kidney,
      RandDist = dist, varfixed = TRUE, varinit = 1 / 3
    )
  )
  stopifnot(
    length(out_vf) == 0L,
    is.numeric(f_vf$RandCoef),
    identical(typeof(f_vf$RandCoef), "double"),
    abs(f_vf$RandCoef[1L, 1L] - 1 / 3) < 1e-12,
    is.na(f_vf$RandCoef[1L, 2L]),
    is.numeric(round(f_vf$RandCoef, 4L))
  )
  p_txt <- paste(capture.output(print(f_vf)), collapse = "\n")
  s_txt <- paste(capture.output(print(summary(f_vf))), collapse = "\n")
  stopifnot(!grepl('"NULL"', p_txt, fixed = TRUE), !grepl('"NULL"', s_txt, fixed = TRUE))
}

# 2. summary.hlike() silent S3 contract & print.summary.hlike()
n_t <- length(unique(test$id))
inits_t <- list(beta = matrix(0, 2, 2), theta = matrix(0.5, 1, 1), v = matrix(0, n_t, 1))
out_cr <- capture.output(
  f_cr <- hlike.frailty(
    CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = test,
    inits = inits_t, order = 1, frailty.cov = "none", MAX.ITER = 50
  )
)
stopifnot(length(out_cr) == 0L, inherits(f_cr, "hlike"))
out_sum_cr <- capture.output(s_cr <- summary(f_cr))
stopifnot(
  length(out_sum_cr) == 0L,
  inherits(s_cr, "summary.hlike"),
  is.finite(s_cr$theta.pvalue),
  all(c("h1", "hp", "Ahp", "s_bv") %in% names(s_cr$likelihood)),
  all(c("cAIC", "rAIC", "rAIC.sbv") %in% names(s_cr$aic)),
  !is.null(s_cr$v_summary)
)
pr_sum_cr <- capture.output(ret_s <- print(s_cr))
stopifnot(
  identical(ret_s, s_cr),
  any(grepl("p-value|theta\\.pvalue", pr_sum_cr, ignore.case = TRUE)),
  any(grepl("cAIC", pr_sum_cr, fixed = TRUE)),
  any(grepl("rAIC", pr_sum_cr, fixed = TRUE))
)
pr_cr <- capture.output(ret_f <- print(f_cr))
stopifnot(identical(ret_f, f_cr), length(pr_cr) > 0L)

# 3. All 5 model fitters run quietly when assigned (no console spam / double-printing)
jm_aft <- jointmodeling("mean", "AFT", "log", Surv(time, status) ~ sex + age + (1 | id), "gaussian")
out_mlm <- capture.output(f_mlm <- mlmfit(jm_aft, kidney, mord = 1, Maxiter = 100))
stopifnot(length(out_mlm) == 0L, inherits(f_mlm, "mlmfit"))

renal_s <- subset(renal, first == 1)
jm_l <- jointmodeling("mean", "gaussian", "identity", icr ~ month + sex + age + (1 | id), "gaussian")
jm_s <- jointmodeling("mean", "FM", "log", Surv(sur_time, status) ~ sex + age + (1 | id), "gaussian")
out_jm <- capture.output(f_jm <- jmfit(list(jm_l, jm_s), list(renal, renal_s), Maxiter = 50))
stopifnot(length(out_jm) == 0L, inherits(f_jm, "jmfit"))

out_vs <- capture.output(
  f_vs <- frailty.vs(
    Surv(time, status) ~ age + sex + (1 | id),
    model = "lognorm", penalty = "lasso", data = kidney, tun1 = 0.05
  )
)
stopifnot(length(out_vs) == 0L, inherits(f_vs, "frailty.vs"))

# 4. summary.frailtyHL conf.int column headers (0.995, 0.05, 0.90)
f_norm <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney, RandDist = "Normal")
s995 <- summary(f_norm, conf.int = 0.995)
s005 <- summary(f_norm, conf.int = 0.05)
s090 <- summary(f_norm, conf.int = 0.90)
stopifnot(
  identical(colnames(s995$conf.int), c("exp(coef)", "exp(-coef)", "lower .995", "upper .995")),
  identical(colnames(s005$conf.int), c("exp(coef)", "exp(-coef)", "lower .05", "upper .05")),
  identical(colnames(s090$conf.int), c("exp(coef)", "exp(-coef)", "lower .90", "upper .90"))
)

# 5. AR1 v_h matches original observation order on unsorted data & Cox-limit rho == 0
rats_u <- unique(ren$rat)
by_r <- split(seq_len(nrow(ren)), factor(ren$rat, levels = rats_u))
idx_int <- as.integer(na.omit(unlist(lapply(seq_len(max(lengths(by_r))), function(k) vapply(by_r, `[`, integer(1L), k)))))
ren_int <- ren[idx_int, ]
f_ar_orig <- frailtyHL(Surv(time, del) ~ gp + (1 | rat), ren, RandDist = "AR1", mord = 0, dord = 1, Maxiter = 500)
f_ar_int <- frailtyHL(Surv(time, del) ~ gp + (1 | rat), ren_int, RandDist = "AR1", mord = 0, dord = 1, Maxiter = 500)
stopifnot(
  identical(unname(f_ar_orig$convergence), "converged"),
  identical(unname(f_ar_int$convergence), "converged"),
  length(f_ar_orig$v_h) == nrow(ren),
  max(abs(unname(f_ar_int$v_h) - unname(f_ar_orig$v_h[idx_int]))) < 1e-8,
  !any(grepl("^rat:[0-9]+$", names(f_ar_orig$v_h)))
)
set.seed(101L)
rows_l <- lapply(1:20, function(i) {
  mi <- sample(2:4, 1); xi <- rnorm(1); g <- rexp(mi, rate = exp(0.2 * xi))
  ts <- c(0, cumsum(g[-mi])) + runif(1, 0, 4)
  data.frame(id = factor(i), t1 = ts, t2 = ts + g, status = rbinom(mi, 1, 0.75), x = xi + rnorm(mi, 0, 0.1))
})
df_ltrc <- do.call(rbind, rows_l)
ord_l <- order(df_ltrc$t1)
f_arl_orig <- frailtyHL(Surv(t1, t2, status) ~ x + (1 | id), df_ltrc, RandDist = "AR1", Maxiter = 500)
f_arl_sort <- frailtyHL(Surv(t1, t2, status) ~ x + (1 | id), df_ltrc[ord_l, ], RandDist = "AR1", Maxiter = 500)
stopifnot(max(abs(unname(f_arl_sort$v_h) - unname(f_arl_orig$v_h[ord_l]))) < 1e-8)

f_ar_cox0 <- frailtyHL(
  Surv(time, del) ~ gp + (1 | rat), ren,
  RandDist = "AR1", varfixed = TRUE, varinit = 0
)
stopifnot(
  identical(f_ar_cox0$Model, "Cox model"),
  identical(as.numeric(f_ar_cox0$rho), 0),
  is.numeric(f_ar_cox0$RandCoef)
)

# 6. mlmfit / jmfit p_value has no cancellation to exact 0 for 8.5 < |t| < 30
set.seed(606L)
n_bigt <- 120L
id_bt <- factor(rep(seq_len(30L), each = 4L))
x_bt <- rnorm(n_bigt)
v_bt <- rnorm(30L, 0, 0.25)[id_bt]
y_bt <- exp(2.0 + 0.30 * x_bt + v_bt + rnorm(n_bigt, 0, 0.25))
df_bt <- data.frame(time = y_bt, status = rep(1L, n_bigt), x = x_bt, id = id_bt)
f_mlm_bt <- mlmfit(
  jointmodeling("mean", "AFT", "log", Surv(time, status) ~ x + (1 | id), "gaussian"),
  df_bt, mord = 0, Maxiter = 100
)
t_x <- abs(f_mlm_bt$F.Est["x", 3L])
p_x <- f_mlm_bt$F.Est["x", 4L]
stopifnot(t_x > 9, t_x < 30, p_x > 0, p_x < 1e-18, abs(p_x - 2 * pnorm(t_x, lower.tail = FALSE)) < 1e-30)

# jmfit large |t| check (longitudinal slope with 9 < |t| < 30)
df_jml_bt <- data.frame(id = id_bt, x = x_bt, y = 1.0 + 0.30 * x_bt + v_bt + rnorm(n_bigt, 0, 0.25))
df_jms_bt <- data.frame(id = factor(seq_len(30L)), x = rnorm(30L), time = rexp(30L, 0.5) + 0.1, status = rep(1L, 30L))
f_jm_bt <- jmfit(
  list(
    jointmodeling("mean", "gaussian", "identity", y ~ x + (1 | id), "gaussian"),
    jointmodeling("mean", "FM", "log", Surv(time, status) ~ x + (1 | id), "gaussian")
  ),
  list(df_jml_bt, df_jms_bt), Maxiter = 50
)
p_jm_x <- f_jm_bt$F.Est[2L, 4L]
t_jm_x <- abs(f_jm_bt$F.Est[2L, 3L])
stopifnot(t_jm_x > 9, t_jm_x < 30, p_jm_x > 0, p_jm_x < 1e-18, abs(p_jm_x - 2 * pnorm(t_jm_x, lower.tail = FALSE)) < 1e-30)

# 7. Dot expansion ~ . + (1 | id) excludes grouping variable; HGLMFactorList no-bar error
kid_sub <- kidney[, c("time", "status", "sex", "age", "id")]
f_dot <- frailtyHL(Surv(time, status) ~ . + (1 | id), kid_sub, RandDist = "Normal")
stopifnot(
  !"id" %in% rownames(f_dot$FixCoef),
  identical(sort(rownames(f_dot$FixCoef)), c("age", "sex"))
)
assert_err(
  frailtynew3:::HGLMFactorList(Surv(time, status) ~ sex + age, fr = list(mf = kid_sub), rmInt = 0L, drop = TRUE),
  "No random effects",
  "HGLMFactorList_nobar"
)

# 8. hlike.frailty: cov_type == 2 with m == 1 rejected, survival::cluster(), NA in CmpRsk, inits validation
X_cr1 <- matrix(c(0.1, -0.2, 0.3, -0.4), ncol = 1L)
g_cr1 <- c(1L, 1L, 2L, 2L)
t_cr1 <- c(1, 2, 3, 4)
idx_cr1 <- c(1L, 0L, 1L, 0L)
assert_err(
  .Call(
    "fhl_fit_competing_risks", X_cr1, g_cr1, 2L, t_cr1, idx_cr1,
    list(c(1, 3)), list(c(1, 1)), matrix(0, 1L, 1L), matrix(0.2, 1L, 1L), matrix(0, 2L, 1L),
    1L, 2L, 0L, 5L, 1e-4, 0L, 0L, PACKAGE = "frailtynew3"
  ),
  "exchangeable|m >= 2|at least 2|cov_type",
  "CR_cov2_m1_native"
)
df_m1 <- data.frame(
  id = rep(1:10, each = 3L),
  time = seq_len(30L) * 0.5,
  status = rep(c(1L, 0L, 1L), 10L),
  x1 = sin(seq_len(30L))
)
assert_err(
  hlike.frailty(
    CmpRsk(time, status) ~ x1 + cluster(id), data = df_m1,
    inits = list(beta = matrix(0, 1, 1), theta = matrix(0.2, 1, 1), v = matrix(0, 10, 1)),
    frailty.cov = "exchangeable"
  ),
  "Invalid frailty\\.cov|exchangeable|at least 2|competing|m >= 2|univariate",
  "CR_cov2_m1_R"
)

f_cr_ns <- hlike.frailty(
  CmpRsk(time, status) ~ x1 + x2 + survival::cluster(id), data = test,
  inits = inits_t, order = 1, frailty.cov = "none", MAX.ITER = 20
)
stopifnot(all(is.finite(f_cr_ns$beta$Estimate)))

test_na_resp <- test
test_na_resp$time[1L] <- NA_real_
test_na_resp$status[2L] <- NA_integer_
f_cr_na <- hlike.frailty(
  CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = test_na_resp,
  inits = inits_t, order = 1, frailty.cov = "none", MAX.ITER = 20
)
stopifnot(nrow(f_cr_na$v) == nrow(test) - 2L, all(is.finite(f_cr_na$beta$Estimate)))

assert_err(hlike.frailty(CmpRsk(time, status) ~ x1 + cluster(id), data = test), "inits", "CR_missing_inits")
assert_err(hlike.frailty(CmpRsk(time, status) ~ x1 + cluster(id), data = test, inits = 123), "inits", "CR_atomic_inits")

kid_inf <- kidney
kid_inf$st <- ifelse(seq_len(nrow(kid_inf)) == 1L, Inf, kid_inf$sex)
assert_err(frailtyHL(Surv(time, status) ~ age + strata(st) + (1 | id), kid_inf), "non-finite|Inf|Missing", "strata_Inf")

# 9. Native safety: unsorted / duplicate dgCMatrix @i and 0-length 3D array beta_init_s
Z_base <- new("dgCMatrix", Dim = c(4L, 2L), p = c(0L, 2L, 4L), i = c(0L, 1L, 2L, 3L), x = c(1, 1, 1, 1))
Z_dup <- Z_base; Z_dup@i <- c(0L, 0L, 2L, 3L)
Z_uns <- Z_base; Z_uns@i <- c(1L, 0L, 2L, 3L)
Mi_4 <- frailtynew3:::fhl_build_risk_set(c(1, 2, 3, 4), rep(0, 4L), c(1, 3))
assert_err(
  .Call("fhl_fit_cox_normal", X_cr1, list(Z_dup), t_cr1, as.double(idx_cr1), Mi_4, 2L, c(1, 3), c(1, 1),
        0, numeric(2), 0.1, 0L, 1L, FALSE, FALSE, 5L, 1e-6, PACKAGE = "frailtynew3"),
  "sorted|duplicate|increasing|strict",
  "dgC_dup_cox_normal"
)
assert_err(
  .Call("fhl_fit_cox_normal", X_cr1, list(Z_uns), t_cr1, as.double(idx_cr1), Mi_4, 2L, c(1, 3), c(1, 1),
        0, numeric(2), 0.1, 0L, 1L, FALSE, FALSE, 5L, 1e-6, PACKAGE = "frailtynew3"),
  "sorted|duplicate|increasing|strict",
  "dgC_unsorted_cox_normal"
)
assert_err(
  .Call("fhl_fit_aft_1re", t_cr1, cbind(1, X_cr1), Z_dup, 2L, as.double(idx_cr1), c(0, 0), numeric(2), 5L,
        PACKAGE = "frailtynew3"),
  "sorted|duplicate|increasing|strict",
  "dgC_dup_aft1"
)
assert_err(
  .Call(
    "fhl_fit_competing_risks", X_cr1, g_cr1, 2L, t_cr1, idx_cr1,
    list(c(1, 3)), list(c(1, 1)), array(numeric(0), dim = c(0L, 1L, 1L)),
    matrix(0.2, 1L, 1L), matrix(0, 2L, 1L),
    1L, 0L, 0L, 5L, 1e-4, 0L, 0L, PACKAGE = "frailtynew3"
  ),
  "matrix|dimension|length|match",
  "CR_3d_array_beta"
)

# 10. print.frailty.vs correlated 2-RE alpha labels & print.mlmfit no -0.00000
bl_vs <- transform(bladder, ev1 = as.integer(status == 1L))
vs_2re <- frailty.vs(
  Surv(surtime, ev1) ~ CHEMO + AGE + SEX + (1 | center) + (CHEMO | center),
  model = "lognorm", penalty = "LASSO", data = bl_vs,
  B = NULL, alpha = c(0.1, 0.2, 0.05), tun1 = 0.05
)
vs_txt <- paste(capture.output(print(vs_2re)), collapse = "\n")
stopifnot(grepl("var1", vs_txt, fixed = TRUE), grepl("var2", vs_txt, fixed = TRUE), grepl("cov12", vs_txt, fixed = TRUE))

mlm_txt <- paste(capture.output(print(f_mlm)), collapse = "\n")
jm_txt <- paste(capture.output(print(f_jm)), collapse = "\n")
stopifnot(!grepl("-0\\.00000", mlm_txt), !grepl("-0\\.00000", jm_txt))

cat("CRAN AUDIT REGRESSION TESTS PASS\n")
