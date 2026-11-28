# Strip-parallel Gram kernel & OpenMP thread-count bitwise determinism tests
library(frailtynew3)
library(survival)

data(kidney, package = "frailtynew3")
data(cgd, package = "frailtynew3")

# 1. Nested & LTRC (general risk-set) HL(1,1) / HL(1,2) / Multi-RE convergence and finiteness
invisible(capture.output({
  fg_k <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), data = kidney,
                    RandDist = "Gamma", mord = 1, dord = 2)
  fn_k <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), data = kidney,
                    RandDist = "Normal", mord = 1, dord = 2)
  fg_ltrc <- frailtyHL(Surv(tstart, tstop, status) ~ treat + (1 | center) + (1 | id), data = cgd,
                       RandDist = "Gamma", mord = 1, dord = 1, Maxiter = 100)
  fn_ltrc <- frailtyHL(Surv(tstart, tstop, status) ~ treat + (1 | center) + (1 | id), data = cgd,
                       RandDist = "Normal", mord = 1, dord = 1, Maxiter = 100)
}))
stopifnot(
  all(is.finite(fg_k$FixCoef)), all(is.finite(fg_k$RandCoef)),
  all(is.finite(fn_k$FixCoef)), all(is.finite(fn_k$RandCoef)),
  all(is.finite(fg_ltrc$FixCoef)), all(is.finite(fg_ltrc$RandCoef)),
  all(is.finite(fn_ltrc$FixCoef)), all(is.finite(fn_ltrc$RandCoef))
)

# 2. Bitwise OMP_NUM_THREADS=1 vs OMP_NUM_THREADS=2 determinism across all 11 sub-engines (12 fits)
rscript <- file.path(R.home("bin"), "Rscript")
lib_vec <- paste(deparse(.libPaths()), collapse = " ")
assert_hex_eq <- function(a, b, label) {
  stopifnot(identical(length(a), length(b)))
  ha <- sprintf("%a", as.double(a))
  hb <- sprintf("%a", as.double(b))
  if (!identical(ha, hb)) {
    idx <- which(ha != hb)[1L]
    stop(sprintf("OpenMP hex mismatch in %s at element %d: %s vs %s", label, idx, ha[idx], hb[idx]))
  }
}

run_omp_sub <- function(nth) {
  scr <- tempfile("fhl_omp_det_", fileext = ".R")
  rds <- tempfile("fhl_omp_det_", fileext = ".rds")
  on.exit(unlink(c(scr, rds), force = TRUE), add = TRUE)
  writeLines(c(
    sprintf("Sys.setenv(OMP_NUM_THREADS = '%d')", nth),
    sprintf(".libPaths(%s)", lib_vec),
    "library(survival); library(frailtynew3)",
    "set.seed(2024L); q <- 200L; N <- q * 4L",
    "id_q <- factor(rep(seq_len(q), each = 4L))",
    "x1_q <- rnorm(N); x2_q <- rnorm(N)",
    "df <- data.frame(y = pmax(rexp(N, 0.25), 1e-4), d = rbinom(N, 1L, 0.75), x1 = x1_q, x2 = x2_q, id = id_q)",
    "data(ren, package = 'frailtynew3'); ren260 <- rbind(ren, transform(ren[1:6, ], rat = max(ren$rat) + 1L))",
    "invisible(capture.output({",
    "  fg <- frailtyHL(Surv(y, d) ~ x1 + x2 + (1 | id), data = df, RandDist = 'Gamma', mord = 1, dord = 2)",
    "  fn <- frailtyHL(Surv(y, d) ~ x1 + x2 + (1 | id), data = df, RandDist = 'Normal', mord = 1, dord = 2)",
    "  fa <- suppressWarnings(frailtyHL(Surv(time, del) ~ gp + (1 | rat), data = ren260, RandDist = 'AR1', mord = 1, dord = 1, Maxiter = 15))",
    "  set.seed(202605L); n_cr <- 160L; ni_cr <- 4L; N_cr <- n_cr * ni_cr",
    "  v1c <- rnorm(n_cr, 0, 0.5); clc <- rep(seq_len(n_cr), each = ni_cr)",
    "  x1c <- rnorm(N_cr); x2c <- rbinom(N_cr, 1L, 0.5)",
    "  t1c <- rexp(N_cr, exp(0.4*x1c - 0.5*x2c + v1c[clc])); t2c <- rexp(N_cr, exp(-0.3*x1c + 0.4*x2c + 0.5*v1c[clc])); tcc <- rexp(N_cr, 0.25)",
    "  tmc <- pmin(t1c, t2c, tcc); stc <- ifelse(tmc == tcc, 0L, ifelse(tmc == t1c, 1L, 2L))",
    "  df_cr <- data.frame(id = clc, time = pmax(tmc, 1e-4), status = stc, x1 = x1c, x2 = x2c)",
    "  fcr_o2 <- suppressWarnings(hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = df_cr, inits = list(beta = matrix(0, 2, 2), theta = matrix(0.15, 1, 1), v = matrix(0, n_cr, 1)), order = 2, frailty.cov = 'none', MAX.ITER = 15, TOL = 1e-8))",
    "  fcr_sh <- suppressWarnings(hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = df_cr, inits = list(beta = matrix(0, 2, 1), theta = matrix(0.15, 1, 1), v = matrix(0, n_cr, 1)), order = 1, frailty.cov = 'none', subHazard = TRUE, MAX.ITER = 15, TOL = 1e-8))",
    "  n_cr2 <- 80L; N_cr2 <- n_cr2 * ni_cr",
    "  v1c2 <- rnorm(n_cr2, 0, 0.4); v2c2 <- 0.3 * v1c2 + rnorm(n_cr2, 0, 0.4); clc2 <- rep(seq_len(n_cr2), each = ni_cr)",
    "  x1c2 <- rnorm(N_cr2); x2c2 <- rbinom(N_cr2, 1L, 0.5)",
    "  t1c2 <- rexp(N_cr2, exp(0.4*x1c2 - 0.5*x2c2 + v1c2[clc2])); t2c2 <- rexp(N_cr2, exp(-0.3*x1c2 + 0.4*x2c2 + v2c2[clc2])); tcc2 <- rexp(N_cr2, 0.25)",
    "  tmc2 <- pmin(t1c2, t2c2, tcc2); stc2 <- ifelse(tmc2 == tcc2, 0L, ifelse(tmc2 == t1c2, 1L, 2L))",
    "  df_cr2 <- data.frame(id = clc2, time = pmax(tmc2, 1e-4), status = stc2, x1 = x1c2, x2 = x2c2)",
    "  fcr_un <- suppressWarnings(hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id), data = df_cr2, inits = list(beta = matrix(0, 2, 2), theta = diag(0.2, 2), v = matrix(0, n_cr2, 2)), order = 1, frailty.cov = 'unstructured', MAX.ITER = 25, TOL = 1e-8))",
    "  jm_aft <- jointmodeling(Model = 'mean', RespDist = 'AFT', Link = 'log', LinPred = Surv(y, d) ~ x1 + x2 + (1 | id), RandDist = 'gaussian')",
    "  faft <- suppressWarnings(mlmfit(jm_aft, df, mord = 1, Maxiter = 20))",
    "  set.seed(202606L)",
    "  v_j <- rnorm(q, 0, 0.35); id_jl <- rep(seq_len(q), each = 3L)",
    "  df_jl <- data.frame(id = id_jl, t = rep(1:3, q), x1 = rnorm(3L * q), y = 1 + 0.3 * rep(1:3, q) - 0.2 * rnorm(3L * q) + v_j[id_jl] + rnorm(3L * q, 0, 0.3))",
    "  df_js <- data.frame(id = seq_len(q), x2 = rnorm(q), x3 = rbinom(q, 1L, 0.5), y = pmax(rexp(q, 0.35), 1e-3), d = rbinom(q, 1L, 0.75), y2 = pmax(rexp(q, 0.30), 1e-3), d2 = rbinom(q, 1L, 0.75))",
    "  jm_l <- jointmodeling(Model = 'mean', RespDist = 'gaussian', Link = 'identity', LinPred = y ~ t + x1 + (1 | id), RandDist = 'gaussian')",
    "  jm_s1 <- jointmodeling(Model = 'mean', RespDist = 'FM', Link = 'log', LinPred = Surv(y, d) ~ x2 + x3 + (1 | id), RandDist = 'gaussian')",
    "  jm_s2 <- jointmodeling(Model = 'mean', RespDist = 'FM', Link = 'log', LinPred = Surv(y2, d2) ~ x2 + x3 + (1 | id), RandDist = 'gaussian')",
    "  fjm2 <- suppressWarnings(jmfit(list(jm_l, jm_s1), list(df_jl, df_js), Maxiter = 20))",
    "  fjm3 <- suppressWarnings(jmfit(list(jm_l, jm_s1, jm_s2), list(df_jl, df_js), Maxiter = 20))",
    "  fjmfm <- suppressWarnings(jmfit(jm_s1, df_js, jm2 = jm_s2, data2 = df_js, Maxiter = 20))",
    "  fvs1 <- suppressWarnings(frailty.vs(Surv(y, d) ~ x1 + x2 + (1 | id), model = 'lognorm', penalty = 'LASSO', data = df, tun1 = 0.03))",
    "  q2 <- 100L; N2 <- q2 * 4L; id2 <- factor(rep(seq_len(q2), each = 4L))",
    "  df2 <- data.frame(y = pmax(rexp(N2, 0.25), 1e-4), d = rbinom(N2, 1L, 0.75), x1 = rnorm(N2), x2 = rnorm(N2), id = id2)",
    "  fvs2 <- suppressWarnings(frailty.vs(Surv(y, d) ~ x1 + x2 + (1 | id) + (x1 | id), model = 'lognorm', penalty = 'LASSO', data = df2, alpha = c(0.3, 0.25, 0.05), tun1 = 0.03))",
    "}))",
    "saveRDS(list(",
    "  g = c(fg$FixCoef, fg$RandCoef, fg$aic, fg$v_h), gi = fg$iter,",
    "  n = c(fn$FixCoef, fn$RandCoef, fn$aic, fn$v_h), ni = fn$iter,",
    "  a = c(fa$FixCoef, fa$RandCoef, fa$rho, fa$aic, fa$v_h),",
    "  cr_o2 = c(fcr_o2$beta$Estimate, fcr_o2$theta$Estimate, fcr_o2$s_bv, fcr_o2$Fh, fcr_o2$v),",
    "  cr_un = c(fcr_un$beta$Estimate, fcr_un$theta$Estimate, fcr_un$Ahp, fcr_un$v),",
    "  cr_sh = c(fcr_sh$beta$Estimate, fcr_sh$theta$Estimate, fcr_sh$Ahp, fcr_sh$v),",
    "  aft = c(faft$F.Est, faft$D.Est, faft$V.Est), aft_i = faft$iter,",
    "  jm2 = c(fjm2$F.Est, fjm2$D.Est, fjm2$V.Est), jm2_i = fjm2$iter,",
    "  jm3 = c(fjm3$F.Est, fjm3$D.Est, fjm3$V.Est), jm3_i = fjm3$iter,",
    "  jmfm = c(fjmfm$F.Est, fjmfm$D.Est, fjmfm$V.Est, fjmfm$h.like, fjmfm$aic), jmfm_i = fjmfm$iter,",
    "  vs1 = c(fvs1$beta, fvs1$se, fvs1$v, fvs1$alpha, fvs1$BIC),",
    "  vs2 = c(fvs2$beta, fvs2$se, fvs2$v, fvs2$alpha, fvs2$BIC)",
    sprintf("), %s)", shQuote(normalizePath(rds, winslash = "/", mustWork = FALSE)))
  ), scr)
  st <- system2(rscript, shQuote(scr), stdout = TRUE, stderr = TRUE)
  if (!is.null(attr(st, "status")) && attr(st, "status") != 0L) {
    stop(paste(c("OMP subprocess failed:", st), collapse = "\n"))
  }
  readRDS(rds)
}

r1 <- run_omp_sub(1L)
r2 <- run_omp_sub(2L)
r4 <- run_omp_sub(4L)
stopifnot(
  identical(r1$gi, r2$gi),
  identical(r1$gi, r4$gi),
  identical(r1$ni, r2$ni),
  identical(r1$ni, r4$ni),
  identical(r1$aft_i, r2$aft_i),
  identical(r1$aft_i, r4$aft_i),
  identical(r1$jm2_i, r2$jm2_i),
  identical(r1$jm2_i, r4$jm2_i),
  identical(r1$jm3_i, r2$jm3_i),
  identical(r1$jm3_i, r4$jm3_i),
  identical(r1$jmfm_i, r2$jmfm_i),
  identical(r1$jmfm_i, r4$jmfm_i)
)
for (nm in c("g", "n", "a", "cr_o2", "cr_un", "cr_sh", "aft", "jm2", "jm3", "jmfm", "vs1", "vs2")) {
  assert_hex_eq(r1[[nm]], r2[[nm]], paste0(nm, "_1v2"))
  assert_hex_eq(r1[[nm]], r4[[nm]], paste0(nm, "_1v4"))
}

cat("OPENMP BITWISE DETERMINISM TESTS PASS\n")
