# Native boundary, input validation, and namespace lifecycle tests for frailtynew3
library(frailtynew3)

assert_rf_error <- function(expr, label, pattern = NULL) {
  caught <- tryCatch({
    force(expr)
    FALSE
  }, error = function(e) {
    msg <- conditionMessage(e)
    if (!is.null(pattern) && !grepl(pattern, msg)) {
      stop(sprintf("Expected error matching '%s' for %s, got: %s", pattern, label, msg))
    }
    TRUE
  })
  if (!isTRUE(caught)) {
    stop(sprintf("Expected Rf_error was not raised for: %s", label))
  }
}

# 1. Competing-risks native boundary checks (fhl_fit_competing_risks)
assert_rf_error(.Call("fhl_fit_competing_risks",
  matrix(1, 2, 1), c(1L, 3L), 2L, c(1.0, 2.0), c(1L, 2L),
  list(c(1.0), c(2.0)), list(c(1.0), c(1.0)),
  matrix(0, 1, 2), matrix(0.5, 1, 1), matrix(0, 2, 1),
  1L, 0L, 0L, 1L, 1e-6, 0L, 0L, PACKAGE = "frailtynew3"), "HlikeFit_group_oob", "Cluster index out of bounds")
assert_rf_error(.Call("fhl_fit_competing_risks",
  matrix(1, 2, 1), c(1L, 2L), 2L, c(1.0, 2.0), c(1L, 2L),
  list(c(1.0), c(2.0)), list(c(1.0), c(1.0)),
  matrix(0, 1, 2), diag(0.5, 2), matrix(0, 2, 2),
  2L, 1L, 0L, 1L, 1e-6, 0L, 0L, PACKAGE = "frailtynew3"), "HlikeFit_order2_cov", "order == 2 requires s == 1")
assert_rf_error(.Call("fhl_fit_competing_risks",
  matrix(1, 2, 1), c(1L, 2L), 2L, c(1.0, 2.0), c(1L, 2L),
  list(c(1.0), c(2.0)), list(c(1.0), c(1.0)),
  matrix(0, 99, 2), matrix(0.5, 1, 1), matrix(0, 2, 1),
  1L, 0L, 0L, 1L, 1e-6, 0L, 0L, PACKAGE = "frailtynew3"), "HlikeFit_beta_dim_mismatch", "Initial value matrix dimensions do not match")
assert_rf_error(.Call("fhl_fit_competing_risks",
  matrix(1, 2, 1), c(1L, 2L), 2L, c(1.0, 2.0), c(1L, 2L),
  list(c(1.0), c(2.0)), list(c(1.0), c(1.0)),
  matrix(0, 1, 2), matrix(0.5, 1, 1), matrix(0, 2, 1),
  1L, 0L, 1L, 1L, 1e-6, 0L, 0L, PACKAGE = "frailtynew3"), "HlikeFit_subhazard_m2", "subhazard = 1 requires m == 1 and cov_type == 0")
assert_rf_error(.Call("fhl_fit_competing_risks",
  matrix(1, 2, 1), c(1L, 2L), 2L, c(1.0, 2.0), c(1L, 2L),
  list(c(1.0)), list(c(1.0)),
  matrix(0, 1, 1), matrix(0.5, 1, 1), matrix(0, 2, 1),
  1L, 1L, 1L, 1L, 1e-6, 0L, 0L, PACKAGE = "frailtynew3"), "HlikeFit_subhazard_cov1", "subhazard = 1 requires m == 1 and cov_type == 0")

# 2. Joint modeling (fhl_fit_jm_cox1, fhl_fit_jm_cox2, fhl_fit_jm_frailty) native boundary checks
Z_ok <- Matrix::sparseMatrix(i = 1:4, j = c(1L, 1L, 2L, 2L), x = 1.0, dims = c(4L, 2L), repr = "C")
Z_badq <- Matrix::sparseMatrix(i = 1:4, j = c(1L, 2L, 3L, 3L), x = 1.0, dims = c(4L, 3L), repr = "C")
Mi_ok <- frailtynew3:::fhl_build_risk_set(c(1.0, 2.0, 1.5, 2.5), rep(0.0, 4L), c(1.0, 2.0))
Mi_bad2 <- frailtynew3:::fhl_build_risk_set(c(1.0, 2.0), rep(0.0, 2L), c(1.0, 2.0))
X_ok <- matrix(1.0, 4, 1)
y_ok <- c(1.0, 2.0, 1.5, 2.5)
del_ok <- c(1.0, 1.0, 0.0, 0.0)
di_ok <- c(1.0, 1.0)
assert_rf_error(.Call("fhl_fit_jm_cox1", y_ok, c(1.0, 2.0), Z_ok, del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, c(0.0, 0.0), 1L, 0L, PACKAGE = "frailtynew3"), "JM2_X1_not_matrix", "X1 must be a numeric matrix in jmfit2")
assert_rf_error(.Call("fhl_fit_jm_cox1", c(1.0, 2.0), X_ok, Z_ok, del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, c(0.0, 0.0), 1L, 0L, PACKAGE = "frailtynew3"), "JM2_y1_len_mismatch", "y1 length mismatch in jmfit2")
assert_rf_error(.Call("fhl_fit_jm_cox1", y_ok, X_ok, Z_ok, del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, c(0.0, 0.0), -1L, 0L, PACKAGE = "frailtynew3"), "JM2_neg_maxiter", "Maxiter must be a positive integer")
assert_rf_error(.Call("fhl_fit_jm_cox1", y_ok, X_ok, Z_ok, del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, c(0.0), 1L, 0L, PACKAGE = "frailtynew3"), "JM2_v_len_mismatch", "v_h0 length mismatch in jmfit2")
assert_rf_error(.Call("fhl_fit_jm_cox2", y_ok, X_ok, Z_ok, del_ok, X_ok, Z_badq, di_ok, Mi_ok, 2L, 0.0, del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, c(0.0, 0.0), 1L, 0L, PACKAGE = "frailtynew3"), "JM3_q_mismatch", "Random-effect dimension mismatch in jmfit3")
assert_rf_error(.Call("fhl_fit_jm_cox2", y_ok, X_ok, Z_ok, del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, c(1.0, 0.0), X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, c(0.0, 0.0), 1L, 0L, PACKAGE = "frailtynew3"), "JM3_del3_len_mismatch", "del length mismatch in jmfit3")
assert_rf_error(.Call("fhl_fit_jm_frailty", del_ok, X_ok, Z_ok, di_ok, Mi_ok, 0L, 0.0, del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, c(0.0, 0.0), 1L, 0L, PACKAGE = "frailtynew3"), "JMFM_idx2_nonpos", "idx2 must be a positive integer in jmfit_FM")
assert_rf_error(.Call("fhl_fit_jm_frailty", del_ok, X_ok, Z_ok, di_ok, Mi_bad2, 2L, 0.0, del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, c(0.0, 0.0), 1L, 0L, PACKAGE = "frailtynew3"), "JMFM_risk_dim_mismatch", "Risk-set dimensions.*mismatch.*jmfit_FM")
assert_rf_error(.Call("fhl_fit_jm_frailty", del_ok, X_ok, Z_ok, di_ok, matrix(1.0, 4, 2), 2L, 0.0, del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, c(0.0, 0.0), 1L, 0L, PACKAGE = "frailtynew3"), "JMFM_dense_Mi_rejected", "Risk-set descriptor Mi must be a list")

# 3. Multilevel AFT, Variable Selection & Cox Gamma native boundary checks
assert_rf_error(.Call("fhl_fit_aft_1re", y_ok, X_ok, c(1L, 1L, 99L, 2L), 2L, del_ok, 0.0, numeric(2), 5L, PACKAGE = "frailtynew3"), "AFT1_cluster_oob", "Invalid cluster index in fhl_fit_aft_1re")
assert_rf_error(.Call("fhl_fit_aft_2re", y_ok, X_ok, c(1L, 1L, 2L, 2L), 2L, c(1L, 2L, 3L, 2L), 2L, del_ok, 0.0, numeric(4), 5L, PACKAGE = "frailtynew3"), "AFT2_group2_oob", "Invalid group2 index in fhl_fit_aft_2re")
assert_rf_error(.Call("fhl_fit_aft_2re", y_ok, matrix(0, 4, 0), c(1L, 1L, 2L, 2L), 2L, c(1L, 2L, 1L, 2L), 2L, del_ok, numeric(0), numeric(4), 5L, PACKAGE = "frailtynew3"), "AFT2_zero_p", "Invalid dimensions in fhl_fit_aft_2re")
assert_rf_error(.Call("fhl_fit_vs_1re", X_ok, numeric(2), list(Z_ok), list(numeric(2)), 0L, 0.1, c(0.01), NULL, di_ok, Mi_ok, del_ok, FALSE, PACKAGE = "frailtynew3"), "VS1_beta_len_mismatch", "non-conformable arguments in fhl_fit_vs_1re")
assert_rf_error(.Call("fhl_fit_vs_2re", X_ok, 0.0, list(Z_ok, Z_ok), list(numeric(2), numeric(2)), 2L, c(0.1, 0.1, 0.1), c(0.2, 0.3), c(0.1), di_ok, Mi_ok, del_ok, PACKAGE = "frailtynew3"), "VS2_tunset2_mismatch", "non-conformable tunset2 in fhl_fit_vs_2re")
assert_rf_error(.Call("fhl_fit_cox_gamma",
  X_ok, list(Z_ok), y_ok, del_ok, matrix(1.0, 4, 2),
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(2), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6, 0L,
  PACKAGE = "frailtynew3"), "CoxGamma_dense_Mi", "Risk-set descriptor Mi must be a list")

# 3b. BUG-1 regression: SEXP buffer lengths, scalar checks, and parameter bounds across .Call entrypoints
assert_rf_error(.Call("fhl_fit_cox_gamma",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, numeric(0), numeric(2), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6, 0L,
  PACKAGE = "frailtynew3"), "CoxGamma_short_beta", "s_beta_init length mismatch")
assert_rf_error(.Call("fhl_fit_cox_gamma",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(0), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6, 0L,
  PACKAGE = "frailtynew3"), "CoxGamma_short_v", "s_v_init length mismatch")
assert_rf_error(.Call("fhl_fit_cox_gamma",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(2), numeric(0),
  0L, 1L, FALSE, FALSE, 1L, 1e-6, 0L,
  PACKAGE = "frailtynew3"), "CoxGamma_short_alpha", "s_alpha_init length mismatch")
assert_rf_error(.Call("fhl_fit_cox_gamma",
  X_ok, list(Z_ok), y_ok, c(1.0, 0.0), Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(2), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6, 0L,
  PACKAGE = "frailtynew3"), "CoxGamma_short_del", "s_del length mismatch")
assert_rf_error(.Call("fhl_fit_cox_gamma",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), c(1.0), 0.0, numeric(2), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6, 0L,
  PACKAGE = "frailtynew3"), "CoxGamma_short_di", "s_di length mismatch")
assert_rf_error(.Call("fhl_fit_cox_gamma",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(2), 0.1,
  9L, 1L, FALSE, FALSE, 1L, 1e-6, 0L,
  PACKAGE = "frailtynew3"), "CoxGamma_bad_mord", "s_mord must be 0 or 1")
assert_rf_error(.Call("fhl_fit_cox_gamma",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(2), 0.1,
  0L, 3L, FALSE, FALSE, 1L, 1e-6, 0L,
  PACKAGE = "frailtynew3"), "CoxGamma_bad_dord", "s_dord must be 0, 1, or 2")
assert_rf_error(.Call("fhl_fit_cox_gamma",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(2), 0.1,
  0L, 1L, FALSE, FALSE, 0L, 1e-6, 0L,
  PACKAGE = "frailtynew3"), "CoxGamma_bad_maxiter", "s_max_iter must be >= 1")
assert_rf_error(.Call("fhl_fit_cox_gamma",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(2), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 0.0, 0L,
  PACKAGE = "frailtynew3"), "CoxGamma_bad_conv", "s_convergence must be positive finite")
assert_rf_error(.Call("fhl_fit_cox_gamma",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(2), -0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6, 0L,
  PACKAGE = "frailtynew3"), "CoxGamma_neg_alpha", "s_alpha_init must be finite and non-negative")

assert_rf_error(.Call("fhl_fit_cox_normal",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, numeric(0), numeric(2), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxNormal_short_beta", "s_beta_init length mismatch")
assert_rf_error(.Call("fhl_fit_cox_normal",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(0), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxNormal_short_v", "s_v_init length mismatch")
assert_rf_error(.Call("fhl_fit_cox_normal",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(2), numeric(0),
  0L, 1L, FALSE, FALSE, 1L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxNormal_short_alpha", "s_alpha_init length mismatch")
assert_rf_error(.Call("fhl_fit_cox_normal",
  X_ok, list(Z_ok), y_ok, c(1.0), Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(2), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxNormal_short_del", "s_del length mismatch")
assert_rf_error(.Call("fhl_fit_cox_normal",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), c(1.0), 0.0, numeric(2), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxNormal_short_di", "s_di length mismatch")
assert_rf_error(.Call("fhl_fit_cox_normal",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(2), 0.1,
  0L, 1L, FALSE, FALSE, 0L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxNormal_bad_maxiter", "s_max_iter must be >= 1")

assert_rf_error(.Call("fhl_fit_cox_ar1",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, numeric(0), numeric(4), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxAR1_short_beta", "beta_init_s length mismatch")
assert_rf_error(.Call("fhl_fit_cox_ar1",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(0), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxAR1_short_v", "v_init_s length mismatch")
assert_rf_error(.Call("fhl_fit_cox_ar1",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(4), numeric(0),
  0L, 1L, FALSE, FALSE, 1L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxAR1_short_alpha", "alpha_init_s length mismatch")
assert_rf_error(.Call("fhl_fit_cox_ar1",
  X_ok, list(Z_ok), y_ok, c(1.0), Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(4), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxAR1_short_del", "del_s length mismatch")
assert_rf_error(.Call("fhl_fit_cox_ar1",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), c(1.0), 0.0, numeric(4), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxAR1_short_di", "di_s length mismatch")
assert_rf_error(.Call("fhl_fit_cox_ar1",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(4), 0.1,
  2L, 1L, FALSE, FALSE, 1L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxAR1_bad_mord", "mord must be 0 or 1")
assert_rf_error(.Call("fhl_fit_cox_ar1",
  X_ok, list(Z_ok), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(4), 0.1,
  0L, 1L, FALSE, FALSE, 0L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxAR1_bad_maxiter", "max_iter must be >= 1")
assert_rf_error(.Call("fhl_fit_cox_ar1",
  X_ok, list(), y_ok, del_ok, Mi_ok,
  2L, c(1.0, 2.0), di_ok, 0.0, numeric(4), 0.1,
  0L, 1L, FALSE, FALSE, 1L, 1e-6,
  PACKAGE = "frailtynew3"), "CoxAR1_empty_zlist", "list of length 1")

assert_rf_error(.Call("fhl_fit_aft_1re", y_ok, X_ok, c(1L, 1L, 2L, 2L), 2L, del_ok, 0.0, numeric(2), 0L, PACKAGE = "frailtynew3"), "AFT1_zero_maxiter", "maxiter must be >= 1")
assert_rf_error(.Call("fhl_fit_aft_1re", y_ok, X_ok, c(1L, 1L, 2L, 2L), 2L, del_ok, 0.0, numeric(2), c(0L, 1L), PACKAGE = "frailtynew3"), "AFT1_hl11_zero_maxiter", "maxiter must be >= 1")
assert_rf_error(.Call("fhl_fit_aft_1re", y_ok, X_ok, c(1L, 1L, 2L, 2L), 2L, del_ok, 0.0, numeric(2), c(5L, 2L), PACKAGE = "frailtynew3"), "AFT1_bad_mord", "mord in maxiter\\[2\\] must be 0 or 1")
assert_rf_error(.Call("fhl_fit_aft_1re", y_ok, X_ok, as.matrix(Z_ok), 2L, del_ok, 0.0, numeric(2), 0L, PACKAGE = "frailtynew3"), "AFT1_gen_zero_maxiter", "maxiter must be >= 1")
assert_rf_error(.Call("fhl_fit_aft_2re", y_ok, X_ok, c(1L, 1L, 2L, 2L), 2L, c(1L, 2L, 1L, 2L), 2L, del_ok, 0.0, numeric(4), 0L, PACKAGE = "frailtynew3"), "AFT2_zero_maxiter", "maxiter must be >= 1")
assert_rf_error(.Call("fhl_fit_aft_2re", y_ok, X_ok, c(1L, 1L, 2L, 2L), 2L, c(1L, 2L, 1L, 2L), 2L, del_ok, 0.0, numeric(4), c(0L, 1L), PACKAGE = "frailtynew3"), "AFT2_hl11_zero_maxiter", "maxiter must be >= 1")
assert_rf_error(.Call("fhl_fit_aft_2re", y_ok, X_ok, as.matrix(Z_ok), 2L, as.matrix(Z_ok), 2L, del_ok, 0.0, numeric(4), 0L, PACKAGE = "frailtynew3"), "AFT2_gen_zero_maxiter", "maxiter must be >= 1")

assert_rf_error(.Call("fhl_fit_vs_1re", X_ok, 0.0, list(Z_ok), list(numeric(2)), 0L, 0.1, c(0.01), NULL, di_ok, Mi_ok, c(1.0), FALSE, PACKAGE = "frailtynew3"), "VS1_short_del", "non-conformable del/di lengths")
assert_rf_error(.Call("fhl_fit_vs_1re", X_ok, 0.0, list(Z_ok), list(numeric(2)), 0L, 0.1, c(0.01), NULL, c(1.0), Mi_ok, del_ok, FALSE, PACKAGE = "frailtynew3"), "VS1_short_di", "non-conformable del/di lengths")
assert_rf_error(.Call("fhl_fit_vs_1re", X_ok, 0.0, list(Z_ok), list(numeric(2)), 5L, 0.1, c(0.01), NULL, di_ok, Mi_ok, del_ok, FALSE, PACKAGE = "frailtynew3"), "VS1_bad_pentype", "Invalid pen_type")
assert_rf_error(.Call("fhl_fit_vs_2re", X_ok, 0.0, list(Z_ok, Z_ok), list(numeric(2), numeric(2)), 0L, c(0.1, 0.1, 0.0), c(0.01), NULL, di_ok, Mi_ok, c(1.0), PACKAGE = "frailtynew3"), "VS2_short_del", "non-conformable del/di lengths")
assert_rf_error(.Call("fhl_fit_vs_2re", X_ok, 0.0, list(Z_ok, Z_ok), list(numeric(2), numeric(2)), 0L, c(0.1, 0.1, 0.0), c(0.01), NULL, c(1.0), Mi_ok, del_ok, PACKAGE = "frailtynew3"), "VS2_short_di", "non-conformable del/di lengths")
assert_rf_error(.Call("fhl_fit_vs_2re", X_ok, 0.0, list(Z_ok, Z_ok), list(numeric(2), numeric(2)), 0L, c(0.1, 0.1, 0.1), c(0.01), NULL, di_ok, Mi_ok, del_ok, PACKAGE = "frailtynew3"), "VS2_nonspd_alpha", "strictly positive definite")
assert_rf_error(.Call("fhl_fit_subhazard_null", X_ok, y_ok, c(1L, 0L, 1L, 0L), c(1.0, 2.0), c(1.0, 1.0), NA, PACKAGE = "frailtynew3"), "SHNull_na_ipcw", "ipcw_left must be a non-NA")

# 3c. BUG-R2-1 & BUG-R2-2 regression: Q == 0 JM .Call guards and AR1 corrupted Z guards
Z0 <- methods::new("dgCMatrix", Dim = c(4L, 0L), p = 0L, i = integer(0), x = numeric(0))
assert_rf_error(.Call("fhl_fit_jm_cox1", y_ok, X_ok, Z0, del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, numeric(0), 5L, 0L, PACKAGE = "frailtynew3"), "JM2_Z1_Q0", "positive")
assert_rf_error(.Call("fhl_fit_jm_cox1", y_ok, X_ok, Z_ok, del_ok, X_ok, Z0, di_ok, Mi_ok, 2L, 0.0, c(0.0, 0.0), 5L, 0L, PACKAGE = "frailtynew3"), "JM2_Z2_Q0", "positive")
assert_rf_error(.Call("fhl_fit_jm_cox2", y_ok, X_ok, Z0, del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, numeric(0), 5L, 0L, PACKAGE = "frailtynew3"), "JM3_Z1_Q0", "positive")
assert_rf_error(.Call("fhl_fit_jm_frailty", del_ok, X_ok, Z0, di_ok, Mi_ok, 2L, 0.0, del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, numeric(0), 5L, 0L, PACKAGE = "frailtynew3"), "JMFM_Z1_Q0", "positive")
assert_rf_error(.Call("fhl_fit_jm_frailty", del_ok, X_ok, Z_ok, di_ok, Mi_ok, 2L, 0.0, del_ok, X_ok, Z0, di_ok, Mi_ok, 2L, 0.0, c(0.0, 0.0), 5L, 0L, PACKAGE = "frailtynew3"), "JMFM_Z2_Q0", "positive")

Z_p_empty <- Z_ok; Z_p_empty@p <- integer(0)
Z_p_na <- Z_ok; Z_p_na@p <- c(0L, NA_integer_, 4L)
Z_p_huge <- Z_ok; Z_p_huge@p <- c(0L, 2L, 5000000L)
Z_dim_empty <- Z_ok; Z_dim_empty@Dim <- integer(0)
Z_i_oob <- Z_ok; Z_i_oob@i[1L] <- 99L
Z_x_nan <- Z_ok; Z_x_nan@x[1L] <- NaN
Z_dense_bad <- matrix("a", 4, 2)
Z_dense_nan <- matrix(c(1, 0, NaN, 1, 0, 1, 0, 0), 4, 2)
assert_rf_error(.Call("fhl_fit_cox_ar1", X_ok, list(Z_p_empty), y_ok, del_ok, Mi_ok, 2L, c(1, 2), di_ok, 0.0, numeric(4), 0.1, 0L, 1L, FALSE, FALSE, 5L, 1e-6, PACKAGE = "frailtynew3"), "AR1_p_empty")
assert_rf_error(.Call("fhl_fit_cox_ar1", X_ok, list(Z_p_na), y_ok, del_ok, Mi_ok, 2L, c(1, 2), di_ok, 0.0, numeric(4), 0.1, 0L, 1L, FALSE, FALSE, 5L, 1e-6, PACKAGE = "frailtynew3"), "AR1_p_na")
assert_rf_error(.Call("fhl_fit_cox_ar1", X_ok, list(Z_p_huge), y_ok, del_ok, Mi_ok, 2L, c(1, 2), di_ok, 0.0, numeric(4), 0.1, 0L, 1L, FALSE, FALSE, 5L, 1e-6, PACKAGE = "frailtynew3"), "AR1_p_huge")
assert_rf_error(.Call("fhl_fit_cox_ar1", X_ok, list(Z_dim_empty), y_ok, del_ok, Mi_ok, 2L, c(1, 2), di_ok, 0.0, numeric(4), 0.1, 0L, 1L, FALSE, FALSE, 5L, 1e-6, PACKAGE = "frailtynew3"), "AR1_dim_empty")
assert_rf_error(.Call("fhl_fit_cox_ar1", X_ok, list(Z_i_oob), y_ok, del_ok, Mi_ok, 2L, c(1, 2), di_ok, 0.0, numeric(4), 0.1, 0L, 1L, FALSE, FALSE, 5L, 1e-6, PACKAGE = "frailtynew3"), "AR1_i_oob")
assert_rf_error(.Call("fhl_fit_cox_ar1", X_ok, list(Z_x_nan), y_ok, del_ok, Mi_ok, 2L, c(1, 2), di_ok, 0.0, numeric(4), 0.1, 0L, 1L, FALSE, FALSE, 5L, 1e-6, PACKAGE = "frailtynew3"), "AR1_x_nan")
assert_rf_error(.Call("fhl_fit_cox_ar1", X_ok, list(Z_dense_bad), y_ok, del_ok, Mi_ok, 2L, c(1, 2), di_ok, 0.0, numeric(4), 0.1, 0L, 1L, FALSE, FALSE, 5L, 1e-6, PACKAGE = "frailtynew3"), "AR1_dense_bad")
assert_rf_error(.Call("fhl_fit_cox_ar1", X_ok, list(Z_dense_nan), y_ok, del_ok, Mi_ok, 2L, c(1, 2), di_ok, 0.0, numeric(4), 0.1, 0L, 1L, FALSE, FALSE, 5L, 1e-6, PACKAGE = "frailtynew3"), "AR1_dense_nan")

# 3d. BUG-R3-1 & BUG-R3-2 regression: AR(1) cluster int overflow, INT_MAX dgCMatrix Dim, and q[i] == 0 guards
Z_dim_intmax <- Z_ok; Z_dim_intmax@Dim <- c(4L, 2147483647L)
assert_rf_error(.Call("fhl_fit_cox_ar1", X_ok, list(c(1L, 2147483647L)), y_ok, del_ok, Mi_ok, 2L, c(1, 2), di_ok, 0.0, numeric(4), 0.1, 0L, 1L, FALSE, FALSE, 5L, 1e-6, PACKAGE = "frailtynew3"), "AR1_cluster_int_overflow", "Invalid AR\\(1\\) cluster sizes")
assert_rf_error(.Call("fhl_fit_cox_ar1", X_ok, list(Z_dim_intmax), y_ok, del_ok, Mi_ok, 2L, c(1, 2), di_ok, 0.0, numeric(4), 0.1, 0L, 1L, FALSE, FALSE, 5L, 1e-6, PACKAGE = "frailtynew3"), "AR1_dgC_dim_intmax")
assert_rf_error(.Call("fhl_fit_cox_gamma", X_ok, list(Z_dim_intmax), y_ok, del_ok, Mi_ok, 2L, c(1, 2), di_ok, 0.0, numeric(2), 0.1, 0L, 1L, FALSE, FALSE, 5L, 1e-6, 0L, PACKAGE = "frailtynew3"), "Gamma_dgC_dim_intmax")
assert_rf_error(.Call("fhl_fit_vs_1re", X_ok, 0.0, list(Z0), list(numeric(0)), 0L, 0.1, 0.01, NULL, di_ok, Mi_ok, del_ok, FALSE, PACKAGE = "frailtynew3"), "VS1_Z0_vf_F", "positive")
assert_rf_error(.Call("fhl_fit_vs_1re", X_ok, 0.0, list(Z0), list(numeric(0)), 0L, 0.1, 0.01, NULL, di_ok, Mi_ok, del_ok, TRUE, PACKAGE = "frailtynew3"), "VS1_Z0_vf_T", "positive")
assert_rf_error(.Call("fhl_fit_vs_1re", X_ok, 0.0, list(Z_ok, Z0), list(numeric(2), numeric(0)), 0L, c(0.1, 0.1), 0.01, NULL, di_ok, Mi_ok, del_ok, TRUE, PACKAGE = "frailtynew3"), "VS1_Z_1_and_0", "positive")
assert_rf_error(.Call("fhl_fit_vs_2re", X_ok, 0.0, list(Z0, Z0), list(numeric(0), numeric(0)), 0L, c(0.1, 0.1, 0.05), 0.01, NULL, di_ok, Mi_ok, del_ok, PACKAGE = "frailtynew3"), "VS2_Z0_both", "positive")
assert_rf_error(.Call("fhl_fit_cox_gamma", X_ok, list(Z_ok, Z0), y_ok, del_ok, Mi_ok, 2L, c(1, 2), di_ok, 0.0, numeric(2), c(0.1, 0.1), 0L, 1L, FALSE, FALSE, 5L, 1e-6, 0L, PACKAGE = "frailtynew3"), "Gamma_Z_1_and_0", "positive")
assert_rf_error(.Call("fhl_fit_cox_normal", X_ok, list(Z_ok, Z0), y_ok, del_ok, Mi_ok, 2L, c(1, 2), di_ok, 0.0, numeric(2), c(0.1, 0.1), 0L, 1L, FALSE, FALSE, 5L, 1e-6, PACKAGE = "frailtynew3"), "Normal_Z_1_and_0", "positive")

# 4. Repeated C-native fits + GC + unloadNamespace / reload lifecycle stress test
data(kidney, package = "frailtynew3")
data(ren, package = "frailtynew3")
# Verify Cox engines always execute iteration 1 even when convergence > 1.0
invisible(capture.output({
  fit_c2_g <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney,
                        RandDist = "Gamma", mord = 0, dord = 1, Maxiter = 5, convergence = 2.0)
  fit_c2_n <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney,
                        RandDist = "Normal", mord = 0, dord = 1, Maxiter = 5, convergence = 2.0)
  fit_c2_a <- frailtyHL(Surv(time, del) ~ gp + (1 | rat), ren,
                        RandDist = "AR1", mord = 0, dord = 1, Maxiter = 5, convergence = 2.0)
}))
stopifnot(
  fit_c2_g$iter >= 1L, fit_c2_g$iter <= 5L,
  all(is.finite(fit_c2_g$FixCoef)), all(is.finite(fit_c2_g$RandCoef)), all(is.finite(fit_c2_g$Hinv)),
  fit_c2_n$iter >= 1L, fit_c2_n$iter <= 5L,
  all(is.finite(fit_c2_n$FixCoef)), all(is.finite(fit_c2_n$RandCoef)), all(is.finite(fit_c2_n$Hinv)),
  fit_c2_a$iter >= 1L, fit_c2_a$iter <= 5L,
  all(is.finite(fit_c2_a$FixCoef)), all(is.finite(fit_c2_a$RandCoef)), all(is.finite(fit_c2_a$Hinv))
)

for (k in seq_len(10L)) {
  invisible(capture.output({
    frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney, RandDist = "Gamma", mord = 1, dord = 2, Maxiter = 10)
    frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney, RandDist = "Normal", mord = 1, dord = 2, Maxiter = 10)
  }))
}
rm(k)
invisible(gc())

unloadNamespace("frailtynew3")
invisible(gc())
library(frailtynew3)
invisible(capture.output(
  fit_reload <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney, RandDist = "Gamma", mord = 0, dord = 1, Maxiter = 15)
))
stopifnot(all(is.finite(fit_reload$FixCoef)), all(is.finite(fit_reload$RandCoef)))

cat("MEMORY SAFETY, BOUNDARY, AND NAMESPACE LIFECYCLE TESTS PASS\n")
