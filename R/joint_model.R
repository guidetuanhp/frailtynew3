# ==============================================================================
# Joint Modeling Engine (jointmodeling, jmfit, jmfit2, jmfit3, jmfit_FM)
# ==============================================================================
jointmodeling <- function(
  Model = "mean", RespDist = "gaussian", Link = NULL, LinPred = "constant", RandDist = NULL,
  Offset = NULL
) {
  if (!is.character(Model) || length(Model) != 1L || is.na(Model) || Model != "mean") {
    stop("Only Model = \"mean\" is supported in jointmodeling()")
  }
  if (!is.character(RespDist) || length(RespDist) != 1L || is.na(RespDist) ||
      !(RespDist %in% c("gaussian", "AFT", "FM"))) {
    stop("Unsupported 'RespDist' in jointmodeling(); expected \"gaussian\", \"AFT\", or \"FM\"")
  }
  if (is.null(Link)) {
    Link <- if (RespDist == "gaussian") "identity" else "log"
  }
  if (!is.character(Link) || length(Link) != 1L || is.na(Link) || !(Link %in% c("identity", "log"))) {
    stop("Unsupported 'Link' in jointmodeling(); expected \"identity\" or \"log\"")
  }
  if (RespDist == "gaussian" && Link != "identity") {
    stop("For RespDist = \"gaussian\", Link must be \"identity\"")
  }
  if (RespDist %in% c("AFT", "FM") && Link != "log") {
    stop("For RespDist = \"AFT\" or \"FM\", Link must be \"log\"")
  }
  if (!is.null(RandDist) && (!is.character(RandDist) || length(RandDist) != 1L || is.na(RandDist) ||
      RandDist != "gaussian")) {
    stop("Unsupported 'RandDist' in jointmodeling(); expected NULL or \"gaussian\"")
  }
  out <- list(Model, Link, LinPred, RandDist, Offset)
  attr(out, "RespDist") <- RespDist
  out
}

fhl_validate_jm_maxiter <- function(Maxiter) {
  if (!is.numeric(Maxiter) || length(Maxiter) != 1L || is.na(Maxiter) ||
      !is.finite(Maxiter) || Maxiter < 1 || Maxiter > .Machine$integer.max ||
      Maxiter != floor(Maxiter)) {
    stop("'Maxiter' must be a finite integer between 1 and .Machine$integer.max")
  }
  as.integer(Maxiter)
}

fhl_validate_exact_deriv <- function(exact.deriv) {
  if (!is.logical(exact.deriv) || length(exact.deriv) != 1L || is.na(exact.deriv)) {
    stop("'exact.deriv' must be TRUE or FALSE")
  }
  isTRUE(exact.deriv)
}

fhl_validate_jm_component <- function(comp, name = "jm", allowed_resp = NULL) {
  if (!is.list(comp) || length(comp) < 3L || !inherits(comp[[3L]], "formula")) {
    stop(sprintf("Invalid '%s' jointmodeling specification", name))
  }
  if (!identical(comp[[1L]], "mean")) {
    stop(sprintf("Only Model = \"mean\" is supported for '%s'", name))
  }
  if (!is.null(comp[[2L]]) && !(comp[[2L]] %in% c("identity", "log"))) {
    stop(sprintf("Unsupported 'Link' in '%s'", name))
  }
  if (length(comp) >= 4L && !is.null(comp[[4L]]) && !identical(comp[[4L]], "gaussian")) {
    stop(sprintf("Unsupported 'RandDist' in '%s'; expected NULL or \"gaussian\"", name))
  }
  if (length(comp) >= 5L && !is.null(comp[[5L]])) {
    stop("'Offset' in jointmodeling() is not supported in jmfit")
  }
  rd <- attr(comp, "RespDist", exact = TRUE)
  if (!is.null(allowed_resp)) {
    if (is.null(rd)) {
      stop(sprintf("Missing 'RespDist' attribute on '%s'; construct submodels with jointmodeling()", name))
    }
    if (!(rd %in% allowed_resp)) {
      if (identical(rd, "AFT") && identical(allowed_resp, "FM")) {
        stop(sprintf("RespDist = \"AFT\" is not supported for Cox-only '%s' in jmfit(); use RespDist = \"FM\" for Cox frailty submodels or mlmfit() for AFT models", name))
      }
      stop(sprintf("Unsupported RespDist '%s' for '%s' in this joint model", rd, name))
    }
  }
  invisible(TRUE)
}

fhl_align_cluster_Z <- function(Z_ref, Z_other, label1 = "model 1", label2 = "model 2") {
  c1 <- colnames(Z_ref)
  c2 <- colnames(Z_other)
  if (is.null(c1) || is.null(c2)) {
    stop(sprintf("Missing cluster column names between %s and %s", label1, label2))
  }
  if (anyDuplicated(c1) || anyDuplicated(c2)) {
    stop(sprintf("Duplicated random-effect cluster column names between %s and %s (random slopes are not supported in jmfit)", label1, label2))
  }
  if (length(c1) != length(c2) || !setequal(c1, c2)) {
    missing_in_2 <- setdiff(c1, c2)
    missing_in_1 <- setdiff(c2, c1)
    stop(sprintf(
      "Random-effect cluster IDs do not match between %s and %s (missing in %s: %d; missing in %s: %d)",
      label1, label2, label2, length(missing_in_2), label1, length(missing_in_1)
    ))
  }
  if (identical(c1, c2)) {
    return(Z_other)
  }
  Z_other[, match(c1, c2), drop = FALSE]
}

# ------------------------------------------------------------------------------
# Joint Modeling Dispatcher (jmfit)
# ------------------------------------------------------------------------------
jmfit <- function(jm, data, jm2 = NULL, data2 = NULL, Maxiter = 200,
                  exact.deriv = getOption("frailtyHL.exact.deriv", FALSE)) {
  Maxiter <- fhl_validate_jm_maxiter(Maxiter)
  exact.deriv <- fhl_validate_exact_deriv(exact.deriv)
  if (is.null(jm2)) {
    if (!is.list(data) || is.data.frame(data) || length(data) < 2L ||
        !is.data.frame(data[[1L]]) || !is.data.frame(data[[2L]])) {
      stop("For jmfit2/jmfit3, 'data' must be a list of two data.frames: list(data_conti, data_surv)")
    }
    kkk <- length(jm)
    if (kkk == 2L) return(jmfit2(jm[[1L]], jm[[2L]], data[[1L]], data[[2L]], Maxiter, exact.deriv = exact.deriv))
    if (kkk == 3L) return(jmfit3(jm[[1L]], jm[[2L]], jm[[3L]], data[[1L]], data[[2L]], Maxiter, exact.deriv = exact.deriv))
    stop("Unsupported number of joint-modeling components in 'jm'")
  }
  if (is.data.frame(data) && is.list(jm2) && length(jm2) >= 3L && inherits(jm2[[3L]], "formula")) {
    if (is.null(data2) || !is.data.frame(data2)) {
      stop("jmfit_FM requires 'data2' as a data.frame corresponding to 'jm2'")
    }
    return(jmfit_FM(jm, jm2, data, data2, Maxiter, exact.deriv = exact.deriv))
  }
  if (is.list(data) && length(data) >= 3L && inherits(data[[3L]], "formula")) {
    if (!is.data.frame(jm2) || is.null(data2) || !is.data.frame(data2)) {
      stop("Legacy jmfit(jm1, jm2, data1, data2) requires data.frame inputs for both survival datasets")
    }
    return(jmfit_FM(jm, data, jm2, data2, Maxiter, exact.deriv = exact.deriv))
  }
  stop("Invalid arguments to jmfit(); supply (list(jm1, jm2[, jm3]), list(data_conti, data_surv)) or (jm1, data1, jm2 = jm2, data2 = data2)")
}

# ------------------------------------------------------------------------------
# Gaussian + Cox Frailty Joint Model Estimator (jmfit2)
# ------------------------------------------------------------------------------
jmfit2 <- function(jm1, jm2, data_conti, data_surv, Maxiter = 200,
                   exact.deriv = getOption("frailtyHL.exact.deriv", FALSE)) {
  Maxiter <- fhl_validate_jm_maxiter(Maxiter)
  exact.deriv <- fhl_validate_exact_deriv(exact.deriv)
  fhl_validate_jm_component(jm1, "jm1", allowed_resp = "gaussian")
  fhl_validate_jm_component(jm2, "jm2", allowed_resp = "FM")
  res1 <- design_hglm(jm1[[3L]], DataMain = data_conti, sparse = TRUE)
  res2 <- design_frailtyHL(jm2[[3L]], data = data_surv, caller_env = environment())

  if (is.null(res1[[3L]]) || length(res1[[7L]]) != 1L || length(res2[[4L]]) != 1L || ncol(res1[[3L]]) != ncol(res2[[4L]][[1L]])) {
    stop("jmfit2 requires matching single random-effect cluster structure between longitudinal and survival models")
  }
  Z2_aligned <- fhl_align_cluster_Z(res1[[3L]], res2[[4L]][[1L]], "jm1", "jm2")

  X1_mat <- as.matrix(res1[[2L]]); storage.mode(X1_mat) <- "double"
  X2_mat <- as.matrix(res2[[2L]]); storage.mode(X2_mat) <- "double"
  if (ncol(X1_mat) + ncol(X2_mat) < 1L) {
    stop("jmfit2 requires at least one fixed-effect covariate (p >= 1)")
  }
  fhl_check_lmm_design_rank(
    X1_mat,
    fn_name = "jmfit2",
    has_icpt = length(res1[[8L]]) > 0L && identical(res1[[8L]][1L], "(Intercept)")
  )
  fhl_check_cox_design_rank(X2_mat, fn_name = "jmfit2")

  c_fit <- .Call(
    "fhl_fit_jm_cox1",
    as.double(res1[[1L]]), X1_mat, res1[[3L]],
    as.double(res2[[3L]]), X2_mat, Z2_aligned,
    as.double(res2[[8L]]), res2[[5L]], as.integer(res2[[6L]]),
    as.double(res2[[9L]]), as.double(res2[[11L]]), as.integer(Maxiter),
    as.integer(isTRUE(exact.deriv)),
    PACKAGE = "frailtynew3"
  )
  beta_h <- c_fit[[1L]]
  se_beh <- c_fit[[2L]]
  v_h0 <- c_fit[[3L]]
  phi_h <- c_fit[[4L]]
  alpha_h <- c_fit[[5L]]
  rho_h <- c_fit[[6L]]
  i <- c_fit[[7L]]
  convergence <- c_fit[[8L]]
  converged_flag <- is.finite(convergence) && (convergence <= 1e-4)
  t_value <- beta_h / se_beh
  p_value <- 2 * pnorm(abs(t_value), lower.tail = FALSE)

  verbose <- fhl_is_verbose()
  if (verbose) {
    print("iterations : ")
    print(i)
    print("convergence : ")
    print(convergence)
    print(if (converged_flag) "converged" else "did not converge")
  }
  if (!converged_flag) {
    warning(sprintf("jmfit did not converge within %d iterations (final error = %s)",
                    as.integer(i), format(convergence, digits = 4)))
  }

  F.Est <- cbind(beta_h, se_beh, t_value, p_value)
  colnames(F.Est) <- c("Estimate", "Std. Error", "t_value", "p_value")
  rownames(F.Est) <- c(res1[[8L]], res2[[15L]])
  D.Est <- cbind(phi_h, alpha_h, rho_h)
  colnames(D.Est) <- c("phi_h", "alpha_h", "gamma_h")
  V.Est <- as.vector(v_h0)
  res <- list(
    F.Est = F.Est, D.Est = D.Est, V.Est = V.Est,
    iter = i, convergence = convergence, converged = converged_flag,
    model = "Joint Model (Longitudinal + Survival)",
    formulas = list(longitudinal = jm1[[3L]], survival = jm2[[3L]]),
    submodel_p = c(longitudinal = ncol(X1_mat), survival = ncol(X2_mat))
  )
  class(res) <- "jmfit"

  if (verbose) {
    print("Estimates for fixed effects")
    print(round(res$F.Est, digits = 5))
    print("Estimates for dispersion parameters")
    print(round(res$D.Est, digits = 5))
  }
  res
}

# ------------------------------------------------------------------------------
# Gaussian + Bivariate Cox Frailty Joint Model Estimator (jmfit3)
# ------------------------------------------------------------------------------
jmfit3 <- function(jm1, jm2, jm3, data_conti, data_surv, Maxiter = 200,
                   exact.deriv = getOption("frailtyHL.exact.deriv", FALSE)) {
  Maxiter <- fhl_validate_jm_maxiter(Maxiter)
  exact.deriv <- fhl_validate_exact_deriv(exact.deriv)
  fhl_validate_jm_component(jm1, "jm1", allowed_resp = "gaussian")
  fhl_validate_jm_component(jm2, "jm2", allowed_resp = "FM")
  fhl_validate_jm_component(jm3, "jm3", allowed_resp = "FM")
  res1 <- design_hglm(jm1[[3L]], DataMain = data_conti, sparse = TRUE)
  res2 <- design_frailtyHL(jm2[[3L]], data = data_surv, caller_env = environment())
  res3 <- design_frailtyHL(jm3[[3L]], data = data_surv, caller_env = environment())

  if (is.null(res1[[3L]]) || length(res1[[7L]]) != 1L || length(res2[[4L]]) != 1L || length(res3[[4L]]) != 1L ||
      ncol(res1[[3L]]) != ncol(res2[[4L]][[1L]]) || ncol(res1[[3L]]) != ncol(res3[[4L]][[1L]])) {
    stop("jmfit3 requires matching single random-effect cluster structure across all three submodels")
  }
  Z2_aligned <- fhl_align_cluster_Z(res1[[3L]], res2[[4L]][[1L]], "jm1", "jm2")
  Z3_aligned <- fhl_align_cluster_Z(res1[[3L]], res3[[4L]][[1L]], "jm1", "jm3")

  X1_mat <- as.matrix(res1[[2L]]); storage.mode(X1_mat) <- "double"
  X2_mat <- as.matrix(res2[[2L]]); storage.mode(X2_mat) <- "double"
  X3_mat <- as.matrix(res3[[2L]]); storage.mode(X3_mat) <- "double"
  if (ncol(X1_mat) + ncol(X2_mat) + ncol(X3_mat) < 1L) {
    stop("jmfit3 requires at least one fixed-effect covariate (p >= 1)")
  }
  fhl_check_lmm_design_rank(
    X1_mat,
    fn_name = "jmfit3",
    has_icpt = length(res1[[8L]]) > 0L && identical(res1[[8L]][1L], "(Intercept)")
  )
  fhl_check_cox_design_rank(X2_mat, fn_name = "jmfit3")
  fhl_check_cox_design_rank(X3_mat, fn_name = "jmfit3")

  c_fit <- .Call(
    "fhl_fit_jm_cox2",
    as.double(res1[[1L]]), X1_mat, res1[[3L]],
    as.double(res2[[3L]]), X2_mat, Z2_aligned,
    as.double(res2[[8L]]), res2[[5L]], as.integer(res2[[6L]]), as.double(res2[[9L]]),
    as.double(res3[[3L]]), X3_mat, Z3_aligned,
    as.double(res3[[8L]]), res3[[5L]], as.integer(res3[[6L]]), as.double(res3[[9L]]),
    as.double(res2[[11L]]), as.integer(Maxiter),
    as.integer(isTRUE(exact.deriv)),
    PACKAGE = "frailtynew3"
  )
  beta_h <- c_fit[[1L]]
  se_beh <- c_fit[[2L]]
  v_h0 <- c_fit[[3L]]
  phi_h <- c_fit[[4L]]
  alpha_h <- c_fit[[5L]]
  rho_h <- c_fit[[6L]]
  rho2_h <- c_fit[[7L]]
  i <- c_fit[[8L]]
  convergence <- c_fit[[9L]]
  converged_flag <- is.finite(convergence) && (convergence <= 1e-4)
  t_value <- beta_h / se_beh
  p_value <- 2 * pnorm(abs(t_value), lower.tail = FALSE)

  verbose <- fhl_is_verbose()
  if (verbose) {
    print("iterations : ")
    print(i)
    print("convergence : ")
    print(convergence)
    print(if (converged_flag) "converged" else "did not converge")
  }
  if (!converged_flag) {
    warning(sprintf("jmfit did not converge within %d iterations (final error = %s)",
                    as.integer(i), format(convergence, digits = 4)))
  }

  rho1_h <- rho_h
  F.Est <- cbind(beta_h, se_beh, t_value, p_value)
  colnames(F.Est) <- c("Estimate", "Std. Error", "t_value", "p_value")
  rownames(F.Est) <- c(res1[[8L]], res2[[15L]], res3[[15L]])
  D.Est <- cbind(phi_h, alpha_h, rho1_h, rho2_h)
  colnames(D.Est) <- c("phi_h", "alpha_h", "gamma1_h", "gamma2_h")
  V.Est <- as.vector(v_h0)
  res <- list(
    F.Est = F.Est, D.Est = D.Est, V.Est = V.Est,
    iter = i, convergence = convergence, converged = converged_flag,
    model = "Joint Model (Longitudinal + Competing-Risks Survival)",
    formulas = list(longitudinal = jm1[[3L]], survival1 = jm2[[3L]], survival2 = jm3[[3L]]),
    submodel_p = c(longitudinal = ncol(X1_mat), survival1 = ncol(X2_mat), survival2 = ncol(X3_mat))
  )
  class(res) <- "jmfit"

  if (verbose) {
    print("Estimates for fixed effects")
    print(round(res$F.Est, digits = 5))
    print("Estimates for dispersion parameters")
    print(round(res$D.Est, digits = 5))
  }
  res
}

# ------------------------------------------------------------------------------
# Bivariate Frailty Model Joint Estimator (jmfit_FM)
# ------------------------------------------------------------------------------
jmfit_FM <- function(jm1, jm2, data_conti, data_surv, Maxiter = 200,
                     exact.deriv = getOption("frailtyHL.exact.deriv", FALSE)) {
  Maxiter <- fhl_validate_jm_maxiter(Maxiter)
  exact.deriv <- fhl_validate_exact_deriv(exact.deriv)
  fhl_validate_jm_component(jm1, "jm1", allowed_resp = "FM")
  fhl_validate_jm_component(jm2, "jm2", allowed_resp = "FM")
  res1 <- design_frailtyHL(jm1[[3L]], data = data_conti, caller_env = environment())
  res2 <- design_frailtyHL(jm2[[3L]], data = data_surv, caller_env = environment())

  if (length(res1[[4L]]) != 1L || length(res2[[4L]]) != 1L ||
      nrow(res1[[2L]]) != nrow(res2[[2L]]) ||
      ncol(res1[[4L]][[1L]]) != ncol(res2[[4L]][[1L]])) {
    stop("jmfit_FM requires matching sample sizes and single random-effect cluster dimensions")
  }
  Z2_aligned <- fhl_align_cluster_Z(res1[[4L]][[1L]], res2[[4L]][[1L]], "jm1", "jm2")

  X1_mat <- as.matrix(res1[[2L]]); storage.mode(X1_mat) <- "double"
  X2_mat <- as.matrix(res2[[2L]]); storage.mode(X2_mat) <- "double"
  if (ncol(X1_mat) + ncol(X2_mat) < 1L) {
    stop("jmfit_FM requires at least one fixed-effect covariate (p >= 1)")
  }
  fhl_check_cox_design_rank(X1_mat, fn_name = "jmfit_FM")
  fhl_check_cox_design_rank(X2_mat, fn_name = "jmfit_FM")

  c_fit <- .Call(
    "fhl_fit_jm_frailty",
    as.double(res1[[3L]]), X1_mat, res1[[4L]][[1L]],
    as.double(res1[[8L]]), res1[[5L]], as.integer(res1[[6L]]), as.double(res1[[9L]]),
    as.double(res2[[3L]]), X2_mat, Z2_aligned,
    as.double(res2[[8L]]), res2[[5L]], as.integer(res2[[6L]]), as.double(res2[[9L]]),
    as.double(res1[[11L]]), as.integer(Maxiter),
    as.integer(isTRUE(exact.deriv)),
    PACKAGE = "frailtynew3"
  )
  beta_h <- c_fit[[1L]]
  se_beh <- c_fit[[2L]]
  v_h0 <- c_fit[[3L]]
  alpha_h <- c_fit[[4L]]
  rho_h <- c_fit[[5L]]
  i <- c_fit[[6L]]
  h0 <- c_fit[[7L]]
  hp <- c_fit[[8L]]
  p.bvh <- c_fit[[9L]]
  cAIC <- c_fit[[10L]]
  rAIC <- c_fit[[11L]]
  convergence <- c_fit[[12L]]
  converged_flag <- is.finite(convergence) && (convergence <= 1e-6)

  t_value <- beta_h / se_beh
  p_value <- 2 * pnorm(abs(t_value), lower.tail = FALSE)

  verbose <- fhl_is_verbose()
  if (verbose) {
    print("iterations : ")
    print(i)
    print("convergence : ")
    print(convergence)
    print(if (converged_flag) "converged" else "did not converge")
  }
  if (!converged_flag) {
    warning(sprintf("jmfit_FM did not converge within %d iterations (final error = %s)",
                    as.integer(i), format(convergence, digits = 4)))
  }

  F.Est <- cbind(beta_h, se_beh, t_value, p_value)
  colnames(F.Est) <- c("Estimate", "Std. Error", "t_value", "p_value")
  rownames(F.Est) <- c(res1[[15L]], res2[[15L]])
  D.Est <- cbind(alpha_h, rho_h)
  colnames(D.Est) <- c("alpha_h", "rho_h")
  V.Est <- as.vector(v_h0)
  h.like <- cbind(h0, hp, p.bvh)
  AIC <- cbind(cAIC, rAIC)

  if (verbose) {
    print("Estimates for fixed effects")
    print(round(F.Est, digits = 5))
    print("Estimates for dispersion parameters")
    print(round(D.Est, digits = 5))
    print("Likelihood")
    print(round(h.like, digits = 5))
    print("AIC")
    print(round(AIC, digits = 5))
  }

  res <- list(
    F.Est = F.Est, D.Est = D.Est, V.Est = V.Est,
    h.like = h.like, aic = AIC,
    iter = i, convergence = convergence, converged = converged_flag,
    model = "Joint Model (Bivariate Survival Frailty)",
    formulas = list(survival1 = jm1[[3L]], survival2 = jm2[[3L]]),
    submodel_p = c(survival1 = ncol(X1_mat), survival2 = ncol(X2_mat))
  )
  class(res) <- "jmfit"
  res
}

# ------------------------------------------------------------------------------
# S3 Print and Summary Methods for jmfit Objects
# ------------------------------------------------------------------------------
fhl_jmfit_split_fe <- function(F.Est, submodel_p) {
  if (is.null(F.Est) || is.null(submodel_p) || sum(submodel_p) != NROW(F.Est)) {
    return(NULL)
  }
  out <- vector("list", length(submodel_p))
  names(out) <- names(submodel_p)
  offset <- 0L
  for (k in seq_along(submodel_p)) {
    pk <- as.integer(submodel_p[k])
    if (pk > 0L) {
      out[[k]] <- F.Est[(offset + 1L):(offset + pk), , drop = FALSE]
    } else {
      out[[k]] <- F.Est[0L, , drop = FALSE]
    }
    offset <- offset + pk
  }
  out
}

fhl_jmfit_submodel_label <- function(nm, idx) {
  switch(
    nm,
    longitudinal = sprintf("Submodel %d (Longitudinal)", idx),
    survival     = sprintf("Submodel %d (Survival)", idx),
    survival1    = sprintf("Submodel %d (Survival 1)", idx),
    survival2    = sprintf("Submodel %d (Survival 2)", idx),
    sprintf("Submodel %d (%s)", idx, nm)
  )
}

print.jmfit <- function(x, digits = 5, ...) {
  title <- if (!is.null(x$model)) x$model else "Joint Model"
  cat(title, "\n", sep = "")
  if (!is.null(x$formulas) && length(x$formulas) > 0L) {
    fnms <- names(x$formulas)
    for (k in seq_along(x$formulas)) {
      lbl <- if (!is.null(fnms)) fhl_jmfit_submodel_label(fnms[k], k) else sprintf("Submodel %d", k)
      cat("  ", lbl, ": ", deparse1(x$formulas[[k]]), "\n", sep = "")
    }
  }
  if (!is.null(x$iter)) {
    st <- if (isTRUE(x$converged)) "converged" else "did not converge"
    conv_txt <- if (!is.null(x$convergence) && is.finite(x$convergence)) {
      paste0(", err = ", format(x$convergence, digits = 4))
    } else {
      ""
    }
    cat("Iterations: ", as.integer(x$iter), " (", st, conv_txt, ")\n", sep = "")
  }
  cat("\nEstimates for fixed effects:\n")
  fe_blocks <- fhl_jmfit_split_fe(x$F.Est, x$submodel_p)
  if (!is.null(fe_blocks)) {
    bnms <- names(fe_blocks)
    for (k in seq_along(fe_blocks)) {
      cat("  ", fhl_jmfit_submodel_label(bnms[k], k), ":\n", sep = "")
      if (NROW(fe_blocks[[k]]) > 0L) {
        print(round(fe_blocks[[k]], digits = digits))
      } else {
        cat("  (no fixed effects)\n")
      }
      if (k < length(fe_blocks)) cat("\n")
    }
  } else if (!is.null(x$F.Est)) {
    print(round(x$F.Est, digits = digits))
  }
  if (!is.null(x$D.Est)) {
    cat("\nEstimates for dispersion parameters:\n")
    print(round(x$D.Est, digits = digits))
  }
  if (!is.null(x$h.like)) {
    cat("\nLikelihood:\n")
    print(round(x$h.like, digits = digits))
  }
  if (!is.null(x$aic)) {
    cat("\nAIC:\n")
    print(round(x$aic, digits = digits))
  }
  if (!is.null(x$V.Est) && length(x$V.Est) > 0L) {
    v_fin <- x$V.Est[is.finite(x$V.Est)]
    if (length(v_fin) > 0L) {
      m_v <- mean(v_fin)
      if (abs(m_v) < 0.5 * 10^(-digits)) m_v <- 0
      sd_v <- if (length(v_fin) > 1L) stats::sd(v_fin) else NA_real_
      cat(sprintf(
        "\nRandom effects (V.Est): %d clusters (mean = %.*f, sd = %.*f)\n",
        length(x$V.Est), digits, m_v, digits, sd_v
      ))
    }
  }
  invisible(x)
}

summary.jmfit <- function(object, ...) {
  v_vec <- object$V.Est
  v_fin <- if (!is.null(v_vec)) v_vec[is.finite(v_vec)] else numeric(0L)
  v_sum <- if (length(v_fin) > 0L) {
    c(
      Min.   = min(v_fin),
      Median = stats::median(v_fin),
      Mean   = mean(v_fin),
      SD     = if (length(v_fin) > 1L) stats::sd(v_fin) else NA_real_,
      Max.   = max(v_fin)
    )
  } else {
    NULL
  }
  ans <- list(
    model       = if (!is.null(object$model)) object$model else "Joint Model",
    formulas    = object$formulas,
    iter        = object$iter,
    convergence = object$convergence,
    converged   = object$converged,
    F.Est       = object$F.Est,
    submodels   = fhl_jmfit_split_fe(object$F.Est, object$submodel_p),
    D.Est       = object$D.Est,
    h.like      = object$h.like,
    aic         = object$aic,
    n_clusters  = length(v_vec),
    v_summary   = v_sum
  )
  class(ans) <- "summary.jmfit"
  ans
}

print.summary.jmfit <- function(x, digits = 5, ...) {
  cat(x$model, "\n", sep = "")
  if (!is.null(x$formulas) && length(x$formulas) > 0L) {
    fnms <- names(x$formulas)
    for (k in seq_along(x$formulas)) {
      lbl <- if (!is.null(fnms)) fhl_jmfit_submodel_label(fnms[k], k) else sprintf("Submodel %d", k)
      cat("  ", lbl, ": ", deparse1(x$formulas[[k]]), "\n", sep = "")
    }
  }
  if (!is.null(x$iter)) {
    st <- if (isTRUE(x$converged)) "converged" else "did not converge"
    conv_txt <- if (!is.null(x$convergence) && is.finite(x$convergence)) {
      paste0(", err = ", format(x$convergence, digits = 4))
    } else {
      ""
    }
    cat("Iterations: ", as.integer(x$iter), " (", st, conv_txt, ")\n", sep = "")
  }
  cat("\nEstimates for fixed effects:\n")
  if (!is.null(x$submodels) && length(x$submodels) > 0L) {
    bnms <- names(x$submodels)
    for (k in seq_along(x$submodels)) {
      cat("  ", fhl_jmfit_submodel_label(bnms[k], k), ":\n", sep = "")
      if (NROW(x$submodels[[k]]) > 0L) {
        print(round(x$submodels[[k]], digits = digits))
      } else {
        cat("  (no fixed effects)\n")
      }
      if (k < length(x$submodels)) cat("\n")
    }
  } else if (!is.null(x$F.Est)) {
    print(round(x$F.Est, digits = digits))
  }
  if (!is.null(x$D.Est)) {
    cat("\nEstimates for dispersion parameters:\n")
    print(round(x$D.Est, digits = digits))
  }
  if (!is.null(x$h.like)) {
    cat("\nLikelihood:\n")
    print(round(x$h.like, digits = digits))
  }
  if (!is.null(x$aic)) {
    cat("\nAIC:\n")
    print(round(x$aic, digits = digits))
  }
  if (!is.null(x$v_summary)) {
    cat(sprintf("\nRandom effects (V.Est, %d clusters):\n", as.integer(x$n_clusters)))
    print(round(x$v_summary, digits = digits))
  }
  invisible(x)
}
