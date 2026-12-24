# ==============================================================================
# Multilevel AFT Frailty Models (mlmfit Dispatcher, mlmfit1, mlmfit2)
# ==============================================================================
fhl_validate_mlm_jm <- function(jm1) {
  if (missing(jm1) || !is.list(jm1) || length(jm1) < 3L || !inherits(jm1[[3L]], "formula")) {
    stop("'jm1' must be a jointmodeling() specification containing a model formula")
  }
  if (!is.null(jm1[[1L]]) && !identical(jm1[[1L]], "mean")) {
    stop("Log-Normal AFT mlmfit requires jointmodeling Model = 'mean'")
  }
  if (!is.null(jm1[[2L]]) && !identical(jm1[[2L]], "log")) {
    stop("Log-Normal AFT mlmfit requires Link = 'log'")
  }
  rd <- attr(jm1, "RespDist", exact = TRUE)
  if (!is.null(rd) && !identical(rd, "AFT")) {
    stop(sprintf("Log-Normal AFT mlmfit requires RespDist = 'AFT' (got '%s')", as.character(rd)[1L]))
  }
  if (length(jm1) >= 4L && !is.null(jm1[[4L]]) && !identical(jm1[[4L]], "gaussian")) {
    stop("Log-Normal AFT mlmfit supports only gaussian random effects (RandDist = 'gaussian')")
  }
  if (length(jm1) >= 5L && !is.null(jm1[[5L]])) {
    stop("'Offset' in jointmodeling() is not supported in mlmfit")
  }
  invisible(TRUE)
}

fhl_validate_mlm_orders <- function(Maxiter, mord, dord) {
  if (!is.numeric(Maxiter) || length(Maxiter) != 1L || is.na(Maxiter) || !is.finite(Maxiter) ||
      Maxiter < 1 || Maxiter > .Machine$integer.max || Maxiter != floor(Maxiter)) {
    stop("'Maxiter' must be a finite integer >= 1 and <= .Machine$integer.max")
  }
  if (!is.numeric(mord) || length(mord) != 1L || is.na(mord) || !(mord %in% c(0, 1))) {
    stop("Only mord = 0 (HL(0,1)) and mord = 1 (HL(1,1)) are supported in mlmfit")
  }
  if (!is.numeric(dord) || length(dord) != 1L || is.na(dord) || dord != 1) {
    stop("Only dord = 1 is supported in mlmfit")
  }
  invisible(TRUE)
}

mlmfit <- function(jm1, data, weights, subset, na.action, Maxiter = 200, mord = 0, dord = 1) {
  Call <- match.call()
  indx <- match(c("data", "weights", "subset", "na.action"),
    names(Call),
    nomatch = 0L
  )
  fhl_validate_mlm_jm(jm1)
  if (indx[1L] == 0L || missing(data))
    stop("A 'data' argument is required in mlmfit")
  if (!missing(weights) && !is.null(Call$weights))
    stop("'weights' argument is not supported in mlmfit")
  if (!missing(subset) && !is.null(Call$subset))
    stop("'subset' argument is not supported in mlmfit")
  if (!missing(na.action) && !is.null(Call$na.action))
    stop("'na.action' argument is not supported in mlmfit")
  fhl_validate_mlm_orders(Maxiter, mord, dord)
  mord <- as.integer(mord)
  dord <- as.integer(dord)
  Maxiter <- as.integer(Maxiter)
  bars <- expandSlash(findbars(jm1[[3L]][[3L]]))
  kkk <- length(bars)
  data_surv <- data
  prep <- fhl_mlm_prepare(jm1[[3L]], data_surv, bars, allow_all_censored = (mord == 1L))
  if (kkk == 1L) {
    return(mlmfit1(jm1 = jm1, data_surv = data_surv, Maxiter = Maxiter, bars = bars, prep = prep, mord = mord, dord = dord))
  }
  if (kkk == 2L) {
    return(mlmfit2(jm1 = jm1, data_surv = data_surv, Maxiter = Maxiter, bars = bars, prep = prep, mord = mord, dord = dord))
  }
  stop("mlmfit supports 1 or 2 random effects")
}

# Validate that AFT response is right-censored Surv(time, status) only
fhl_validate_mlm_response <- function(Y) {
  nc_y <- ncol(Y)
  stype <- attr(Y, "type")
  if (isTRUE(nc_y == 3L) || identical(stype, "counting")) {
    stop("Left-truncated/counting-process Surv(entry, exit, status) data are not supported in mlmfit (right censoring only)")
  }
  if (is.null(nc_y) || nc_y != 2L || (!is.null(stype) && !identical(stype, "right"))) {
    stop("mlmfit only supports right-censored Surv(time, status) responses")
  }
  invisible(TRUE)
}

# Reject NaN or Inf values across model-frame columns before na.action omits NaNs (NA still uses na.action)
fhl_validate_mf_nonfinite <- function(frame_form, data, special = c("strata", "cluster")) {
  mf_terms <- if (!missing(data) && !is.null(data)) terms(frame_form, special, data = data) else terms(frame_form, special)
  mf_pass <- model.frame(mf_terms, data = data, na.action = stats::na.pass)
  for (nm in names(mf_pass)) {
    col <- mf_pass[[nm]]
    if (is.numeric(col) && (any(is.nan(col)) || any(is.infinite(col)))) {
      stop("Non-finite values (NaN/Inf) are not allowed in mlmfit inputs")
    }
  }
  invisible(TRUE)
}

# Unified single-pass model-frame & random-effect preparation for 1-RE / 2-RE AFT models
fhl_mlm_prepare <- function(formula, data, bars, allow_all_censored = FALSE) {
  special <- c("strata", "cluster")
  fhl_check_no_special_calls(formula, specials = special, fn_name = "mlmfit()")
  frame_form <- subbars(formula)
  fixed_form <- nobars(formula)
  if (!inherits(fixed_form, "formula")) {
    fixed_form <- stats::as.formula(substitute(foo ~ 1, list(foo = fixed_form)), env = environment(formula))
  }
  environment(fixed_form) <- environment(frame_form) <- environment(formula)
  fhl_validate_mf_nonfinite(frame_form, data, special = special)
  mf_terms <- if (!missing(data) && !is.null(data)) terms(frame_form, special, data = data) else terms(frame_form, special)
  mf <- model.frame(mf_terms, data = data, drop.unused.levels = TRUE)
  if (length(model.offset(mf)) > 0L) {
    stop("'offset()' terms are not supported in mlmfit")
  }
  if (length(model.weights(mf)) > 0L) {
    stop("'weights' are not supported in mlmfit")
  }
  Y <- model.response(mf, "any")
  fhl_validate_mlm_response(Y)
  nrand <- length(bars)
  if (!(nrand %in% c(1L, 2L))) {
    stop("mlmfit supports 1 or 2 random effects")
  }
  y_time <- as.double(Y[, 1L])
  delta_vec <- as.double(Y[, 2L])
  mt_fix <- if ("." %in% all.vars(fixed_form)) {
    re_vars <- setdiff(fhl_re_group_vars(formula), all.vars(fixed_form))
    src_df <- if (!missing(data) && !is.null(data)) data else mf
    drop_nm <- intersect(names(src_df), re_vars)
    src_rhs <- if (length(drop_nm) > 0L) src_df[, setdiff(names(src_df), drop_nm), drop = FALSE] else src_df
    terms(fixed_form, special, data = src_rhs)
  } else if (!missing(data) && !is.null(data)) {
    terms(fixed_form, special, data = data)
  } else {
    terms(fixed_form, special, data = mf)
  }
  sp_fix <- attr(mt_fix, "specials")
  if (!is.null(sp_fix$cluster) || !is.null(sp_fix$strata)) {
    stop("'cluster()' and 'strata()' terms are not supported in the fixed part of mlmfit")
  }
  x_mat <- if (!is.empty.model(mt_fix)) model.matrix(mt_fix, mf) else matrix(0.0, nrow(mf), 0L)
  if (ncol(x_mat) < 1L) {
    stop("mlmfit requires at least one fixed-effect predictor or intercept (pp >= 1)")
  }
  x_names <- colnames(x_mat)
  has_icpt <- isTRUE(attr(mt_fix, "intercept") == 1L) ||
    (!is.null(x_names) && length(x_names) >= 1L && identical(x_names[1L], "(Intercept)"))
  dimnames(x_mat) <- NULL
  storage.mode(x_mat) <- "double"
  if (allow_all_censored) {
    if (length(y_time) < 1L || any(!is.finite(y_time)) || any(y_time <= 0))
      stop("Survival times must be strictly positive and finite in mlmfit")
    if (any(!is.finite(delta_vec)) || any(!(delta_vec %in% c(0, 1))))
      stop("Event indicator must be binary (0 or 1) in mlmfit")
    if (any(!is.finite(x_mat)))
      stop("Non-finite values are not allowed in fixed-effect design matrix in mlmfit")
  } else {
    fhl_validate_surv_data(y_time, delta_vec, x_mat, fn_name = "mlmfit", require_pos_time = TRUE)
  }

  is_intercept_only <- TRUE
  for (b in bars) {
    if (!is.numeric(b[[2L]]) || length(b[[2L]]) != 1L || b[[2L]] != 1) {
      is_intercept_only <- FALSE
      break
    }
  }

  if (is_intercept_only) {
    group_list <- vector("list", nrand)
    qq_vec <- integer(nrand)
    form_env <- environment(formula)
    for (k in seq_len(nrand)) {
      fac <- fhl_eval_group_factor(bars[[k]][[3L]], mf, form_env)
      group_list[[k]] <- as.integer(fac)
      qq_vec[k] <- nlevels(fac)
    }
    if (any(qq_vec < 2L)) {
      stop("Random-effect grouping factor must have at least 2 levels")
    }
    return(list(
      y = log(as.double(y_time)),
      x_mat = x_mat,
      x_names = x_names,
      has_icpt = has_icpt,
      delta = delta_vec,
      intercept_only = TRUE,
      re_list = group_list,
      qq_vec = qq_vec
    ))
  }

  FL <- HGLMFactorList(formula, list(mf = mf), 0L, 0L, sparse = TRUE)
  z_list <- vector("list", nrand)
  qq_vec <- integer(nrand)
  for (k in seq_len(nrand)) {
    zi_mat <- FL$Design[[k]]
    if (nrow(zi_mat) != nrow(mf)) {
      stop("Random-effect design matrix row count does not match number of observations")
    }
    if (inherits(zi_mat, "dgCMatrix")) {
      if (any(!is.finite(zi_mat@x))) {
        stop("Non-finite values (NA/NaN/Inf) are not allowed in random-effect design matrix in mlmfit")
      }
    } else {
      zi_mat <- as.matrix(zi_mat)
      if (any(!is.finite(zi_mat))) {
        stop("Non-finite values (NA/NaN/Inf) are not allowed in random-effect design matrix in mlmfit")
      }
      storage.mode(zi_mat) <- "double"
    }
    z_list[[k]] <- zi_mat
    qq_vec[k] <- ncol(zi_mat)
  }
  if (any(qq_vec < 2L)) {
    stop("Random-effect grouping factor must have at least 2 levels")
  }
  list(
    y = log(as.double(y_time)),
    x_mat = x_mat,
    x_names = x_names,
    has_icpt = has_icpt,
    delta = delta_vec,
    intercept_only = FALSE,
    re_list = z_list,
    qq_vec = qq_vec
  )
}

fhl_format_aft_result <- function(beta_h, se_beh, v_h, d_est, d_names, i, convergence,
                                  formula = NULL, x_names = NULL) {
  verbose <- fhl_is_verbose()
  t_value <- beta_h / se_beh
  p_value <- 2 * pnorm(abs(t_value), lower.tail = FALSE)
  converged_flag <- is.finite(convergence) && (convergence <= 1e-6)

  if (verbose) {
    print("iterations : ")
    print(i)
    print("convergence : ")
    print(convergence)
    print(if (converged_flag) "converged" else "did not converge")
  }
  if (!converged_flag) {
    warning(sprintf("mlmfit did not converge within %d iterations (final error = %s)",
                    as.integer(i), format(convergence, digits = 4)))
  }

  F.Est <- cbind(beta_h = beta_h, se_beh = se_beh, t_value = t_value, p_value = p_value)
  colnames(F.Est) <- c("Estimate", "Std. Error", "t_value", "p_value")
  if (!is.null(x_names) && length(x_names) == nrow(F.Est)) {
    rownames(F.Est) <- x_names
  }
  D.Est <- d_est
  colnames(D.Est) <- d_names
  V.Est <- as.vector(v_h)
  ress1 <- list(
    F.Est = F.Est,
    D.Est = D.Est,
    V.Est = V.Est,
    Method = "HL(0,1)",
    mord = 0L,
    dord = 1L,
    formula = formula,
    iter = i,
    convergence = convergence,
    converged = converged_flag
  )
  class(ress1) <- "mlmfit"

  if (verbose) {
    print("Estimates for fixed effects")
    print(round(ress1$F.Est, digits = 5))
    print("Estimates for dispersion parameters")
    print(round(ress1$D.Est, digits = 5))
  }
  ress1
}

fhl_mlm_check_rank <- function(prep, fn_name = "mlmfit") {
  tryCatch(
    fhl_check_lmm_design_rank(prep$x_mat, fn_name = fn_name, has_icpt = prep$has_icpt),
    error = function(e) {
      msg <- conditionMessage(e)
      if (grepl("rank deficient", msg, fixed = TRUE)) {
        stop("Fixed-effect design matrix X is rank-deficient.", call. = FALSE)
      }
      stop(e)
    }
  )
}

fhl_mlmfit_hl11_dispatch <- function(prep, nrand, Maxiter, formula = NULL) {
  pp <- ncol(prep$x_mat)
  qq <- sum(prep$qq_vec)
  d_names <- if (nrand == 1L) c("alpha_h", "phi_h") else c("alpha1_h", "alpha2_h", "phi_h")
  x_names <- prep$x_names

  make_fail <- function(reason) {
    warning(reason)
    se_na <- rep(NA_real_, pp)
    F.Est <- cbind(beta_h = se_na, se_beh = se_na, t_value = se_na, p_value = se_na)
    colnames(F.Est) <- c("Estimate", "Std. Error", "t_value", "p_value")
    if (!is.null(x_names) && length(x_names) == nrow(F.Est)) rownames(F.Est) <- x_names
    D.Est <- if (nrand == 1L) cbind(alpha_h = NA_real_, phi_h = NA_real_) else cbind(alpha1_h = NA_real_, alpha2_h = NA_real_, phi_h = NA_real_)
    out <- list(
      F.Est = F.Est, D.Est = D.Est, V.Est = rep(NA_real_, qq),
      Method = "HL(1,1)", mord = 1L, dord = 1L, formula = formula,
      iter = 0L, convergence = NA_real_, converged = FALSE, status = "NOT_CONVERGED"
    )
    class(out) <- "mlmfit"
    out
  }

  if (sum(prep$delta) == 0) {
    return(make_fail("All observations are right-censored (sum(delta) == 0); location is unidentifiable."))
  }
  rank_err <- tryCatch({
    fhl_mlm_check_rank(prep, fn_name = "mlmfit")
    NULL
  }, error = function(e) conditionMessage(e))
  if (!is.null(rank_err)) {
    if (grepl("rank-deficient", rank_err, fixed = TRUE)) {
      return(make_fail("Fixed-effect design matrix X is rank-deficient."))
    }
    stop(rank_err, call. = FALSE)
  }
  if (sum(prep$delta) <= pp) {
    warning(sprintf("Very few uncensored events (%d <= p = %d); estimates may hit parameter boundary or fail.",
                    as.integer(sum(prep$delta)), pp))
  }

  if (nrand == 1L) {
    qq1 <- prep$qq_vec[1L]
    c_fit <- .Call(
      "fhl_fit_aft_1re",
      prep$y, prep$x_mat, prep$re_list[[1L]], as.integer(qq1), prep$delta,
      numeric(pp), numeric(qq1), c(as.integer(Maxiter), 1L),
      PACKAGE = "frailtynew3"
    )
  } else {
    qq1 <- prep$qq_vec[1L]
    qq2 <- prep$qq_vec[2L]
    c_fit <- .Call(
      "fhl_fit_aft_2re",
      prep$y, prep$x_mat,
      prep$re_list[[1L]], as.integer(qq1),
      prep$re_list[[2L]], as.integer(qq2),
      prep$delta, numeric(pp), numeric(qq1 + qq2), c(as.integer(Maxiter), 1L),
      PACKAGE = "frailtynew3"
    )
  }

  beta_h <- as.numeric(c_fit[[1L]])
  se_beh <- as.numeric(c_fit[[2L]])
  v_h <- as.vector(c_fit[[3L]])
  alpha_vec <- as.numeric(c_fit[[4L]])
  phi_h <- as.numeric(c_fit[[5L]])
  iter_done <- as.integer(c_fit[[6L]])
  conv_val <- as.numeric(c_fit[[7L]])
  conv_flag <- isTRUE(c_fit[[8L]])
  status_str <- as.character(c_fit[[9L]])
  reason_str <- as.character(c_fit[[10L]])

  if (!conv_flag) {
    warning(sprintf("HL(1,1) did not converge: %s (iter = %d, convergence = %s)",
                    reason_str, iter_done, format(conv_val, digits = 4)))
    t_value <- rep(NA_real_, pp)
    p_value <- rep(NA_real_, pp)
  } else {
    t_value <- beta_h / se_beh
    p_value <- 2 * pnorm(abs(t_value), lower.tail = FALSE)
  }

  F.Est <- cbind(beta_h = beta_h, se_beh = se_beh, t_value = t_value, p_value = p_value)
  colnames(F.Est) <- c("Estimate", "Std. Error", "t_value", "p_value")
  if (!is.null(x_names) && length(x_names) == nrow(F.Est)) rownames(F.Est) <- x_names
  D.Est <- if (nrand == 1L) {
    cbind(alpha_h = alpha_vec[1L], phi_h = phi_h)
  } else {
    cbind(alpha1_h = alpha_vec[1L], alpha2_h = alpha_vec[2L], phi_h = phi_h)
  }

  if (fhl_is_verbose()) {
    print("Method : HL(1,1)")
    print("iterations : ")
    print(iter_done)
    print("convergence : ")
    print(conv_val)
    print(paste("status :", status_str))
    print("Estimates for fixed effects")
    print(round(F.Est, digits = 5))
    print("Estimates for dispersion parameters")
    print(round(D.Est, digits = 5))
  }

  out <- list(
    F.Est = F.Est, D.Est = D.Est, V.Est = v_h,
    Method = "HL(1,1)", mord = 1L, dord = 1L, formula = formula,
    iter = iter_done, convergence = conv_val,
    converged = conv_flag, status = status_str
  )
  class(out) <- "mlmfit"
  out
}

# ------------------------------------------------------------------------------
# Single-RE AFT Frailty Solver (mlmfit1)
# ------------------------------------------------------------------------------
mlmfit1 <- function(jm1, data_surv, Maxiter = 200, bars = NULL, prep = NULL, mord = 0, dord = 1) {
  fhl_validate_mlm_jm(jm1)
  fhl_validate_mlm_orders(Maxiter, mord, dord)
  mord <- as.integer(mord)
  if (is.null(bars)) bars <- expandSlash(findbars(jm1[[3L]][[3L]]))
  if (is.null(prep)) prep <- fhl_mlm_prepare(jm1[[3L]], data_surv, bars, allow_all_censored = (mord == 1L))
  if (mord == 1L) {
    return(fhl_mlmfit_hl11_dispatch(prep, nrand = 1L, Maxiter = as.integer(Maxiter), formula = jm1[[3L]]))
  }
  pp <- ncol(prep$x_mat)
  fhl_mlm_check_rank(prep, fn_name = "mlmfit1")
  qq <- prep$qq_vec[1L]
  c_fit <- .Call(
    "fhl_fit_aft_1re",
    prep$y, prep$x_mat, prep$re_list[[1L]], as.integer(qq), prep$delta,
    numeric(pp), numeric(qq), as.integer(Maxiter),
    PACKAGE = "frailtynew3"
  )
  fhl_format_aft_result(
    beta_h = c_fit[[1L]],
    se_beh = c_fit[[2L]],
    v_h = c_fit[[3L]],
    d_est = cbind(alpha_h = c_fit[[4L]], phi_h = c_fit[[5L]]),
    d_names = c("alpha_h", "phi_h"),
    i = c_fit[[6L]],
    convergence = c_fit[[7L]],
    formula = jm1[[3L]],
    x_names = prep$x_names
  )
}

# ------------------------------------------------------------------------------
# Two-RE AFT Frailty Solver (mlmfit2)
# ------------------------------------------------------------------------------
mlmfit2 <- function(jm1, data_surv, Maxiter = 200, bars = NULL, prep = NULL, mord = 0, dord = 1) {
  fhl_validate_mlm_jm(jm1)
  fhl_validate_mlm_orders(Maxiter, mord, dord)
  mord <- as.integer(mord)
  if (is.null(bars)) bars <- expandSlash(findbars(jm1[[3L]][[3L]]))
  if (is.null(prep)) prep <- fhl_mlm_prepare(jm1[[3L]], data_surv, bars, allow_all_censored = (mord == 1L))
  if (mord == 1L) {
    return(fhl_mlmfit_hl11_dispatch(prep, nrand = 2L, Maxiter = as.integer(Maxiter), formula = jm1[[3L]]))
  }
  pp <- ncol(prep$x_mat)
  fhl_mlm_check_rank(prep, fn_name = "mlmfit2")
  qq1 <- prep$qq_vec[1L]
  qq2 <- prep$qq_vec[2L]
  c_fit <- .Call(
    "fhl_fit_aft_2re",
    prep$y, prep$x_mat,
    prep$re_list[[1L]], as.integer(qq1),
    prep$re_list[[2L]], as.integer(qq2),
    prep$delta, numeric(pp), numeric(qq1 + qq2), as.integer(Maxiter),
    PACKAGE = "frailtynew3"
  )
  fhl_format_aft_result(
    beta_h = c_fit[[1L]],
    se_beh = c_fit[[2L]],
    v_h = c_fit[[3L]],
    d_est = cbind(alpha1_h = c_fit[[4L]], alpha2_h = c_fit[[5L]], phi_h = c_fit[[6L]]),
    d_names = c("alpha1_h", "alpha2_h", "phi_h"),
    i = c_fit[[7L]],
    convergence = c_fit[[8L]],
    formula = jm1[[3L]],
    x_names = prep$x_names
  )
}

# ------------------------------------------------------------------------------
# S3 Print and Summary Methods for mlmfit Objects
# ------------------------------------------------------------------------------
print.mlmfit <- function(x, digits = 5, ...) {
  cat("Accelerated Failure Time (AFT) Random-Effects Model\n")
  if (!is.null(x$formula)) {
    cat("Formula: ", deparse1(x$formula), "\n", sep = "")
  }
  if (!is.null(x$Method)) cat("Method : ", x$Method, "\n", sep = "")
  if (!is.null(x$iter)) {
    st <- if (!is.null(x$status)) x$status else if (isTRUE(x$converged)) "converged" else "did not converge"
    conv_txt <- if (!is.null(x$convergence) && is.finite(x$convergence)) {
      paste0(", err = ", format(x$convergence, digits = 4))
    } else {
      ""
    }
    cat("Iterations: ", as.integer(x$iter), " (", st, conv_txt, ")\n", sep = "")
  }
  if (!is.null(x$F.Est)) {
    cat("\nEstimates for fixed effects:\n")
    print(round(x$F.Est, digits = digits))
  }
  if (!is.null(x$D.Est)) {
    cat("\nEstimates for dispersion parameters:\n")
    print(round(x$D.Est, digits = digits))
  }
  if (!is.null(x$V.Est) && length(x$V.Est) > 0L) {
    v_fin <- x$V.Est[is.finite(x$V.Est)]
    if (length(v_fin) > 0L) {
      m_v <- mean(v_fin)
      if (abs(m_v) < 0.5 * 10^(-digits)) m_v <- 0
      sd_v <- if (length(v_fin) > 1L) stats::sd(v_fin) else NA_real_
      cat(sprintf(
        "\nRandom effects (V.Est): %d levels (mean = %.*f, sd = %.*f)\n",
        length(x$V.Est), digits, m_v, digits, sd_v
      ))
    }
  }
  invisible(x)
}

summary.mlmfit <- function(object, ...) {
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
    formula     = object$formula,
    Method      = object$Method,
    status      = object$status,
    iter        = object$iter,
    convergence = object$convergence,
    converged   = object$converged,
    F.Est       = object$F.Est,
    D.Est       = object$D.Est,
    n_levels    = length(v_vec),
    v_summary   = v_sum
  )
  class(ans) <- "summary.mlmfit"
  ans
}

print.summary.mlmfit <- function(x, digits = 5, ...) {
  cat("Accelerated Failure Time (AFT) Random-Effects Model\n")
  if (!is.null(x$formula)) {
    cat("Formula: ", deparse1(x$formula), "\n", sep = "")
  }
  if (!is.null(x$Method)) cat("Method : ", x$Method, "\n", sep = "")
  if (!is.null(x$iter)) {
    st <- if (!is.null(x$status)) x$status else if (isTRUE(x$converged)) "converged" else "did not converge"
    conv_txt <- if (!is.null(x$convergence) && is.finite(x$convergence)) {
      paste0(", err = ", format(x$convergence, digits = 4))
    } else {
      ""
    }
    cat("Iterations: ", as.integer(x$iter), " (", st, conv_txt, ")\n", sep = "")
  }
  if (!is.null(x$F.Est)) {
    cat("\nEstimates for fixed effects:\n")
    print(round(x$F.Est, digits = digits))
  }
  if (!is.null(x$D.Est)) {
    cat("\nEstimates for dispersion parameters:\n")
    print(round(x$D.Est, digits = digits))
  }
  if (!is.null(x$v_summary)) {
    cat(sprintf("\nRandom effects (V.Est, %d levels):\n", as.integer(x$n_levels)))
    print(round(x$v_summary, digits = digits))
  }
  invisible(x)
}
