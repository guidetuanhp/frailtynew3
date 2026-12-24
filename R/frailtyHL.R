# ==============================================================================
# Public Cox Frailty API, Data Preparation, Formatter & Lifecycle
# ==============================================================================

fhl_is_verbose <- function() {
  isTRUE(getOption("frailtyHL.verbose", FALSE))
}

frailtyHL <- function(
  formula, data, weights, subset, na.action, RandDist = "Normal",
  mord = 0, dord = 1, Maxiter = 200, convergence = 10^-6, varfixed = FALSE,
  varinit = c(0.163), varnonneg = FALSE,
  exact.deriv = getOption("frailtyHL.exact.deriv", FALSE)
) {
  fhl_validate_frailtyhl_args(
    formula, RandDist, mord, dord, Maxiter, convergence,
    varfixed, varinit, varnonneg, exact.deriv
  )
  caller_env <- parent.frame()
  mc <- match.call()
  prep <- fhl_prepare_cox_data(
    mc = mc,
    formula = formula,
    caller_env = caller_env,
    varinit = varinit
  )
  if (RandDist == "Gamma") {
    non_binary <- !all(vapply(prep$z, fhl_is_binary_z, logical(1L)))
    if (non_binary) {
      if (dord == 2L || dord == 0L) {
        stop(
          "Gamma frailty with dord = ", dord,
          " requires binary cluster-indicator random-effect matrices Z in {0, 1} ",
          "(simplified F(h) and dord = 0 assume conjugate cluster indicators); ",
          "use RandDist = \"Normal\" or dord = 1 for continuous/random-slope Z"
        )
      } else if (dord == 1L) {
        warning(
          "Non-binary/continuous random-effect design Z used with RandDist = \"Gamma\" and dord = 1; ",
          "standard Gamma-Poisson conjugacy assumes binary cluster indicators Z in {0, 1}"
        )
      }
    }
  }
  if (RandDist == "Normal" && dord == 2L) {
    non_binary <- !all(vapply(prep$z, fhl_is_binary_z, logical(1L)))
    if (non_binary) {
      warning(
        "Non-binary/continuous random-effect design Z used with RandDist = \"Normal\" and dord = 2; ",
        "the simplified unprofiled F(h) correction assumes binary cluster indicators Z in {0, 1}; ",
        "use dord = 1 (HL(0,1) or HL(1,1)) for continuous random slopes"
      )
    }
  }
  if (RandDist == "AR1" && dord == 2L) {
    warning(
      "RandDist = \"AR1\" with dord = 2 uses the unprofiled second-order Laplace correction F_AR1(h) ",
      "(Ha, Jeong & Lee 2017 Ch. 5 defines dord = 2 only for Gamma frailty); dord = 1 is recommended"
    )
  }
  if (isTRUE(varfixed) && length(varinit) < length(prep$alpha_h)) {
    warning(sprintf(
      "varfixed = TRUE received %d varinit value(s) for %d random-effect components; remaining components are fixed at default 0.1 (%s)",
      length(varinit), length(prep$alpha_h),
      paste(format(prep$alpha_h, trim = TRUE), collapse = ", ")
    ))
  }
  if (isTRUE(varfixed) && any(prep$alpha_h > 0 & prep$alpha_h < 1e-30)) {
    warning(sprintf(
      "Positive varinit < 1e-30 under RandDist = \"%s\" with varfixed = TRUE is floored to 1e-30 (use varinit = 0 for the exact Cox-limit model)",
      RandDist
    ))
  }
  fit_c <- switch(RandDist,
    Gamma  = fhl_run_cox_gamma(prep, mord, dord, varfixed, varnonneg, Maxiter, convergence, exact_deriv = exact.deriv),
    Normal = fhl_run_cox_normal(prep, mord, dord, varfixed, varnonneg, Maxiter, convergence),
    AR1    = fhl_run_cox_ar1(prep, mord, dord, varfixed, varnonneg, Maxiter, convergence)
  )
  fhl_format_cox_result(
    fit_c = fit_c,
    prep = prep,
    formula = formula,
    RandDist = RandDist,
    mord = mord,
    dord = dord,
    varfixed = varfixed,
    varinit = varinit,
    convergence = convergence
  )
}

summary.frailtyHL <- function(object, conf.int = 0.95, ...) {
  if (!is.numeric(conf.int) || length(conf.int) != 1L || !is.finite(conf.int) ||
      conf.int <= 0 || conf.int >= 1) {
    stop("'conf.int' must be a single finite number strictly between 0 and 1")
  }
  ans <- list()
  ans$Model <- if (identical(object$Model, "Cox model")) {
    "Results from the Cox model"
  } else if (identical(object$Model, "gamma frailty model")) {
    "Results from the gamma frailty model"
  } else if (identical(object$Model, "log-normal frailty model")) {
    "Results from the log-normal frailty model"
  } else if (identical(object$Model, "log-normal frailty model with AR(1)")) {
    "Results from the log-normal frailty model with AR(1)"
  } else if (is.character(object$Model) && length(object$Model) == 1L && nzchar(object$Model)) {
    paste("Results from the", object$Model)
  } else {
    "Results from the frailtyHL model"
  }
  ans$formula <- object$formula
  if (!is.null(object$Method)) {
    ans$method <- paste0("Method : ", object$Method)
  }
  ans$FixCoef <- object$FixCoef
  z_crit <- qnorm((1 + conf.int) / 2)
  ci_lbl <- sub("^0\\.", ".", format(round(conf.int, 6), nsmall = 2L, trim = TRUE, scientific = FALSE))
  ci_cols <- paste0(c("lower ", "upper "), ci_lbl)
  if (!is.null(object$FixCoef) && NROW(object$FixCoef) > 0L) {
    b_hat <- as.numeric(object$FixCoef[, "Estimate"])
    se_b <- as.numeric(object$FixCoef[, "Std. Error"])
    hr_tbl <- cbind(
      exp(b_hat),
      exp(-b_hat),
      exp(b_hat - z_crit * se_b),
      exp(b_hat + z_crit * se_b)
    )
    colnames(hr_tbl) <- c("exp(coef)", "exp(-coef)", ci_cols)
    rownames(hr_tbl) <- rownames(object$FixCoef)
    ans$conf.int <- hr_tbl
  }
  ans$RandCoef <- object$RandCoef
  if (identical(object$Model, "log-normal frailty model with AR(1)") && !is.null(object$rho)) {
    ans$rho <- object$rho
  }
  if (!is.null(object$nstrata) && object$nstrata > 1L) {
    ans$nstrata <- object$nstrata
    ans$strata_levels <- object$strata_levels
  }
  ans$likelihood <- object$likelihood
  ans$iter <- object$iter
  ans$convergence <- object$convergence
  ans$aic <- object$aic
  if (!identical(object$Model, "Cox model") && !is.null(object$v_h) && length(object$v_h) > 0L) {
    v_hat <- as.numeric(object$v_h)
    q_tot <- length(v_hat)
    p_fix <- if (!is.null(object$p)) {
      as.integer(object$p)
    } else if (!is.null(object$FixCoef)) {
      NROW(object$FixCoef)
    } else {
      0L
    }
    se_v <- rep(NA_real_, q_tot)
    if (!is.null(object$Hinv) && is.matrix(object$Hinv) && nrow(object$Hinv) >= p_fix + q_tot) {
      dv <- diag(object$Hinv)[seq.int(p_fix + 1L, p_fix + q_tot)]
      se_v <- ifelse(is.finite(dv) & dv >= 0, sqrt(dv), NA_real_)
    }
    frailty_tbl <- cbind(
      exp(v_hat),
      exp(-v_hat),
      exp(v_hat - z_crit * se_v),
      exp(v_hat + z_crit * se_v)
    )
    colnames(frailty_tbl) <- c("exp(v)", "exp(-v)", ci_cols)
    v_rn <- if (is.matrix(object$v_h)) rownames(object$v_h) else names(object$v_h)
    rownames(frailty_tbl) <- if (!is.null(v_rn) && length(v_rn) == q_tot) {
      v_rn
    } else {
      as.character(seq_len(q_tot))
    }
    ans$frailty <- frailty_tbl
  }
  class(ans) <- "summary.frailtyHL"
  ans
}

print.frailtyHL <- function(x, ...) {
  if (!is.null(x$Model)) cat(x$Model, "\n", sep = "")
  if (!is.null(x$formula)) {
    cat("Formula: ", deparse1(x$formula), "\n", sep = "")
  }
  if (!is.null(x$Method)) {
    cat("Method : ", x$Method, "\n", sep = "")
  } else if (!is.null(x$method)) {
    cat(x$method, "\n", sep = "")
  }
  if (!is.null(x$nstrata) && x$nstrata > 1L) {
    cat("Strata : ", as.integer(x$nstrata), " (", paste(x$strata_levels, collapse = ", "), ")\n", sep = "")
  }
  if (!is.null(x$iter) && !is.null(x$convergence)) {
    cat("Iterations: ", as.integer(x$iter), " (", as.character(x$convergence), ")\n", sep = "")
  }
  if (!is.null(x$FixCoef) && NROW(x$FixCoef) > 0L) {
    cat("\nFixed effects:\n")
    print(x$FixCoef, digits = 4)
  }
  if (!is.null(x$RandCoef)) {
    cat("\nDispersion parameters:\n")
    print(x$RandCoef, digits = 4)
  }
  if (isTRUE(grepl("AR\\(1\\)$", x$Model)) && !is.null(x$rho)) {
    cat("AR(1) rho: ", format(x$rho, digits = 4), "\n", sep = "")
  }
  if (!is.null(x$likelihood)) {
    cat("\nLikelihood:\n")
    print(x$likelihood, digits = 5)
  }
  if (!is.null(x$aic)) {
    cat("\nAIC:\n")
    print(x$aic, digits = 5)
  }
  if (!is.null(x$conf.int) && NROW(x$conf.int) > 0L) {
    cat("\nHazard ratios:\n")
    print(x$conf.int, digits = 4)
  }
  if (!is.null(x$frailty) && NROW(x$frailty) > 0L) {
    ev <- as.numeric(x$frailty[, "exp(v)"])
    ev_fin <- ev[is.finite(ev)]
    cat(sprintf("\nIndividual frailties (exp(v), %d levels):\n", NROW(x$frailty)))
    if (length(ev_fin) > 0L) {
      f_sum <- c(
        Min.   = min(ev_fin),
        Median = stats::median(ev_fin),
        Mean   = mean(ev_fin),
        SD     = if (length(ev_fin) > 1L) stats::sd(ev_fin) else NA_real_,
        Max.   = max(ev_fin)
      )
      print(round(f_sum, digits = 4))
    } else {
      cat("  (no finite frailty estimates)\n")
    }
  }
  invisible(x)
}

print.summary.frailtyHL <- function(x, ...) print.frailtyHL(x, ...)

fhl_validate_frailtyhl_args <- function(
  formula, RandDist, mord, dord, Maxiter, convergence, varfixed, varinit, varnonneg,
  exact.deriv = FALSE
) {
  if (missing(formula) || !inherits(formula, "formula") || length(formula) < 3L) {
    stop("'formula' must be a two-sided formula")
  }
  bars <- expandSlash(findbars(formula[[3]]))
  if (!length(bars)) {
    stop("No random effects terms specified in formula")
  }
  for (b in bars) {
    cc <- findplus(b)
    if (cc == 1) {
      stop("Correlated random effects are not currently allowed in the HGLM routines")
    }
    if (cc == -1) {
      stop("You do not need to specify '-1' for no intercept; it is done by default")
    }
  }
  if (!is.character(RandDist) || length(RandDist) != 1L || is.na(RandDist) ||
    !(RandDist %in% c("Normal", "Gamma", "AR1"))) {
    stop("'RandDist' must be one of \"Normal\", \"Gamma\", or \"AR1\"")
  }
  if (RandDist == "AR1" && length(bars) != 1L) {
    stop("AR(1) frailty currently requires a single random-effect term")
  }
  if (!is.numeric(mord) || length(mord) != 1L || is.na(mord) || !is.finite(mord) ||
    !(mord %in% c(0, 1))) {
    stop("'mord' must be 0 or 1")
  }
  if (!is.numeric(dord) || length(dord) != 1L || is.na(dord) || !is.finite(dord) ||
    !(dord %in% c(0, 1, 2))) {
    stop("'dord' must be 0, 1, or 2")
  }
  if (!is.logical(varfixed) || length(varfixed) != 1L || is.na(varfixed)) {
    stop("'varfixed' must be TRUE or FALSE")
  }
  if (!is.logical(varnonneg) || length(varnonneg) != 1L || is.na(varnonneg)) {
    stop("'varnonneg' must be TRUE or FALSE")
  }
  if (!is.logical(exact.deriv) || length(exact.deriv) != 1L || is.na(exact.deriv)) {
    stop("'exact.deriv' must be TRUE or FALSE")
  }
  if (!is.numeric(varinit) || length(varinit) < 1L || any(!is.finite(varinit)) ||
    any(varinit < 0)) {
    stop("'varinit' must contain finite non-negative numeric values")
  }
  if (!is.numeric(Maxiter) || length(Maxiter) != 1L || is.na(Maxiter) || !is.finite(Maxiter) ||
    Maxiter < 1) {
    stop("'Maxiter' must be >= 1")
  }
  if (!is.numeric(convergence) || length(convergence) != 1L || is.na(convergence) ||
    !is.finite(convergence) || convergence <= 0) {
    stop("'convergence' must be a positive finite number")
  }
  invisible(TRUE)
}

fhl_is_binary_z <- function(zi, tol = 1e-12) {
  if (!is.null(attr(zi, "fhl_group"))) {
    return(TRUE)
  }
  vals <- if (methods::is(zi, "dgCMatrix") || methods::is(zi, "dsparseMatrix")) {
    zi@x
  } else if (methods::is(zi, "nsparseMatrix") || methods::is(zi, "lsparseMatrix")) {
    return(TRUE)
  } else {
    as.numeric(zi)
  }
  if (length(vals) == 0L) return(TRUE)
  all(is.finite(vals) & (abs(vals) <= tol | abs(vals - 1.0) <= tol))
}

fhl_prepare_cox_data <- function(mc, formula, caller_env, varinit) {
  indx <- match(c("formula", "data", "weights", "subset", "na.action"),
    names(mc),
    nomatch = 0L
  )
  if (indx[1L] == 0L) {
    stop("A formula argument is required")
  }
  fhl_check_no_special_calls(formula, specials = "cluster", fn_name = "frailtyHL()")
  formula_norm <- fhl_normalize_strata_calls(formula)
  fr <- FrailtyFrames(mc, formula_norm, contrasts = NULL, eval_env = caller_env, allow_strata = TRUE)
  mt_sp <- terms(subbars(formula_norm), specials = "cluster", data = fr$mf)
  sp <- attr(mt_sp, "specials")
  if (!is.null(sp$cluster)) {
    stop("'cluster()' terms are not supported in frailtyHL(); use '(1 | group)' for random effects.")
  }
  strata_vec <- fr$strata
  Y <- fr$Y
  if (length(fr$off) > 0L) {
    stop("'offset()' terms are not supported in frailtyHL")
  }
  if (length(fr$wts) > 0L) {
    warning("'weights' argument is ignored by frailtyHL (weighted Cox frailty likelihood is not implemented)")
  }
  has_icpt <- length(fr$fixef) > 0L && identical(names(fr$fixef)[1L], "(Intercept)")
  namesX <- if (has_icpt) names(fr$fixef)[-1L] else names(fr$fixef)
  FL <- HGLMFactorList(formula_norm, fr, 0L, 0L, sparse = TRUE, group_fast = TRUE)
  namesRE <- FL$namesRE
  nc_y <- ncol(Y)
  if (is.null(nc_y) || !(nc_y %in% c(2L, 3L))) {
    stop("'formula' response must be a valid Surv(time, status) or Surv(entry, exit, status) object")
  }
  leftT <- if (nc_y == 3L) 1L else 0L
  n_y <- nrow(Y)
  y <- matrix(Y[, if (leftT == 0L) 1L else 2L], n_y, 1L)
  L0 <- if (leftT == 0L) matrix(0, n_y, 1L) else matrix(Y[, 1L], n_y, 1L)
  x <- if (has_icpt) fr$X[, -1L, drop = FALSE] else fr$X
  fr <- NULL
  z <- FL$Design
  namesV <- unlist(lapply(seq_len(length(z)), function(r) {
    lv <- levels(FL$Subject[[r]])
    cn <- colnames(z[[r]])
    q_r <- dim(z[[r]])[2L]
    lbl <- if (q_r == length(lv)) {
      lv
    } else if (length(cn) == q_r) {
      cn
    } else {
      as.character(seq_len(q_r))
    }
    paste0(namesRE[r], ":", lbl)
  }), use.names = FALSE)
  ar1_namesV <- if (length(FL$Subject) == 1L) {
    fac1 <- FL$Subject[[1L]]
    obs_in_cl <- stats::ave(seq_along(fac1), fac1, FUN = seq_along)
    paste0(namesRE[1L], ":", as.character(fac1), "[", obs_in_cl, "]")
  } else {
    character(0L)
  }
  FL <- NULL
  n <- nrow(x)
  nrand <- length(z)
  q <- vapply(z, function(zi) dim(zi)[2L], integer(1L))
  if (any(q < 2L)) {
    stop("Random-effect grouping factor must have at least 2 levels")
  }
  del <- matrix(0, n, 1L)
  del[, 1L] <- censor <- Y[, if (leftT == 0L) 2L else 3L]
  fhl_validate_surv_data(y, censor, x, L0, fn_name = "frailtyHL", z = z)
  fhl_check_cox_design_rank(x, fn_name = "frailtyHL", strata = strata_vec)
  p <- ncol(x)
  ar1_seq <- seq_len(n)
  res1 <- fhl_make_data(y, x, del, z, L0, strata = strata_vec)
  o_sort <- attr(res1, "sort_order")
  if (!is.null(o_sort)) {
    ar1_seq <- ar1_seq[o_sort]
  }
  y <- res1[[1L]]
  x <- res1[[2L]]
  del <- res1[[3L]]
  z <- res1[[4L]]
  Mi <- res1[[5L]]
  idx2 <- res1[[6L]]
  t2 <- res1[[7L]]
  di <- res1[[8L]]
  beta_h <- matrix(0, p, 1L)
  qcum <- cumsum(c(0L, q))
  v_h <- matrix(0, qcum[nrand + 1L], 1L)
  alpha_h <- rep(0.1, nrand)
  k_init <- min(length(varinit), nrand)
  if (k_init > 0L) alpha_h[seq_len(k_init)] <- varinit[seq_len(k_init)]
  list(
    n = n, p = p, q = q, nrand = nrand,
    x = x, z = z, y = y, del = del, Mi = Mi, idx2 = idx2, t2 = t2, di = di,
    beta_h = beta_h, v_h = v_h, alpha_h = alpha_h, ar1_seq = ar1_seq,
    sort_order = o_sort, ar1_namesV = ar1_namesV,
    namesX = namesX, namesRE = namesRE, namesV = namesV, censor = censor,
    strata = strata_vec,
    baseline_meta = attr(res1, "baseline_meta")
  )
}

fhl_compute_cox_baseline <- function(prep, beta_h, v_h, RandDist) {
  meta <- prep$baseline_meta
  if (is.null(meta) || length(meta$time) == 0L) {
    return(NULL)
  }
  eta <- if (prep$p > 0L) as.numeric(prep$x %*% beta_h) else numeric(prep$n)
  if (identical(RandDist, "AR1")) {
    eta <- eta + as.numeric(v_h)
  } else if (prep$nrand > 0L) {
    qcum <- cumsum(c(0L, prep$q))
    for (r in seq_len(prep$nrand)) {
      v_r <- as.numeric(v_h[(qcum[r] + 1L):qcum[r + 1L]])
      z_r <- prep$z[[r]]
      grp <- attr(z_r, "fhl_group")
      if (!is.null(grp)) {
        eta <- eta + v_r[grp]
      } else {
        eta <- eta + as.numeric(z_r %*% v_r)
      }
    }
  }
  w <- exp(eta)
  lo <- prep$Mi$lo
  hi <- prep$Mi$hi
  m_tot <- length(meta$time)
  active <- which(hi > lo)
  risk_denom <- numeric(m_tot)
  if (!isTRUE(meta$has_ltrc)) {
    bucket <- numeric(m_tot)
    if (length(active) > 0L) {
      rs <- rowsum(w[active], hi[active], reorder = FALSE)
      bucket[as.integer(rownames(rs))] <- as.numeric(rs[, 1L])
    }
    off <- 0L
    for (m_s in meta$counts) {
      if (m_s > 0L) {
        rng <- (off + 1L):(off + m_s)
        risk_denom[rng] <- rev(cumsum(rev(bucket[rng])))
        off <- off + m_s
      }
    }
  } else {
    diff_arr <- numeric(m_tot)
    if (length(active) > 0L) {
      rs_add <- rowsum(w[active], lo[active] + 1L, reorder = FALSE)
      add_idx <- as.integer(rownames(rs_add))
      diff_arr[add_idx] <- diff_arr[add_idx] + as.numeric(rs_add[, 1L])
      pos_counts <- meta$counts[meta$counts > 0L]
      is_end <- logical(m_tot)
      is_end[cumsum(pos_counts)] <- TRUE
      sub_idx <- active[!is_end[hi[active]]]
      if (length(sub_idx) > 0L) {
        rs_sub <- rowsum(w[sub_idx], hi[sub_idx] + 1L, reorder = FALSE)
        s_idx <- as.integer(rownames(rs_sub))
        diff_arr[s_idx] <- diff_arr[s_idx] - as.numeric(rs_sub[, 1L])
      }
    }
    off <- 0L
    for (m_s in meta$counts) {
      if (m_s > 0L) {
        rng <- (off + 1L):(off + m_s)
        risk_denom[rng] <- cumsum(diff_arr[rng])
        off <- off + m_s
      }
    }
    bad <- which(!is.finite(risk_denom) | risk_denom <= 0)
    if (length(bad) > 0L) {
      for (k in bad) {
        risk_denom[k] <- sum(w[lo < k & hi >= k])
      }
    }
  }
  jumps <- meta$di / risk_denom
  cumhaz <- numeric(m_tot)
  off <- 0L
  for (m_s in meta$counts) {
    if (m_s > 0L) {
      rng <- (off + 1L):(off + m_s)
      cumhaz[rng] <- cumsum(jumps[rng])
      off <- off + m_s
    }
  }
  data.frame(
    stratum = meta$stratum,
    time = meta$time,
    hazard = jumps,
    cumhaz = cumhaz,
    stringsAsFactors = FALSE
  )
}

fhl_print_model_header <- function(varfixed, alpha_init, RandDist, censor, n, formula, mord, dord, strata = NULL) {
  verbose <- fhl_is_verbose()
  result <- list()
  if (isTRUE(varfixed) && all(abs(alpha_init) <= 0)) {
    if (verbose) print("Results from the Cox model")
    result$Model <- "Cox model"
  } else {
    if (RandDist == "Gamma") {
      if (verbose) print("Results from the gamma frailty model")
      result$Model <- "gamma frailty model"
    }
    if (RandDist == "Normal") {
      if (verbose) print("Results from the log-normal frailty model")
      result$Model <- "log-normal frailty model"
    }
    if (RandDist == "AR1") {
      if (verbose) print("Results from the log-normal frailty model with AR(1)")
      result$Model <- "log-normal frailty model with AR(1)"
    }
  }
  nevent <- sum(censor)
  if (verbose) {
    print("Number of data : ")
    print(n)
    print("Number of event : ")
    print(nevent)
    if (!is.null(strata) && nlevels(strata) > 1L) {
      print("Number of strata : ")
      print(nlevels(strata))
    }
    print("Model for conditional hazard : ")
    cat(deparse1(formula), "\n", sep = "")
  }
  result$formula <- formula
  result$Method <- sprintf("HL(%d,%d)", as.integer(mord), as.integer(dord))
  if (verbose) {
    print(paste0("Method : ", result$Method))
    print("Estimates from the mean model")
  }
  result
}

fhl_format_cox_result <- function(
  fit_c, prep, formula, RandDist, mord, dord, varfixed, varinit, convergence
) {
  verbose <- fhl_is_verbose()
  res2 <- fit_c[[1L]]
  res3 <- fit_c[[2L]]
  print_i <- fit_c[[3L]]
  print_err <- fit_c[[4L]]
  beta_h <- res2[[11L]]
  v_h <- res2[[12L]]
  alpha_h <- res2[[14L]]
  Hinv <- res2[[16L]]
  se_beta <- res2[[20L]]
  u_h <- if (RandDist == "Gamma") res2[[23L]] else NULL
  Hinv_u <- if (RandDist == "Gamma") res2[[24L]] else NULL
  rho_h <- if (RandDist == "AR1") res2[[24L]] else 0.5

  converged_flag <- is.finite(print_err) && (print_err < convergence)
  names(print_i) <- "iteration : "
  names(print_err) <- "convergence : "
  if (verbose) {
    print(print_i)
    print(print_err)
    print(if (converged_flag) "converged" else "did not converge")
  }
  if (!converged_flag) {
    warning(sprintf(
      "frailtyHL did not converge within %d iterations (final error = %s)",
      as.integer(print_i), format(print_err, digits = 4)
    ))
  }

  result <- fhl_print_model_header(
    varfixed, prep$alpha_h, RandDist, prep$censor, prep$n, formula, mord, dord,
    strata = prep$strata
  )
  z_beta <- beta_h / se_beta
  pval <- 2 * pnorm(abs(z_beta), lower.tail = FALSE)
  beta_coeff <- cbind(beta_h, se_beta, z_beta, pval)
  colnames(beta_coeff) <- c("Estimate", "Std. Error", "t-value", "p-value")
  rownames(beta_coeff) <- prep$namesX
  result$FixCoef <- beta_coeff
  if (verbose) {
    print(beta_coeff, 4)
    print("Estimates from the dispersion model")
  }

  se_alpha_h <- res3[[1L]]
  hlike <- -2 * res3[[2L]]
  p1 <- -2 * res3[[3L]]
  p2 <- -2 * res3[[4L]]
  p3 <- -2 * res3[[5L]]
  p0 <- -2 * res3[[6L]]
  p4 <- p3 - (p1 - p2)
  df1 <- res3[[7L]]

  alpha_h <- as.numeric(alpha_h)
  for (i in seq_len(prep$nrand)) {
    if (is.finite(alpha_h[i]) && alpha_h[i] < 1e-5) {
      alpha_h[i] <- 0
    }
  }
  se_alpha_num <- if (is.character(se_alpha_h)) {
    rep(NA_real_, length(alpha_h))
  } else {
    as.numeric(se_alpha_h)
  }
  if (RandDist == "AR1") {
    lam_coeff <- cbind(alpha_h)
    colnames(lam_coeff) <- "Estimate"
  } else {
    lam_coeff <- cbind(alpha_h, se_alpha_num)
    colnames(lam_coeff) <- c("Estimate", "Std. Error")
  }
  rownames(lam_coeff) <- prep$namesRE
  if (verbose) print(lam_coeff, 4)
  result$RandCoef <- lam_coeff
  if (RandDist == "Gamma" && dord == 2L && !isTRUE(varfixed) &&
      (!converged_flag || any(!is.finite(se_alpha_num)))) {
    warning(
      "Gamma frailty with dord = 2 ",
      if (any(!is.finite(se_alpha_num))) {
        "encountered a non-concave dispersion Hessian (NA dispersion SE)"
      } else {
        "did not converge"
      },
      "; consider dord = 1 (HL(0,1) or HL(1,1)) for sparse-cluster or boundary datasets"
    )
  }
  is_cox_limit <- isTRUE(varfixed) && all(abs(prep$alpha_h) <= 0)
  result$rho <- if (RandDist == "AR1" && !is_cox_limit) rho_h else 0
  if (RandDist == "AR1" && !is_cox_limit && verbose) {
    rho_coeff <- cbind(rho_h)
    print("Estimates for rho in the AR(1) model")
    print(rho_coeff, 4)
  }

  if (mord == 0 && dord <= 1) {
    like_value <- cbind(p0, hlike, p1)
    colnames(like_value) <- c("-2h0", "-2*hp", "-2*p_b,v(hp)")
  } else if (mord == 0 && dord == 2) {
    like_value <- cbind(p0, hlike, p1, p3)
    colnames(like_value) <- c("-2h0", "-2*hp", "-2*p_b,v(hp)", "-2*s_b,v(hp)")
  } else if (mord == 1 && dord <= 1) {
    like_value <- cbind(p0, hlike, p2, p1)
    colnames(like_value) <- c("-2h0", "-2*hp", "-2*p_v(hp)", "-2*p_b,v(hp)")
  } else {
    like_value <- cbind(p0, hlike, p2, p4, p1, p3)
    colnames(like_value) <- c(
      "-2h0", "-2*hp", "-2*p_v(hp)", "-2*s_v(hp)", "-2*p_b,v(hp)", "-2*s_b,v(hp)"
    )
  }
  result$likelihood <- like_value
  result$iter <- print_i
  result$convergence <- if (converged_flag) "converged" else "did not converge"
  names(result$convergence) <- "convergence : "
  if (verbose) print(like_value, 5)

  caic <- p0 + 2 * df1
  if (is_cox_limit) {
    n_lam <- 0L
    maic <- hlike + 2 * nrow(beta_coeff)
    raic <- p1
  } else {
    n_lam <- if (RandDist == "AR1") {
      if (isTRUE(varfixed)) 1L else 2L
    } else {
      if (isTRUE(varfixed)) 0L else nrow(lam_coeff)
    }
    maic <- (if (dord == 2) p4 else p2) + 2 * nrow(beta_coeff) + 2 * n_lam
    raic <- (if (dord == 2) p3 else p1) + 2 * n_lam
  }
  aic <- cbind(caic, maic, raic)
  colnames(aic) <- c("cAIC", "pAIC", "rAIC")
  if (verbose) print(aic, 5)

  result$aic <- aic
  result$baseline <- fhl_compute_cox_baseline(prep, beta_h, v_h, RandDist)

  if (identical(RandDist, "AR1") && !is.null(prep$sort_order) && length(v_h) == length(prep$sort_order)) {
    inv_o <- order(prep$sort_order)
    if (is.matrix(v_h)) {
      v_h <- v_h[inv_o, , drop = FALSE]
    } else {
      v_h <- v_h[inv_o]
    }
    if (!is.null(Hinv) && is.matrix(Hinv) && nrow(Hinv) == prep$p + length(inv_o) &&
        ncol(Hinv) == prep$p + length(inv_o)) {
      idx_perm <- c(seq_len(prep$p), prep$p + inv_o)
      Hinv <- Hinv[idx_perm, idx_perm, drop = FALSE]
    }
  }
  if (length(v_h) > 0L) {
    v_names <- if (identical(RandDist, "AR1") && length(prep$ar1_namesV) == length(v_h)) {
      prep$ar1_namesV
    } else if (length(prep$namesV) == length(v_h)) {
      prep$namesV
    } else {
      paste0(prep$namesRE[1L], ":", seq_len(length(v_h)))
    }
    if (is.matrix(v_h)) {
      rownames(v_h) <- v_names
    } else {
      names(v_h) <- v_names
    }
  }
  result$v_h <- v_h
  result$Hinv <- Hinv
  result$p <- prep$p
  result$q <- prep$q
  if (!is.null(prep$strata)) {
    result$nstrata <- nlevels(prep$strata)
    result$strata_levels <- levels(prep$strata)
  }
  if (RandDist == "Gamma") {
    result$u_h <- u_h
    result$Hinv_u <- Hinv_u
  }
  class(result) <- "frailtyHL"
  result
}

# ------------------------------------------------------------------------------
# Package Unload Hook
# ------------------------------------------------------------------------------
.onUnload <- function(libpath) {
  library.dynam.unload("frailtynew3", libpath)
}
