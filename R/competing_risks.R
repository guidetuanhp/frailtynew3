# ==============================================================================
# Competing Risks Hierarchical-Likelihood Models (CmpRsk, hlike.frailty)
# ==============================================================================
CmpRsk <- function(time, index) {
  if (!is.numeric(time) || !is.numeric(index) || length(time) < 1L || length(time) != length(index)) {
    stop("Invalid time or index")
  }
  if (any(!is.finite(time)) || any(time < 0)) stop("Invalid time")
  if (any(!is.finite(index)) || any(index < 0) || !any(index > 0) || any(index != floor(index))) {
    stop("Invalid index")
  }
  u_idx <- sort(unique(index))
  pos_idx <- u_idx[u_idx > 0]
  if (length(pos_idx) < 1L || !identical(as.integer(pos_idx), seq_len(max(as.integer(pos_idx))))) {
    stop("Invalid index")
  }
  temp <- cbind(time, index)
  class(temp) <- "CmpRsk"
  temp
}

hlike.frailty <- function(
  formula, data, inits, order = 1, frailty.cov = "none",
  subHazard = FALSE, failcode = 1, alpha = .05, MAX.ITER = 100, TOL = 1E-6,
  ipcw.left = FALSE, exact.deriv = getOption("frailtyHL.exact.deriv", FALSE)
) {
  if (missing(formula) || !inherits(formula, "formula") || length(formula) < 3L) {
    stop("Invalid formula")
  }
  if (!is.numeric(MAX.ITER) || length(MAX.ITER) != 1L || is.na(MAX.ITER) || !is.finite(MAX.ITER) || MAX.ITER < 1) {
    stop("'MAX.ITER' must be >= 1")
  }
  if (!is.numeric(TOL) || length(TOL) != 1L || is.na(TOL) || !is.finite(TOL) || TOL <= 0) {
    stop("'TOL' must be positive finite")
  }
  if (!is.numeric(alpha) || length(alpha) != 1L || is.na(alpha) || !is.finite(alpha) || alpha <= 0 || alpha >= 1) {
    stop("'alpha' must be in (0, 1)")
  }
  if (!is.logical(ipcw.left) || length(ipcw.left) != 1L || is.na(ipcw.left)) {
    stop("'ipcw.left' must be TRUE or FALSE")
  }
  if (!is.logical(exact.deriv) || length(exact.deriv) != 1L || is.na(exact.deriv)) {
    stop("'exact.deriv' must be TRUE or FALSE")
  }
  if (!is.numeric(failcode) || length(failcode) != 1L || is.na(failcode) ||
      !is.finite(failcode) || failcode < 1 || failcode != floor(failcode)) {
    stop("'failcode' must be a positive integer")
  }
  failcode_int <- as.integer(failcode)
  failcode_missing <- missing(failcode)
  if (is.logical(subHazard) && length(subHazard) == 1L && !is.na(subHazard)) {
    is_subhazard <- subHazard
    sh_event <- failcode_int
  } else if (is.numeric(subHazard) && length(subHazard) == 1L && !is.na(subHazard) &&
             is.finite(subHazard) && subHazard >= 0 && subHazard == floor(subHazard)) {
    sh_int <- as.integer(subHazard)
    if (sh_int == 0L) {
      is_subhazard <- FALSE
      sh_event <- 1L
    } else {
      is_subhazard <- TRUE
      if (!failcode_missing && failcode_int != sh_int) {
        stop("Conflicting 'subHazard' and 'failcode' event types")
      }
      sh_event <- sh_int
    }
  } else {
    stop("'subHazard' must be TRUE, FALSE, or a positive integer event code")
  }
  if (!is_subhazard && !failcode_missing && failcode_int != 1L) {
    stop("'failcode' is only applicable when 'subHazard = TRUE'")
  }
  fhl_check_no_special_calls(formula, specials = "strata", fn_name = "hlike.frailty()")
  mf <- model.frame(formula, data)
  if (length(model.offset(mf)) > 0L) stop("'offset()' terms are not supported in hlike.frailty")
  if (length(model.weights(mf)) > 0L) stop("'weights' argument is not supported in hlike.frailty")
  mt_sp <- terms(formula, specials = "strata", data = mf)
  if (!is.null(attr(mt_sp, "specials")$strata)) {
    stop("'strata()' terms are not supported in hlike.frailty().")
  }
  tt <- terms(mf)
  resp_idx <- attr(tt, "response")
  if (resp_idx < 1L || !is(model.response(mf), "CmpRsk")) stop("Invalid formula")
  term_labels <- attr(tt, "term.labels")
  cl_pos <- which(grepl("^cluster\\(", term_labels))
  if (length(cl_pos) != 1L) stop("Invalid formula")
  clust_col <- pmatch("cluster(", names(mf))
  if (is.na(clust_col)) stop("Invalid formula")
  rhs_labels <- term_labels[-cl_pos]
  if (length(rhs_labels) < 1L) stop("hlike.frailty requires at least one fixed predictor")
  rhs_form <- stats::reformulate(rhs_labels, intercept = (attr(tt, "intercept") == 1L))
  X_raw <- model.matrix(rhs_form, data = mf)
  icpt_col <- which(colnames(X_raw) == "(Intercept)")
  X_mm <- if (length(icpt_col) > 0L) X_raw[, -icpt_col, drop = FALSE] else X_raw
  pred <- colnames(X_mm)
  if (length(pred) < 1L) stop("hlike.frailty requires at least one fixed predictor")

  resp_mat <- unclass(model.response(mf))
  time_vec <- as.double(resp_mat[, 1L])
  index_vec <- as.integer(resp_mat[, 2L])
  cluster_vec <- mf[[clust_col]]
  ord_idx <- order(time_vec)
  time_s <- time_vec[ord_idx]
  index_s <- index_vec[ord_idx]
  cluster_s <- cluster_vec[ord_idx]
  N <- length(time_s)
  if (N < 1L) stop("No observations after model framing")
  n <- length(unique(cluster_s))
  if (any(!is.finite(index_s)) || any(index_s < 0L)) {
    stop("Invalid event indicators (must be finite non-negative integers)")
  }
  m <- max(index_s)
  p <- length(pred)
  if (m < 1L) stop("At least one competing event (index >= 1) is required")
  if (any(vapply(seq_len(m), function(k) !any(index_s == k), logical(1L)))) {
    stop(sprintf("Each competing event cause 1..%d must have at least one event after framing", m))
  }

  X <- X_mm[ord_idx, , drop = FALSE]
  colnames(X) <- pred
  storage.mode(X) <- "double"
  if (any(!is.finite(time_s)) || any(time_s < 0) ||
      any(time_s == 0 & index_s > 0) ||
      any(!is.finite(index_s)) || any(!is.finite(X))) {
    stop("Invalid or non-finite values in hlike.frailty inputs")
  }
  fhl_check_cox_design_rank(X, fn_name = "hlike.frailty")
  cl_fac <- droplevels(factor(cluster_s))
  if (nlevels(cl_fac) < 2L)
    stop("Random-effect grouping factor must have at least 2 levels")
  if (!is.numeric(order) || length(order) != 1L || is.na(order) || !(order %in% c(0, 1, 2)))
    stop("'order' must be 0, 1, or 2")
  group_idx <- as.integer(cl_fac)
  if (all(tabulate(group_idx) == 1L)) {
    warning("All clusters have size m_i = 1; normal-frailty variance components are non-identifiable against the baseline hazard when every cluster is a singleton.")
  }

  if (m == 1 && frailty.cov != "none") stop("Invalid frailty.cov argument")
  if (is_subhazard && frailty.cov != "none") stop("Invalid frailty.cov argument")
  if (is_subhazard && sh_event > m) {
    stop(sprintf("Event type %d exceeds maximum competing event cause %d", sh_event, m))
  }
  s <- switch(frailty.cov,
    none = 1L,
    independent = m,
    exchangeable = m + 1L,
    unstructured = sum(1:m),
    stop("Invalid frailty.cov argument")
  )
  if (order == 2 && frailty.cov != "none") {
    stop("order = 2 is only supported when frailty.cov = 'none'")
  }
  if (is_subhazard) {
    if (sh_event != 1L) {
      index_s <- ifelse(index_s == sh_event, 1L, ifelse(index_s == 0L, 0L, 2L))
    }
    m <- 1L
    type_codes <- sh_event
  } else {
    type_codes <- seq_len(m)
  }
  if (!all(c("beta", "theta", "v") %in% names(inits))) stop("Invalid initial values")
  if (any(!is.finite(as.double(inits$beta))) || any(!is.finite(as.double(inits$theta))) ||
      any(!is.finite(as.double(inits$v)))) {
    stop("Initial values in 'inits' must be finite")
  }
  if (length(inits$beta) != p * m || min(m, s) != ncol(as.matrix(inits$v)) ||
      nrow(as.matrix(inits$theta)) != min(m, s) || ncol(as.matrix(inits$theta)) != min(m, s) ||
      nrow(as.matrix(inits$v)) != n) {
    stop("Invalid initial values")
  }

  y <- vector("list", m)
  d <- vector("list", m)
  for (k in seq_len(m)) {
    t_k <- time_s[index_s == k]
    y_k <- unique(t_k)
    y[[k]] <- as.double(y_k)
    d[[k]] <- as.double(tabulate(match(t_k, y_k), nbins = length(y_k)))
  }
  cov_type_int <- switch(frailty.cov,
    none = 0L,
    independent = 1L,
    exchangeable = 2L,
    unstructured = 3L
  )
  m_s <- min(m, s)
  beta_init_mat <- matrix(as.double(inits$beta), nrow = p, ncol = m)
  theta_init_mat <- matrix(as.double(inits$theta), nrow = m_s, ncol = m_s)
  if (max(abs(theta_init_mat - t(theta_init_mat))) > 1e-12) {
    stop("inits$theta must be symmetric")
  }
  if (cov_type_int == 1L && m_s > 1L) {
    off_max <- max(abs(theta_init_mat - diag(diag(theta_init_mat), nrow = m_s)))
    if (off_max > 1e-12) stop("inits$theta must be diagonal for frailty.cov = 'independent'")
  } else if (cov_type_int == 2L && m_s > 1L) {
    off_vals <- theta_init_mat[lower.tri(theta_init_mat)]
    if (length(off_vals) > 1L && max(abs(off_vals - off_vals[1L])) > 1e-12) {
      stop("inits$theta must have equal off-diagonal entries for frailty.cov = 'exchangeable'")
    }
  }
  pd_ok <- tryCatch({ chol(theta_init_mat); TRUE }, error = function(e) FALSE)
  if (!pd_ok) stop("inits$theta must be strictly positive definite")
  v_init_mat <- matrix(as.double(inits$v), nrow = n, ncol = m_s)

  c_fit <- .Call(
    "fhl_fit_competing_risks",
    X, group_idx, as.integer(n),
    as.double(time_s), as.integer(index_s),
    y, d,
    beta_init_mat, theta_init_mat, v_init_mat,
    as.integer(order), as.integer(cov_type_int),
    as.integer(is_subhazard),
    as.integer(MAX.ITER), as.double(TOL),
    as.integer(isTRUE(ipcw.left)),
    as.integer(isTRUE(exact.deriv)),
    PACKAGE = "frailtynew3"
  )
  beta_est <- c_fit[[1L]]
  theta_est <- c_fit[[2L]]
  v_i <- c_fit[[3L]]
  H <- c_fit[[4L]]
  H0 <- c_fit[[5L]]
  beta.SE <- c_fit[[6L]]
  lambda.0 <- c_fit[[7L]]
  h.1 <- c_fit[[8L]]
  h.p <- c_fit[[9L]]
  A.h.p <- c_fit[[10L]]
  rAIC <- c_fit[[11L]]
  cAIC <- c_fit[[12L]]
  converge <- c_fit[[13L]]
  i <- c_fit[[14L]]
  s.b.v <- c_fit[[15L]]
  F.h <- c_fit[[16L]]

  if (m_s == 1L) {
    v.out <- matrix(v_i[group_idx, 1L], nrow = N, ncol = 1L)
  } else {
    v.out <- v_i[group_idx, , drop = FALSE]
    colnames(v.out) <- as.character(seq_len(m_s))
  }
  rownames(v.out) <- cluster_s

  lower.beta <- c(beta_est) - qnorm(1 - alpha / 2) * beta.SE
  upper.beta <- c(beta_est) + qnorm(1 - alpha / 2) * beta.SE
  beta.CI <- data.frame(
    rep(type_codes, each = p), rep(colnames(X), times = m),
    c(beta_est), beta.SE, lower.beta, upper.beta
  )
  colnames(beta.CI) <- c(
    "Type", "Effect", "Estimate", "SE",
    paste0(alpha / 2 * 100, "%"), paste0((1 - alpha / 2) * 100, "%")
  )
  Var.Comp <- paste(
    "Sigma.",
    unlist(sapply(seq_len(m_s), function(q) q:m_s)),
    rep(seq_len(m_s), times = m_s:1),
    sep = ""
  )
  theta.Est <- data.frame(
    Var.Comp,
    Estimate = theta_est[lower.tri(theta_est, diag = TRUE)]
  )

  if (is_subhazard) {
    null_fit <- .Call(
      "fhl_fit_subhazard_null",
      X, as.double(time_s), as.integer(index_s),
      y[[1L]], d[[1L]], as.integer(isTRUE(ipcw.left)),
      PACKAGE = "frailtynew3"
    )
    loglik.noFrailty <- as.numeric(null_fit[[4L]])
    if (is.na(null_fit[[5L]]) || null_fit[[5L]] != 1L) {
      warning("Subdistribution null model did not converge (possible monotone likelihood); LRT p-value may be approximate.")
    }
  } else {
    ctrl_cox <- survival::coxph.control()
    loglik.noFrailty <- sum(vapply(seq_len(m), function(k) {
      ev_k <- as.integer(index_s == k)
      cf <- survival::coxph.fit(
        x = X, y = survival::Surv(time_s, ev_k),
        strata = NULL, offset = NULL, init = NULL,
        control = ctrl_cox, weights = NULL,
        method = "breslow", rownames = NULL, resid = FALSE
      )
      I_k <- solve(cf$var)
      as.numeric(cf$loglik[2L]) -
        0.5 * as.numeric(determinant(I_k / (2 * pi), logarithm = TRUE)$modulus)
    }, numeric(1L)))
  }
  if (frailty.cov == "none") {
    lik_comp <- if (order == 2) s.b.v else A.h.p
    psi.hat <- -2 * (loglik.noFrailty - lik_comp)
    theta.pvalue <- if (!is.finite(psi.hat)) {
      NA_real_
    } else if (psi.hat <= 0) {
      1
    } else {
      0.5 * pchisq(psi.hat, 1, lower.tail = FALSE)
    }
  } else {
    theta.pvalue <- NULL
  }

  out <- list(
    beta = beta.CI, theta = theta.Est, v = v.out, theta.pvalue = theta.pvalue,
    lambda.0 = lapply(seq_len(m), function(k) {
      matrix(lambda.0[[k]], dimnames = list(Time = y[[k]], Type = type_codes[k]))
    }),
    time = y, h1 = h.1, hp = h.p, Ahp = A.h.p, s_bv = s.b.v, Fh = F.h,
    loglik.noFrailty = loglik.noFrailty, rAIC = rAIC,
    rAIC.sbv = -2 * s.b.v + 2 * s, cAIC = cAIC, H = H, H0 = H0,
    converge = converge, iterations = i, call = match.call()
  )
  class(out) <- "hlike"
  print(out$beta); cat("\n"); print(out$theta)
  cat("\n", ifelse(out$converge == 1, "Successfully Converged", "Failed to Converge"), "\n")
  if (out$converge != 1) {
    warning(sprintf("hlike.frailty did not converge within MAX.ITER = %d (converge = %d)",
                    as.integer(MAX.ITER), as.integer(out$converge)))
  }
  out
}

print.hlike <- function(x, ...) {
  print(x$beta); cat("\n"); print(x$theta)
  cat("\n", ifelse(x$converge == 1, "Successfully Converged", "Failed to Converge"), "\n")
  invisible(x)
}

summary.hlike <- function(object, ...) {
  print(object$beta); cat("\n"); print(object$theta)
  cat("\n", ifelse(object$converge == 1, "Successfully Converged", "Failed to Converge"), "\n")
  invisible(object)
}
