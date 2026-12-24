\name{frailty.vs}
\alias{frailty.vs}
\alias{print.frailty.vs}
\alias{summary.frailty.vs}
\alias{print.summary.frailty.vs}
\title{Penalized Variable Selection for Frailty Models}
\description{
\code{frailty.vs} performs penalized variable selection (LASSO, SCAD, and HL)
for fixed effects in log-normal Cox frailty models via hierarchical likelihood.
}
\usage{
frailty.vs(formula, model, penalty, data, B = NULL, v = NULL,
alpha = NULL, tun1 = NULL, tun2 = NULL, varfixed = FALSE, varinit = 0.1)

\method{print}{frailty.vs}(x, digits = 5, ...)

\method{summary}{frailty.vs}(object, ...)

\method{print}{summary.frailty.vs}(x, digits = 5, ...)
}
\arguments{
  \item{formula}{A formula object, with the response on the left of a \code{~} operator,
and the terms for the fixed and random effects on the right, e.g.,
\code{Surv(time, status) ~ x + (1 | id)}.}
  \item{model}{Character string specifying the frailty distribution (\code{"lognorm"}).}
  \item{penalty}{Penalty function (\code{"LASSO"}, \code{"SCAD"}, or \code{"HL"}, case-insensitive).}
  \item{data}{Data frame containing the variables in \code{formula}.}
  \item{B}{Optional numeric vector of initial fixed-effect coefficients.}
  \item{v}{Optional list of initial random-effect vectors (zeros by default).}
  \item{alpha}{Optional numeric vector of initial frailty variance components:
length \code{nrand} for independent/diagonal random effects, or length \code{3}
\code{c(s1, s2, cov12)} specifying the symmetric \eqn{2 \times 2} covariance matrix
\eqn{S_0} for correlated two-component models.}
  \item{tun1}{Tuning parameter \eqn{\gamma \ge 0} for LASSO and SCAD (per-observation
scale \eqn{\lambda = \gamma_{\mathrm{book}}/n}), or shape parameter \eqn{\tau > 0} for
HL (\eqn{\tau = 2} corresponds to LASSO; \eqn{\tau < 2} gives Ridge-type shrinkage;
\eqn{\tau > 2} gives sparse HL shrinkage).}
  \item{tun2}{Prior scale parameter \eqn{\theta = 1/\gamma > 0} for the HL penalty
(required when \code{penalty = "HL"}; not used for LASSO or SCAD). Because
\code{tun2} enters the HL penalty as \eqn{8\tau\beta^2/\mathrm{tun2}}, larger
\code{tun2} corresponds to weaker regularization.}
  \item{varfixed}{Logical; if \code{TRUE} (\code{FALSE}), frailty variance parameters are fixed (estimated).
Note that \code{varfixed = TRUE} is not supported for correlated two-component models
(\code{alpha} of length \code{3}).}
  \item{varinit}{Starting value for frailty variance when \code{alpha} is \code{NULL} (default \code{0.1}).}
  \item{x}{An object of class \code{"frailty.vs"} or \code{"summary.frailty.vs"}.}
  \item{object}{An object of class \code{"frailty.vs"}.}
  \item{digits}{Number of decimal digits used when printing estimates (default \code{5}).}
  \item{...}{Further arguments passed to or from other methods.}
}
\details{
For LASSO and SCAD, \code{tun1} specifies the per-observation regularization parameter
\eqn{\lambda = \gamma_{\mathrm{book}}/n} and \code{tun2} may be omitted (\code{NULL}).
For the HL penalty, \code{tun1} specifies the shape parameter \eqn{\tau > 0}
(e.g., \code{c(2.1, 3, 10, 30, 50)}) and \code{tun2} specifies the prior scale
parameter \eqn{\theta = 1/\gamma > 0}. Whereas LASSO and SCAD scale the penalty
by \eqn{n} in \eqn{h_v}, the HL penalty divides by \eqn{n} so \eqn{n W_L} cancels
to unit scale \eqn{-\sum_j p_{\gamma,w}(|\beta_j|)} (Ha, Jeong and Lee, 2017, Eq. 7.8).

Both uncorrelated/1-RE models and correlated two-component models
report the H-likelihood BIC
\eqn{-2 p_v(h_p) + e(\gamma, w)\log(n)} (Eq. 7.13) rather than classical GCV.
Note on monograph errata: on \code{kidney} with SCAD, the
minimum BIC on a fine grid occurs at \code{tun1 = 0.075} (\code{369.04658}) rather
than \code{0.078} (\code{369.12107}). See \code{system.file("ERRATA.md", package = "frailtynew3")}
for Chapter 7 monograph errata.
}
\value{
An object of class \code{"frailty.vs"} (a named list) containing:
\item{beta}{Estimated fixed-effect regression coefficients at the selected tuning parameter.}
\item{se}{Sandwich standard errors of the estimated fixed-effect coefficients.}
\item{v}{Estimated random-effect (log-frailty) predictions.}
\item{alpha}{Estimated (or fixed) frailty variance-covariance parameters.}
\item{tuning_parameter}{Selected tuning parameter value(s) minimizing the selection criterion.}
\item{BIC}{Minimum H-likelihood BIC (Eq. 7.13) achieved on the tuning grid (computed for both uncorrelated and correlated two-component models).}
\item{repetition}{Iteration count for the selected tuning parameter.}
\item{convergence}{Integer convergence indicator (\code{1} for converged).}
\item{res1}{Internal preprocessed data and compressed risk-set list containing sorted event
times, design matrices, censoring indicators, and risk-set indices (not a tuning-grid summary matrix).}
\item{model}{Character frailty distribution label (\code{"lognorm"}).}
\item{penalty}{Normalized penalty label (\code{"lasso"}, \code{"scad"}, or \code{"hl"}).}
\item{formula}{Model formula supplied to \code{frailty.vs}.}
\item{FixCoef}{Two-column matrix of estimated fixed effects and standard errors with predictor row names.}

\code{summary.frailty.vs} returns an object of class \code{"summary.frailty.vs"}
containing the model metadata, fixed-effect table (\code{FixCoef}), dispersion
estimates (\code{alpha}), selected tuning parameter(s), \code{BIC}, number of
selected predictors (\code{n_selected}, \code{n_total}), and summary statistics
for the random effects (\code{v_summary}).
\code{print.frailty.vs} and \code{print.summary.frailty.vs} print concise
summaries and return \code{x} invisibly.
}
\references{
Ha, I. D., Pan, J., Oh, S. and Lee, Y. (2014). Penalized variable selection for
frailty models via hierarchical likelihood. Journal of Computational and Graphical
Statistics, 23(4), 1044-1060.

Ha, I. D., Jeong, J. and Lee, Y. (2017). Statistical modelling of survival data with
random effects: h-likelihood approach (Chapter 7). Springer.
}
\examples{
data(kidney, package = "frailtynew3")
kidney_std <- kidney
kidney_std$age <- (kidney_std$age - mean(kidney_std$age)) / sd(kidney_std$age)
fit_lasso <- frailty.vs(Surv(time, status) ~ age + sex + GN + AN + PKD + (1 | id),
  model = "lognorm", penalty = "lasso", data = kidney_std,
  B = c(0.09, -1.66, 0.17, 0.39, -1.16), tun1 = 0.032)
fit_hl <- frailty.vs(Surv(time, status) ~ age + sex + GN + AN + PKD + (1 | id),
  model = "lognorm", penalty = "HL", data = kidney_std,
  B = c(0.09, -1.66, 0.17, 0.39, -1.16), tun1 = 2.1, tun2 = 0.224)
}
