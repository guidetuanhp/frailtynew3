\name{hlike.frailty}
\alias{hlike.frailty}
\title{Competing Risk Frailty Models using H-Likelihood}
\description{
Performs hierarchical-likelihood estimation for univariate frailty models,
cause-specific competing-risk frailty models, and Fine-Gray subhazard frailty
models under univariate or multivariate normal random-effect distributions.
}
\usage{
hlike.frailty(formula, data, inits, order = 1, frailty.cov = "none",
  subHazard = FALSE, failcode = 1, alpha = 0.05, MAX.ITER = 100, TOL = 1e-06,
  ipcw.left = FALSE,
  exact.deriv = getOption("frailtyHL.exact.deriv", FALSE))
}
\arguments{
  \item{formula}{Formula whose left-hand side is a \code{CmpRsk} object and right-hand
side specifies predictors plus a \code{cluster()} term.}
  \item{data}{Data frame containing the variables used in \code{formula}.}
  \item{inits}{Named list of initial values with components \code{beta}, \code{v}, and \code{theta}.}
  \item{order}{Order of Laplace approximation: \code{0}, \code{1} (first-order), or \code{2}
(second-order; supported when \code{frailty.cov = "none"}).}
  \item{frailty.cov}{Covariance structure for the frailty distribution: \code{"none"}
(univariate normal), \code{"independent"}, \code{"exchangeable"}, or \code{"unstructured"}.}
  \item{subHazard}{Logical or integer; if \code{TRUE} (or a positive integer event code
such as \code{subHazard = 2}), fits the Fine-Gray subdistribution hazard frailty model.
When a positive integer is supplied, it selects that competing event cause directly
(\code{0} is treated as \code{FALSE}).}
  \item{failcode}{Positive integer specifying the event type of interest when
\code{subHazard = TRUE} (default \code{1}, matching \code{cmprsk::crr}). For example,
setting \code{failcode = 2} fits the subdistribution hazard frailty model for event
type \code{2} without manual status recoding and labels the output \code{Type} as \code{2}.}
  \item{alpha}{Significance level for \eqn{100(1 - \alpha)\%} confidence intervals.}
  \item{MAX.ITER}{Maximum number of iterations.}
  \item{TOL}{Convergence tolerance.}
  \item{ipcw.left}{Logical; if \code{FALSE} (default), Fine-Gray IPCW weights
(\code{subHazard = TRUE}) use the right-continuous Kaplan-Meier censoring distribution
\eqn{\hat{G}(t)} as in Ha, Jeong and Lee (2017) Eq. (6.41). If \code{TRUE}, uses
left-continuous \eqn{\hat{G}(t-)} for exact tie parity with \code{cmprsk::crr}.}
  \item{exact.deriv}{Logical; defaults to \code{getOption("frailtyHL.exact.deriv", FALSE)}.
When \code{FALSE}, preserves \code{v2.3}/\code{v2.4.0} and Ha, Jeong and Lee (2017)
Appendix 6.7.2 point estimates (fixed-\eqn{\beta} dispersion score and fixed-\eqn{A_j}
\code{order = 2} path). When \code{TRUE}, enables exact implicit
\eqn{\partial\hat{\beta}/\partial\theta} (\code{ISS-M22-003}) and
\eqn{\partial A_j/\partial\theta} (\code{ISS-M22-005}) dispersion derivatives.
Defaults to \code{FALSE} for backward compatibility with \code{v2.3}--\code{v2.5.0}
monograph estimates.}
}
\value{
An object of class \code{"hlike"} containing:
\item{beta}{Data frame of fixed-effect estimates with columns \code{Type}, \code{Effect},
\code{Estimate}, \code{SE}, and Wald \eqn{100(1 - \alpha)\%} confidence limits;
z-statistics and p-values are not returned.}
\item{theta}{Data frame with columns \code{Var.Comp} and \code{Estimate} giving
estimated frailty variance-covariance components (standard errors for \code{theta}
are not computed).}
\item{v}{Matrix of predicted cluster-level random effects.}
\item{theta.pvalue}{Likelihood-ratio test p-value against the no-frailty model.}
\item{lambda.0}{List of estimated baseline hazard increments per event type.}
\item{time}{List of distinct observed event times per event type.}
\item{h1, hp, Ahp}{Hierarchical and adjusted profile log-likelihood values.}
\item{s_bv}{Second-order Laplace marginal log-likelihood approximation for \code{order = 2}; \code{0} otherwise.}
\item{Fh}{Second-order Laplace correction term \eqn{F(h)} (with \eqn{F(h)/24} subtracted in \code{s_bv} for \code{order = 2}).}
\item{loglik.noFrailty}{Log-likelihood of the corresponding model without frailty.}
\item{rAIC, cAIC}{Restricted and conditional AIC model-selection criteria.}
\item{rAIC.sbv}{Second-order restricted AIC \code{-2 * s_bv + 2 * s}.}
\item{H, H0}{Full and unpenalized Hessian matrices at the final state.}
\item{converge}{Integer convergence indicator (\code{1} if converged, \code{0} otherwise).}
\item{iterations}{Number of outer iterations executed.}
\item{call}{Matched function call.}
}
\references{
Christian, N. J., Ha, I. D. and Jeong, J. H. (2016). Hierarchical likelihood inference
on clustered competing risks data. Statistics in Medicine, 35, 251-267.

Ha, I. D., Christian, N. J., Jeong, J. H., Park, J. and Lee, Y. (2016a). Analysis
of clustered competing risks data using subdistribution hazard models with
multivariate frailties. Statistical Methods in Medical Research, 25, 2488-2505.

Ha, I. D., Jeong, J. and Lee, Y. (2017). Statistical modelling of survival data with
random effects: h-likelihood approach (Chapter 6). Springer.
}
\examples{
data(test, package = "frailtynew3")
n_t <- length(unique(test$id))

# Cause-specific competing-risk frailty model (Types 1 & 2 jointly)
inits_t <- list(
  beta = matrix(0, 2, 2),
  theta = matrix(0.5, 1, 1),
  v = matrix(0, n_t, 1)
)
fit_cr <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id),
  data = test, inits = inits_t, order = 1, frailty.cov = "none", MAX.ITER = 20)

# Subhazard frailty models for Type 1 (failcode = 1) and Type 2 (failcode = 2)
inits_sh <- list(beta = c(0, 0), theta = 0.05, v = rep(0, n_t))
fit_sh1 <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id),
  data = test, inits = inits_sh, order = 1, frailty.cov = "none",
  subHazard = TRUE, failcode = 1, MAX.ITER = 50)
fit_sh2 <- hlike.frailty(CmpRsk(time, status) ~ x1 + x2 + cluster(id),
  data = test, inits = inits_sh, order = 1, frailty.cov = "none",
  subHazard = TRUE, failcode = 2, MAX.ITER = 50)
}
