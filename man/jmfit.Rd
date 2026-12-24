\name{jmfit}
\alias{jmfit}
\alias{print.jmfit}
\alias{summary.jmfit}
\alias{print.summary.jmfit}
\title{Joint Modelling of Longitudinal and Time-to-Event Data}
\description{
\code{jmfit} fits joint models of longitudinal repeated measurements and
time-to-event survival data (including bivariate or competing-event frailty
models) via hierarchical likelihood.
}
\usage{
jmfit(jm, data, jm2 = NULL, data2 = NULL, Maxiter = 200,
  exact.deriv = getOption("frailtyHL.exact.deriv", FALSE))

\method{print}{jmfit}(x, digits = 5, ...)

\method{summary}{jmfit}(object, ...)

\method{print}{summary.jmfit}(x, digits = 5, ...)
}
\arguments{
  \item{jm}{A \code{jointmodeling} object (for bivariate frailty models) or a list of
two or three \code{jointmodeling} objects specifying the longitudinal and survival submodels.
Cox survival submodels must use \code{jointmodeling(..., RespDist = "FM", Link = "log", ...)}
(\code{RespDist = "AFT"} is rejected in \code{jmfit}; use \code{mlmfit()} for AFT models).
Only single scalar cluster intercepts \code{(1 | id)} are supported.}
  \item{data}{A data frame (when \code{jm2} is supplied) or a list of data frames containing
the longitudinal and survival datasets used in \code{jm}.}
  \item{jm2}{Optional second \code{jointmodeling} object when fitting a bivariate survival frailty model.}
  \item{data2}{Optional data frame corresponding to \code{jm2}.}
  \item{Maxiter}{Maximum number of iterations (default \code{200}).}
  \item{exact.deriv}{Logical; defaults to \code{getOption("frailtyHL.exact.deriv", FALSE)}.
When \code{FALSE}, preserves Ha, Jeong and Lee (2017) Section 9.2.1 fixed-\eqn{\tau}
PREML dispersion updates for backward compatibility with published monograph estimates;
when \code{TRUE}, evaluates exact implicit PREML profile derivatives
(\eqn{dW_{\mathrm{surv}}^*/d\gamma_k} and \eqn{d\hat{\tau}/d\psi}).}
  \item{x}{An object of class \code{"jmfit"} or \code{"summary.jmfit"}.}
  \item{object}{An object of class \code{"jmfit"}.}
  \item{digits}{Number of decimal digits used when printing estimates (default \code{5}).}
  \item{...}{Further arguments passed to or from other methods.}
}
\details{
Survival submodels inside \code{jmfit()} require \code{RespDist = "FM"} and
\code{Link = "log"}; passing \code{RespDist = "AFT"} raises an error.

When \code{jm2} is supplied (\code{jmfit_FM}), the two survival submodels share a
rank-1 scaled random effect \eqn{(v_i, \rho v_i)} with variance \eqn{\alpha > 0}
and association \eqn{\rho \in \mathbb{R}}. Swapping \code{(jm1, jm2)} maps
\eqn{(\alpha, \rho) \mapsto (\rho^2\alpha, 1/\rho)} when both components have
positive variance, and becomes asymmetric at the boundary \eqn{\alpha_1 = 0 < \alpha_2}.
Bivariate survival frailty fits require equal row counts
\code{nrow(data) == nrow(data2)} and matching single cluster IDs.
See \code{system.file("ERRATA.md", package = "frailtynew3")} for Chapter 9 and
Ha and Lee (2021) errata.
}
\value{
An object of class \code{"jmfit"} (a named list) containing:
\item{F.Est}{Matrix of fixed-effect parameter estimates, standard errors, t-values, and p-values across submodels.}
\item{D.Est}{Matrix (or vector) of dispersion, frailty variance, and association parameter estimates.}
\item{V.Est}{Estimated shared subject-level random effects.}
\item{h.like}{Matrix of hierarchical and profile log-likelihood values (\code{h0}, \code{hp}, \code{p.bvh}); returned for bivariate frailty models when \code{jm2} is supplied.}
\item{aic}{Matrix of conditional and restricted AIC values (\code{cAIC}, \code{rAIC}); returned for bivariate frailty models when \code{jm2} is supplied.}
\item{iter}{Number of iterations performed.}
\item{convergence}{Final parameter-change convergence norm.}
\item{converged}{Logical flag indicating whether convergence was achieved within \code{Maxiter}.}
\item{model}{Character string describing the joint model family.}
\item{formulas}{Named list of submodel formulas.}
\item{submodel_p}{Named integer vector giving the number of fixed effects in each submodel.}

\code{summary.jmfit} returns an object of class \code{"summary.jmfit"}
containing the model label, submodel formulas, convergence metadata, per-submodel
fixed-effect tables (\code{submodels}), dispersion/association estimates
(\code{D.Est}), likelihoods and AICs (when available), and summary statistics
for the random effects (\code{v_summary}).
\code{print.jmfit} and \code{print.summary.jmfit} print concise summaries and
return \code{x} invisibly.
}
\references{
Ha, I. D., Noh, M. and Lee, Y. (2017). H-likelihood approach for joint modelling of
longitudinal and survival data. Biometrical Journal, 59, 1122-1143.

Ha, I. D., Jeong, J. and Lee, Y. (2017). Statistical modelling of survival data with
random effects: h-likelihood approach (Chapter 9). Springer.
}
\examples{
data(renal, package = "frailtynew3")
renal_s <- subset(renal, first == 1)
jm_l <- jointmodeling(Model = "mean", RespDist = "gaussian", Link = "identity",
  LinPred = icr ~ month + sex + age + (1 | id), RandDist = "gaussian")
jm_s <- jointmodeling(Model = "mean", RespDist = "FM", Link = "log",
  LinPred = Surv(sur_time, status) ~ sex + age + (1 | id), RandDist = "gaussian")
fit_jm <- jmfit(list(jm_l, jm_s), list(renal, renal_s), Maxiter = 200)
}
