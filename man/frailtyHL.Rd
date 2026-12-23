\name{frailtyHL}
\alias{frailtyHL}
\alias{print.frailtyHL}
\alias{summary.frailtyHL}
\alias{print.summary.frailtyHL}
\title{Fitting Frailty Models using H-likelihood Approach}
\description{
\code{frailtyHL} fits Cox proportional-hazards frailty models using h-likelihood
estimation procedures for normal (log-normal), gamma, and AR(1) frailty
distributions, including shared and multilevel (nested) random-effect structures
(Ha, Lee and Song, 2001; Ha and Lee, 2003, 2005; Lee, Nelder and Pawitan, 2017).
}
\usage{
frailtyHL(formula, data, weights, subset, na.action, RandDist = "Normal",
  mord = 0, dord = 1, Maxiter = 200, convergence = 10^-6, varfixed = FALSE,
  varinit = c(0.163), varnonneg = FALSE,
  exact.deriv = getOption("frailtyHL.exact.deriv", FALSE),
  strata.event = c("none", "common", "specific"), max.strata = NULL)

\method{summary}{frailtyHL}(object, ...)

\method{print}{frailtyHL}(x, ...)

\method{print}{summary.frailtyHL}(x, ...)
}
\arguments{
  \item{formula}{A formula object, with the \code{Surv} response on the left of a \code{~}
operator, and the fixed, optional \code{strata()}, and random-effect terms on the right, e.g.,
\code{Surv(time, status) ~ x + (1 | id)} or \code{Surv(time, status) ~ x + strata(group) + (1 | id)}.}
  \item{data}{Data frame containing the variables named in \code{formula}.}
  \item{weights}{Vector of case weights (ignored with a warning by the Cox frailty engine).}
  \item{subset}{Expression indicating which subset of rows of \code{data} should be used.}
  \item{na.action}{A missing-data filter function.}
  \item{RandDist}{Distribution for random effects (\code{"Normal"}, \code{"Gamma"}, or \code{"AR1"}).}
  \item{mord}{Order of Laplace approximation for mean parameters (\code{0} or \code{1}; default \code{0}).}
  \item{dord}{Order of Laplace approximation for dispersion components (\code{0}, \code{1}, or \code{2};
default \code{1}). Note that \code{dord = 0} uses a PQL-type dispersion estimating equation
(see Ha, Jeong and Lee, 2017, Table 4.1 for standard HL orders).}
  \item{Maxiter}{Maximum number of outer iterations (default \code{200}).}
  \item{convergence}{Convergence tolerance (default \code{1e-6}).}
  \item{varfixed}{Logical; if \code{TRUE} (\code{FALSE}), frailty variance components are fixed (estimated).}
  \item{varinit}{Starting value(s) for frailty variance components (default \code{c(0.163)}).}
  \item{varnonneg}{Logical; if \code{TRUE} (\code{FALSE}), reports zero (\code{NaN}) SE at zero variance estimates.}
  \item{exact.deriv}{Logical; defaults to \code{getOption("frailtyHL.exact.deriv", FALSE)}.
When \code{FALSE}, \code{RandDist = "Gamma"} with \code{mord = 1} omits the implicit
\eqn{dQ/d\beta} term in \code{ad1}, matching \code{v2.3}/\code{v2.4.0} and Ha, Jeong
and Lee (2017) Section 4.3.1 point estimates; when \code{TRUE}, includes the exact
\eqn{dQ/d\beta} term (\code{ISS-M1-001}). Defaults to \code{FALSE} for backward
compatibility with \code{v2.3}--\code{v2.5.0} monograph estimates.}
  \item{strata.event}{Character string controlling automatic event-order stratification
within each subject/cluster (derived from the innermost random-effect grouping factor):
\code{"none"} (default) disables automatic event-order stratification;
\code{"common"} fits distinct baseline hazards \eqn{\lambda_{0j}(t)} per event order
(\code{"Event 1"}, \code{"Event 2"}, \dots) with shared regression coefficients \eqn{\beta};
\code{"specific"} fits both event-order-specific baseline hazards \eqn{\lambda_{0j}(t)} and
event-order-specific regression coefficients \eqn{\beta_j} for all fixed covariates
(PWP-type recurrent-event frailty model). Cannot be combined with an explicit \code{strata()}
term in \code{formula}.}
  \item{max.strata}{Optional integer \eqn{\ge 2} (default \code{NULL}) capping the maximum
number of event-order strata when \code{strata.event != "none"}. Higher-order recurrences
are pooled into the final stratum (e.g., \code{max.strata = 2} creates \code{"Event 1"} and
\code{"Event 2+"}).}
  \item{object}{A fitted object of class \code{"frailtyHL"}.}
  \item{x}{A fitted object of class \code{"frailtyHL"} or \code{"summary.frailtyHL"}.}
  \item{...}{Further arguments passed to or from other methods (ignored).}
}
\details{
The \code{frailtynew3} package produces estimates of fixed effects and frailty
parameters as well as their standard errors, marginal likelihood approximations,
and AIC criteria (cAIC, mAIC, and rAIC) for shared, multilevel, and AR(1) frailty models.

Left-truncated counting-process formulas \code{Surv(entry, exit, status)} use the
half-open risk-set interval \code{(entry, exit]} (\eqn{a_{ij} < t_k \le y_{ij}}),
matching \code{survival::coxph} (monograph Section 4.6 erratum \code{ISS-M26-E01}).

Stratified baseline hazards are supported via \code{strata()} in \code{formula}
(e.g., \code{Surv(time, status) ~ x + strata(s) + (1 | id)}), fitting
\eqn{\lambda_s(t \mid x, v) = \lambda_{0s}(t) \exp(x'\beta + z'v)} with a
distinct baseline hazard \eqn{\lambda_{0s}(t)} per stratum and shared fixed
effects \eqn{\beta} and frailty \eqn{v} across \code{"Normal"}, \code{"Gamma"},
and \code{"AR1"} frailty distributions. Stratum-specific covariate interactions
such as \code{x:strata(s)} or \code{x * strata(s)} are also supported directly
in \code{formula}. For recurrent-event data, setting \code{strata.event = "common"}
or \code{strata.event = "specific"} (optionally with \code{max.strata}) automatically
stratifies by within-cluster event order (\code{"Event 1"}, \code{"Event 2"}, \dots)
and, under \code{"specific"}, estimates separate covariate effects \eqn{\beta_j}
for each recurrence order.

For \code{RandDist = "Normal"}, \code{RandCoef} dispersion standard errors are
computed using the fixed-\eqn{\beta} curvature \eqn{H_{22}} convention of Ha, Jeong
and Lee (2017, Eq. 5.15; \code{ISS-M21-007}); for \code{RandDist = "AR1"},
dispersion standard errors for \eqn{(\alpha, \rho)} are omitted.
For \code{RandDist = "AR1"} with \code{dord = 2}, the fourth-order Laplace
correction uses the tensor Wick expansion \eqn{F_{\mathrm{AR1}}^{\mathrm{Wick}}(h)/12}
(\code{ISS-M21-021}), and \code{dord = 1} is recommended for AR(1) models.
For sparse-cluster or gap-time Gamma models (such as \code{cgd}) under
\code{dord = 2}, the dispersion surface can hit a non-concave boundary; a
diagnostic warning is emitted recommending \code{dord = 1} (\code{ISS-M3-007}).
}
\value{
\code{frailtyHL} returns an object of class \code{"frailtyHL"} containing:
\item{Model}{Character description of the fitted model family.}
\item{formula}{Model formula used in the fit.}
\item{Method}{Hierarchical-likelihood approximation order label (e.g., \code{"HL(0,1)"}).}
\item{FixCoef}{Matrix of fixed-effect estimates, standard errors, t-statistics, and p-values.}
\item{RandCoef}{Matrix of frailty variance estimates and standard errors.}
\item{rho}{Estimated autocorrelation parameter (for \code{RandDist = "AR1"}).}
\item{likelihood}{Matrix of h-likelihood and adjusted profile likelihood values.}
\item{iter}{Number of iterations performed.}
\item{convergence}{Character convergence status (\code{"converged"} or \code{"did not converge"}).}
\item{aic}{Matrix of conditional, marginal, and restricted AIC values (\code{cAIC}, \code{mAIC}, \code{rAIC}).}
\item{v_h}{Predicted log-frailty random effects.}
\item{Hinv}{Inverse h-likelihood Hessian matrix at convergence.}
\item{p}{Number of fixed-effect parameters.}
\item{q}{Vector of random-effect dimensions.}
\item{baseline}{Data frame of Breslow baseline hazard estimates at distinct observed event
times with columns \code{stratum} (\code{"All"} when unstratified, or the stratum label),
\code{time}, \code{hazard} (baseline hazard jump \eqn{\hat{\lambda}_{0s}(t_k)}), and
\code{cumhaz} (cumulative baseline hazard \eqn{\hat{\Lambda}_{0s}(t_k)} within each stratum).}
\item{nstrata}{Number of strata (present when \code{strata()} or \code{strata.event != "none"} is specified).}
\item{strata_levels}{Character vector of stratum levels (present when stratified).}
\item{strata_event}{Automatic event-order stratification mode (\code{"common"} or \code{"specific"}, present when \code{strata.event != "none"}).}
\item{u_h}{Predicted frailty values \eqn{\exp(v_h)} (for \code{RandDist = "Gamma"}).}
\item{Hinv_u}{Frailty-scale inverse Hessian matrix (for \code{RandDist = "Gamma"}).}

\code{summary.frailtyHL} returns an object of class \code{"summary.frailtyHL"} summarizing
the model formula, approximation method, fixed and random coefficient tables, likelihoods, and AICs.
\code{print.frailtyHL} prints a concise summary of the fitted model and returns \code{x} invisibly.
}
\references{
Ha, I. D. and Lee, Y. (2003). Estimating frailty models via Poisson Hierarchical generalized linear
models. Journal of Computational and Graphical Statistics, 12, 663-681.

Ha, I. D. and Lee, Y. (2005). Comparison of hierarchical likelihood versus orthodox best linear
unbiased predictor approaches for frailty models. Biometrika, 92, 717-723.

Ha, I. D., Lee, Y. and Song, J. K. (2001). Hierarchical likelihood approach for frailty models.
Biometrika, 88, 233-243.

Ha, I. D., Noh, M. and Lee, Y. (2012). frailtyHL: A Package for Fitting Frailty Models
with H-likelihood. The R Journal, 4(2), 28-37.

Ha, I. D., Jeong, J. and Lee, Y. (2017). Statistical Modelling of Survival Data with
Random Effects: H-Likelihood Approach. Springer.

Lee, Y., Nelder, J. A. and Pawitan, Y. (2017). Generalised linear models with random effects:
unified analysis via h-likelihood. 2nd Edition. Chapman and Hall: London.}
\examples{
data(kidney, package = "frailtynew3")
kidney_ln01 <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney,
  RandDist = "Normal", mord = 0, dord = 1)

data(rats, package = "frailtynew3")
rat_cox <- frailtyHL(Surv(time, status) ~ rx + (1 | litter), rats,
  varfixed = TRUE, varinit = c(0))

\donttest{
kidney_ln11 <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney,
  RandDist = "Normal", mord = 1, dord = 1)
kidney_g12 <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney,
  RandDist = "Gamma", mord = 1, dord = 2)
kidney_ev_spec <- frailtyHL(Surv(time, status) ~ sex + age + (1 | id), kidney,
  RandDist = "Normal", mord = 0, dord = 1, strata.event = "specific")
data(cgd, package = "frailtynew3")
cgd_ln11 <- frailtyHL(Surv(tstop - tstart, status) ~ treat + (1 | center) + (1 | id),
  cgd, RandDist = "Normal", mord = 1, dord = 1, convergence = 1e-4,
  varinit = c(0.03, 1.0))
}
}
