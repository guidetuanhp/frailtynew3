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
  exact.deriv = getOption("frailtyHL.exact.deriv", FALSE))

\method{summary}{frailtyHL}(object, conf.int = 0.95, ...)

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
  \item{varfixed}{Logical; if \code{TRUE} (\code{FALSE}), frailty variance components are fixed (estimated).
When \code{TRUE}, standard errors in \code{RandCoef} are reported as \code{NA}.}
  \item{varinit}{Starting value(s) for frailty variance components (default \code{c(0.163)}).}
  \item{varnonneg}{Logical; if \code{TRUE} (\code{FALSE}), reports zero (\code{NaN}) SE at zero variance estimates.}
  \item{exact.deriv}{Logical; defaults to \code{getOption("frailtyHL.exact.deriv", FALSE)}.
When \code{FALSE}, \code{RandDist = "Gamma"} with \code{mord = 1} omits the implicit
\eqn{dQ/d\beta} term in \code{ad1}, matching Ha, Jeong and Lee (2017) Section 4.3.1
point estimates for backward compatibility; when \code{TRUE}, includes the exact
\eqn{dQ/d\beta} term.}
  \item{object}{A fitted object of class \code{"frailtyHL"}.}
  \item{conf.int}{Confidence level for fixed-effect hazard ratios and individual frailty intervals in \code{summary.frailtyHL} (default \code{0.95}).}
  \item{x}{A fitted object of class \code{"frailtyHL"} or \code{"summary.frailtyHL"}.}
  \item{...}{Further arguments passed to or from other methods (ignored).}
}
\details{
The \code{frailtynew3} package produces estimates of fixed effects and frailty
parameters as well as their standard errors, marginal likelihood approximations,
and AIC criteria (\code{cAIC}, \code{pAIC}, and \code{rAIC}) for shared, multilevel, and AR(1) frailty models.

Left-truncated counting-process formulas \code{Surv(entry, exit, status)} use the
half-open risk-set interval \code{(entry, exit]} (\eqn{a_{ij} < t_k \le y_{ij}}),
matching \code{survival::coxph}.

Stratified baseline hazards follow the standard \code{survival::coxph}
\code{strata()} formula syntax across \code{"Normal"}, \code{"Gamma"}, and
\code{"AR1"} frailty distributions:
\itemize{
  \item Common regression effects \eqn{\beta} with stratum-specific baseline
    hazards \eqn{\lambda_{0s}(t)}:
    \code{Surv(time, status) ~ age + sex + strata(event) + (1 | id)}.
  \item Stratum-specific regression effects \eqn{\beta_s}: direct stratum slopes
    for numeric covariates via
    \code{age:event + sex:event + strata(event) + (1 | id)} (make sure
    \code{event} is a \code{factor}, not numeric) or
    \code{(age + sex):strata(event) + (1 | id)}; or contrast-coded interactions
    \code{(age + sex) * strata(event) + (1 | id)} and
    \code{age + disease * strata(event) + (1 | id)}, which estimate baseline-stratum
    effects plus stratum differences and work cleanly for both numeric and factor
    covariates (avoid bare \code{age * event + strata(event)}, whose main effect
    \code{event} is collinear with \eqn{\lambda_{0s}(t)}).
  \item Mixed models with some shared and some stratum-specific covariates:
    \code{Surv(time, status) ~ age + sex * strata(event) + (1 | id)}.
}
For recurrent-event data, construct an explicit event-order factor before fitting,
e.g., \code{dat$event <- factor(ave(seq_len(nrow(dat)), dat$id, FUN = seq_along))},
or pool sparse higher-order recurrences into a capped final stratum via
\code{dat$event <- factor(pmin(ave(seq_len(nrow(dat)), dat$id, FUN = seq_along), 2L), labels = c("1", "2+"))}.

For \code{RandDist = "Normal"}, \code{RandCoef} dispersion standard errors are
computed using the fixed-\eqn{\beta} curvature \eqn{H_{22}} convention of Ha, Jeong
and Lee (2017, Eq. 5.15); for \code{RandDist = "AR1"},
dispersion standard errors for \eqn{(\alpha, \rho)} are omitted.
For \code{RandDist = "AR1"} with \code{dord = 2}, the fourth-order Laplace
correction uses the tensor Wick expansion \eqn{F_{\mathrm{AR1}}^{\mathrm{Wick}}(h)/12},
and \code{dord = 1} is recommended for AR(1) models.
For sparse-cluster or gap-time Gamma models (such as \code{cgd}) under
\code{dord = 2}, the dispersion surface can hit a non-concave boundary; a
diagnostic warning is emitted recommending \code{dord = 1}.
}
\value{
\code{frailtyHL} returns an object of class \code{"frailtyHL"} containing:
\item{Model}{Character description of the fitted model family.}
\item{formula}{Model formula used in the fit.}
\item{Method}{Hierarchical-likelihood approximation order label (e.g., \code{"HL(0,1)"}).}
\item{FixCoef}{Matrix of fixed-effect estimates, standard errors, t-statistics, and p-values.}
\item{RandCoef}{Numeric matrix of frailty variance estimates and standard errors (standard errors are \code{NA} when \code{varfixed = TRUE}).}
\item{rho}{Estimated autocorrelation parameter for \code{RandDist = "AR1"} (always returned; \code{0} for non-AR(1) models and the Cox-limit model).}
\item{likelihood}{Matrix of h-likelihood and adjusted profile likelihood values.}
\item{iter}{Number of iterations performed.}
\item{convergence}{Character convergence status (\code{"converged"} or \code{"did not converge"}).}
\item{aic}{Matrix of conditional, marginal (profile), and restricted AIC values (\code{cAIC}, \code{pAIC}, \code{rAIC}).}
\item{v_h}{Predicted log-frailty random effects (for \code{RandDist = "AR1"}, returned in the original input observation order with observation-level labels).}
\item{Hinv}{Inverse h-likelihood Hessian matrix at convergence.}
\item{p}{Number of fixed-effect parameters.}
\item{q}{Vector of random-effect dimensions.}
\item{baseline}{Data frame of Breslow baseline hazard estimates at distinct observed event
times with columns \code{stratum} (\code{"All"} when unstratified, or the stratum label),
\code{time}, \code{hazard} (baseline hazard jump \eqn{\hat{\lambda}_{0s}(t_k)}), and
\code{cumhaz} (cumulative baseline hazard \eqn{\hat{\Lambda}_{0s}(t_k)} within each stratum).}
\item{nstrata}{Number of strata (present when \code{strata()} is specified).}
\item{strata_levels}{Character vector of stratum levels (present when stratified).}
\item{u_h}{Predicted frailty values \eqn{\exp(v_h)} (for \code{RandDist = "Gamma"}).}
\item{Hinv_u}{Frailty-scale inverse Hessian matrix (for \code{RandDist = "Gamma"}).}

\code{summary.frailtyHL} returns an object of class \code{"summary.frailtyHL"} summarizing
the model formula, approximation method, fixed and random coefficient tables,
fixed-effect hazard ratios with confidence intervals (\code{conf.int}),
individual frailties \eqn{\exp(v_i)} with confidence intervals (\code{frailty}),
likelihoods, and AICs.
\code{print.frailtyHL} and \code{print.summary.frailtyHL} print concise summaries of the fitted model (with a compact summary of individual frailties while \code{summary(object)$frailty} retains the full table) and return \code{x} invisibly.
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

# Stratified shared frailty (survival::coxph strata() syntax)
kidney_ev <- transform(
  kidney,
  event = factor(ave(seq_len(nrow(kidney)), id, FUN = seq_along))
)
# Common beta, stratum-specific baseline hazards
kidney_str_common <- frailtyHL(
  Surv(time, status) ~ age + sex + strata(event) + (1 | id),
  kidney_ev, RandDist = "Normal", mord = 0, dord = 1
)
# Stratum-specific beta_j (direct slopes; event is a factor)
kidney_str_spec <- frailtyHL(
  Surv(time, status) ~ age:event + sex:event + strata(event) + (1 | id),
  kidney_ev, RandDist = "Normal", mord = 0, dord = 1
)
# Stratum-specific beta_j with Gamma frailty (contrast coding works for factors too)
kidney_str_gam <- frailtyHL(
  Surv(time, status) ~ (age + sex) * strata(event) + (1 | id),
  kidney_ev, RandDist = "Gamma", mord = 1, dord = 2
)

data(cgd, package = "frailtynew3")
cgd_ln11 <- frailtyHL(Surv(tstop - tstart, status) ~ treat + (1 | center) + (1 | id),
  cgd, RandDist = "Normal", mord = 1, dord = 1, convergence = 1e-4,
  varinit = c(0.03, 1.0))
}
}
