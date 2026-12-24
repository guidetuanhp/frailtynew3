\name{mlmfit}
\alias{mlmfit}
\alias{print.mlmfit}
\alias{summary.mlmfit}
\alias{print.summary.mlmfit}
\title{Accelerated Failure Time (AFT) Models with Random Effects}
\description{
\code{mlmfit} fits right-censored log-normal accelerated failure time (AFT)
linear mixed models with one or two random-effect components via hierarchical
likelihood.
}
\usage{
mlmfit(jm1, data, weights, subset, na.action, Maxiter = 200, mord = 0, dord = 1)

\method{print}{mlmfit}(x, digits = 5, ...)

\method{summary}{mlmfit}(object, ...)

\method{print}{summary.mlmfit}(x, digits = 5, ...)
}
\arguments{
  \item{jm1}{A \code{jointmodeling} object specifying the AFT random-effect model (\code{RespDist = "AFT"}).}
  \item{data}{Data frame containing the variables referenced in \code{jm1}.}
  \item{weights}{Case weights (unsupported; must be omitted).}
  \item{subset}{Subset expression (unsupported; must be omitted).}
  \item{na.action}{Missing-data filter function (unsupported; must be omitted).}
  \item{Maxiter}{Maximum number of outer iterations (default \code{200}).}
  \item{mord}{Order of Laplace approximation for fixed effects: \code{0} for \code{HL(0,1)} (default)
or \code{1} for \code{HL(1,1)}.}
  \item{dord}{Order of Laplace approximation for dispersion parameters (currently \code{1}).}
  \item{x}{An object of class \code{"mlmfit"} or \code{"summary.mlmfit"}.}
  \item{object}{An object of class \code{"mlmfit"}.}
  \item{digits}{Number of decimal digits used when printing estimates (default \code{5}).}
  \item{...}{Further arguments passed to or from other methods.}
}
\details{
Both \code{HL(0,1)} (\code{mord = 0}) and \code{HL(1,1)} (\code{mord = 1}) use the
Lee-Nelder REML dispersion approximation (\eqn{\partial\hat{\beta}/\partial\theta_k = 0};
Ha, Jeong and Lee, 2017, Appendix 8.6.3). Note on CGD 2-RE reconciliation:
Section 8.4.2 of the monograph prints output from an early stop at iteration 91,
whereas the current estimator converges to the joint fixed point in 97 iterations.
See \code{system.file("ERRATA.md", package = "frailtynew3")} for verified Chapter 8
errata.
}
\value{
An object of class \code{"mlmfit"} (a named list) containing:
\item{F.Est}{Matrix of fixed-effect estimates, standard errors, t-statistics, and p-values.}
\item{D.Est}{Matrix of residual and random-effect variance component estimates (point estimates only; standard errors are not computed).}
\item{V.Est}{Estimated random-effect predictions.}
\item{Method}{Estimation method label (\code{"HL(0,1)"} or \code{"HL(1,1)"}).}
\item{formula}{Model formula supplied in \code{jm1}.}
\item{mord}{Laplace order for fixed effects (returned when \code{mord = 1}).}
\item{dord}{Laplace order for dispersion parameters (returned when \code{mord = 1}).}
\item{iter}{Number of outer iterations executed.}
\item{convergence}{Final convergence criterion value.}
\item{converged}{Logical indicator of convergence within \code{Maxiter}.}
\item{status}{Convergence classification string (\code{"CONVERGED_INTERIOR"}, \code{"BOUNDARY_SOLUTION"}, or \code{"NOT_CONVERGED"}; returned when \code{mord = 1}).}

\code{summary.mlmfit} returns an object of class \code{"summary.mlmfit"}
containing the model formula, approximation method, convergence metadata,
fixed-effect table (\code{F.Est}), dispersion estimates (\code{D.Est}), and
summary statistics for the random effects (\code{v_summary}).
\code{print.mlmfit} and \code{print.summary.mlmfit} print concise summaries and
return \code{x} invisibly.
}
\references{
Ha, I. D., Lee, Y. and Song, J. K. (2002). Hierarchical-likelihood approach for
mixed linear models with censored data. Lifetime Data Analysis, 8, 163-176.

Ha, I. D. and Lee, Y. (2005). Multilevel mixed linear models for survival data.
Lifetime Data Analysis, 11, 131-142.

Ha, I. D., Jeong, J. and Lee, Y. (2017). Statistical modelling of survival data with
random effects: h-likelihood approach (Chapter 8). Springer.
}
\examples{
data(kidney, package = "frailtynew3")
jm_aft <- jointmodeling(Model = "mean", RespDist = "AFT", Link = "log",
  LinPred = Surv(time, status) ~ sex + age + (1 | id), RandDist = "gaussian")
fit_aft <- mlmfit(jm_aft, kidney, mord = 1)
}
