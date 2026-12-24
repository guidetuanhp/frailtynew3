# Verified Literature, Monograph, and Package Errata (`frailtyHL` 2.5.0)

This compendium documents all verified errata in the reference monograph
(Ha, I. D., Jeong, J. and Lee, Y., 2017, *Statistical Modelling of Survival Data
with Random Effects: H-Likelihood Approach*, Springer), supporting articles,
and historical `frailtyHL` documentation, together with the `v2.5.0` policy for
optional exact-derivative (`exact.deriv`) and tie-handling (`ipcw.left`) modes.

---

## 1. Group E Monograph, Literature, and `.Rd` Errata (12 `ISS-*` Items)

| `ISS-*` | Module | Source | Summary & Mathematical / Documentation Correction |
|---|---|---|---|
| `ISS-M21-016` | `MOD-04` | Monograph Sec. 4.6 p. 96 & App. A.2(2) p. 262 | `ERR-E-01`: LTRC risk set prints `a_{ij} <= y_{(k)} <= y_{ij}` instead of strict left inequality `a_{ij} < y_{(k)} <= y_{ij}`. `ERR-E-06`: App. A.2(2) misprints `y_0^* = (w^{*T}, R^T Q^{-1})^T` with extraneous `Q^{-1}` (code uses `R^T`). |
| `ISS-M21-017` | `MOD-05` | Monograph Ch. 5 pp. 107, 110, 113, 120, 122-123 | `ERR-E-02`: Eq. (5.6) omits cluster block-diagonalization `BD_{i=1}^q A_i(rho)`. `ERR-E-03`: p. 110 omits `v` in `h` and writes `v_r` for `v^{(r)}`; p. 120 cites `(5.1)` instead of `(5.11)`. `ERR-E-04`: Sec. 5.3.2 p. 113 prints `"is not rejected"` despite `4.2 > 3.84` rejecting `rho = 0`. `ERR-E-05`: pp. 122-123 omit `\\partial` before `\\alpha_s` and print literal `"word"` instead of transpose `^T`. |
| `ISS-M21-018` | `MOD-04` | Monograph p. 269 & Ha & Lee (2021) pp. 1161, 1167, 1177 | `ERR-E-07`: Both cite Ha, Noh & Lee (2012, *The R Journal*, 4(2)) with pages `307-320`; actual pages are `28-37`. `ERR-E-08`: Ha & Lee (2021) p. 1161 writes `lambda_k` for `lambda_{0k}` and p. 1167 ambiguously writes `"v_i ~ N(0, sigma^2) or u_i = exp(v_i) ~ Gamma"`. |
| `ISS-M21-021` | `MOD-05` | Monograph Ch. 3 Sec. 3.3 Eq. (3.11) p. 55 (PDF p. 68) | `ERR-E-09`: Matrix shorthand `F(h) = tr[-{3(d^4 h/dv^4) + 5(d^3 h/dv^3) H^{-1} (d^3 h/dv^3)} H^{-2}]` holds for diagonal `H` (App. 3.5 p. 65); for non-diagonal `H` (such as AR(1) `T(rho)`), Wick's theorem separates `5 -> 3 D_{rr} D_{ru} D_{uu} + 2 D_{ru}^3` (`F_AR1^Wick(h)/12 = 0.515665` vs `0.740156` on `ren HL(1,2)`). |
| `ISS-M23-011` | `MOD-09` | Monograph Ch. 8 pp. 201-227 (`ERR-CH8-01..08`) | Eight verified Ch. 8 errata (detailed in Section 3 below): `ERR-CH8-01` through `ERR-CH8-08`, including App. 8.6.3 `sigma_epsilon^2` exponent sign, Sec. 8.4.2 CGD iter-91 vs iter-97 reconciliation, `df_c = p` vs `tr(H^{-1} H^*)`, and Variant B `dbeta/dtheta = 0`. |
| `ISS-M2.4-010` | `MOD-10` | Monograph Ch. 9 pp. 229-243, App. A.2(5) p. 262 & Ha & Lee (2021) Sec. 5.1 p. 1173 | Five verified Ch. 9 & JJSD errata (`ERR-JM-001..005`, detailed in Section 4 below): `I_{p_1}` vs `I_{n_1}`, omitted asterisks in App. A.2(5), `BD(X_1, X_2, X_2)`, omitted `dtau/dpsi`, and JJSD 2021 typos/trivariate formulation. |
| `ISS-M25-009` | `MOD-11` | `man/frailty.vs.Rd` (`v2.3` L18-24, `v2.4` L22-43) | `v2.3` swapped HL `tun1`/`tun2`; `v2.4` mislabeled `tun2` as `gamma` instead of prior scale `theta = 1/gamma`, restricted `omega > 2` (code supports `tau > 0`), stated 2-RE `BIC` reported GCV, and described `res1` as a tuning summary matrix (`res1` is the internal `fhl_make_data` list). Cross-referenced with `ISS-M22-009` (`man/hlike.frailty.Rd`) and `ISS-M23-002` (`man/mlmfit.Rd`). Fixed in `v2.5.0`. |
| `ISS-M25-010` | `MOD-11` | Monograph Ch. 7 & Ha & Lee (2021) (`ERR-VS-01..08`) | Eight verified Ch. 7 errata (detailed in Section 5 below), including `tun2 = theta = 1/gamma`, `kidney` SCAD minimum BIC at `0.075` (`369.04658`) vs `0.078` (`369.12107`), `cgd` `inherit` sign, and App. 7 typos. |
| `ISS-M26-E01` | `MOD-12` | Monograph Ch. 4 Sec. 4.6 p. 96 (PDF p. 108) | Inclusive LTRC risk set `a_{ij} <= y_{(k)} <= y_{ij}` vs exact counting-process half-open interval `a_{ij} < y_{(k)} <= y_{ij}` (`Surv(entry, exit, status)`, matching `survival::coxph` to `2.54e-13`). |
| `ISS-M26-E02` | `MOD-12` | Monograph App. A.2(2)/(6) pp. 262-263 | Misprints `(P^T V P) tau_hat = P^T y_0^*` with `y_0^* = (w^{*T}, R^T Q^{-1})^T` (extraneous `Q^{-1}`); code uses exact `R^T` (Ch. 4 Eq. 4.13). |
| `ISS-M26-E03` | `MOD-12` | Monograph Ch. 2 App. 2.6.1 p. 33 & App. 2.6.3 p. 35 | App. 2.6.3 prints `W_2 = (W_3 M) C^{-1} (W_3 M)` omitting transpose on the second factor `(M^T W_3)`; App. 2.6.1 omits subscript `i` on the first `delta` in `f_theta(t_i)^delta S_theta(t_i)^{1-delta_i}`. |
| `ISS-M3-006` | `MOD-13` | Monograph App. A.2(6) p. 263 (PDF p. 270) | Prints sign typo `w_j^* = W_j^* eta_j + (delta_j + mu_j)` instead of `(delta_j - mu_j)` for Ch. 10 semi-competing risks (not implemented in `frailtyHL`). |

---

## 2. Competing-Risks Errata (`E-CR-01`..`E-CR-13`) & External Paper Erratum

### 2.1 Competing Risks (`E-CR-01`..`E-CR-13`)
Sources: Christian, Ha & Jeong (2016, *Statistics in Medicine* 35:251-267),
Ha, Christian, Jeong, Park & Lee (2016a, *SMMR* 25:2488-2505), and Monograph Ch. 6.

- **`E-CR-01`** (Christian et al. 2016 p. 7 Eq. 13; Monograph p. 165 Eq. 6.28):
  For `k = 2`, prints `-\sum_{i=1}^n v_i * (sigma^{kk}, sigma^{12})`; should be
  `(sigma^{12}, sigma^{22})` and the unsummed vector `v_i^T (Sigma^{-1})_{*,k}`
  (code uses exact `kron(-SigmaInv, I_n) %*% v`).
- **`E-CR-02`** (Christian et al. 2016 Eq. 14-15; Monograph Eq. 6.29-6.30):
  Reuses `M_k` / `mu_k` for both `N x N` diagonal matrix and `N x 1` vector
  (`mu_k = Lambda_0k * exp(eta_k)`, `M_k = diag(mu_k)`).
- **`E-CR-03`** (Christian et al. 2016 p. 8 Eq. 18-20):
  Calls `Q` an "`n x n`" matrix (actually `m_s * n x m_s * n`), and Eq. (20)
  writes `+(p + n)/2 * log(2*pi)` instead of `+m*(p + n)/2 * log(2*pi)` (fixed
  in Monograph p. 137; code uses `dim_H`).
- **`E-CR-04`** (Christian et al. 2016 p. 19 App.):
  Swaps `q, s`, prints `-(Q'_q v_hat)(dv_hat/dtheta_s)` with wrong sign, and
  includes an extraneous `Sigma^{-1}` in `tr(Sigma^{-1} Sigma'_s Sigma^{-1} Sigma'_q Sigma^{-1})`
  (corrected in Monograph p. 170 and in `v2.4+` C; `v2.3` had the sign bug `ISS-M22-011`).
- **`E-CR-05`** (Monograph p. 170 App. 6.7.2):
  Prints `+Sigma^{-1} Sigma''_{rs}` inside `-0.5 * tr(.)` instead of `-Sigma^{-1} Sigma''_{rs}`
  and omits transpose on `(Q'_r v_hat)^T (dv_hat/dtheta_s)` (`Sigma''_{rs} = 0` in `frailtyHL`).
- **`E-CR-06`** (Monograph p. 166 Eq. 6.31 & 6.33):
  Omits minus signs in `-d^2 h_p / dtau^2 = (-d^2 h / dtau^2) - H_2` (code uses `W_k^* = W_1 - W_2`).
- **`E-CR-07`** (Monograph p. 167 App. 6.7.1):
  Univariate `H_p` `(2,2)` block prints `X^T W_2^* Z`; should be `Z^T W_2^* Z`.
- **`E-CR-08`** (Monograph pp. 165, 167):
  Cross-references cite `(6.18)`, `(6.19)`, `(5.12)` instead of `(6.10)-(6.12)` and `(6.15)`.
- **`E-CR-09`** (Monograph pp. 142-143 Sec. 6.3.2.2):
  Eq. (6.23) writes scalar `w` inside `mu = exp(log w + log Lambda_01^s + eta)`
  and prints typos `q^* = Kq` and `H_pw H_pw(theta)`; weights `m_{ij,r}` are risk-time
  dependent as in App. 6.7.3.
- **`E-CR-10`** (Monograph p. 171 Eq. 6.41 & Ha et al. 2016a Eq. 17):
  Prints `I{y_{ij} >= y_{(r)}} + I{y_{ij} <= y_{(r)} and xi_{ij} > 1} G(y_{(r)})/G(y_{ij})`,
  which double-counts exact ties `y_{ij} = y_{(r)}`; the second indicator must be strict
  `y_{ij} < y_{(r)}` (code uses `r < h_i` vs `r >= h_i`).
- **`E-CR-11`** (Monograph p. 146 Sec. 6.4.1.3):
  Numerator of `Lambda_0k` and `lambda_k` writes `delta_{ijk}` instead of `d_{(kr)} = sum_{ij in D_{(kr)}} delta_{ijk}`.
- **`E-CR-12`** (Monograph p. 148 Table 6.2 & p. 159 Sec. 6.5.1):
  Prints CI `(-1.057, -0.271)` (true `(-1.098, -0.270)`) and arithmetic difference
  `1130.0 - 1122.3 = 9.7` (true `7.7`; Table 6.6 gives `1316.2 - 1284.3 = 31.9`).
- **`E-CR-13`** (Monograph p. 155 Sec. 6.5.1 & `man/test.Rd`):
  States `n = 100`, `(q, n_i) = (50, 3)`, and `"Bernoulli normal distribution"`;
  `data(test)` actually has `N = 250`, `q = 50`, `n_i = 5` (`status`: `0 = 63`,
  `1 = 133`, `2 = 54`), and `x2 ~ Bernoulli(0.5)` (`man/test.Rd` fixed in `v2.5.0`).

### 2.2 External Paper Erratum: Wu, Feng & Li (2025) Eq. (17)
- **Wu, Feng & Li (2025)** (*Statistics in Biosciences* 17:791-812, DOI `10.1007/s12561-024-09444-7`),
  Eq. (17): misprints the constant difference between `h^*` and `h_p` as depending
  on `log h_0_hat`. As proven in Ha, Jeong & Lee (2017) Eq. (4.6), the exact
  difference is data-only: `sum_{k=1}^D d_{(k)} (log d_{(k)} - 1)`.

---

## 3. Monograph Chapter 8 Errata (`ERR-CH8-01`..`ERR-CH8-08`, `ISS-M23-011`)

- `ERR-CH8-01` (App. 8.6.3 p. 224 lines 7 & 11): prints `sigma_epsilon^2` instead
  of `sigma_epsilon^{-2}` before `(Z^T W Z + Lambda) du_hat/dtheta_k`.
- `ERR-CH8-02` (App. 8.6.3 p. 223 & App. 8.6.4 p. 225): stray parentheses
  `d(u_hat_i/dsigma_epsilon^2)` and 1-RE scalar `u_hat_i` instead of `z_k^T v_hat`.
- `ERR-CH8-03` (Sec. 8.3.4 p. 218): defines `df_c = p` instead of `tr(H^{-1} H^*)`.
- `ERR-CH8-04` (Table 8.3 vs Sec. 8.4.2 p. 219): Sec. 8.4.2 CGD M4 output
  reflects `v2.3` `mlmfit2.R` early stopping at iteration 91 (`ISS-M23-006`)
  rather than the converged joint fixed point at iteration 97 (`v2.4+`).
- `ERR-CH8-05` (App. 8.6.1 pp. 220-221): omits `log` on `T_{ij}` and prints
  integral domain `(0, inf)` instead of `(-inf, inf)`.
- `ERR-CH8-06` (App. 8.6.6 Eq. 8.39-8.41): omits `W` and `w^*` in LTRC score equations.
- `ERR-CH8-07` (Eq. 8.4 pp. 201-202): omits `u` in `h(beta, sigma_epsilon^2, sigma_u^2)`
  and overloads `*` between `W^* = W/sigma_epsilon^2` and `w^* = mu + W^{-1}(y^* - mu)`.
- `ERR-CH8-08` (App. 8.6.3 p. 223): Lee-Nelder REML approximation drops `dbeta_hat/dtheta_k`
  (Variant B), preserved intentionally in `mlmfit()`.

---

## 4. Monograph Chapter 9 & Ha-Lee (2021) Errata (`ERR-JM-001`..`ERR-JM-005`, `ISS-M2.4-010`)

- `ERR-JM-001` (Monograph pp. 232, 237): misprints `W_1 = phi^{-1} I_{p_1}`
  instead of `phi^{-1} I_{n_1}` (`n_1 = sum_{i=1}^q n_i`).
- `ERR-JM-002` (App. A.2(5-1)/(5-2) p. 262): omits asterisks on `y_0^* = (w_1^{*T}, w_2^{*T}[, w_3^{*T}], 0^T)^T`
  and `W = BD(W_1, W_2^*[, W_3^*])`.
- `ERR-JM-003` (Sec. 9.3 pp. 236-237): prints `psi = (phi, alpha, gamma_k)^T`
  instead of `(phi, alpha, gamma_1, gamma_2)^T` and `BD(X_1, X_2, X_2)` (`jmfit3` supports `X_2 != X_3`).
- `ERR-JM-004` (Sec. 9.2.1 p. 233): omits implicit `dtau_hat/dpsi` and `dp_tau(h_p)/dgamma`
  (see Section 6 for `exact.deriv`).
- `ERR-JM-005` (Ha & Lee 2021, *JJSD* Sec. 5.1 p. 1173): prints `"liner mixed model"`
  and `"jointmodelling()"` and formulates trivariate `v_i ~ N(0, Sigma_3)` vs scalar `v_i` in `jmfit3`.

---

## 5. Monograph Chapter 7 Errata (`ERR-VS-01`..`ERR-VS-08`, `ISS-M25-010`)

- `ERR-VS-01` (Monograph Sec. 7.4): labels `tun2` as `gamma`, whereas code uses `tun2 = theta = 1/gamma` (`8*tau*beta^2/tun2`).
- `ERR-VS-02` (Monograph Ch. 7 `kidney` SCAD): printed table reports minimum BIC at `tun1 = 0.078` (`369.12107`); true minimum on fine grid is at `tun1 = 0.075` (`369.04658`).
- `ERR-VS-03` (Monograph Table 7.3 `cgd`): `inherit` (`autosomal`) estimate is `+0.5763` (`-0.576` printed for reference level), and `propylac` shrinks to `-0.00002`.
- `ERR-VS-04` (Eq. 7.14): prints spurious `sum_j` in penalty derivative expression.
- `ERR-VS-05` (Eq. 7.18): omits matrix inverse in sandwich covariance expression.
- `ERR-VS-06` (App. 7.7.3): omits `/24` divisor in second-order term.
- `ERR-VS-07` (Eq. 7.9 & App. A.2(7)): conflates `(p + q)` and `p` matrix dimensions.
- `ERR-VS-08` (Sec. 7.4 `lognorm2.GCV`): function computes H-likelihood BIC `-2*p_v(h_p) + e(gamma, w)*log(n)` (Eq. 7.13), not classical GCV (`ISS-M25-004`).

---

## 6. Group A Policy: `exact.deriv`, `ipcw.left`, and Tier 3 Conventions (`v2.5.0`)

In `v2.5.0`, point estimates and likelihoods match the `v2.3`/`v2.4.0` monograph
tables by default (`exact.deriv = getOption("frailtyHL.exact.deriv", FALSE)`,
`ipcw.left = FALSE`), while exposing opt-in flags for exact first-principles
derivatives and left-continuous Fine-Gray censoring weights:

- **`ISS-M1-001` (`frailtyHL`, `exact.deriv`):** `RandDist = "Gamma", mord = 1`
  omits implicit `dQ/dbeta` in `ad1` when `exact.deriv = FALSE` (matching Section
  4.3.1), and includes exact `dQ/dbeta` when `exact.deriv = TRUE` (opt-in via
  `exact.deriv = TRUE` or `options(frailtyHL.exact.deriv = TRUE)`).
- **`ISS-M22-003` & `ISS-M22-005` part 2 (`hlike.frailty`, `exact.deriv`):**
  `exact.deriv = FALSE` preserves Appendix 6.7.2 fixed-`beta` and fixed-`A_j`
  dispersion derivatives; `exact.deriv = TRUE` solves `-H_p^{-1}(0, Q'_q v)^T`
  and exact `dA_j/dtheta` (verified `0/126` convergence failures and `|grad| < 4e-7`).
- **`ISS-M2.4-001` & `ISS-M2.4-002` (`jmfit`, `exact.deriv`):**
  `exact.deriv = FALSE` preserves Section 9.2.1 fixed-`tau` PREML updates (e.g.,
  `renal` `jmfit2` stops at `gamma = -15.25595` with `|grad(p_tau)|_inf = 4.04145`);
  `exact.deriv = TRUE` evaluates `dW_surv^*/dgamma_k` and implicit `dtau/dpsi`,
  converging on `renal` to `gamma = -15.70112` with `|grad(p_tau)|_inf = 2.82e-7`.
- **`ISS-M22-006` (`hlike.frailty`, `ipcw.left`):** `ipcw.left = FALSE` uses
  right-continuous `G(t)` (Monograph Eq. 6.41); `ipcw.left = TRUE` uses
  left-continuous `G(t-)` for exact tie parity with `cmprsk::crr` (`<= 1e-12`).
- **Tier 3 Documented Conventions:** `ISS-M21-007` (Normal `se_lam` fixed-`beta`
  Eq. 5.15; AR(1) dispersion SEs omitted), `ISS-M22-009` (`hlike.frailty` return
  schema), `ISS-M23-002` (`mlmfit` `D.Est` point estimates and `mord = 0` vs `1`
  metadata), `ISS-M25-004` (`frailty.vs` `1/n` HL scaling and BIC in `lognorm2.GCV`),
  `ISS-M2.4-004` (`jmfit_FM` rank-1 `(v_i, rho * v_i)` swap asymmetry at
  `alpha_1 = 0 < alpha_2`), and `ISS-M3-007` (diagnostic warning on sparse
  Gamma `dord = 2` boundaries recommending `dord = 1`).
