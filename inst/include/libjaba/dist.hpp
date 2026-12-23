// 常用分配的對數密度（逐元素，不配置記憶體）。給融合迴圈用：在 C++ 裡邊算線性預測式邊算概似，
// 不必先在 R 展開「列 × 節點」的陣列。需要 lgamma、常態分配函數的版本以後端 B 為樣板參數，
// R 後端下數值和 stats::d*() 相同（同一個 Rmath 函數）。
#ifndef LIBJABA_DIST_HPP
#define LIBJABA_DIST_HPP

#include <cmath>
#include "math.hpp"

namespace libjaba {

constexpr double log_sqrt_2pi = 0.918938533204672741780329736406;

inline double lpdf_normal(double x, double mu, double sd) {
  if (!(sd > 0)) return sd == 0 && x == mu ? std::numeric_limits<double>::infinity() : neg_inf;
  const double z = (x - mu) / sd;
  return -(log_sqrt_2pi + 0.5 * z * z + std::log(sd));
}

// 對數常態：log x 的常態密度減 log x（Jacobian）
inline double lpdf_lognormal(double x, double meanlog, double sdlog) {
  if (!(x > 0)) return neg_inf;
  const double lx = std::log(x);
  return lpdf_normal(lx, meanlog, sdlog) - lx;
}

inline double lpdf_exponential(double x, double rate) {
  return x < 0 ? neg_inf : std::log(rate) - rate * x;
}

inline double lpdf_logistic(double x, double location, double scale) {
  const double z = (x - location) / scale;
  return -z - 2.0 * softplus(-z) - std::log(scale);
}

template <class B>
inline double lpdf_gamma(double x, double shape, double scale) {
  if (x < 0) return neg_inf;
  if (x == 0) return shape < 1 ? std::numeric_limits<double>::infinity() : (shape == 1 ? -std::log(scale) : neg_inf);
  return (shape - 1) * std::log(x) - x / scale - B::lgamma(shape) - shape * std::log(scale);
}

// 逆 Gamma(shape, scale)：1 / x ~ Gamma(shape, 1 / scale)
template <class B>
inline double lpdf_invgamma(double x, double shape, double scale) {
  if (!(x > 0)) return neg_inf;
  return shape * std::log(scale) - B::lgamma(shape) - (shape + 1) * std::log(x) - scale / x;
}

template <class B>
inline double lpdf_beta(double x, double a, double b) {
  if (x < 0 || x > 1) return neg_inf;
  return (a - 1) * std::log(x) + (b - 1) * std::log1p(-x) - (B::lgamma(a) + B::lgamma(b) - B::lgamma(a + b));
}

template <class B>
inline double lpdf_student_t(double x, double df, double mu, double sigma) {
  const double z = (x - mu) / sigma;
  return B::lgamma((df + 1) / 2) - B::lgamma(df / 2) - 0.5 * std::log(df * 3.141592653589793238462643383280) -
         (df + 1) / 2 * std::log1p(z * z / df) - std::log(sigma);
}

template <class B>
inline double lpmf_poisson(double x, double lambda) {
  if (x < 0 || x != std::floor(x)) return neg_inf;
  if (lambda == 0) return x == 0 ? 0.0 : neg_inf;
  return x * std::log(lambda) - lambda - B::lgamma(x + 1);
}

// 二項，以 logit 參數化：lchoose(size, x) + x eta - size log(1 + exp(eta))。lc 可先算好傳入
inline double lpmf_binomial_logit(double x, double size, double eta, double lc = 0.0) {
  return lc + x * eta - size * softplus(eta);
}

// probit 二元：log Phi(eta)（x = 1）或 log Phi(-eta)（x = 0）
template <class B>
inline double lpmf_bernoulli_probit(double x, double eta) {
  return B::pnorm(x > 0.5 ? eta : -eta, true, true);
}

// probit 上尾 Mills 比減去 m：r(m) - m = phi(m) / Phi(-m) - m > 0（m >= 8 用 Laplace 連分數，無相消與溢位）
inline double probit_tail_delta(double m) {
  if (!std::isfinite(m)) return 0.0;
  double acc = 0.0;
  for (int k = 16; k >= 1; --k) acc = (double) k / (m + acc);
  return acc;
}

// probit 擴充變數的條件平均 E[z | y, eta]（截斷常態平均，極端反向尾端保持嚴格正負號且不產生 NaN）
template <class B>
inline double probit_latent_mean(double y, double eta) {
  if (y > 0.5) {
    if (eta < -8.0) return probit_tail_delta(-eta);
    return eta + std::exp(B::dnorm(eta, true) - B::pnorm(eta, true, true));
  }
  if (eta > 8.0) return -probit_tail_delta(eta);
  return eta - std::exp(B::dnorm(eta, true) - B::pnorm(-eta, true, true));
}

// ---- 尾端穩定的版本（數值作法和 lumos 的 td_* 相同，torch 層與 C++ 層結果一致）----

// log(1 - exp(a))，a <= 0（Mächler 2012，在 -log 2 分段）
inline double log1mexp(double a) {
  return a > -0.6931471805599453 ? std::log(-std::expm1(a)) : std::log1p(-std::exp(a));
}

// log(Phi(b) - Phi(a))，a < b，可為 ±Inf。a + b > 0 時用對稱性翻到左半，避免 log Phi 下溢
template <class B>
inline double log_ndtr_diff(double a, double b) {
  if (!(b > a)) return neg_inf;
  if (std::isinf(a) && std::isinf(b)) return 0.0;
  if (std::isinf(a)) return B::pnorm(b, true, true);
  if (std::isinf(b)) return B::pnorm(-a, true, true);
  double hi = b, lo = a;
  if (a + b > 0) {
    hi = -a;
    lo = -b;
  }
  const double lh = B::pnorm(hi, true, true), ll = B::pnorm(lo, true, true);
  if (!std::isfinite(lh)) return neg_inf;
  const double diff = ll - lh;
  return diff >= 0.0 ? neg_inf : lh + log1mexp(diff);
}

// 截斷於 [lo, hi] 的常態
template <class B>
inline double lpdf_normal_trunc(double x, double mu, double sd, double lo, double hi) {
  if (x < lo || x > hi) return neg_inf;
  return lpdf_normal(x, mu, sd) - log_ndtr_diff<B>((lo - mu) / sd, (hi - mu) / sd);
}

// 設限常態：status 0 觀測、1 右設限（x 以上）、-1 左設限（x 以下）、2 區間 [lo, hi]
template <class B>
inline double lpdf_normal_cens(double x, double mu, double sd, double lo, double hi, int status) {
  if (status == 0) return lpdf_normal(x, mu, sd);
  if (status == 1) return B::pnorm(-(x - mu) / sd, true, true);
  if (status == -1) return B::pnorm((x - mu) / sd, true, true);
  return log_ndtr_diff<B>((lo - mu) / sd, (hi - mu) / sd);
}

// cloglog 二元：p = 1 - exp(-exp(eta))
inline double lpmf_bernoulli_cloglog(double x, double eta) {
  double log_p;
  if (eta < -9) {
    const double u = std::exp(eta);
    log_p = eta - u / 2 + u * u / 24;
  } else if (eta <= std::log(std::log(2.0))) {
    log_p = std::log(-std::expm1(-std::exp(eta)));
  } else if (eta <= 3.65) {
    log_p = std::log1p(-std::exp(-std::exp(eta)));
  } else {
    log_p = 0.0;
  }
  return x > 0.5 ? log_p : -std::exp(eta);
}

// Poisson，log 連結
template <class B>
inline double lpmf_poisson_log(double x, double log_lambda) {
  if (x < 0 || x != std::floor(x)) return neg_inf;
  return x * log_lambda - std::exp(log_lambda) - B::lgamma(x + 1);
}

// 負二項（log mu、log size），同 stats::dnbinom(x, size, mu = mu)
template <class B>
inline double lpmf_nbinom_log(double x, double log_mu, double log_size) {
  if (x < 0 || x != std::floor(x)) return neg_inf;
  const double size = std::exp(log_size);
  const double log_p_size = -log_add(0.0, log_mu - log_size);
  const double log_p_mu = -log_add(0.0, log_size - log_mu);
  return B::lgamma(x + size) - B::lgamma(size) - B::lgamma(x + 1) + size * log_p_size + x * log_p_mu;
}

}  // namespace libjaba
#endif
