// 對數尺度的基本運算（不依賴後端）
#ifndef LIBJABA_MATH_HPP
#define LIBJABA_MATH_HPP

#include <cmath>
#include <limits>

namespace libjaba {

constexpr double neg_inf = -std::numeric_limits<double>::infinity();

// log(exp(a) + exp(b))
inline double log_add(double a, double b) {
  if (a == neg_inf) return b;
  if (b == neg_inf) return a;
  return a > b ? a + std::log1p(std::exp(b - a)) : b + std::log1p(std::exp(a - b));
}

// log(1 + exp(x))
inline double softplus(double x) { return (x > 0 ? x : 0.0) + std::log1p(std::exp(-std::fabs(x))); }

// Pólya–Gamma PG(size, eta) 的平均 size tanh(eta / 2) / (2 eta)；eta 近 0 時是 size / 4
inline double pg_mean(double eta, double size = 1.0) {
  return std::fabs(eta) < 1e-6 ? size / 4.0 : size * std::tanh(eta / 2.0) / (2.0 * eta);
}

}  // namespace libjaba
#endif
