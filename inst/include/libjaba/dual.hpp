#ifndef LIBJABA_DUAL_HPP
#define LIBJABA_DUAL_HPP

#include <cmath>
#include <limits>

namespace libjaba {

// 輕量堆疊前向微分雙數（零動態配置，供外層伴隨三階導數與交叉導數使用）
struct Dual {
  double v;
  double d;

  constexpr Dual() : v(0.0), d(0.0) {}
  constexpr Dual(double val) : v(val), d(0.0) {}
  constexpr Dual(double val, double der) : v(val), d(der) {}

  constexpr Dual operator+() const { return *this; }
  constexpr Dual operator-() const { return Dual(-v, -d); }

  Dual& operator+=(const Dual& rhs) { v += rhs.v; d += rhs.d; return *this; }
  Dual& operator-=(const Dual& rhs) { v -= rhs.v; d -= rhs.d; return *this; }
  Dual& operator*=(const Dual& rhs) { d = d * rhs.v + v * rhs.d; v *= rhs.v; return *this; }
  Dual& operator/=(const Dual& rhs) {
    const double inv = 1.0 / rhs.v;
    d = (d - v * inv * rhs.d) * inv;
    v *= inv;
    return *this;
  }
  Dual& operator+=(double rhs) { v += rhs; return *this; }
  Dual& operator-=(double rhs) { v -= rhs; return *this; }
  Dual& operator*=(double rhs) { v *= rhs; d *= rhs; return *this; }
  Dual& operator/=(double rhs) { const double inv = 1.0 / rhs; v *= inv; d *= inv; return *this; }
};

inline constexpr Dual operator+(const Dual& a, const Dual& b) { return Dual(a.v + b.v, a.d + b.d); }
inline constexpr Dual operator+(const Dual& a, double b) { return Dual(a.v + b, a.d); }
inline constexpr Dual operator+(double a, const Dual& b) { return Dual(a + b.v, b.d); }

inline constexpr Dual operator-(const Dual& a, const Dual& b) { return Dual(a.v - b.v, a.d - b.d); }
inline constexpr Dual operator-(const Dual& a, double b) { return Dual(a.v - b, a.d); }
inline constexpr Dual operator-(double a, const Dual& b) { return Dual(a - b.v, -b.d); }

inline constexpr Dual operator*(const Dual& a, const Dual& b) { return Dual(a.v * b.v, a.d * b.v + a.v * b.d); }
inline constexpr Dual operator*(const Dual& a, double b) { return Dual(a.v * b, a.d * b); }
inline constexpr Dual operator*(double a, const Dual& b) { return Dual(a * b.v, a * b.d); }

inline Dual operator/(const Dual& a, const Dual& b) {
  const double inv = 1.0 / b.v;
  const double q = a.v * inv;
  return Dual(q, (a.d - q * b.d) * inv);
}
inline Dual operator/(const Dual& a, double b) { const double inv = 1.0 / b; return Dual(a.v * inv, a.d * inv); }
inline Dual operator/(double a, const Dual& b) {
  const double inv = 1.0 / b.v;
  const double q = a * inv;
  return Dual(q, -q * inv * b.d);
}

namespace ad {

inline constexpr double val(double x) { return x; }
inline constexpr double val(const Dual& x) { return x.v; }

inline constexpr double der(double) { return 0.0; }
inline constexpr double der(const Dual& x) { return x.d; }

inline double exp(double x) { return std::exp(x); }
inline Dual exp(const Dual& x) {
  const double e = std::exp(x.v);
  return Dual(e, e * x.d);
}

inline double log(double x) { return std::log(x); }
inline Dual log(const Dual& x) { return Dual(std::log(x.v), x.d / x.v); }

inline double log1p(double x) { return std::log1p(x); }
inline Dual log1p(const Dual& x) { return Dual(std::log1p(x.v), x.d / (1.0 + x.v)); }

inline double expm1(double x) { return std::expm1(x); }
inline Dual expm1(const Dual& x) { return Dual(std::expm1(x.v), std::exp(x.v) * x.d); }

inline double sqrt(double x) { return std::sqrt(x); }
inline Dual sqrt(const Dual& x) {
  const double s = std::sqrt(x.v);
  return Dual(s, 0.5 * x.d / s);
}

inline double softplus(double x) {
  return x > 0.0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
}
inline Dual softplus(const Dual& x) {
  if (x.v > 0.0) {
    const double e = std::exp(-x.v);
    return Dual(x.v + std::log1p(e), (1.0 / (1.0 + e)) * x.d);
  } else {
    const double e = std::exp(x.v);
    return Dual(std::log1p(e), (e / (1.0 + e)) * x.d);
  }
}

inline double sigmoid(double x) {
  if (x >= 0.0) {
    const double e = std::exp(-x);
    return 1.0 / (1.0 + e);
  } else {
    const double e = std::exp(x);
    return e / (1.0 + e);
  }
}
inline Dual sigmoid(const Dual& x) {
  double p;
  if (x.v >= 0.0) {
    const double e = std::exp(-x.v);
    p = 1.0 / (1.0 + e);
  } else {
    const double e = std::exp(x.v);
    p = e / (1.0 + e);
  }
  return Dual(p, p * (1.0 - p) * x.d);
}

// 精確無消去 log(exp(a) - exp(b))，要求 a > b；若 a <= b 回傳 NaN
inline double logspace_sub(double a, double b) {
  const double u = b - a;
  if (!(u < 0.0)) return std::numeric_limits<double>::quiet_NaN();
  return a + std::log(-std::expm1(u));
}
inline Dual logspace_sub(const Dual& a, const Dual& b) {
  const double u = b.v - a.v;
  if (!(u < 0.0)) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return Dual(nan, nan);
  }
  const double q = -std::expm1(u);
  const double r = std::exp(u) / q;
  return Dual(a.v + std::log(q), a.d - r * (b.d - a.d));
}

}  // namespace ad
}  // namespace libjaba

#endif
