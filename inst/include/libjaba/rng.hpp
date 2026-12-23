// 隨機抽樣器。全部是以後端 B 為樣板參數的函數：B 提供 unif()、norm()、exp()、gamma(shape, scale)、
// pnorm(x, lower, log_p)、qnorm(p, lower, log_p)。R 用 libjaba/backend_r.hpp 的 RBackend。
// 演算法從 birtRcpp（jiewenTsai/birtRcpp, src/rng.cpp）搬來，經 jaba.cond 使用，未改動。
//
// Pólya–Gamma 抽樣器（pg_coef、pg_mass_exp、pg_tinvgauss、rpg1）譯自 Julia 套件 PolyaGammaSamplers.jl 0.1.0
// 的 src/polyagammapswsampler.jl（acoef、mass_texpon、rtigauss、rpg_devroye_1）：
// Copyright (c) 2021 Iván Gutiérrez and contributors，MIT 授權。birtRcpp 的 Julia 前身用那個套件抽 Pólya–Gamma，
// 搬到 Rcpp 時照它改寫。那個套件的寫法又跟著 R 套件 BayesLogit：
// (C) Nicholas Polson, James Scott, Jesse Windle, 2012-2019，GPL 第 3 版以上。
// birtRcpp 與 libjaba 的改動（2026）：改成以亂數後端為樣板參數的 C++ 函數，級數項改在對數尺度算，
// 加上極大值與非有限值的防護和拒絕次數上限。兩份聲明與 MIT 授權全文在 inst/COPYRIGHTS。
#ifndef LIBJABA_RNG_HPP
#define LIBJABA_RNG_HPP

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include "math.hpp"

namespace libjaba {

namespace detail {

constexpr double pg_t = 0.64;
constexpr double pi = 3.141592653589793238462643383280;

// J* 密度級數的第 n 項
inline double pg_coef(int n, double x) {
  double k = (n + 0.5) * pi;
  if (x > pg_t) return k * std::exp(-0.5 * k * k * x);
  if (x <= 0) return 0.0;
  return std::exp(-1.5 * (std::log(0.5 * pi) + std::log(x)) + std::log(k) - 2.0 * (n + 0.5) * (n + 0.5) / x);
}

// 提議分配裡指數那一塊的機率
template <class B>
double pg_mass_exp(double z) {
  if (z > 1e150) return 1.0;
  double fz = 0.125 * pi * pi + 0.5 * z * z;
  double b = std::sqrt(1.0 / pg_t) * (pg_t * z - 1.0);
  double a = -std::sqrt(1.0 / pg_t) * (pg_t * z + 1.0);
  double x0 = std::log(fz) + fz * pg_t;
  double xb = x0 - z + B::pnorm(b, true, true);
  double xa = x0 + z + B::pnorm(a, true, true);
  return 1.0 / (1.0 + 4.0 / pi * (std::exp(xb) + std::exp(xa)));
}

// 截在 (0, t) 的逆高斯(1 / z, 1)
template <class B>
double pg_tinvgauss(double z) {
  double mu = 1.0 / z, x = pg_t + 1.0;
  if (mu > pg_t) {
    double alpha = 0.0;
    while (B::unif() > alpha) {
      double e1 = B::exp(), e2 = B::exp();
      while (e1 * e1 > 2.0 * e2 / pg_t) { e1 = B::exp(); e2 = B::exp(); }
      x = pg_t / ((1.0 + pg_t * e1) * (1.0 + pg_t * e1));
      alpha = std::exp(-0.5 * z * z * x);
    }
  } else {
    while (x > pg_t) {
      double y = B::norm(); y *= y;
      x = mu + 0.5 * mu * mu * y - 0.5 * mu * std::sqrt(4.0 * mu * y + (mu * y) * (mu * y));
      if (B::unif() > mu / (mu + x)) x = mu * mu / x;
    }
  }
  return x;
}

}  // namespace detail

// Pólya–Gamma PG(1, z)：PG(1, z) = J*(1, z / 2) / 4，J* 用 Devroye 的方法抽
// （Polson, Scott & Windle, 2013, Section 4）。z 不是有限值時丟 std::domain_error
template <class B>
double rpg1(double z) {
  if (!std::isfinite(z))
    throw std::domain_error("non-finite linear predictor in the Polya-Gamma step: a parameter diverged (e.g. a "
                            "discrimination, a variance going to 0 or a person value running off); check the data "
                            "(items without variation, extreme times) or simplify the model");
  z = std::fabs(z) * 0.5;
  if (!std::isfinite(z)) throw std::domain_error("rpg1: z must be finite");
  if (z > 1e12) return 0.25 / z;
  double fz = 0.125 * detail::pi * detail::pi + 0.5 * z * z;
  const double mass_exp = detail::pg_mass_exp<B>(z);  // 拒絕迴圈裡不變，先算一次
  for (int tries = 0; tries < 100000; ++tries) {
    double x = (B::unif() < mass_exp) ? detail::pg_t + B::exp() / fz : detail::pg_tinvgauss<B>(z);
    double s = detail::pg_coef(0, x), y = B::unif() * s;
    for (int n = 1; n < 1000; ++n) {
      if (n % 2 == 1) { s -= detail::pg_coef(n, x); if (y <= s) return 0.25 * x; }
      else            { s += detail::pg_coef(n, x); if (y > s) break; }
    }
  }
  throw std::runtime_error("Polya-Gamma sampler did not accept a draw (z = " + std::to_string(2.0 * z) + ")");
}

// PG(n, z)，n 是正整數：n 個 PG(1, z) 的和
template <class B>
double rpg(int n, double z) {
  double w = 0;
  for (int h = 0; h < n; ++h) w += rpg1<B>(z);
  return w;
}

// N(mu, sd^2) 截在 (lo, hi)，lo、hi 可以是 -Inf、Inf。反函數法，尾端在對數尺度
template <class B>
double rtnorm(double mu, double sd, double lo, double hi) {
  double a = (lo - mu) / sd, b = (hi - mu) / sd, u = B::unif(), x;
  if (a >= 0) {
    double la = B::pnorm(a, false, true), lb = B::pnorm(b, false, true);
    x = B::qnorm(la + std::log1p(-u * (1.0 - std::exp(lb - la))), false, true);
  } else if (b <= 0) {
    double la = B::pnorm(a, true, true), lb = B::pnorm(b, true, true);
    x = B::qnorm(lb + std::log1p(-u * (1.0 - std::exp(la - lb))), true, true);
  } else {
    double pa = B::pnorm(a, true, false), pb = B::pnorm(b, true, false);
    x = B::qnorm(pa + u * (pb - pa), true, false);
  }
  x = std::min(std::max(x, a), b);
  return mu + sd * x;
}

// 逆高斯(mu, lambda)（Michael, Schucany & Haas, 1976），有理化的寫法避免 z 大時相消
template <class B>
double rinvgauss(double mu, double lambda) {
  double y = B::norm(); y *= y;
  if (y == 0.0) return mu;
  double z = mu * y / lambda;
  if (z > 1e150) return lambda / y;
  double x = mu / (1.0 + 0.5 * z + std::sqrt(z + 0.25 * z * z));
  return (B::unif() <= mu / (mu + x)) ? x : mu * mu / x;
}

// 逆 Gamma(shape, scale)：1 / Gamma(shape, rate = scale)
template <class B>
double rinvgamma(double shape, double scale) { return 1.0 / B::gamma(shape, 1.0 / scale); }

}  // namespace libjaba
#endif
