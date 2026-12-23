// 純 C++ 的分配函數（不碰 R），給多緒的 worker 用。pnorm 是 R nmath/pnorm.c 的 Cody（1969）演算法，
// qnorm 是 R nmath/qnorm.c 的 Wichura（1988）AS241，兩者都照 R 的對數尺度處理移植（R 與 libjaba 都是 GPL）。
// 數值和 R 的 pnorm()、qnorm() 相同到捨入誤差（tests/testthat/test-pure.R）。
// Rmath 本身在實務上可以多緒呼叫，但 R 不保證；這個後端讓 worker 完全不依賴它。
//
// pnorm.c: Copyright (C) 2000-2024 The R Core Team, Copyright (C) 2003 The R Foundation, Copyright (C) 1998 Ross Ihaka.
// qnorm.c: Copyright (C) 2000--2023 The R Core Team, Copyright (C) 1998 Ross Ihaka,
//          based on AS 241 (C) 1988 Royal Statistical Society.
// R 的 Mathlib 是 GPL 第 2 版以上，這裡照第 3 版以上使用。libjaba 的改動（2026）：改成不呼叫 R 的
// 標頭函數，平均數與標準差固定為 0 與 1。這個檔其餘的部分是 libjaba 的，Copyright (C) 2026 Jie-Wen Tsai。
#ifndef LIBJABA_MATH_PURE_HPP
#define LIBJABA_MATH_PURE_HPP

#include <cfloat>
#include <cmath>
#include <limits>

namespace libjaba {

namespace pure_detail {

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();
constexpr double one_sqrt_2pi = 0.398942280401432677939946059934;
constexpr double ln_sqrt_2pi = 0.918938533204672741780329736406;

// 回傳下尾與上尾（log_p 時是對數）
inline void pnorm_both(double x, double& cum, double& ccum, bool lower, bool upper, bool log_p) {
  static const double a[5] = {2.2352520354606839287, 161.02823106855587881, 1067.6894854603709582,
                              18154.981253343561249, 0.065682337918207449113};
  static const double b[4] = {47.20258190468824187, 976.09855173777669322, 10260.932208618978205,
                              45507.789335026729956};
  static const double c[9] = {0.39894151208813466764, 8.8831497943883759412, 93.506656132177855979,
                              597.27027639480026226,  2494.5375852903726711, 6848.1904505362823326,
                              11602.651437647350124,  9842.7148383839780218, 1.0765576773720192317e-8};
  static const double d[8] = {22.266688044328115691, 235.38790178262499861, 1519.377599407554805,
                              6485.558298266760755,  18615.571640885098091, 34900.952721145977266,
                              38912.003286093271411, 19685.429676859990727};
  static const double p[6] = {0.21589853405795699,     0.1274011611602473639, 0.022235277870649807,
                              0.001421619193227893466, 2.9112874951168792e-5, 0.02307344176494017303};
  static const double q[5] = {1.28426009614491121, 0.468238212480865118, 0.0659881378689285515,
                              0.00378239633202758244, 7.29751555083966205e-5};
  const double eps = DBL_EPSILON * 0.5;
  double xden, xnum, temp, del, xsq, y = std::fabs(x);
  auto do_del = [&](double X) {
    xsq = std::trunc(X * 16) / 16;
    del = (X - xsq) * (X + xsq);
    if (log_p) {
      cum = (-xsq * std::ldexp(xsq, -1)) - std::ldexp(del, -1) + std::log(temp);
      if ((lower && x > 0.) || (upper && x <= 0.))
        ccum = std::log1p(-std::exp(-xsq * std::ldexp(xsq, -1)) * std::exp(-std::ldexp(del, -1)) * temp);
    } else {
      cum = std::exp(-xsq * std::ldexp(xsq, -1)) * std::exp(-std::ldexp(del, -1)) * temp;
      ccum = 1.0 - cum;
    }
  };
  auto swap_tail = [&]() {
    if (x > 0.) {
      temp = cum;
      if (lower) cum = ccum;
      ccum = temp;
    }
  };
  if (y <= 0.67448975) {
    if (y > eps) {
      xsq = x * x;
      xnum = a[4] * xsq;
      xden = xsq;
      for (int i = 0; i < 3; ++i) {
        xnum = (xnum + a[i]) * xsq;
        xden = (xden + b[i]) * xsq;
      }
    } else {
      xnum = xden = 0.0;
    }
    temp = x * (xnum + a[3]) / (xden + b[3]);
    if (lower) cum = 0.5 + temp;
    if (upper) ccum = 0.5 - temp;
    if (log_p) {
      if (lower) cum = std::log(cum);
      if (upper) ccum = std::log(ccum);
    }
  } else if (y <= 5.656854249492380195206754896838) {
    xnum = c[8] * y;
    xden = y;
    for (int i = 0; i < 7; ++i) {
      xnum = (xnum + c[i]) * y;
      xden = (xden + d[i]) * y;
    }
    temp = (xnum + c[7]) / (xden + d[7]);
    do_del(y);
    swap_tail();
  } else if ((log_p && y < 1e170) || (lower && -38.4674 < x && x < 8.2924) || (upper && -8.2924 < x && x < 38.4674)) {
    xsq = 1.0 / (x * x);
    xnum = p[5] * xsq;
    xden = xsq;
    for (int i = 0; i < 4; ++i) {
      xnum = (xnum + p[i]) * xsq;
      xden = (xden + q[i]) * xsq;
    }
    temp = xsq * (xnum + p[4]) / (xden + q[4]);
    temp = (one_sqrt_2pi - temp) / y;
    do_del(x);
    swap_tail();
  } else {
    const double d1 = log_p ? 0.0 : 1.0, d0 = log_p ? -inf : 0.0;
    if (x > 0) {
      cum = d1;
      ccum = d0;
    } else {
      cum = d0;
      ccum = d1;
    }
  }
}

inline double pnorm(double x, bool lower, bool log_p) {
  if (std::isnan(x)) return x;
  double cum = 0, ccum = 0;
  pnorm_both(x, cum, ccum, lower, !lower, log_p);
  return lower ? cum : ccum;
}

inline double qnorm(double p, bool lower, bool log_p) {
  if (std::isnan(p)) return p;
  if (log_p) {
    if (p > 0) return nan;
    if (p == 0) return lower ? inf : -inf;
    if (p == -inf) return lower ? -inf : inf;
  } else {
    if (p < 0 || p > 1) return nan;
    if (p == 0) return lower ? -inf : inf;
    if (p == 1) return lower ? inf : -inf;
  }
  const double p_ = log_p ? (lower ? std::exp(p) : -std::expm1(p)) : (lower ? p : 0.5 - p + 0.5);
  const double q = p_ - 0.5;
  double r, val;
  if (std::fabs(q) <= .425) {
    r = .180625 - q * q;
    return q * (((((((r * 2509.0809287301226727 + 33430.575583588128105) * r + 67265.770927008700853) * r +
                    45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r +
                 133.14166789178437745) * r + 3.387132872796366608) /
           (((((((r * 5226.495278852545925 + 28729.085735721942674) * r + 39307.89580009271061) * r +
                21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r +
             42.313330701600911252) * r + 1.);
  }
  double lp;
  if (log_p && ((lower && q <= 0) || (!lower && q > 0))) {
    lp = p;
  } else {
    const double cp = log_p ? (lower ? -std::expm1(p) : std::exp(p)) : (lower ? 0.5 - p + 0.5 : p);
    lp = std::log((q > 0) ? cp : p_);
  }
  r = std::sqrt(-lp);
  if (r <= 5.) {
    r += -1.6;
    val = (((((((r * 7.7454501427834140764e-4 + .0227238449892691845833) * r + .24178072517745061177) * r +
               1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r +
            4.6303378461565452959) * r + 1.42343711074968357734) /
          (((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r + .0151986665636164571966) * r +
               .14810397642748007459) * r + .68976733498510000455) * r + 1.6763848301838038494) * r +
            2.05319162663775882187) * r + 1.);
  } else if (r >= 816) {
    val = r * 1.41421356237309504880;
  } else {
    r += -5.;
    val = (((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r + .0012426609473880784386) * r +
               .026532189526576123093) * r + .29656057182850489123) * r + 1.7848265399172913358) * r +
            5.4637849111641143699) * r + 6.6579046435011037772) /
          (((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r +
               7.868691311456132591e-4) * r + .0148753612908506148525) * r + .13692988092273580531) * r +
            .59983220655588793769) * r + 1.);
    // 很遠的尾巴：在對數尺度上用牛頓法修正（R 4.3 起的作法相同精神），x 是小的那一尾
    if (log_p || r > 22) {
      double x = -val;
      for (int it = 0; it < 4; ++it) {
        double cum, ccum;
        pnorm_both(x, cum, ccum, true, false, true);
        const double ld = -0.5 * x * x - ln_sqrt_2pi;
        const double step = (cum - lp) * std::exp(cum - ld);
        x -= step;
        if (std::fabs(step) < 1e-15 * std::fabs(x)) break;
      }
      val = -x;
    }
  }
  if (q < 0.0) val = -val;
  return val;
}

inline double log1pexp(double x) {
  if (x <= 18.) return std::log1p(std::exp(x));
  if (x > 33.3) return x;
  return x + std::exp(-x);
}

}  // namespace pure_detail

// 純數學後端：沒有亂數（要亂數時配 StreamBackend<PureMath>）
struct PureMath {
  static double pnorm(double x, bool lower, bool log_p) { return pure_detail::pnorm(x, lower, log_p); }
  static double qnorm(double p, bool lower, bool log_p) { return pure_detail::qnorm(p, lower, log_p); }
  static double plogis(double x, bool lower, bool log_p) {
    if (std::isnan(x)) return x;
    const double z = lower ? -x : x;
    return log_p ? -pure_detail::log1pexp(z) : 1.0 / (1.0 + std::exp(z));
  }
  static double dnorm(double x, bool log_p) {
    const double l = -0.5 * x * x - pure_detail::ln_sqrt_2pi;
    return log_p ? l : std::exp(l);
  }
  static double lgamma(double x) { return std::lgamma(x); }
  static double lchoose(double n, double k) { return std::lgamma(n + 1) - std::lgamma(k + 1) - std::lgamma(n - k + 1); }
};

}  // namespace libjaba
#endif
