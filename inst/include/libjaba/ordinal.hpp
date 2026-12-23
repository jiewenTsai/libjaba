// 多類別題目被選到那一類的對數機率（一列、一個 eta）。
// type 0：部分給分（PCM／GPCM／TPPCM），log P(k) = sum_{h<k} disc_h (eta - cut_h) - logsumexp
// type 1：累積 logit，type 2：累積 probit，P(k) = F(cut_k - eta) - F(cut_{k-1} - eta)
// cut 與 disc 是長度 L 的陣列，元素間距 stride（column-major 矩陣的一列用 stride = 列數）；
// disc_stride = 0 表示所有步驟共用 disc[0]。k 是類別 1..L+1，呼叫端先檢查
#ifndef LIBJABA_ORDINAL_HPP
#define LIBJABA_ORDINAL_HPP

#include <cmath>
#include "dist.hpp"
#include "math.hpp"

namespace libjaba {

template <class B>
double ordinal_logp(int type, double eta, const double* cut, long stride, const double* disc, long disc_stride,
                    int L, int k) {
  if (type == 0) {
    double cum = 0, chosen = 0, vmax = 0;
    for (int h = 0; h < L; h++) {
      cum += disc[h * disc_stride] * (eta - cut[h * stride]);
      if (cum > vmax) vmax = cum;
      if (h + 2 == k) chosen = cum;
    }
    double s = std::exp(-vmax);
    cum = 0;
    for (int h = 0; h < L; h++) {
      cum += disc[h * disc_stride] * (eta - cut[h * stride]);
      s += std::exp(cum - vmax);
    }
    return chosen - (vmax + std::log(s));
  }
  const bool logit = type == 1;
  auto lower = [&](double z) { return logit ? B::plogis(z, true, true) : B::pnorm(z, true, true); };
  auto upper = [&](double z) { return logit ? B::plogis(z, false, true) : B::pnorm(z, false, true); };
  if (k == 1) return lower(cut[0] - eta);
  if (k == L + 1) return upper(cut[(L - 1) * stride] - eta);
  const double a = cut[(k - 2) * stride] - eta, b = cut[(k - 1) * stride] - eta;
  if (!(b > a)) return neg_inf;
  if (a > 0) {
    const double ua = upper(a), ub = upper(b);
    if (!std::isfinite(ua)) return neg_inf;
    const double diff = ub - ua;
    return diff >= 0.0 ? neg_inf : ua + log1mexp(diff);
  }
  const double la = lower(a), lb = lower(b);
  if (!std::isfinite(lb)) return neg_inf;
  const double diff = la - lb;
  return diff >= 0.0 ? neg_inf : lb + log1mexp(diff);
}

// 累積模型（GRM）一列的對數機率與一、二階導數：P = F(b) - F(a)，b = cut_k - eta，a = cut_{k-1} - eta。
// 最低一類沒有 a，最高一類沒有 b。所有分支皆消去 0/0 與 Inf - Inf。
struct CumTerms {
  double logp, sa, sb;
  double haa, hbb, hab;
};

template <class M>
inline CumTerms cum_terms(bool logit, bool has_a, bool has_b, double a, double b) {
  CumTerms o = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if ((has_a && std::isnan(a)) || (has_b && std::isnan(b))) {
    o.logp = o.sa = o.sb = o.haa = o.hbb = o.hab = std::numeric_limits<double>::quiet_NaN();
    return o;
  }
  if (has_a && has_b && !(b > a)) {
    o.logp = neg_inf;
    return o;
  }
  if (logit) {
    const double pa = has_a ? softplus(a) : 0.0, pb = has_b ? softplus(b) : 0.0;
    const double Fa = has_a ? std::exp(a - pa) : 0.0, Fb = has_b ? std::exp(b - pb) : 1.0;
    const double fa = has_a ? Fa * std::exp(-pa) : 0.0, fb = has_b ? Fb * std::exp(-pb) : 0.0;
    if (!has_a) {
      o.logp = b - pb;
      o.sb = std::exp(-pb);
      o.hbb = -fb;
    } else if (!has_b) {
      o.logp = -pa;
      o.sa = -Fa;
      o.haa = -fa;
    } else {
      const double d = b - a;
      const double gap = -std::expm1(-d);
      const double log_gap = d > 0.6931471805599453 ? std::log1p(-std::exp(-d)) : std::log(gap);
      const double inv = std::exp(-d) / gap;
      const double q = inv / gap;
      o.logp = b - pb - pa + log_gap;
      o.sb = std::exp(-pb) + inv;
      o.sa = -Fa - inv;
      o.haa = -fa - q;
      o.hbb = -fb - q;
      o.hab = q;
    }
    return o;
  }
  // probit
  if (!has_a) {
    o.logp = M::pnorm(b, true, true);
    if (b < -8.0) {
      const double m = -b, d = probit_tail_delta(m);
      o.sb = m + d;
      o.hbb = -o.sb * d;
    } else if (std::isfinite(o.logp)) {
      o.sb = std::exp(-log_sqrt_2pi - 0.5 * b * b - o.logp);
      o.hbb = -b * o.sb - o.sb * o.sb;
    }
    return o;
  }
  if (!has_b) {
    o.logp = M::pnorm(a, false, true);
    if (a > 8.0) {
      const double d = probit_tail_delta(a);
      o.sa = -(a + d);
      o.haa = o.sa * d;
    } else if (std::isfinite(o.logp)) {
      o.sa = -std::exp(-log_sqrt_2pi - 0.5 * a * a - o.logp);
      o.haa = -a * o.sa - o.sa * o.sa;
    }
    return o;
  }
  o.logp = log_ndtr_diff<M>(a, b);
  if (!std::isfinite(o.logp)) {
    // 兩個切點都在極遠同側尾端且 Phi(b) == Phi(a) 下溢：以區間近似保持有限且凹的導數，避免 NaN
    if (a > 0.0) {
      const double d = probit_tail_delta(a);
      o.sa = -(a + d) - 1.0 / (b - a);
      o.sb = 1.0 / (b - a);
    } else {
      const double m = -b, d = probit_tail_delta(m);
      o.sb = (m + d) + 1.0 / (b - a);
      o.sa = -1.0 / (b - a);
    }
    const double q = 1.0 / ((b - a) * (b - a));
    o.haa = -1.0 - q;
    o.hbb = -1.0 - q;
    o.hab = q;
    return o;
  }
  const double ra = std::exp(-log_sqrt_2pi - 0.5 * a * a - o.logp);
  const double rb = std::exp(-log_sqrt_2pi - 0.5 * b * b - o.logp);
  if (std::isfinite(ra) && std::isfinite(rb)) {
    o.sa = -ra;
    o.sb = rb;
    o.haa = a * ra - ra * ra;
    o.hbb = -b * rb - rb * rb;
    o.hab = -o.sa * o.sb;
  }
  return o;
}

}  // namespace libjaba
#endif
