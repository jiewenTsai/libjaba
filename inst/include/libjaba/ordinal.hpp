// 多類別題目被選到那一類的對數機率（一列、一個 eta）。
// type 0：部分給分（PCM／GPCM／TPPCM），log P(k) = sum_{h<k} disc_h (eta - cut_h) - logsumexp
// type 1：累積 logit，type 2：累積 probit，P(k) = F(cut_k - eta) - F(cut_{k-1} - eta)
// cut 與 disc 是長度 L 的陣列，元素間距 stride（column-major 矩陣的一列用 stride = 列數）；
// disc_stride = 0 表示所有步驟共用 disc[0]。k 是類別 1..L+1，呼叫端先檢查
#ifndef LIBJABA_ORDINAL_HPP
#define LIBJABA_ORDINAL_HPP

#include <cmath>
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
    return ua + std::log1p(-std::exp(ub - ua));
  }
  const double la = lower(a), lb = lower(b);
  return lb + std::log1p(-std::exp(la - lb));
}

}  // namespace libjaba
#endif
