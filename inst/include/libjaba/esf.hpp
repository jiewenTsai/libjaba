// 初等對稱函數（elementary symmetric functions）與 Rasch 家族的條件概似，在對數尺度計算
#ifndef LIBJABA_ESF_HPP
#define LIBJABA_ESF_HPP

#include <vector>
#include "math.hpp"

namespace libjaba {

// lg 是目前多項式係數的對數（長度 R），乘上一題的多項式 sum_{k=0}^{L} exp(le[k]) z^k
inline void log_esf_mul(std::vector<double>& lg, const double* le, int L) {
  std::vector<double> nw(lg.size() + L, neg_inf);
  for (size_t r = 0; r < lg.size(); r++) {
    if (lg[r] == neg_inf) continue;
    for (int k = 0; k <= L; k++) nw[r + k] = log_add(nw[r + k], lg[r] + le[k]);
  }
  lg.swap(nw);
}

// 一組題目的 log gamma_r，r = 0..(題數 L)。le 是 J x (L + 1) 的列優先陣列，
// le[i * (L + 1) + k] = -tau_ik（tau_i0 = 0）
inline std::vector<double> log_esf(const double* le, int L, const int* items, int n_items) {
  std::vector<double> lg(1, 0.0);
  for (int t = 0; t < n_items; t++) log_esf_mul(lg, le + items[t] * (L + 1), L);
  return lg;
}

// 步驟參數 delta（J x L，column-major）轉成 le，並回傳 -sum(delta * m)
inline double cml_prepare(const double* delta, const double* m, int J, int L, std::vector<double>& le) {
  le.assign(J * (L + 1), 0.0);
  double lin = 0;
  for (int i = 0; i < J; i++) {
    double acc = 0;
    for (int l = 0; l < L; l++) {
      acc += delta[i + l * J];
      le[i * (L + 1) + l + 1] = -acc;
      lin -= delta[i + l * J] * m[i + l * J];
    }
  }
  return lin;
}

}  // namespace libjaba
#endif
