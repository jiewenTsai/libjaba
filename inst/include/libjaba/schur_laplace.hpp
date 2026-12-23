#ifndef LIBJABA_SCHUR_LAPLACE_HPP
#define LIBJABA_SCHUR_LAPLACE_HPP

#include <armadillo>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <libjaba/dual.hpp>

namespace libjaba {

// 純 Laplace 二部圖 Schur 補數引擎（純 C++17，對應 jaba 的 CCREM / 單雙區塊純 Laplace 模式）
// 支援：
//   - 1-block（I == 0）：H11 嚴格對角
//   - 2-block 二部圖（P >= I > 0）：H11 對角、H12 稠密 P x I、H22 對角／稠密 I x I，以 Schur 補數 S = H22 - H12^T H11^{-1} H12 精確求解
//   - 觀測家族：Bernoulli logit (0/0), Poisson log (0/1), Normal (0/2), Partial Credit (1/L), Ordered Logit GRM (2/L)
//   - 內層融合阻尼 Schur Newton（零 R<->C++ 往返）+ 精確 Dual 伴隨外層梯度（僅需 W11 對角、W12、W22，記憶體 O(P*I + I^2)）

static constexpr int SL_MAX_L = 16;

struct SchurLaplaceData {
  int P;          // 區塊 1 維度（大區塊，對角 H11）
  int I;          // 區塊 2 維度（小區塊，0 表示單區塊）
  int M;          // 觀測列數
  int p_phi;      // 統一外層參數向量長度
  int fam_type;   // 0 = GLM, 1 = PARTIAL_CREDIT, 2 = ORDERED_LOGIT
  int sub_fam;    // fam_type==0: 0=Bern, 1=Pois, 2=Norm; fam_type==1/2: L
  int sig_e_phi;  // Normal 殘差 SD 在 phi 的索引（-1 表示常數）
  double sig_e_const;

  const int* u1_idx;       // [M] 0..P-1（-1 表示無）
  const double* u1_coef;   // [M]
  const int* u2_idx;       // [M] 0..I-1（-1 表示無）
  const double* u2_coef;   // [M]

  const double* y;         // [M]
  const double* y_const;   // [M]
  const double* offset;    // [M]

  // 固定效果加法項（CSR，長度 M+1）
  const int* fix_ptr;      // [M + 1]
  const int* fix_phi;      // [nnz]
  const double* fix_val;   // [nnz]

  // 可選外層斜率 disc（0=CONST, 1=PHI, 2=EXP_PHI）
  const int* disc_kind;    // [M]（NULL 表示常數 1）
  const int* disc_idx;     // [M]
  const double* disc_val;  // [M]

  // PC / GRM 切點與（PC 用）步驟斜率（皆為 [M * L] 列主序，僅含 CONST / PHI / EXP_PHI）
  const int* cut_kind;
  const int* cut_idx;
  const double* cut_val;
  const int* sdisc_kind;
  const int* sdisc_idx;
  const double* sdisc_val;
};

struct SchurLaplaceResult {
  bool ok;
  int iters;
  double fn;
  double f_val;
  double log_det_h;
  arma::vec u1;
  arma::vec u2;
  arma::vec gr_phi;
  arma::vec gr_mu1;
  arma::vec gr_ls1;
  arma::vec gr_mu2;
  arma::vec gr_ls2;
};

namespace sl_detail {

template <typename T>
inline T make_seed(double v, double d) { return T(v); }
template <>
inline Dual make_seed<Dual>(double v, double d) { return Dual(v, d); }

template <typename T>
inline T eval_outer_arg(int kind, int idx, double cval, const double* phi, int phi_seed) {
  switch (kind) {
    case 0: return T(cval);
    case 1: return make_seed<T>(phi[idx], idx == phi_seed ? 1.0 : 0.0);
    case 2: return ad::exp(make_seed<T>(phi[idx], idx == phi_seed ? 1.0 : 0.0));
    default: return T(cval);
  }
}

// 針對純量線性預測器 eta 算單列的 (l0, l1 = d l0 / d eta, l2 = -d^2 l0 / d eta^2)
// 模板化於 T（double 或 Dual）：
//   - 用 T = Dual seed eta -> 得 l2.d = d(l2)/d(eta) = -d^3 l0 / d eta^3！
//   - 用 T = Dual seed phi_m -> 得 l0.d, l1.d, l2.d 對外層參數的精確導數！
template <typename T>
inline void eval_scalar_dens(const SchurLaplaceData& dat, int r, const T& eta,
                             const double* phi, int phi_seed,
                             T& l0, T& l1, T& l2) {
  if (dat.fam_type == 0) {
    const double yr = dat.y[r];
    if (dat.sub_fam == 0) {
      const T p = ad::sigmoid(eta);
      l0 = yr * eta - ad::softplus(eta);
      l1 = yr - p;
      l2 = p * (1.0 - p);
    } else if (dat.sub_fam == 1) {
      const T mu = ad::exp(eta);
      l0 = yr * eta - mu + dat.y_const[r];
      l1 = yr - mu;
      l2 = mu;
    } else {
      const T se = dat.sig_e_phi >= 0
        ? make_seed<T>(phi[dat.sig_e_phi], dat.sig_e_phi == phi_seed ? 1.0 : 0.0)
        : T(dat.sig_e_const);
      const T iv = 1.0 / (se * se);
      const T diff = yr - eta;
      static constexpr double half_log2pi = 0.91893853320467274178;
      l0 = -0.5 * diff * diff * iv - ad::log(se) - half_log2pi;
      l1 = diff * iv;
      l2 = iv;
    }
    return;
  }

  if (dat.fam_type == 1) {
    const int L = dat.sub_fam;
    const int yk = static_cast<int>(dat.y[r]) - 1;
    const std::size_t off = static_cast<std::size_t>(r) * L;
    T z[SL_MAX_L + 1], A_cum[SL_MAX_L + 1];
    z[0] = T(0.0);
    A_cum[0] = T(0.0);
    double mz = 0.0;
    for (int h = 0; h < L; ++h) {
      const T bh = eval_outer_arg<T>(dat.cut_kind[off + h], dat.cut_idx[off + h], dat.cut_val[off + h], phi, phi_seed);
      const T ah = eval_outer_arg<T>(dat.sdisc_kind[off + h], dat.sdisc_idx[off + h], dat.sdisc_val[off + h], phi, phi_seed);
      z[h + 1] = z[h] + ah * (eta - bh);
      A_cum[h + 1] = A_cum[h] + ah;
      if (ad::val(z[h + 1]) > mz) mz = ad::val(z[h + 1]);
    }
    T ez[SL_MAX_L + 1], sum_e = T(0.0);
    for (int c = 0; c <= L; ++c) {
      ez[c] = ad::exp(z[c] - mz);
      sum_e += ez[c];
    }
    const T inv_se = 1.0 / sum_e;
    l0 = z[yk] - (mz + ad::log(sum_e));
    T mean_A = T(0.0), mean_A2 = T(0.0);
    for (int c = 0; c <= L; ++c) {
      const T pc = ez[c] * inv_se;
      mean_A += pc * A_cum[c];
      mean_A2 += pc * A_cum[c] * A_cum[c];
    }
    l1 = A_cum[yk] - mean_A;
    l2 = mean_A2 - mean_A * mean_A;
    return;
  }

  // fam_type == 2: ORDERED_LOGIT (GRM)
  const int L = dat.sub_fam;
  const int yk = static_cast<int>(dat.y[r]) - 1;
  const std::size_t off = static_cast<std::size_t>(r) * L;
  if (yk == 0) {
    const T c0 = eval_outer_arg<T>(dat.cut_kind[off], dat.cut_idx[off], dat.cut_val[off], phi, phi_seed);
    const T u = c0 - eta;
    const T su = ad::sigmoid(u);
    l0 = -ad::softplus(-u);
    l1 = su - 1.0;
    l2 = su * (1.0 - su);
  } else if (yk == L) {
    const T cL = eval_outer_arg<T>(dat.cut_kind[off + L - 1], dat.cut_idx[off + L - 1], dat.cut_val[off + L - 1], phi, phi_seed);
    const T w = cL - eta;
    const T sw = ad::sigmoid(w);
    l0 = -ad::softplus(w);
    l1 = sw;
    l2 = sw * (1.0 - sw);
  } else {
    const T cu = eval_outer_arg<T>(dat.cut_kind[off + yk], dat.cut_idx[off + yk], dat.cut_val[off + yk], phi, phi_seed);
    const T cv = eval_outer_arg<T>(dat.cut_kind[off + yk - 1], dat.cut_idx[off + yk - 1], dat.cut_val[off + yk - 1], phi, phi_seed);
    const T u = cu - eta;
    const T w = cv - eta;
    l0 = ad::logspace_sub(u, w) - ad::softplus(u) - ad::softplus(w);
    if (!std::isfinite(ad::val(l0))) {
      const T nan = T(std::numeric_limits<double>::quiet_NaN());
      l1 = nan; l2 = nan;
      return;
    }
    const T su = ad::sigmoid(u);
    const T sw = ad::sigmoid(w);
    // 已驗證：(r 消去) d l0 / d eta = su + sw - 1，-d^2 l0 / d eta^2 = su(1-su) + sw(1-sw)
    l1 = su + sw - 1.0;
    l2 = su * (1.0 - su) + sw * (1.0 - sw);
  }
}

template <typename T>
inline void eval_row_eta(const SchurLaplaceData& dat, int r,
                         const arma::vec& u1, const arma::vec& u2,
                         const double* phi, int phi_seed,
                         T& a_val, T& eta_val) {
  T fix_eta = T(dat.offset[r]);
  if (dat.fix_ptr) {
    for (int q = dat.fix_ptr[r]; q < dat.fix_ptr[r + 1]; ++q) {
      const int pid = dat.fix_phi[q];
      fix_eta += dat.fix_val[q] * make_seed<T>(phi[pid], pid == phi_seed ? 1.0 : 0.0);
    }
  }
  a_val = dat.disc_kind
    ? eval_outer_arg<T>(dat.disc_kind[r], dat.disc_idx[r], dat.disc_val[r], phi, phi_seed)
    : T(1.0);
  double u_lin = 0.0;
  const int p = dat.u1_idx[r];
  if (p >= 0) u_lin += dat.u1_coef[r] * u1[p];
  const int i = dat.u2_idx[r];
  if (i >= 0) u_lin += dat.u2_coef[r] * u2[i];
  eta_val = fix_eta + a_val * u_lin;
}

inline int collect_row_phis(const SchurLaplaceData& dat, int r, int* out_buf) {
  int cnt = 0;
  auto push_u = [&](int idx) {
    if (idx < 0) return;
    for (int i = 0; i < cnt; ++i) if (out_buf[i] == idx) return;
    out_buf[cnt++] = idx;
  };
  if (dat.fix_ptr) {
    for (int q = dat.fix_ptr[r]; q < dat.fix_ptr[r + 1]; ++q) push_u(dat.fix_phi[q]);
  }
  if (dat.disc_kind && (dat.disc_kind[r] == 1 || dat.disc_kind[r] == 2)) push_u(dat.disc_idx[r]);
  if (dat.fam_type == 0) {
    if (dat.sub_fam == 2 && dat.sig_e_phi >= 0) push_u(dat.sig_e_phi);
  } else if (dat.fam_type == 1) {
    const int L = dat.sub_fam;
    const std::size_t off = static_cast<std::size_t>(r) * L;
    for (int h = 0; h < L; ++h) {
      if (dat.cut_kind[off + h] == 1 || dat.cut_kind[off + h] == 2) push_u(dat.cut_idx[off + h]);
      if (dat.sdisc_kind[off + h] == 1 || dat.sdisc_kind[off + h] == 2) push_u(dat.sdisc_idx[off + h]);
    }
  } else {
    const int L = dat.sub_fam;
    const int yk = static_cast<int>(dat.y[r]) - 1;
    const std::size_t off = static_cast<std::size_t>(r) * L;
    if (yk == 0) {
      if (dat.cut_kind[off] == 1 || dat.cut_kind[off] == 2) push_u(dat.cut_idx[off]);
    } else if (yk == L) {
      if (dat.cut_kind[off + L - 1] == 1 || dat.cut_kind[off + L - 1] == 2) push_u(dat.cut_idx[off + L - 1]);
    } else {
      if (dat.cut_kind[off + yk] == 1 || dat.cut_kind[off + yk] == 2) push_u(dat.cut_idx[off + yk]);
      if (dat.cut_kind[off + yk - 1] == 1 || dat.cut_kind[off + yk - 1] == 2) push_u(dat.cut_idx[off + yk - 1]);
    }
  }
  return cnt;
}

inline double eval_fgh(const SchurLaplaceData& dat,
                       const arma::vec& u1, const arma::vec& u2,
                       const double* phi,
                       const double* mu1, const double* ls1,
                       const double* mu2, const double* ls2,
                       bool need_h,
                       arma::vec& g1, arma::vec& g2,
                       arma::vec& h11, arma::mat& H12, arma::mat& H22) {
  const int P = dat.P;
  const int I = dat.I;
  static constexpr double half_log2pi = 0.91893853320467274178;

  double f = 0.0;
  g1.set_size(P);
  if (need_h) h11.set_size(P);
  for (int p = 0; p < P; ++p) {
    const double sp = std::exp(ls1[p]);
    const double iv = 1.0 / (sp * sp);
    const double d = u1[p] - mu1[p];
    f += 0.5 * d * d * iv + ls1[p] + half_log2pi;
    g1[p] = d * iv;
    if (need_h) h11[p] = iv;
  }

  if (I > 0) {
    g2.set_size(I);
    if (need_h) {
      H12.zeros(P, I);
      H22.zeros(I, I);
    }
    for (int i = 0; i < I; ++i) {
      const double sp = std::exp(ls2[i]);
      const double iv = 1.0 / (sp * sp);
      const double d = u2[i] - mu2[i];
      f += 0.5 * d * d * iv + ls2[i] + half_log2pi;
      g2[i] = d * iv;
      if (need_h) H22(i, i) = iv;
    }
  }

  for (int r = 0; r < dat.M; ++r) {
    double a_val, eta;
    eval_row_eta<double>(dat, r, u1, u2, phi, -1, a_val, eta);
    double l0, l1, l2;
    eval_scalar_dens<double>(dat, r, eta, phi, -1, l0, l1, l2);
    if (!std::isfinite(l0) || !std::isfinite(l1) || (need_h && !std::isfinite(l2))) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    f -= l0;
    const int p = dat.u1_idx[r];
    const int i = dat.u2_idx[r];
    const double a1 = p >= 0 ? (a_val * dat.u1_coef[r]) : 0.0;
    const double a2 = i >= 0 ? (a_val * dat.u2_coef[r]) : 0.0;
    if (p >= 0) g1[p] -= a1 * l1;
    if (i >= 0) g2[i] -= a2 * l1;
    if (need_h) {
      if (p >= 0) h11[p] += a1 * a1 * l2;
      if (i >= 0) H22(i, i) += a2 * a2 * l2;
      if (p >= 0 && i >= 0) H12(p, i) += a1 * a2 * l2;
    }
  }
  return f;
}

inline bool schur_factor(const arma::vec& h11, const arma::mat& H12, const arma::mat& H22,
                         double damp, arma::vec& h11_d, arma::mat& L_S, double& ld_out) {
  const int P = h11.n_elem;
  const int I = H22.n_rows;
  h11_d = damp > 0.0 ? (h11 + damp) : h11;
  double ld1 = 0.0;
  for (int p = 0; p < P; ++p) {
    if (!(h11_d[p] > 0.0) || !std::isfinite(h11_d[p])) return false;
    ld1 += std::log(h11_d[p]);
  }
  if (I == 0) {
    ld_out = ld1;
    return true;
  }
  // S = (H22 + damp * I) - H12^T diag(1/h11_d) H12
  arma::mat scaled = H12;
  for (int p = 0; p < P; ++p) scaled.row(p) *= (1.0 / std::sqrt(h11_d[p]));
  arma::mat S = H22;
  if (damp > 0.0) S.diag() += damp;
  S -= scaled.t() * scaled;
  S = 0.5 * (S + S.t());
  if (!arma::chol(L_S, S, "lower")) return false;
  const double ld2 = 2.0 * arma::sum(arma::log(L_S.diag()));
  ld_out = ld1 + ld2;
  return std::isfinite(ld_out);
}

inline void schur_solve_rhs(const arma::vec& h11_d, const arma::mat& H12, const arma::mat& L_S,
                            const arma::vec& r1, const arma::vec& r2,
                            arma::vec& v1, arma::vec& v2) {
  const int I = L_S.n_rows;
  if (I == 0) {
    v1 = r1 / h11_d;
    v2.reset();
    return;
  }
  arma::vec r1s = r1 / h11_d;
  arma::vec rhs2 = r2 - H12.t() * r1s;
  arma::vec y2 = arma::solve(arma::trimatl(L_S), rhs2);
  v2 = arma::solve(arma::trimatu(L_S.t()), y2);
  v1 = (r1 - H12 * v2) / h11_d;
}

}  // namespace sl_detail

inline SchurLaplaceResult schur_laplace_solve(const SchurLaplaceData& dat,
                                              const double* u1_init, const double* u2_init,
                                              const double* phi,
                                              const double* mu1, const double* ls1,
                                              const double* mu2, const double* ls2,
                                              bool need_grad, double inner_tol, int max_iter) {
  SchurLaplaceResult res;
  res.ok = false;
  res.iters = 0;
  res.fn = std::numeric_limits<double>::quiet_NaN();
  res.f_val = std::numeric_limits<double>::quiet_NaN();
  res.log_det_h = std::numeric_limits<double>::quiet_NaN();

  const int P = dat.P;
  const int I = dat.I;

  arma::vec u1(P), u2(I);
  for (int p = 0; p < P; ++p) u1[p] = u1_init[p];
  for (int i = 0; i < I; ++i) u2[i] = u2_init[i];

  arma::vec g1(P), g2(I), g1_t(P), g2_t(I), h11(P), h11_d(P);
  arma::mat H12, H22, H12_d, H22_d, L_S;

  double f_cur = sl_detail::eval_fgh(dat, u1, u2, phi, mu1, ls1, mu2, ls2, true, g1, g2, h11, H12, H22);
  if (!std::isfinite(f_cur)) {
    for (int p = 0; p < P; ++p) u1[p] = mu1[p];
    for (int i = 0; i < I; ++i) u2[i] = mu2[i];
    f_cur = sl_detail::eval_fgh(dat, u1, u2, phi, mu1, ls1, mu2, ls2, true, g1, g2, h11, H12, H22);
    if (!std::isfinite(f_cur)) return res;
  }

  double damp = 0.0;
  bool converged = false;
  double ld_fin = std::numeric_limits<double>::quiet_NaN();
  double g_prev = std::numeric_limits<double>::infinity();
  int n_stall = 0;

  for (int it = 0; it < max_iter; ++it) {
    const double gm1 = arma::abs(g1).max();
    const double gm2 = I > 0 ? arma::abs(g2).max() : 0.0;
    const double g_max = std::max(gm1, gm2);
    if (std::isfinite(g_max) && g_max < inner_tol && sl_detail::schur_factor(h11, H12, H22, 0.0, h11_d, L_S, ld_fin)) {
      converged = true;
      break;
    }

    arma::vec d1(P), d2(I);
    bool fac_ok = false;
    double d_try = damp;
    double ld_try = std::numeric_limits<double>::quiet_NaN();
    for (int att = 0; att < 12; ++att) {
      if (sl_detail::schur_factor(h11, H12, H22, d_try, h11_d, L_S, ld_try)) {
        sl_detail::schur_solve_rhs(h11_d, H12, L_S, g1, g2, d1, d2);
        if (d1.is_finite() && (I == 0 || d2.is_finite())) {
          fac_ok = true;
          break;
        }
      }
      d_try = (d_try == 0.0) ? 1e-8 : d_try * 10.0;
    }
    if (!fac_ok) break;

    const double slope = arma::dot(g1, d1) + (I > 0 ? arma::dot(g2, d2) : 0.0);
    if (!std::isfinite(slope) || slope < 0.0) {
      damp = (d_try == 0.0) ? 1e-4 : d_try * 100.0;
      if (damp > 1e10) break;
      continue;
    }

    const bool stalled = (d_try == 0.0) &&
                         (0.5 * slope < 64.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(f_cur))) &&
                         (g_max > 0.5 * g_prev);
    n_stall = stalled ? (n_stall + 1) : 0;
    if (n_stall >= 2 && sl_detail::schur_factor(h11, H12, H22, 0.0, h11_d, L_S, ld_fin)) {
      converged = true;
      break;
    }

    double alpha = 1.0;
    bool accepted = false;
    arma::vec u1_n(P), u2_n(I);
    for (int ls = 0; ls < 25; ++ls) {
      u1_n = u1 - alpha * d1;
      if (I > 0) u2_n = u2 - alpha * d2;
      const double f_new = sl_detail::eval_fgh(dat, u1_n, u2_n, phi, mu1, ls1, mu2, ls2, false, g1_t, g2_t, h11_d, H12_d, H22_d);
      if (std::isfinite(f_new) && g1_t.is_finite() && (I == 0 || g2_t.is_finite()) && f_new <= f_cur + 1e-10 * std::abs(f_cur)) {
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) {
      damp = (d_try == 0.0) ? 1e-4 : d_try * 100.0;
      if (damp > 1e10) break;
      continue;
    }

    g_prev = g_max;
    u1 = u1_n;
    if (I > 0) u2 = u2_n;
    res.iters = it + 1;
    damp = (d_try > 0.0) ? d_try * 0.01 : 0.0;
    if (damp < 1e-8) damp = 0.0;

    f_cur = sl_detail::eval_fgh(dat, u1, u2, phi, mu1, ls1, mu2, ls2, true, g1, g2, h11, H12, H22);
    if (!std::isfinite(f_cur)) break;

    const double sm1 = alpha * arma::abs(d1).max();
    const double sm2 = I > 0 ? alpha * arma::abs(d2).max() : 0.0;
    const double gm_now = std::max(arma::abs(g1).max(), I > 0 ? arma::abs(g2).max() : 0.0);
    if (std::max(sm1, sm2) < 1e-11 && gm_now < 1e-6 &&
        sl_detail::schur_factor(h11, H12, H22, 0.0, h11_d, L_S, ld_fin)) {
      converged = true;
      break;
    }
  }

  if (!converged) {
    const double gm_now = std::max(arma::abs(g1).max(), I > 0 ? arma::abs(g2).max() : 0.0);
    if (std::isfinite(gm_now) && gm_now < 1e-5 &&
        sl_detail::schur_factor(h11, H12, H22, 0.0, h11_d, L_S, ld_fin)) {
      converged = true;
    }
  }
  if (!converged) return res;

  static constexpr double half_log2pi = 0.91893853320467274178;
  res.ok = true;
  res.f_val = f_cur;
  res.log_det_h = ld_fin;
  res.fn = f_cur + 0.5 * ld_fin - (P + I) * half_log2pi;
  res.u1 = u1;
  res.u2 = u2;

  if (need_grad) {
    // 1. 精確計算 W22 = S^{-1}, W12 = -D1^{-1} H12 S^{-1}, W11_diag = 1/h11 - rowSums((D1^{-1} H12) % W12)
    arma::vec W11_diag = 1.0 / h11;
    arma::mat W12, W22;
    if (I > 0) {
      arma::mat L_inv = arma::solve(arma::trimatl(L_S), arma::eye<arma::mat>(I, I));
      W22 = L_inv.t() * L_inv;
      W22 = 0.5 * (W22 + W22.t());
      arma::mat D1inv_H12 = H12;
      for (int p = 0; p < P; ++p) D1inv_H12.row(p) *= (1.0 / h11[p]);
      W12 = -(D1inv_H12 * W22);
      for (int p = 0; p < P; ++p) {
        double add = 0.0;
        for (int i = 0; i < I; ++i) add -= D1inv_H12(p, i) * W12(p, i);
        W11_diag[p] += add;
      }
    }

    // 2. 計算 r_u = d(0.5 * log|H|) / du（含 l3 = d(l2)/d(eta) 經 Dual 自動取得）
    arma::vec r1(P, arma::fill::zeros), r2(I, arma::fill::zeros);
    for (int r = 0; r < dat.M; ++r) {
      double a_val, eta;
      sl_detail::eval_row_eta<double>(dat, r, u1, u2, phi, -1, a_val, eta);
      Dual l0_D, l1_D, l2_D;
      sl_detail::eval_scalar_dens<Dual>(dat, r, Dual(eta, 1.0), phi, -1, l0_D, l1_D, l2_D);
      const double l3 = l2_D.d;
      const int p = dat.u1_idx[r];
      const int i = dat.u2_idx[r];
      const double a1 = p >= 0 ? (a_val * dat.u1_coef[r]) : 0.0;
      const double a2 = i >= 0 ? (a_val * dat.u2_coef[r]) : 0.0;
      double q_r = 0.0;
      if (p >= 0) q_r += a1 * a1 * W11_diag[p];
      if (i >= 0) q_r += a2 * a2 * W22(i, i);
      if (p >= 0 && i >= 0) q_r += 2.0 * a1 * a2 * W12(p, i);
      const double fac = 0.5 * q_r * l3;
      if (p >= 0) r1[p] += fac * a1;
      if (i >= 0) r2[i] += fac * a2;
    }

    // 3. 解伴隨系統 H v = r_u
    arma::vec v1(P), v2(I);
    sl_detail::schur_solve_rhs(h11, H12, L_S, r1, r2, v1, v2);

    // 4. 對每列掃描該列碰到的外層參數 phi_m（Dual 一次拿到 d f/d phi、d(0.5 log|H|)/d phi、-(d g_u/d phi).v）
    res.gr_phi.zeros(dat.p_phi);
    int row_phis[64];
    for (int r = 0; r < dat.M; ++r) {
      const int n_rp = sl_detail::collect_row_phis(dat, r, row_phis);
      if (n_rp == 0) continue;
      const int p = dat.u1_idx[r];
      const int i = dat.u2_idx[r];
      const double c1 = p >= 0 ? dat.u1_coef[r] : 0.0;
      const double c2 = i >= 0 ? dat.u2_coef[r] : 0.0;
      const double w11p = p >= 0 ? W11_diag[p] : 0.0;
      const double w22i = i >= 0 ? W22(i, i) : 0.0;
      const double w12pi = (p >= 0 && i >= 0) ? W12(p, i) : 0.0;
      const double v1p = p >= 0 ? v1[p] : 0.0;
      const double v2i = i >= 0 ? v2[i] : 0.0;

      for (int q = 0; q < n_rp; ++q) {
        const int m = row_phis[q];
        Dual a_D, eta_D, l0_D, l1_D, l2_D;
        sl_detail::eval_row_eta<Dual>(dat, r, u1, u2, phi, m, a_D, eta_D);
        sl_detail::eval_scalar_dens<Dual>(dat, r, eta_D, phi, m, l0_D, l1_D, l2_D);
        const Dual a1_D = a_D * c1;
        const Dual a2_D = a_D * c2;
        const Dual q_D = a1_D * a1_D * w11p + a2_D * a2_D * w22i + 2.0 * a1_D * a2_D * w12pi;
        const Dual ld_term = 0.5 * l2_D * q_D;
        const Dual gu_v = -(a1_D * v1p + a2_D * v2i) * l1_D;
        res.gr_phi[m] += -l0_D.d + ld_term.d - gu_v.d;
      }
    }

    // 5. u1 / u2 常態先驗梯度
    res.gr_mu1.set_size(P);
    res.gr_ls1.set_size(P);
    for (int p = 0; p < P; ++p) {
      const double sp = std::exp(ls1[p]);
      const double iv = 1.0 / (sp * sp);
      const double d = u1[p] - mu1[p];
      res.gr_mu1[p] = (-d + v1[p]) * iv;
      res.gr_ls1[p] = (1.0 - d * d * iv) - W11_diag[p] * iv + 2.0 * d * v1[p] * iv;
    }
    res.gr_mu2.set_size(I);
    res.gr_ls2.set_size(I);
    for (int i = 0; i < I; ++i) {
      const double sp = std::exp(ls2[i]);
      const double iv = 1.0 / (sp * sp);
      const double d = u2[i] - mu2[i];
      res.gr_mu2[i] = (-d + v2[i]) * iv;
      res.gr_ls2[i] = (1.0 - d * d * iv) - W22(i, i) * iv + 2.0 * d * v2[i] * iv;
    }
  }

  return res;
}

}  // namespace libjaba

#endif
