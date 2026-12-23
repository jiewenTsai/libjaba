#ifndef LIBJABA_LOUIS_BLOCK_HPP
#define LIBJABA_LOUIS_BLOCK_HPP

#include <armadillo>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <thread>
#include <vector>

#include <libjaba/dual.hpp>

namespace libjaba {

// 通用多區塊 / 多類別 / 雙線性 streaming Louis 引擎（純 C++17）
// 支援：
//   fam_type == 0: BILINEAR_GLM（Bernoulli logit / Poisson log / Normal，含 2PL 隨機 (la, b) 與題項外層斜率 a[i]）
//   fam_type == 1: PARTIAL_CREDIT（TPPCM / GPCM / PCM）
//   fam_type == 2: ORDERED_LOGIT（GRM）
//   以及多元素 Laplace 區塊（m_b <= 16）、部分觀測 sr（unit == -1 的區塊外列）、多執行緒 streaming。
// 內層阻尼 Newton 全程使用純 double 解析一、二階導數；
// 外層精確伴隨梯度在收斂的 psi_hat 以 Dual 雙數掃描區塊內局部座標與列上外層參數，零手推三階張量。

static constexpr int LB_MAX_MB = 16;
static constexpr int LB_MAX_L = 16;

// ArgSpec kind 編碼：
//   0 = CONST (val)
//   1 = PHI (phi[idx])
//   2 = EXP_PHI (exp(phi[idx]))
//   3 = PSI (psi_loc[idx])
//   4 = EXP_PSI (exp(psi_loc[idx]))
struct LouisBlockData {
  int N;          // 求積單位數
  int n_t;        // 每單位求積節點數
  int D;          // 每單位潛在維度數
  int k;          // Laplace 參數總數
  int n_blk;      // Laplace 區塊數
  int p_phi;      // 統一外層參數向量長度
  int M_in;       // 單位內觀測列數（依單位 0..N-1 排序）
  int M_out;      // 單位外觀測列數（例如部分觀測的 sr，權重 1、無求積變異）
  int fam_type;   // 0 = BILINEAR_GLM, 1 = PARTIAL_CREDIT, 2 = ORDERED_LOGIT
  int sub_fam;    // fam_type==0: 0=Bern, 1=Pois, 2=Norm; fam_type==1/2: L (步驟／門檻數)
  int sig_e_phi;  // Normal 殘差 SD 在 phi 的索引（-1 表示常數 sig_e_const）
  double sig_e_const;
  double log_det_sum;
  double const_ll;  // 常數對數概似（例如部分觀測 sr 的固定常態先驗）

  // Laplace 區塊切分（blk_psi_idx 為 0 起算原始 psi 索引之排列）
  const int* blk_ptr;      // [n_blk + 1]
  const int* blk_psi_idx;  // [k]

  // 單位與列結構（M = M_in + M_out）
  const int* unit_ptr;     // [N + 1]（僅涵蓋 0..M_in-1）
  const int* row_blk;      // [M]（-1 表示該列不讀 Laplace 參數）

  const double* y;         // [M]（PC/GRM 為 1..L+1，GLM 為數值）
  const double* y_const;   // [M]（Poisson 的 -lgamma(y+1)）
  const double* offset;    // [M]（eta 的常數偏移）
  const double* theta_const;  // [M]（theta_lin 的常數偏移）

  // 固定效果加法項（CSR，長度 M+1）
  const int* fix_ptr;      // [M + 1]
  const int* fix_phi;      // [nnz_fix]
  const double* fix_val;   // [nnz_fix]

  // 個人維度載荷與尺度
  const double* Z;         // [M * D] 列主序（單位外列存放 coef * theta_obs）
  const int* s_phi_idx;    // [D]（-1 表示常數 1.0）

  // 求積節點與底權
  const double* U;         // [N * D * n_t] 列主序 [p, d, t]
  const double* base_pt;   // [N * n_t] 列主序 [p, t]

  // GLM (fam_type==0) 與 GRM (fam_type==2) 的斜率 disc 與括號內線性 psi 項
  const int* disc_kind;    // [M]（NULL 表示常數 1）
  const int* disc_idx;     // [M]
  const double* disc_val;  // [M]
  const int* lin_ptr;      // [M + 1]（NULL 表示無）
  const int* lin_slot;     // [nnz_lin] 區塊內局部索引 0..m_b-1
  const double* lin_coef;  // [nnz_lin]
  const int* lin_scaled;   // [nnz_lin] 1 = 乘在 disc 括號內，0 = 加在 disc 括號外（NULL 表示全部為 1）

  // PC (fam_type==1) 與 GRM (fam_type==2) 的切點與（PC 用）步驟斜率（皆為 [M * L] 列主序）
  const int* cut_kind;
  const int* cut_idx;
  const double* cut_val;
  const int* sdisc_kind;
  const int* sdisc_idx;
  const double* sdisc_val;
};

struct LouisBlockResult {
  bool ok;
  int iters;
  double fn;
  double j_val;
  double log_det_h;
  arma::vec psi;           // 原始 psi 順序
  arma::mat H;             // 原始 psi 順序
  arma::vec gr_phi;        // [p_phi]
  arma::vec gr_mu_psi;     // [k] 原始 psi 順序
  arma::vec gr_log_sig_psi;// [k] 原始 psi 順序
  arma::mat pi;            // [n_t, N]（僅 need_pi）
};

namespace lb_detail {

template <typename T>
inline T make_seed(double v, double d) {
  return T(v);
}
template <>
inline Dual make_seed<Dual>(double v, double d) {
  return Dual(v, d);
}

template <typename T>
inline T eval_arg(int kind, int idx, double cval,
                  const double* psi_loc, int psi_seed,
                  const double* phi, int phi_seed) {
  switch (kind) {
    case 0: return T(cval);
    case 1: return make_seed<T>(phi[idx], idx == phi_seed ? 1.0 : 0.0);
    case 2: return ad::exp(make_seed<T>(phi[idx], idx == phi_seed ? 1.0 : 0.0));
    case 3: return make_seed<T>(psi_loc[idx], idx == psi_seed ? 1.0 : 0.0);
    case 4: return ad::exp(make_seed<T>(psi_loc[idx], idx == psi_seed ? 1.0 : 0.0));
    default: return T(cval);
  }
}

// 計算單列的 (fix_eta, theta_lin)，同時支援單位內 (u_pd != nullptr) 與單位外 (u_pd == nullptr)
template <typename T>
inline void eval_lin_base(const LouisBlockData& dat, int r, int t, const double* U_p,
                          const double* phi, int phi_seed, T& fix_eta, T& theta_lin) {
  fix_eta = T(dat.offset[r]);
  if (dat.fix_ptr) {
    const int f0 = dat.fix_ptr[r];
    const int f1 = dat.fix_ptr[r + 1];
    for (int q = f0; q < f1; ++q) {
      const int pid = dat.fix_phi[q];
      fix_eta += dat.fix_val[q] * make_seed<T>(phi[pid], pid == phi_seed ? 1.0 : 0.0);
    }
  }
  theta_lin = T(dat.theta_const[r]);
  const int D = dat.D;
  const double* zr = dat.Z + static_cast<std::size_t>(r) * D;
  for (int d = 0; d < D; ++d) {
    const double zrd = zr[d];
    if (zrd == 0.0) continue;
    const double u_val = U_p ? U_p[static_cast<std::size_t>(d) * dat.n_t + t] : 1.0;
    const double zu = zrd * u_val;
    const int sp = dat.s_phi_idx[d];
    if (sp >= 0) {
      theta_lin += zu * make_seed<T>(phi[sp], sp == phi_seed ? 1.0 : 0.0);
    } else {
      theta_lin += zu;
    }
  }
}

// 僅算對數密度 l0（double 快速路徑，供 Pass 1 計算 pi[t]）
inline double eval_row_l0(const LouisBlockData& dat, int r, int t, const double* U_p,
                          const double* psi_loc, const double* phi) {
  double fix_eta, theta_lin;
  eval_lin_base<double>(dat, r, t, U_p, phi, -1, fix_eta, theta_lin);

  if (dat.fam_type == 0) {
    double v = theta_lin;
    double psi_out = 0.0;
    if (dat.lin_ptr) {
      const int l0 = dat.lin_ptr[r];
      const int l1 = dat.lin_ptr[r + 1];
      for (int q = l0; q < l1; ++q) {
        const double term = dat.lin_coef[q] * psi_loc[dat.lin_slot[q]];
        if (!dat.lin_scaled || dat.lin_scaled[q]) v += term;
        else psi_out += term;
      }
    }
    const double disc = dat.disc_kind
      ? eval_arg<double>(dat.disc_kind[r], dat.disc_idx[r], dat.disc_val[r], psi_loc, -1, phi, -1)
      : 1.0;
    const double eta = fix_eta + disc * v + psi_out;
    const double yr = dat.y[r];
    if (dat.sub_fam == 0) {
      return yr * eta - ad::softplus(eta);
    } else if (dat.sub_fam == 1) {
      return yr * eta - std::exp(eta) + dat.y_const[r];
    } else {
      const double se = dat.sig_e_phi >= 0 ? phi[dat.sig_e_phi] : dat.sig_e_const;
      const double inv_se = 1.0 / se;
      const double diff = (yr - eta) * inv_se;
      static constexpr double half_log2pi = 0.91893853320467274178;
      return -0.5 * diff * diff - std::log(se) - half_log2pi;
    }
  } else if (dat.fam_type == 1) {
    const int L = dat.sub_fam;
    const int yk = static_cast<int>(dat.y[r]) - 1;
    const double eta = fix_eta + theta_lin;
    const std::size_t off = static_cast<std::size_t>(r) * L;
    double z[LB_MAX_L + 1];
    z[0] = 0.0;
    double mz = 0.0;
    for (int h = 0; h < L; ++h) {
      const double bh = eval_arg<double>(dat.cut_kind[off + h], dat.cut_idx[off + h], dat.cut_val[off + h], psi_loc, -1, phi, -1);
      const double ah = eval_arg<double>(dat.sdisc_kind[off + h], dat.sdisc_idx[off + h], dat.sdisc_val[off + h], psi_loc, -1, phi, -1);
      z[h + 1] = z[h] + ah * (eta - bh);
      if (z[h + 1] > mz) mz = z[h + 1];
    }
    double se = 0.0;
    for (int c = 0; c <= L; ++c) se += std::exp(z[c] - mz);
    return z[yk] - (mz + std::log(se));
  } else {
    // fam_type == 2: ORDERED_LOGIT (GRM)
    const int L = dat.sub_fam;
    const int yk = static_cast<int>(dat.y[r]) - 1;
    double v = theta_lin;
    double psi_out = 0.0;
    if (dat.lin_ptr) {
      const int l0 = dat.lin_ptr[r];
      const int l1 = dat.lin_ptr[r + 1];
      for (int q = l0; q < l1; ++q) {
        const double term = dat.lin_coef[q] * psi_loc[dat.lin_slot[q]];
        if (!dat.lin_scaled || dat.lin_scaled[q]) v += term;
        else psi_out += term;
      }
    }
    const double disc = dat.disc_kind
      ? eval_arg<double>(dat.disc_kind[r], dat.disc_idx[r], dat.disc_val[r], psi_loc, -1, phi, -1)
      : 1.0;
    const double eta = fix_eta + disc * v + psi_out;
    const std::size_t off = static_cast<std::size_t>(r) * L;
    if (yk == 0) {
      const double c0 = eval_arg<double>(dat.cut_kind[off], dat.cut_idx[off], dat.cut_val[off], psi_loc, -1, phi, -1);
      return -ad::softplus(-(c0 - eta));
    } else if (yk == L) {
      const double cL = eval_arg<double>(dat.cut_kind[off + L - 1], dat.cut_idx[off + L - 1], dat.cut_val[off + L - 1], psi_loc, -1, phi, -1);
      return -ad::softplus(cL - eta);
    } else {
      const double cu = eval_arg<double>(dat.cut_kind[off + yk], dat.cut_idx[off + yk], dat.cut_val[off + yk], psi_loc, -1, phi, -1);
      const double cv = eval_arg<double>(dat.cut_kind[off + yk - 1], dat.cut_idx[off + yk - 1], dat.cut_val[off + yk - 1], psi_loc, -1, phi, -1);
      const double u = cu - eta;
      const double w = cv - eta;
      return ad::logspace_sub(u, w) - ad::softplus(u) - ad::softplus(w);
    }
  }
}

// 完整模板化單列求值：同時輸出 l0、g_loc[m_b] (= d l0 / d psi_loc) 與 S_loc[m_b * m_b] (= -d^2 l0 / d psi_loc^2)
// 當 T = double 時零 AD 開銷；當 T = Dual 時同時獲得對 psi_seed 或 phi_seed 的精確一、二、三階導數！
template <typename T>
inline void eval_row_full(const LouisBlockData& dat, int r, int t, const double* U_p,
                          const double* psi_loc, int m_b, int psi_seed,
                          const double* phi, int phi_seed,
                          bool need_S, T& l0_out, T* g_loc, T* S_loc) {
  for (int i = 0; i < m_b; ++i) g_loc[i] = T(0.0);
  if (need_S) {
    for (int i = 0; i < m_b * m_b; ++i) S_loc[i] = T(0.0);
  }

  T fix_eta, theta_lin;
  eval_lin_base<T>(dat, r, t, U_p, phi, phi_seed, fix_eta, theta_lin);

  if (dat.fam_type == 0) {
    T v = theta_lin;
    T psi_out = T(0.0);
    const int l0 = dat.lin_ptr ? dat.lin_ptr[r] : 0;
    const int l1 = dat.lin_ptr ? dat.lin_ptr[r + 1] : 0;
    for (int q = l0; q < l1; ++q) {
      const int sl = dat.lin_slot[q];
      const T term = dat.lin_coef[q] * make_seed<T>(psi_loc[sl], sl == psi_seed ? 1.0 : 0.0);
      if (!dat.lin_scaled || dat.lin_scaled[q]) v += term;
      else psi_out += term;
    }
    const int dk = dat.disc_kind ? dat.disc_kind[r] : 0;
    const int di = dat.disc_idx ? dat.disc_idx[r] : 0;
    const double dv = dat.disc_val ? dat.disc_val[r] : 1.0;
    const T disc = eval_arg<T>(dk, di, dv, psi_loc, psi_seed, phi, phi_seed);
    const T eta = fix_eta + disc * v + psi_out;

    const double yr = dat.y[r];
    T w1, w2;
    if (dat.sub_fam == 0) {
      const T p = ad::sigmoid(eta);
      l0_out = yr * eta - ad::softplus(eta);
      w1 = yr - p;
      w2 = p * (1.0 - p);
    } else if (dat.sub_fam == 1) {
      const T mu = ad::exp(eta);
      l0_out = yr * eta - mu + dat.y_const[r];
      w1 = yr - mu;
      w2 = mu;
    } else {
      const T se = dat.sig_e_phi >= 0
        ? make_seed<T>(phi[dat.sig_e_phi], dat.sig_e_phi == phi_seed ? 1.0 : 0.0)
        : T(dat.sig_e_const);
      const T inv_var = 1.0 / (se * se);
      const T diff = yr - eta;
      static constexpr double half_log2pi = 0.91893853320467274178;
      l0_out = -0.5 * diff * diff * inv_var - ad::log(se) - half_log2pi;
      w1 = diff * inv_var;
      w2 = inv_var;
    }

    if (m_b == 0) return;

    // d(eta)/d(psi_loc)
    T J_eta[LB_MAX_MB];
    for (int i = 0; i < m_b; ++i) J_eta[i] = T(0.0);
    for (int q = l0; q < l1; ++q) {
      const bool sc = !dat.lin_scaled || dat.lin_scaled[q];
      J_eta[dat.lin_slot[q]] += sc ? (disc * dat.lin_coef[q]) : T(dat.lin_coef[q]);
    }
    if (dk == 3) {
      J_eta[di] += v;
    } else if (dk == 4) {
      J_eta[di] += disc * v;
    }

    for (int i = 0; i < m_b; ++i) g_loc[i] = w1 * J_eta[i];
    if (need_S) {
      for (int i = 0; i < m_b; ++i) {
        for (int j = 0; j < m_b; ++j) {
          S_loc[i * m_b + j] = w2 * J_eta[i] * J_eta[j];
        }
      }
      // 扣除 w1 * d^2(eta)/(d psi_i d psi_j)
      if (dk == 4) {
        S_loc[di * m_b + di] -= w1 * disc * v;
        for (int q = l0; q < l1; ++q) {
          if (dat.lin_scaled && !dat.lin_scaled[q]) continue;
          const int sl = dat.lin_slot[q];
          const T cross = w1 * disc * dat.lin_coef[q];
          S_loc[di * m_b + sl] -= cross;
          S_loc[sl * m_b + di] -= cross;
        }
      } else if (dk == 3) {
        for (int q = l0; q < l1; ++q) {
          if (dat.lin_scaled && !dat.lin_scaled[q]) continue;
          const int sl = dat.lin_slot[q];
          const T cross = w1 * dat.lin_coef[q];
          S_loc[di * m_b + sl] -= cross;
          S_loc[sl * m_b + di] -= cross;
        }
      }
    }
    return;
  }

  if (dat.fam_type == 1) {
    // PARTIAL_CREDIT (TPPCM / GPCM / PCM)
    const int L = dat.sub_fam;
    const int yk = static_cast<int>(dat.y[r]) - 1;
    const T eta = fix_eta + theta_lin;
    const std::size_t off = static_cast<std::size_t>(r) * L;

    T ah_v[LB_MAX_L], diff_v[LB_MAX_L], delta_v[LB_MAX_L];
    T z[LB_MAX_L + 1];
    z[0] = T(0.0);
    double mz = 0.0;
    for (int h = 0; h < L; ++h) {
      const T bh = eval_arg<T>(dat.cut_kind[off + h], dat.cut_idx[off + h], dat.cut_val[off + h], psi_loc, psi_seed, phi, phi_seed);
      const T ah = eval_arg<T>(dat.sdisc_kind[off + h], dat.sdisc_idx[off + h], dat.sdisc_val[off + h], psi_loc, psi_seed, phi, phi_seed);
      ah_v[h] = ah;
      diff_v[h] = eta - bh;
      delta_v[h] = ah * diff_v[h];
      z[h + 1] = z[h] + delta_v[h];
      if (ad::val(z[h + 1]) > mz) mz = ad::val(z[h + 1]);
    }

    T ez[LB_MAX_L + 1];
    T sum_e = T(0.0);
    for (int c = 0; c <= L; ++c) {
      ez[c] = ad::exp(z[c] - mz);
      sum_e += ez[c];
    }
    const T lse = mz + ad::log(sum_e);
    l0_out = z[yk] - lse;
    if (m_b == 0) return;

    const T inv_se = 1.0 / sum_e;
    T p_cat[LB_MAX_L + 1];
    for (int c = 0; c <= L; ++c) p_cat[c] = ez[c] * inv_se;

    // 上尾累積機率 P_h = sum_{c = h+1}^L p_cat[c]
    T P_up[LB_MAX_L];
    T acc = T(0.0);
    for (int h = L - 1; h >= 0; --h) {
      acc += p_cat[h + 1];
      P_up[h] = acc;
    }

    T r_step[LB_MAX_L];
    for (int h = 0; h < L; ++h) {
      r_step[h] = (yk >= h + 1 ? 1.0 : 0.0) - P_up[h];
    }

    // 步驟 Jacobian J_step[h, i] = d(delta_h)/d(psi_loc[i])（每列至多 2 個非零）
    // 同時累積 g_loc 與（若 need_S）S_loc 的二階導數校正項
    int s_b[LB_MAX_L], s_a[LB_MAX_L];
    T j_b[LB_MAX_L], j_a[LB_MAX_L];
    for (int h = 0; h < L; ++h) {
      s_b[h] = -1;
      s_a[h] = -1;
      const int bk = dat.cut_kind[off + h];
      const int bi = dat.cut_idx[off + h];
      const int ak = dat.sdisc_kind[off + h];
      const int ai = dat.sdisc_idx[off + h];
      if (bk == 3) {
        s_b[h] = bi;
        j_b[h] = -ah_v[h];
        g_loc[bi] += r_step[h] * j_b[h];
      }
      if (ak == 4) {
        s_a[h] = ai;
        j_a[h] = delta_v[h];
        g_loc[ai] += r_step[h] * j_a[h];
        if (need_S) {
          S_loc[ai * m_b + ai] -= r_step[h] * delta_v[h];
          if (bk == 3) {
            const T cr = r_step[h] * (-ah_v[h]);
            S_loc[ai * m_b + bi] -= cr;
            S_loc[bi * m_b + ai] -= cr;
          }
        }
      } else if (ak == 3) {
        s_a[h] = ai;
        j_a[h] = diff_v[h];
        g_loc[ai] += r_step[h] * j_a[h];
        if (need_S && bk == 3) {
          const T cr = -r_step[h];
          S_loc[ai * m_b + bi] -= cr;
          S_loc[bi * m_b + ai] -= cr;
        }
      }
    }

    if (need_S) {
      // S_loc += J^T W J，其中 W_{h, h'} = P_up[max(h, h')] - P_up[h] * P_up[h']
      for (int h = 0; h < L; ++h) {
        const int sb1 = s_b[h], sa1 = s_a[h];
        if (sb1 < 0 && sa1 < 0) continue;
        for (int hp = 0; hp < L; ++hp) {
          const int sb2 = s_b[hp], sa2 = s_a[hp];
          if (sb2 < 0 && sa2 < 0) continue;
          const T W_hh = P_up[h > hp ? h : hp] - P_up[h] * P_up[hp];
          if (sb1 >= 0 && sb2 >= 0) S_loc[sb1 * m_b + sb2] += W_hh * j_b[h] * j_b[hp];
          if (sb1 >= 0 && sa2 >= 0) S_loc[sb1 * m_b + sa2] += W_hh * j_b[h] * j_a[hp];
          if (sa1 >= 0 && sb2 >= 0) S_loc[sa1 * m_b + sb2] += W_hh * j_a[h] * j_b[hp];
          if (sa1 >= 0 && sa2 >= 0) S_loc[sa1 * m_b + sa2] += W_hh * j_a[h] * j_a[hp];
        }
      }
    }
    return;
  }

  // fam_type == 2: ORDERED_LOGIT (GRM)
  const int L = dat.sub_fam;
  const int yk = static_cast<int>(dat.y[r]) - 1;
  T v = theta_lin;
  T psi_out = T(0.0);
  const int l0 = dat.lin_ptr ? dat.lin_ptr[r] : 0;
  const int l1 = dat.lin_ptr ? dat.lin_ptr[r + 1] : 0;
  for (int q = l0; q < l1; ++q) {
    const int sl = dat.lin_slot[q];
    const T term = dat.lin_coef[q] * make_seed<T>(psi_loc[sl], sl == psi_seed ? 1.0 : 0.0);
    if (!dat.lin_scaled || dat.lin_scaled[q]) v += term;
    else psi_out += term;
  }
  const int dk = dat.disc_kind ? dat.disc_kind[r] : 0;
  const int di = dat.disc_idx ? dat.disc_idx[r] : 0;
  const double dv = dat.disc_val ? dat.disc_val[r] : 1.0;
  const T disc = eval_arg<T>(dk, di, dv, psi_loc, psi_seed, phi, phi_seed);
  const T eta = fix_eta + disc * v + psi_out;
  const std::size_t off = static_cast<std::size_t>(r) * L;

  // d(eta)/d(psi_loc)
  T J_eta[LB_MAX_MB];
  for (int i = 0; i < m_b; ++i) J_eta[i] = T(0.0);
  for (int q = l0; q < l1; ++q) {
    const bool sc = !dat.lin_scaled || dat.lin_scaled[q];
    J_eta[dat.lin_slot[q]] += sc ? (disc * dat.lin_coef[q]) : T(dat.lin_coef[q]);
  }
  if (dk == 3) J_eta[di] += v;
  else if (dk == 4) J_eta[di] += disc * v;

  T d_l_deta = T(0.0);
  if (yk == 0) {
    const int ck = dat.cut_kind[off];
    const int ci = dat.cut_idx[off];
    const T c0 = eval_arg<T>(ck, ci, dat.cut_val[off], psi_loc, psi_seed, phi, phi_seed);
    const T u = c0 - eta;
    const T su = ad::sigmoid(u);
    l0_out = -ad::softplus(-u);
    if (m_b == 0) return;
    const T gu = 1.0 - su;
    const T wuu = su * (1.0 - su);
    d_l_deta = -gu;
    T Ju[LB_MAX_MB];
    for (int i = 0; i < m_b; ++i) Ju[i] = -J_eta[i];
    if (ck == 3) Ju[ci] += 1.0;
    for (int i = 0; i < m_b; ++i) g_loc[i] = gu * Ju[i];
    if (need_S) {
      for (int i = 0; i < m_b; ++i)
        for (int j = 0; j < m_b; ++j)
          S_loc[i * m_b + j] = wuu * Ju[i] * Ju[j];
    }
  } else if (yk == L) {
    const int ck = dat.cut_kind[off + L - 1];
    const int ci = dat.cut_idx[off + L - 1];
    const T cL = eval_arg<T>(ck, ci, dat.cut_val[off + L - 1], psi_loc, psi_seed, phi, phi_seed);
    const T w = cL - eta;
    const T sw = ad::sigmoid(w);
    l0_out = -ad::softplus(w);
    if (m_b == 0) return;
    const T gw = -sw;
    const T www = sw * (1.0 - sw);
    d_l_deta = -gw;
    T Jw[LB_MAX_MB];
    for (int i = 0; i < m_b; ++i) Jw[i] = -J_eta[i];
    if (ck == 3) Jw[ci] += 1.0;
    for (int i = 0; i < m_b; ++i) g_loc[i] = gw * Jw[i];
    if (need_S) {
      for (int i = 0; i < m_b; ++i)
        for (int j = 0; j < m_b; ++j)
          S_loc[i * m_b + j] = www * Jw[i] * Jw[j];
    }
  } else {
    const int cku = dat.cut_kind[off + yk];
    const int ciu = dat.cut_idx[off + yk];
    const int ckv = dat.cut_kind[off + yk - 1];
    const int civ = dat.cut_idx[off + yk - 1];
    const T cu = eval_arg<T>(cku, ciu, dat.cut_val[off + yk], psi_loc, psi_seed, phi, phi_seed);
    const T cv = eval_arg<T>(ckv, civ, dat.cut_val[off + yk - 1], psi_loc, psi_seed, phi, phi_seed);
    const T u = cu - eta;
    const T w = cv - eta;
    l0_out = ad::logspace_sub(u, w) - ad::softplus(u) - ad::softplus(w);
    if (m_b == 0) return;
    if (!std::isfinite(ad::val(l0_out))) {
      const T nan = T(std::numeric_limits<double>::quiet_NaN());
      for (int i = 0; i < m_b; ++i) g_loc[i] = nan;
      if (need_S) for (int i = 0; i < m_b * m_b; ++i) S_loc[i] = nan;
      return;
    }
    const T diff = w - u;
    const T q = -ad::expm1(diff);
    const T rr = ad::exp(diff) / q;
    const T su = ad::sigmoid(u);
    const T sw = ad::sigmoid(w);
    const T gu = (1.0 + rr) - su;
    const T gw = -rr - sw;
    d_l_deta = -(gu + gw);

    T Ju[LB_MAX_MB], Jw[LB_MAX_MB];
    for (int i = 0; i < m_b; ++i) {
      Ju[i] = -J_eta[i];
      Jw[i] = -J_eta[i];
    }
    if (cku == 3) Ju[ciu] += 1.0;
    if (ckv == 3) Jw[civ] += 1.0;
    for (int i = 0; i < m_b; ++i) g_loc[i] = gu * Ju[i] + gw * Jw[i];
    if (need_S) {
      const T r1r = rr * (1.0 + rr);
      const T wuu = r1r + su * (1.0 - su);
      const T www = r1r + sw * (1.0 - sw);
      const T wuw = -r1r;
      for (int i = 0; i < m_b; ++i) {
        for (int j = 0; j < m_b; ++j) {
          S_loc[i * m_b + j] = wuu * Ju[i] * Ju[j] + www * Jw[i] * Jw[j] +
                               wuw * (Ju[i] * Jw[j] + Jw[i] * Ju[j]);
        }
      }
    }
  }

  // 若 eta 含雙線性乘積，扣除 d_l_deta * d^2(eta)/(d psi_i d psi_j)
  if (need_S) {
    if (dk == 4) {
      S_loc[di * m_b + di] -= d_l_deta * disc * v;
      for (int q = l0; q < l1; ++q) {
        if (dat.lin_scaled && !dat.lin_scaled[q]) continue;
        const int sl = dat.lin_slot[q];
        const T cr = d_l_deta * disc * dat.lin_coef[q];
        S_loc[di * m_b + sl] -= cr;
        S_loc[sl * m_b + di] -= cr;
      }
    } else if (dk == 3) {
      for (int q = l0; q < l1; ++q) {
        if (dat.lin_scaled && !dat.lin_scaled[q]) continue;
        const int sl = dat.lin_slot[q];
        const T cr = d_l_deta * dat.lin_coef[q];
        S_loc[di * m_b + sl] -= cr;
        S_loc[sl * m_b + di] -= cr;
      }
    }
  }
}

// 收集列 r 所依賴的所有不重複外層參數索引 phi_idx
inline int collect_row_phis(const LouisBlockData& dat, int r, int* out_buf) {
  int cnt = 0;
  auto push_u = [&](int idx) {
    if (idx < 0) return;
    for (int i = 0; i < cnt; ++i) if (out_buf[i] == idx) return;
    out_buf[cnt++] = idx;
  };
  if (dat.fix_ptr) {
    for (int q = dat.fix_ptr[r]; q < dat.fix_ptr[r + 1]; ++q) push_u(dat.fix_phi[q]);
  }
  const double* zr = dat.Z + static_cast<std::size_t>(r) * dat.D;
  for (int d = 0; d < dat.D; ++d) {
    if (zr[d] != 0.0 && dat.s_phi_idx[d] >= 0) push_u(dat.s_phi_idx[d]);
  }
  if (dat.fam_type == 0) {
    if (dat.disc_kind && (dat.disc_kind[r] == 1 || dat.disc_kind[r] == 2)) push_u(dat.disc_idx[r]);
    if (dat.sub_fam == 2 && dat.sig_e_phi >= 0) push_u(dat.sig_e_phi);
  } else if (dat.fam_type == 1) {
    const int L = dat.sub_fam;
    const std::size_t off = static_cast<std::size_t>(r) * L;
    for (int h = 0; h < L; ++h) {
      if (dat.cut_kind[off + h] == 1 || dat.cut_kind[off + h] == 2) push_u(dat.cut_idx[off + h]);
      if (dat.sdisc_kind[off + h] == 1 || dat.sdisc_kind[off + h] == 2) push_u(dat.sdisc_idx[off + h]);
    }
  } else {
    if (dat.disc_kind && (dat.disc_kind[r] == 1 || dat.disc_kind[r] == 2)) push_u(dat.disc_idx[r]);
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

struct BlockInnerAccum {
  bool ok = true;
  double sum_mp = 0.0;
  arma::vec g_sub;     // [k]（已含負號，對應 grad J）
  arma::mat B_blk;     // 若 need_h：只存區塊對角元素扁平向量更好；這裡改用 vector<double>
  std::vector<double> B_flat;  // [sum_b m_b * m_b]
  arma::mat C_mat;     // [k, k]
};

inline void eval_inner_range(const LouisBlockData& dat, const std::vector<int>& b_flat_off,
                             int p_beg, int p_end, const arma::vec& psi_ord, const double* phi,
                             bool need_h, bool need_pi, arma::mat* pi_out, BlockInnerAccum& acc) {
  const int n_t = dat.n_t;
  const int D = dat.D;
  const int k = dat.k;
  const int total_b_flat = b_flat_off.back();

  acc.ok = true;
  acc.sum_mp = 0.0;
  acc.g_sub.zeros(k);
  if (need_h) {
    acc.B_flat.assign(total_b_flat, 0.0);
    acc.C_mat.zeros(k, k);
  }

  std::vector<double> a(n_t), pi(n_t);
  arma::mat g_u(n_t, k);
  std::vector<int> touched;
  touched.reserve(k);
  std::vector<unsigned char> seen(k, 0);

  const int chunk_cap = need_h ? std::min(64, std::max(1, p_end - p_beg)) : 0;
  arma::mat G_chunk;
  if (need_h) G_chunk.set_size(chunk_cap * n_t, k);
  int c_rows = 0;

  auto flush_chunk = [&]() {
    if (c_rows > 0) {
      acc.C_mat += G_chunk.rows(0, c_rows - 1).t() * G_chunk.rows(0, c_rows - 1);
      c_rows = 0;
    }
  };

  double g_loc[LB_MAX_MB];
  double S_loc[LB_MAX_MB * LB_MAX_MB];
  constexpr double neg_inf = -std::numeric_limits<double>::infinity();

  for (int p = p_beg; p < p_end; ++p) {
    const double* base_p = dat.base_pt + static_cast<std::size_t>(p) * n_t;
    const double* U_p = dat.U + static_cast<std::size_t>(p) * D * n_t;
    for (int t = 0; t < n_t; ++t) a[t] = base_p[t];

    const int r0 = dat.unit_ptr[p];
    const int r1 = dat.unit_ptr[p + 1];

    // Pass 1：僅算 l0 得到 log-sum-exp 與後驗權重 pi[t]
    for (int r = r0; r < r1; ++r) {
      const int b = dat.row_blk[r];
      const double* psi_b = b >= 0 ? (psi_ord.memptr() + dat.blk_ptr[b]) : nullptr;
      for (int t = 0; t < n_t; ++t) {
        const double l0 = eval_row_l0(dat, r, t, U_p, psi_b, phi);
        if (!std::isfinite(l0)) { acc.ok = false; return; }
        a[t] += l0;
      }
    }

    double amax = neg_inf;
    for (int t = 0; t < n_t; ++t) if (a[t] > amax) amax = a[t];
    if (!std::isfinite(amax)) { acc.ok = false; return; }
    double sum_w = 0.0;
    for (int t = 0; t < n_t; ++t) {
      const double w = std::exp(a[t] - amax);
      pi[t] = w;
      sum_w += w;
    }
    if (!(sum_w > 0.0) || !std::isfinite(sum_w)) { acc.ok = false; return; }
    acc.sum_mp += amax + std::log(sum_w);
    const double inv_sw = 1.0 / sum_w;
    for (int t = 0; t < n_t; ++t) pi[t] *= inv_sw;
    if (need_pi && pi_out) {
      for (int t = 0; t < n_t; ++t) (*pi_out)(p, t) = pi[t];
    }

    // Pass 2：對每個列算解析 (g_loc, S_loc) 並累積 g_u 與 B_flat
    touched.clear();
    for (int r = r0; r < r1; ++r) {
      const int b = dat.row_blk[r];
      if (b < 0) continue;
      const int b0 = dat.blk_ptr[b];
      const int mb = dat.blk_ptr[b + 1] - b0;
      for (int c = 0; c < mb; ++c) {
        const int j = b0 + c;
        if (!seen[j]) {
          seen[j] = 1;
          touched.push_back(j);
          double* col = g_u.colptr(j);
          for (int t = 0; t < n_t; ++t) col[t] = 0.0;
        }
      }
    }

    for (int r = r0; r < r1; ++r) {
      const int b = dat.row_blk[r];
      if (b < 0) continue;
      const int b0 = dat.blk_ptr[b];
      const int mb = dat.blk_ptr[b + 1] - b0;
      const double* psi_b = psi_ord.memptr() + b0;
      double* B_b = need_h ? (acc.B_flat.data() + b_flat_off[b]) : nullptr;

      for (int t = 0; t < n_t; ++t) {
        const double pt = pi[t];
        if (pt == 0.0) continue;
        double l0_dummy;
        eval_row_full<double>(dat, r, t, U_p, psi_b, mb, -1, phi, -1, need_h, l0_dummy, g_loc, S_loc);
        for (int c = 0; c < mb; ++c) g_u.colptr(b0 + c)[t] += g_loc[c];
        if (need_h) {
          for (int q = 0; q < mb * mb; ++q) B_b[q] += pt * S_loc[q];
        }
      }
    }

    if (need_h) {
      double* g_dst_base = G_chunk.memptr();
      const std::size_t ld = G_chunk.n_rows;
      for (int j = 0; j < k; ++j) {
        if (seen[j]) continue;
        double* dst = g_dst_base + static_cast<std::size_t>(j) * ld + c_rows;
        for (int t = 0; t < n_t; ++t) dst[t] = 0.0;
      }
      for (int j : touched) {
        const double* gj = g_u.colptr(j);
        double gb = 0.0;
        for (int t = 0; t < n_t; ++t) gb += pi[t] * gj[t];
        acc.g_sub[j] -= gb;
        double* dst = g_dst_base + static_cast<std::size_t>(j) * ld + c_rows;
        for (int t = 0; t < n_t; ++t) dst[t] = std::sqrt(pi[t]) * (gj[t] - gb);
      }
      c_rows += n_t;
      if (c_rows == chunk_cap * n_t) flush_chunk();
    } else {
      for (int j : touched) {
        const double* gj = g_u.colptr(j);
        double gb = 0.0;
        for (int t = 0; t < n_t; ++t) gb += pi[t] * gj[t];
        acc.g_sub[j] -= gb;
      }
    }

    for (int j : touched) seen[j] = 0;
  }

  if (need_h) flush_chunk();
}

inline double eval_inner(const LouisBlockData& dat, const std::vector<int>& b_flat_off,
                         const arma::vec& psi_ord, const double* phi,
                         const arma::vec& mu_ord, const arma::vec& log_sig_ord,
                         bool need_h, bool need_pi, int n_threads,
                         arma::vec& g_psi, arma::mat& H_psi, arma::mat& pi_out) {
  const int N = dat.N;
  const int k = dat.k;
  static constexpr double half_log2pi = 0.91893853320467274178;

  double neg_o = -dat.const_ll;
  g_psi.set_size(k);
  arma::vec inv_var_psi(k);
  for (int j = 0; j < k; ++j) {
    const double sp = std::exp(log_sig_ord[j]);
    const double iv = 1.0 / (sp * sp);
    inv_var_psi[j] = iv;
    const double diff = psi_ord[j] - mu_ord[j];
    neg_o += 0.5 * diff * diff * iv + log_sig_ord[j] + half_log2pi;
    g_psi[j] = diff * iv;
  }

  if (need_pi) pi_out.set_size(N, dat.n_t);

  const int nt_use = std::max(1, std::min(n_threads, N / 16 > 0 ? N / 16 : 1));
  std::vector<BlockInnerAccum> accs(nt_use);

  if (nt_use == 1) {
    eval_inner_range(dat, b_flat_off, 0, N, psi_ord, phi, need_h, need_pi,
                     need_pi ? &pi_out : nullptr, accs[0]);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(nt_use - 1);
    for (int tid = 0; tid < nt_use; ++tid) {
      const int p0 = (tid * N) / nt_use;
      const int p1 = ((tid + 1) * N) / nt_use;
      if (tid + 1 < nt_use) {
        pool.emplace_back([&, tid, p0, p1]() {
          eval_inner_range(dat, b_flat_off, p0, p1, psi_ord, phi, need_h, need_pi,
                           need_pi ? &pi_out : nullptr, accs[tid]);
        });
      } else {
        eval_inner_range(dat, b_flat_off, p0, p1, psi_ord, phi, need_h, need_pi,
                         need_pi ? &pi_out : nullptr, accs[tid]);
      }
    }
    for (auto& th : pool) th.join();
  }

  double sum_mp = 0.0;
  std::vector<double> B_tot;
  if (need_h) {
    B_tot.assign(b_flat_off.back(), 0.0);
    H_psi.zeros(k, k);
  }
  for (int tid = 0; tid < nt_use; ++tid) {
    if (!accs[tid].ok) return std::numeric_limits<double>::quiet_NaN();
    sum_mp += accs[tid].sum_mp;
    g_psi += accs[tid].g_sub;
    if (need_h) {
      for (std::size_t q = 0; q < B_tot.size(); ++q) B_tot[q] += accs[tid].B_flat[q];
      H_psi -= accs[tid].C_mat;
    }
  }

  // 單位外觀測列（partly-data sr：權重 1、無求積變異）
  double g_loc[LB_MAX_MB];
  double S_loc[LB_MAX_MB * LB_MAX_MB];
  for (int idx_o = 0; idx_o < dat.M_out; ++idx_o) {
    const int r = dat.M_in + idx_o;
    const int b = dat.row_blk[r];
    const int b0 = b >= 0 ? dat.blk_ptr[b] : 0;
    const int mb = b >= 0 ? (dat.blk_ptr[b + 1] - b0) : 0;
    const double* psi_b = b >= 0 ? (psi_ord.memptr() + b0) : nullptr;
    double l0;
    eval_row_full<double>(dat, r, 0, nullptr, psi_b, mb, -1, phi, -1, need_h, l0, g_loc, S_loc);
    if (!std::isfinite(l0)) return std::numeric_limits<double>::quiet_NaN();
    sum_mp += l0;
    for (int c = 0; c < mb; ++c) g_psi[b0 + c] -= g_loc[c];
    if (need_h && b >= 0) {
      double* B_b = B_tot.data() + b_flat_off[b];
      for (int q = 0; q < mb * mb; ++q) B_b[q] += S_loc[q];
    }
  }

  if (need_h) {
    for (int b = 0; b < dat.n_blk; ++b) {
      const int b0 = dat.blk_ptr[b];
      const int mb = dat.blk_ptr[b + 1] - b0;
      const double* B_b = B_tot.data() + b_flat_off[b];
      for (int i = 0; i < mb; ++i) {
        for (int j = 0; j < mb; ++j) {
          H_psi(b0 + i, b0 + j) += B_b[i * mb + j];
        }
      }
    }
    for (int j = 0; j < k; ++j) H_psi(j, j) += inv_var_psi[j];
    H_psi = 0.5 * (H_psi + H_psi.t());
  }

  return -(dat.log_det_sum + sum_mp) + neg_o;
}

struct BlockGradAccum {
  arma::vec dJ_dphi;
  arma::vec T_psi;
  arma::vec T_phi;
  arma::mat J_phi_psi;
};

inline void eval_outer_grad_range(const LouisBlockData& dat, int p_beg, int p_end,
                                  const arma::vec& psi_ord, const double* phi,
                                  const arma::mat& W, BlockGradAccum& ga) {
  const int n_t = dat.n_t;
  const int D = dat.D;
  const int k = dat.k;
  const int p_phi = dat.p_phi;

  ga.dJ_dphi.zeros(p_phi);
  ga.T_psi.zeros(k);
  ga.T_phi.zeros(p_phi);
  ga.J_phi_psi.zeros(p_phi, k);

  std::vector<double> a(n_t), pi(n_t), tau(n_t), kappa(n_t);
  arma::mat d_u(n_t, k), wd_u(n_t, k);
  arma::mat f_u;
  if (p_phi > 0) f_u.set_size(n_t, p_phi);

  std::vector<int> touched_psi, touched_phi;
  touched_psi.reserve(k);
  touched_phi.reserve(p_phi);
  std::vector<unsigned char> seen_psi(k, 0), seen_phi(p_phi, 0);

  double g_loc_d[LB_MAX_MB], S_loc_d[LB_MAX_MB * LB_MAX_MB];
  Dual g_loc_D[LB_MAX_MB], S_loc_D[LB_MAX_MB * LB_MAX_MB];
  double W_blk[LB_MAX_MB * LB_MAX_MB];
  int row_phis[64];
  constexpr double neg_inf = -std::numeric_limits<double>::infinity();

  for (int p = p_beg; p < p_end; ++p) {
    const double* base_p = dat.base_pt + static_cast<std::size_t>(p) * n_t;
    const double* U_p = dat.U + static_cast<std::size_t>(p) * D * n_t;
    for (int t = 0; t < n_t; ++t) {
      a[t] = base_p[t];
      tau[t] = 0.0;
    }

    const int r0 = dat.unit_ptr[p];
    const int r1 = dat.unit_ptr[p + 1];

    // Pass 1：l0 -> pi[t]
    for (int r = r0; r < r1; ++r) {
      const int b = dat.row_blk[r];
      const double* psi_b = b >= 0 ? (psi_ord.memptr() + dat.blk_ptr[b]) : nullptr;
      for (int t = 0; t < n_t; ++t) {
        a[t] += eval_row_l0(dat, r, t, U_p, psi_b, phi);
      }
    }
    double amax = neg_inf;
    for (int t = 0; t < n_t; ++t) if (a[t] > amax) amax = a[t];
    double sum_w = 0.0;
    for (int t = 0; t < n_t; ++t) {
      const double w = std::isfinite(a[t]) ? std::exp(a[t] - amax) : 0.0;
      pi[t] = w;
      sum_w += w;
    }
    const double inv_sw = 1.0 / sum_w;
    for (int t = 0; t < n_t; ++t) pi[t] *= inv_sw;

    // 標記本單位碰到的 psi 與 phi
    touched_psi.clear();
    touched_phi.clear();
    for (int r = r0; r < r1; ++r) {
      const int b = dat.row_blk[r];
      if (b >= 0) {
        const int b0 = dat.blk_ptr[b];
        const int mb = dat.blk_ptr[b + 1] - b0;
        for (int c = 0; c < mb; ++c) {
          const int j = b0 + c;
          if (!seen_psi[j]) {
            seen_psi[j] = 1;
            touched_psi.push_back(j);
            double* col = d_u.colptr(j);
            for (int t = 0; t < n_t; ++t) col[t] = 0.0;
          }
        }
      }
      const int n_rp = collect_row_phis(dat, r, row_phis);
      for (int q = 0; q < n_rp; ++q) {
        const int m = row_phis[q];
        if (!seen_phi[m]) {
          seen_phi[m] = 1;
          touched_phi.push_back(m);
          double* col = f_u.colptr(m);
          for (int t = 0; t < n_t; ++t) col[t] = 0.0;
        }
      }
    }

    // Pass 2（純 double）：組 d_u 與 tau[t] = sum_r tr(W_b * S_loc)
    for (int r = r0; r < r1; ++r) {
      const int b = dat.row_blk[r];
      if (b < 0) continue;
      const int b0 = dat.blk_ptr[b];
      const int mb = dat.blk_ptr[b + 1] - b0;
      const double* psi_b = psi_ord.memptr() + b0;
      for (int i = 0; i < mb; ++i)
        for (int j = 0; j < mb; ++j)
          W_blk[i * mb + j] = W(b0 + i, b0 + j);

      for (int t = 0; t < n_t; ++t) {
        if (pi[t] == 0.0) continue;
        double l0_dummy;
        eval_row_full<double>(dat, r, t, U_p, psi_b, mb, -1, phi, -1, true, l0_dummy, g_loc_d, S_loc_d);
        for (int c = 0; c < mb; ++c) d_u.colptr(b0 + c)[t] += g_loc_d[c];
        double tr_ws = 0.0;
        for (int q = 0; q < mb * mb; ++q) tr_ws += W_blk[q] * S_loc_d[q];
        tau[t] += tr_ws;
      }
    }

    // 中心化 d_u 並算 wd_u = d_u * W 與 kappa[t] = d_u(t) . wd_u(t)
    // 未碰到的欄在 d_u 設 0（只在有未碰欄時清零）
    if (static_cast<int>(touched_psi.size()) < k) {
      for (int j = 0; j < k; ++j) {
        if (!seen_psi[j]) {
          double* col = d_u.colptr(j);
          for (int t = 0; t < n_t; ++t) col[t] = 0.0;
        }
      }
    }
    for (int j : touched_psi) {
      double* dj = d_u.colptr(j);
      double gb = 0.0;
      for (int t = 0; t < n_t; ++t) gb += pi[t] * dj[t];
      for (int t = 0; t < n_t; ++t) dj[t] -= gb;
    }
    wd_u = d_u * W;
    for (int t = 0; t < n_t; ++t) kappa[t] = 0.0;
    for (int j : touched_psi) {
      const double* dj = d_u.colptr(j);
      const double* wdj = wd_u.colptr(j);
      for (int t = 0; t < n_t; ++t) kappa[t] += dj[t] * wdj[t];
    }

    // t1 + t3 對 psi：+sum_t pi[t] * (tau[t] - kappa[t]) * d_u(t, j)
    for (int j : touched_psi) {
      const double* dj = d_u.colptr(j);
      double acc_t = 0.0;
      for (int t = 0; t < n_t; ++t) acc_t += pi[t] * (tau[t] - kappa[t]) * dj[t];
      ga.T_psi[j] += acc_t;
    }

    // Pass 3（Dual）：算每列的 t2(psi), t4(psi), f_u, t2(phi), t4(phi), J_phi_psi(直接項)
    for (int r = r0; r < r1; ++r) {
      const int b = dat.row_blk[r];
      const int b0 = b >= 0 ? dat.blk_ptr[b] : 0;
      const int mb = b >= 0 ? (dat.blk_ptr[b + 1] - b0) : 0;
      const double* psi_b = b >= 0 ? (psi_ord.memptr() + b0) : nullptr;
      if (mb > 0) {
        for (int i = 0; i < mb; ++i)
          for (int j = 0; j < mb; ++j)
            W_blk[i * mb + j] = W(b0 + i, b0 + j);
      }
      const int n_rp = collect_row_phis(dat, r, row_phis);

      for (int t = 0; t < n_t; ++t) {
        const double pt = pi[t];
        if (pt == 0.0) continue;

        // (a) 掃描區塊內每個 psi 座標：c == 0 同時給出 S_loc.v 用於 t4(psi)
        for (int c = 0; c < mb; ++c) {
          Dual l0_D;
          eval_row_full<Dual>(dat, r, t, U_p, psi_b, mb, c, phi, -1, true, l0_D, g_loc_D, S_loc_D);
          double tr_wdS = 0.0;
          for (int q = 0; q < mb * mb; ++q) tr_wdS += W_blk[q] * S_loc_D[q].d;
          ga.T_psi[b0 + c] += pt * tr_wdS;

          if (c == 0) {
            // t4(psi): +2 * pi[t] * (S_loc * wd_u_b)
            for (int i = 0; i < mb; ++i) {
              double sw = 0.0;
              for (int j = 0; j < mb; ++j) sw += S_loc_D[i * mb + j].v * wd_u(t, b0 + j);
              ga.T_psi[b0 + i] += 2.0 * pt * sw;
            }
          }
        }

        // (b) 掃描該列碰到的每個外層參數 phi_m
        for (int q = 0; q < n_rp; ++q) {
          const int m = row_phis[q];
          Dual l0_D;
          eval_row_full<Dual>(dat, r, t, U_p, psi_b, mb, -1, phi, m, mb > 0, l0_D, g_loc_D, S_loc_D);
          f_u.colptr(m)[t] += l0_D.d;
          if (mb > 0) {
            double tr_wdS = 0.0;
            for (int z = 0; z < mb * mb; ++z) tr_wdS += W_blk[z] * S_loc_D[z].d;
            ga.T_phi[m] += pt * tr_wdS;

            double wg_dot = 0.0;
            for (int c = 0; c < mb; ++c) {
              const double dgc = g_loc_D[c].d;
              wg_dot += wd_u(t, b0 + c) * dgc;
              ga.J_phi_psi(m, b0 + c) -= pt * dgc;
            }
            ga.T_phi[m] -= 2.0 * pt * wg_dot;
          }
        }
      }
    }

    // 結束本單位：中心化 f_u 並累加 dJ_dphi、t1+t3(phi)、J_phi_psi(共變異數項)
    for (int m : touched_phi) {
      double* fm = f_u.colptr(m);
      double fb = 0.0;
      for (int t = 0; t < n_t; ++t) fb += pi[t] * fm[t];
      ga.dJ_dphi[m] -= fb;
      for (int t = 0; t < n_t; ++t) fm[t] -= fb;

      double acc_t = 0.0;
      for (int t = 0; t < n_t; ++t) acc_t += pi[t] * (tau[t] - kappa[t]) * fm[t];
      ga.T_phi[m] += acc_t;

      for (int j : touched_psi) {
        const double* dj = d_u.colptr(j);
        double cov = 0.0;
        for (int t = 0; t < n_t; ++t) cov += pi[t] * fm[t] * dj[t];
        ga.J_phi_psi(m, j) -= cov;
      }
    }

    for (int j : touched_psi) seen_psi[j] = 0;
    for (int m : touched_phi) seen_phi[m] = 0;
  }
}

inline void eval_outer_grad(const LouisBlockData& dat, const arma::vec& psi_ord,
                            const double* phi, const arma::vec& mu_ord, const arma::vec& log_sig_ord,
                            const arma::mat& W, int n_threads,
                            arma::vec& gr_phi, arma::vec& gr_mu_ord, arma::vec& gr_ls_ord) {
  const int N = dat.N;
  const int k = dat.k;
  const int p_phi = dat.p_phi;

  const int nt_use = std::max(1, std::min(n_threads, N / 16 > 0 ? N / 16 : 1));
  std::vector<BlockGradAccum> gas(nt_use);

  if (nt_use == 1) {
    eval_outer_grad_range(dat, 0, N, psi_ord, phi, W, gas[0]);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(nt_use - 1);
    for (int tid = 0; tid < nt_use; ++tid) {
      const int p0 = (tid * N) / nt_use;
      const int p1 = ((tid + 1) * N) / nt_use;
      if (tid + 1 < nt_use) {
        pool.emplace_back([&, tid, p0, p1]() {
          eval_outer_grad_range(dat, p0, p1, psi_ord, phi, W, gas[tid]);
        });
      } else {
        eval_outer_grad_range(dat, p0, p1, psi_ord, phi, W, gas[tid]);
      }
    }
    for (auto& th : pool) th.join();
  }

  arma::vec dJ_dphi(p_phi, arma::fill::zeros);
  arma::vec T_psi(k, arma::fill::zeros);
  arma::vec T_phi(p_phi, arma::fill::zeros);
  arma::mat J_phi_psi(p_phi, k, arma::fill::zeros);
  for (int tid = 0; tid < nt_use; ++tid) {
    dJ_dphi += gas[tid].dJ_dphi;
    T_psi += gas[tid].T_psi;
    T_phi += gas[tid].T_phi;
    J_phi_psi += gas[tid].J_phi_psi;
  }

  // 單位外觀測列（權重 1，只貢獻 dJ_dphi、t2、J_phi_psi 直接項）
  Dual g_loc_D[LB_MAX_MB], S_loc_D[LB_MAX_MB * LB_MAX_MB];
  double W_blk[LB_MAX_MB * LB_MAX_MB];
  int row_phis[64];
  for (int idx_o = 0; idx_o < dat.M_out; ++idx_o) {
    const int r = dat.M_in + idx_o;
    const int b = dat.row_blk[r];
    const int b0 = b >= 0 ? dat.blk_ptr[b] : 0;
    const int mb = b >= 0 ? (dat.blk_ptr[b + 1] - b0) : 0;
    const double* psi_b = b >= 0 ? (psi_ord.memptr() + b0) : nullptr;
    if (mb > 0) {
      for (int i = 0; i < mb; ++i)
        for (int j = 0; j < mb; ++j)
          W_blk[i * mb + j] = W(b0 + i, b0 + j);
    }
    for (int c = 0; c < mb; ++c) {
      Dual l0_D;
      eval_row_full<Dual>(dat, r, 0, nullptr, psi_b, mb, c, phi, -1, true, l0_D, g_loc_D, S_loc_D);
      double tr_wdS = 0.0;
      for (int z = 0; z < mb * mb; ++z) tr_wdS += W_blk[z] * S_loc_D[z].d;
      T_psi[b0 + c] += tr_wdS;
    }
    const int n_rp = collect_row_phis(dat, r, row_phis);
    for (int q = 0; q < n_rp; ++q) {
      const int m = row_phis[q];
      Dual l0_D;
      eval_row_full<Dual>(dat, r, 0, nullptr, psi_b, mb, -1, phi, m, mb > 0, l0_D, g_loc_D, S_loc_D);
      dJ_dphi[m] -= l0_D.d;
      if (mb > 0) {
        double tr_wdS = 0.0;
        for (int z = 0; z < mb * mb; ++z) tr_wdS += W_blk[z] * S_loc_D[z].d;
        T_phi[m] += tr_wdS;
        for (int c = 0; c < mb; ++c) J_phi_psi(m, b0 + c) -= g_loc_D[c].d;
      }
    }
  }

  arma::vec v = 0.5 * (W * T_psi);
  if (p_phi > 0) {
    gr_phi = dJ_dphi + 0.5 * T_phi - J_phi_psi * v;
  } else {
    gr_phi.reset();
  }

  gr_mu_ord.set_size(k);
  gr_ls_ord.set_size(k);
  for (int j = 0; j < k; ++j) {
    const double sp = std::exp(log_sig_ord[j]);
    const double iv = 1.0 / (sp * sp);
    const double diff = psi_ord[j] - mu_ord[j];
    gr_mu_ord[j] = (-diff + v[j]) * iv;
    gr_ls_ord[j] = (1.0 - diff * diff * iv) - W(j, j) * iv + 2.0 * diff * v[j] * iv;
  }
}

}  // namespace lb_detail

// 完整單次外層求值（融合 Marquardt 阻尼 Newton + 精確 Dual 伴隨梯度）
inline LouisBlockResult louis_block_solve(const LouisBlockData& dat,
                                          const double* psi_init, const double* phi,
                                          const double* mu_psi, const double* log_sig_psi,
                                          bool need_grad, bool need_pi,
                                          double inner_tol, int max_iter, int n_threads) {
  LouisBlockResult res;
  res.ok = false;
  res.iters = 0;
  res.fn = std::numeric_limits<double>::quiet_NaN();
  res.j_val = std::numeric_limits<double>::quiet_NaN();
  res.log_det_h = std::numeric_limits<double>::quiet_NaN();

  const int k = dat.k;
  const int n_blk = dat.n_blk;
  std::vector<int> b_flat_off(n_blk + 1, 0);
  for (int b = 0; b < n_blk; ++b) {
    const int mb = dat.blk_ptr[b + 1] - dat.blk_ptr[b];
    if (mb < 0 || mb > LB_MAX_MB) return res;
    b_flat_off[b + 1] = b_flat_off[b] + mb * mb;
  }

  // 轉為區塊連續順序
  arma::vec psi_ord(k), mu_ord(k), ls_ord(k);
  for (int j = 0; j < k; ++j) {
    const int orig = dat.blk_psi_idx[j];
    psi_ord[j] = psi_init[orig];
    mu_ord[j] = mu_psi[orig];
    ls_ord[j] = log_sig_psi[orig];
  }

  arma::vec g_psi(k), g_try(k);
  arma::mat H_psi(k, k), H_dummy, pi_dummy;
  arma::mat L_chol(k, k);

  double j_cur = lb_detail::eval_inner(dat, b_flat_off, psi_ord, phi, mu_ord, ls_ord,
                                       true, false, n_threads, g_psi, H_psi, pi_dummy);
  if (!std::isfinite(j_cur)) {
    psi_ord = mu_ord;
    j_cur = lb_detail::eval_inner(dat, b_flat_off, psi_ord, phi, mu_ord, ls_ord,
                                  true, false, n_threads, g_psi, H_psi, pi_dummy);
    if (!std::isfinite(j_cur)) return res;
  }

  double damp = 0.0;
  bool converged = false;
  double ld_fin = std::numeric_limits<double>::quiet_NaN();
  double g_prev = std::numeric_limits<double>::infinity();
  int n_stall = 0;

  for (int it = 0; it < max_iter; ++it) {
    const double g_max = arma::abs(g_psi).max();
    if (std::isfinite(g_max) && g_max < inner_tol && arma::chol(L_chol, H_psi, "lower")) {
      ld_fin = 2.0 * arma::sum(arma::log(L_chol.diag()));
      converged = std::isfinite(ld_fin);
      break;
    }

    arma::vec step(k);
    bool chol_ok = false;
    double d_try = damp;
    for (int att = 0; att < 12; ++att) {
      arma::mat H_d = H_psi;
      if (d_try > 0.0) {
        for (int j = 0; j < k; ++j) H_d(j, j) += d_try * std::max(1.0, std::abs(H_psi(j, j)));
      }
      if (arma::chol(L_chol, H_d, "lower")) {
        arma::vec y_sol = arma::solve(arma::trimatl(L_chol), g_psi);
        step = arma::solve(arma::trimatu(L_chol.t()), y_sol);
        if (step.is_finite()) {
          chol_ok = true;
          break;
        }
      }
      d_try = (d_try == 0.0) ? 1e-8 : d_try * 10.0;
    }
    if (!chol_ok) break;

    const double slope = arma::dot(g_psi, step);
    if (!std::isfinite(slope) || slope < 0.0) {
      damp = (d_try == 0.0) ? 1e-4 : d_try * 100.0;
      if (damp > 1e10) break;
      continue;
    }

    // Boyd Newton 減量浮點極限停止準則（處理 σ = 1e-8 邊界時先驗精度 1e16 造成的 |g| 捨入地板）
    const bool stalled = (d_try == 0.0) &&
                         (0.5 * slope < 64.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(j_cur))) &&
                         (g_max > 0.5 * g_prev);
    n_stall = stalled ? (n_stall + 1) : 0;
    if (n_stall >= 2 && arma::chol(L_chol, H_psi, "lower")) {
      ld_fin = 2.0 * arma::sum(arma::log(L_chol.diag()));
      converged = std::isfinite(ld_fin);
      break;
    }

    double alpha = 1.0;
    bool accepted = false;
    double j_new = std::numeric_limits<double>::quiet_NaN();
    arma::vec psi_new(k);
    for (int ls = 0; ls < 25; ++ls) {
      psi_new = psi_ord - alpha * step;
      j_new = lb_detail::eval_inner(dat, b_flat_off, psi_new, phi, mu_ord, ls_ord,
                                    false, false, n_threads, g_try, H_dummy, pi_dummy);
      if (std::isfinite(j_new) && g_try.is_finite() && j_new <= j_cur + 1e-10 * std::abs(j_cur)) {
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
    psi_ord = psi_new;
    res.iters = it + 1;
    damp = (d_try > 0.0) ? d_try * 0.01 : 0.0;
    if (damp < 1e-8) damp = 0.0;

    j_cur = lb_detail::eval_inner(dat, b_flat_off, psi_ord, phi, mu_ord, ls_ord,
                                  true, false, n_threads, g_psi, H_psi, pi_dummy);
    if (!std::isfinite(j_cur)) break;

    const double step_max = alpha * arma::abs(step).max();
    const double gm_now = arma::abs(g_psi).max();
    if (step_max < 1e-11 && gm_now < 1e-6 && arma::chol(L_chol, H_psi, "lower")) {
      ld_fin = 2.0 * arma::sum(arma::log(L_chol.diag()));
      converged = std::isfinite(ld_fin);
      break;
    }
  }

  if (!converged) {
    const double g_max = arma::abs(g_psi).max();
    if (std::isfinite(g_max) && g_max < 1e-5 && arma::chol(L_chol, H_psi, "lower")) {
      ld_fin = 2.0 * arma::sum(arma::log(L_chol.diag()));
      converged = std::isfinite(ld_fin);
    }
  }
  if (!converged) return res;

  if (need_pi) {
    lb_detail::eval_inner(dat, b_flat_off, psi_ord, phi, mu_ord, ls_ord,
                          false, true, n_threads, g_try, H_dummy, res.pi);
  }

  static constexpr double half_log2pi = 0.91893853320467274178;
  res.ok = true;
  res.j_val = j_cur;
  res.log_det_h = ld_fin;
  res.fn = j_cur + 0.5 * ld_fin - k * half_log2pi;

  // 反排列回原始 psi 順序
  res.psi.set_size(k);
  res.H.set_size(k, k);
  for (int i = 0; i < k; ++i) {
    const int oi = dat.blk_psi_idx[i];
    res.psi[oi] = psi_ord[i];
    for (int j = 0; j < k; ++j) {
      res.H(oi, dat.blk_psi_idx[j]) = H_psi(i, j);
    }
  }

  if (need_grad) {
    arma::mat L_inv = arma::solve(arma::trimatl(L_chol), arma::eye<arma::mat>(k, k));
    arma::mat W = L_inv.t() * L_inv;
    W = 0.5 * (W + W.t());
    arma::vec gr_mu_ord, gr_ls_ord;
    lb_detail::eval_outer_grad(dat, psi_ord, phi, mu_ord, ls_ord, W, n_threads,
                               res.gr_phi, gr_mu_ord, gr_ls_ord);
    res.gr_mu_psi.set_size(k);
    res.gr_log_sig_psi.set_size(k);
    for (int i = 0; i < k; ++i) {
      const int oi = dat.blk_psi_idx[i];
      res.gr_mu_psi[oi] = gr_mu_ord[i];
      res.gr_log_sig_psi[oi] = gr_ls_ord[i];
    }
  }

  return res;
}

}  // namespace libjaba

#endif
