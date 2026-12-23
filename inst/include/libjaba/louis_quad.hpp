// Streaming 多維求積 + Louis Hessian + 融合內層 Newton + 精確伴隨外層梯度（需 Armadillo）
// 專為個人多維求積（2D/3D+）疊加稠密共用 Laplace 層設計：
//   1. 逐單位（unit）streaming 累加，不配置整張 [N, n_t, k] 大陣列，3D 343 點仍維持 < 2 MB 工作記憶體。
//   2. 內圈對節點 t = 0..n_t-1 連續存取（SIMD 友善），以小批次 BLAS dsyrk 累加遺失資訊矩陣 C。
//   3. 內層阻尼 Newton（Marquardt 阻尼＋回溯線搜尋）完全在 C++ 執行，零 R <-> C++ 往返。
//   4. 外層梯度以 Louis 恆等式＋Margossian et al. (2020) 伴隨法（t1..t4）精確計算。
#ifndef LIBJABA_LOUIS_QUAD_HPP
#define LIBJABA_LOUIS_QUAD_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>
#include "math.hpp"

namespace libjaba {

struct LouisQuadData {
  int N;           // 求積單位數（人數）
  int n_t;         // 每單位節點數（q^D）
  int D;           // 個人潛在維度
  int k;           // Laplace 隨機效果維度（例如題數 J）
  int p_fix;       // 固定效果設計矩陣 X 的欄數
  int family;      // 0 = bernoulli_logit, 1 = poisson_log, 2 = normal
  double log_det_sum;  // sum_p log|L_p|

  // 觀測已依 unit 排序後的 CSR 陣列（長度 M = unit_ptr[N]）
  const int* unit_ptr;     // N + 1（0-based）
  const int* lap_idx;      // M（0-based, 0..k-1，或 < 0 表示無 Laplace 項）
  const double* lap_coef;  // M（例如 -b[item] 為 -1.0）
  const double* y;         // M
  const double* y_const;   // M（例如 Poisson 的 -lgamma(y + 1)，已預先算好）
  const double* offset;    // M（常數線性偏移，無則全 0）
  const double* X;         // M * p_fix（row-major: X[r * p_fix + m]）
  const double* Z;         // M * D（row-major: Z[r * D + d]）

  // 節點與基礎 log 權重（unit-major，使 t = 0..n_t-1 在記憶體中連續）
  const double* U;        // N * D * n_t: U[(p * D + d) * n_t + t]
  const double* base_pt;  // N * n_t: log_c[p, t] + prior_u[p, t]
};

struct LouisQuadResult {
  bool ok = false;
  double fn = std::numeric_limits<double>::quiet_NaN();
  double j_val = std::numeric_limits<double>::quiet_NaN();
  double log_det_h = std::numeric_limits<double>::quiet_NaN();
  double g_max = std::numeric_limits<double>::infinity();
  int iters = 0;
  arma::vec psi;
  arma::mat H;
  arma::vec gr_beta;           // p_fix
  arma::vec gr_s;              // D（對自然尺度 s_d 的導數；若用 log(s_d) 則再乘 s_d）
  arma::vec gr_mu_psi;         // k（逐元素對 psi 先驗平均的導數）
  arma::vec gr_log_sig_psi;    // k（逐元素對 log(sigma_psi) 的導數）
  double gr_log_sig_e = 0.0;   // family == 2 時對 log(sigma_e) 的導數
  arma::mat pi_mat;            // 若 need_pi == true，回傳 N x n_t 後驗權重供動差置中
};

namespace detail {

// 逐列密度的 (l0, l1, l2, l3) 對線性預測器 eta 的 0..3 階導數（每個密度僅 1 次 exp）
inline void row_derivs(int family, double y, double yc, double eta, double inv_var_e, double log_sig_e,
                       double& l0, double& l1, double& l2, double& l3) {
  if (family == 0) {
    // Bernoulli logit：共用單一次 std::exp(-|eta|) 同時算 softplus 與 sigmoid
    const double ae = std::fabs(eta);
    const double ez = std::exp(-ae);
    const double sp = (eta > 0.0 ? eta : 0.0) + std::log1p(ez);
    const double inv1p = 1.0 / (1.0 + ez);
    const double p = eta >= 0.0 ? inv1p : ez * inv1p;
    const double pq = p * (1.0 - p);
    l0 = y * eta - sp;
    l1 = y - p;
    l2 = -pq;
    l3 = -pq * (1.0 - 2.0 * p);
  } else if (family == 1) {
    // Poisson log
    const double lam = std::exp(eta);
    l0 = y * eta - lam + yc;
    l1 = y - lam;
    l2 = -lam;
    l3 = -lam;
  } else {
    // Normal
    const double r = y - eta;
    l0 = -0.5 * r * r * inv_var_e - log_sig_e - 0.91893853320467274178;
    l1 = r * inv_var_e;
    l2 = -inv_var_e;
    l3 = 0.0;
  }
}

// 計算單位區間 [p_beg, p_end) 的內層累加（純 C++ 執行緒安全，不碰任何 R API）
struct InnerAccum {
  bool ok = true;
  double sum_mp = 0.0;
  arma::vec g_sub;
  arma::vec b_diag;
  arma::mat C_mat;
};

inline void louis_eval_inner_range(const LouisQuadData& dat, int p_beg, int p_end,
                                   const arma::vec& psi, const double* beta, const double* s,
                                   double inv_var_e, double log_sig_e,
                                   bool need_h, bool need_pi,
                                   arma::mat* pi_out, InnerAccum& acc) {
  const int n_t = dat.n_t;
  const int D = dat.D;
  const int k = dat.k;
  const int p_fix = dat.p_fix;
  const int fam = dat.family;

  acc.ok = true;
  acc.sum_mp = 0.0;
  acc.g_sub.zeros(k);
  if (need_h) {
    acc.b_diag.zeros(k);
    acc.C_mat.zeros(k, k);
  }

  const int n_loc = p_end - p_beg;
  const int chunk_units = std::max(1, std::min(n_loc, 2048 / std::max(1, n_t)));
  arma::mat D_chunk;
  if (need_h) D_chunk.set_size(chunk_units * n_t, k);
  int chunk_pos = 0;

  std::vector<double> a(n_t), pi(n_t), sqrt_pi(n_t), eta_v(n_t);
  std::vector<double> d_u(static_cast<std::size_t>(n_t) * k);
  std::vector<double> s2_u(need_h ? static_cast<std::size_t>(n_t) * k : 1);
  std::vector<int> touched;
  touched.reserve(k);
  std::vector<unsigned char> seen(k, 0);

  for (int p = p_beg; p < p_end; ++p) {
    const double* base_p = dat.base_pt + static_cast<std::size_t>(p) * n_t;
    for (int t = 0; t < n_t; ++t) a[t] = base_p[t];

    const int r0 = dat.unit_ptr[p];
    const int r1 = dat.unit_ptr[p + 1];
    touched.clear();
    for (int r = r0; r < r1; ++r) {
      const int j = dat.lap_idx[r];
      if (j >= 0 && !seen[j]) {
        seen[j] = 1;
        touched.push_back(j);
        std::fill_n(d_u.data() + static_cast<std::size_t>(j) * n_t, n_t, 0.0);
        if (need_h) std::fill_n(s2_u.data() + static_cast<std::size_t>(j) * n_t, n_t, 0.0);
      }
    }

    const double* U_p = dat.U + static_cast<std::size_t>(p) * D * n_t;

    for (int r = r0; r < r1; ++r) {
      double eta_base = dat.offset[r];
      if (p_fix > 0) {
        const double* xr = dat.X + static_cast<std::size_t>(r) * p_fix;
        for (int m = 0; m < p_fix; ++m) eta_base += xr[m] * beta[m];
      }
      const int j = dat.lap_idx[r];
      const double cr = dat.lap_coef[r];
      if (j >= 0) eta_base += cr * psi[j];

      for (int t = 0; t < n_t; ++t) eta_v[t] = eta_base;
      const double* zr = dat.Z + static_cast<std::size_t>(r) * D;
      for (int d = 0; d < D; ++d) {
        const double zsd = zr[d] * s[d];
        if (zsd == 0.0) continue;
        const double* u_pd = U_p + static_cast<std::size_t>(d) * n_t;
        for (int t = 0; t < n_t; ++t) eta_v[t] += zsd * u_pd[t];
      }

      const double yr = dat.y[r];
      const double ycr = dat.y_const[r];
      double* dj = j >= 0 ? (d_u.data() + static_cast<std::size_t>(j) * n_t) : nullptr;
      double* s2j = (need_h && j >= 0) ? (s2_u.data() + static_cast<std::size_t>(j) * n_t) : nullptr;
      const double cr2 = cr * cr;

      for (int t = 0; t < n_t; ++t) {
        double l0, l1, l2, l3;
        row_derivs(fam, yr, ycr, eta_v[t], inv_var_e, log_sig_e, l0, l1, l2, l3);
        a[t] += l0;
        if (j >= 0) {
          dj[t] += cr * l1;
          if (need_h) s2j[t] += cr2 * l2;
        }
      }
    }

    double amax = neg_inf;
    for (int t = 0; t < n_t; ++t) {
      if (a[t] > amax) amax = a[t];
    }
    if (!std::isfinite(amax)) { acc.ok = false; return; }
    double sum_w = 0.0;
    for (int t = 0; t < n_t; ++t) {
      const double w = std::isfinite(a[t]) ? std::exp(a[t] - amax) : 0.0;
      pi[t] = w;
      sum_w += w;
    }
    if (!(sum_w > 0.0) || !std::isfinite(sum_w)) { acc.ok = false; return; }
    const double inv_sw = 1.0 / sum_w;
    acc.sum_mp += amax + std::log(sum_w);
    for (int t = 0; t < n_t; ++t) pi[t] *= inv_sw;
    if (need_pi && pi_out != nullptr) {
      for (int t = 0; t < n_t; ++t) (*pi_out)(p, t) = pi[t];
    }

    if (need_h) {
      for (int t = 0; t < n_t; ++t) sqrt_pi[t] = std::sqrt(pi[t]);
      const int row_base = chunk_pos * n_t;
      if (static_cast<int>(touched.size()) < k) {
        D_chunk.rows(row_base, row_base + n_t - 1).zeros();
      }
      for (int j : touched) {
        const double* dj = d_u.data() + static_cast<std::size_t>(j) * n_t;
        const double* s2j = s2_u.data() + static_cast<std::size_t>(j) * n_t;
        double gb = 0.0, bs = 0.0;
        for (int t = 0; t < n_t; ++t) {
          gb += pi[t] * dj[t];
          bs += pi[t] * s2j[t];
        }
        acc.g_sub[j] -= gb;
        acc.b_diag[j] += bs;
        double* dst_col = D_chunk.colptr(j) + row_base;
        for (int t = 0; t < n_t; ++t) dst_col[t] = sqrt_pi[t] * (dj[t] - gb);
      }
      chunk_pos++;
      if (chunk_pos == chunk_units) {
        acc.C_mat += D_chunk.t() * D_chunk;
        chunk_pos = 0;
      }
    } else {
      for (int j : touched) {
        const double* dj = d_u.data() + static_cast<std::size_t>(j) * n_t;
        double gb = 0.0;
        for (int t = 0; t < n_t; ++t) gb += pi[t] * dj[t];
        acc.g_sub[j] -= gb;
      }
    }

    for (int j : touched) seen[j] = 0;
  }

  if (need_h && chunk_pos > 0) {
    acc.C_mat += D_chunk.rows(0, chunk_pos * n_t - 1).t() * D_chunk.rows(0, chunk_pos * n_t - 1);
  }
}

// 計算單一 psi 下的 (J, g_psi, 可選 H_psi, 可選 pi_mat)，支援純 C++17 多執行緒分段平行
inline double louis_eval_inner(const LouisQuadData& dat, const arma::vec& psi,
                               const double* beta, const double* s,
                               const double* mu_psi, const double* log_sig_psi, double log_sig_e,
                               bool need_h, bool need_pi, int n_threads,
                               arma::vec& g_psi, arma::mat& H_psi, arma::mat& pi_out) {
  const int N = dat.N;
  const int k = dat.k;
  const int fam = dat.family;

  const double sig_e = fam == 2 ? std::exp(log_sig_e) : 1.0;
  const double inv_var_e = fam == 2 ? 1.0 / (sig_e * sig_e) : 1.0;

  double neg_o = 0.0;
  g_psi.zeros(k);
  std::vector<double> inv_var_psi(k);
  for (int j = 0; j < k; ++j) {
    const double sp = std::exp(log_sig_psi[j]);
    const double iv = 1.0 / (sp * sp);
    inv_var_psi[j] = iv;
    const double diff = psi[j] - mu_psi[j];
    neg_o += 0.5 * diff * diff * iv + 0.91893853320467274178 + log_sig_psi[j];
    g_psi[j] = diff * iv;
  }
  if (need_pi) pi_out.set_size(N, dat.n_t);

  const int nt_use = std::max(1, std::min(n_threads, N / 16 > 0 ? N / 16 : 1));
  std::vector<InnerAccum> accs(nt_use);

  if (nt_use == 1) {
    louis_eval_inner_range(dat, 0, N, psi, beta, s, inv_var_e, log_sig_e,
                           need_h, need_pi, need_pi ? &pi_out : nullptr, accs[0]);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(nt_use - 1);
    for (int tid = 0; tid < nt_use; ++tid) {
      const int p0 = (tid * N) / nt_use;
      const int p1 = ((tid + 1) * N) / nt_use;
      if (tid + 1 < nt_use) {
        pool.emplace_back([&, tid, p0, p1]() {
          louis_eval_inner_range(dat, p0, p1, psi, beta, s, inv_var_e, log_sig_e,
                                 need_h, need_pi, need_pi ? &pi_out : nullptr, accs[tid]);
        });
      } else {
        louis_eval_inner_range(dat, p0, p1, psi, beta, s, inv_var_e, log_sig_e,
                               need_h, need_pi, need_pi ? &pi_out : nullptr, accs[tid]);
      }
    }
    for (auto& th : pool) th.join();
  }

  double sum_mp = 0.0;
  if (need_h) H_psi.zeros(k, k);
  arma::vec b_diag;
  if (need_h) b_diag.zeros(k);
  for (int tid = 0; tid < nt_use; ++tid) {
    if (!accs[tid].ok) return std::numeric_limits<double>::quiet_NaN();
    sum_mp += accs[tid].sum_mp;
    g_psi += accs[tid].g_sub;
    if (need_h) {
      b_diag += accs[tid].b_diag;
      H_psi -= accs[tid].C_mat;
    }
  }
  if (need_h) {
    for (int j = 0; j < k; ++j) H_psi(j, j) += (-b_diag[j] + inv_var_psi[j]);
    H_psi = 0.5 * (H_psi + H_psi.t());
  }
  return -(dat.log_det_sum + sum_mp) + neg_o;
}

struct GradAccum {
  arma::vec dJ_dphi;
  arma::vec T_psi;
  arma::vec T_phi;
  arma::mat J_phi_psi;
};

inline void louis_eval_outer_grad_range(const LouisQuadData& dat, int p_beg, int p_end,
                                        const arma::vec& psi, const arma::mat& W, const arma::vec& W_diag,
                                        const double* beta, const double* s,
                                        double inv_var_e, double log_sig_e,
                                        GradAccum& ga) {
  const int n_t = dat.n_t;
  const int D = dat.D;
  const int k = dat.k;
  const int p_fix = dat.p_fix;
  const int fam = dat.family;
  const int P_eta = p_fix + D;
  const bool has_sig_e = (fam == 2);
  const int P_tot = P_eta + (has_sig_e ? 1 : 0);

  ga.dJ_dphi.zeros(P_tot);
  ga.T_psi.zeros(k);
  ga.T_phi.zeros(P_tot);
  ga.J_phi_psi.zeros(P_tot, k);

  std::vector<double> a(n_t), pi(n_t), tau(n_t), kappa(n_t), eta_v(n_t);
  std::vector<double> l1_rows, l2_rows, l3_rows;
  arma::mat d_u(n_t, k), f_u(n_t, P_tot), wd_u(n_t, k);
  std::vector<int> touched;
  touched.reserve(k);
  std::vector<unsigned char> seen(k, 0);

  for (int p = p_beg; p < p_end; ++p) {
    const double* base_p = dat.base_pt + static_cast<std::size_t>(p) * n_t;
    for (int t = 0; t < n_t; ++t) {
      a[t] = base_p[t];
      tau[t] = 0.0;
    }

    const int r0 = dat.unit_ptr[p];
    const int r1 = dat.unit_ptr[p + 1];
    const int n_r = r1 - r0;
    l1_rows.resize(static_cast<std::size_t>(n_r) * n_t);
    l2_rows.resize(static_cast<std::size_t>(n_r) * n_t);
    l3_rows.resize(static_cast<std::size_t>(n_r) * n_t);

    d_u.zeros();
    f_u.zeros();
    touched.clear();
    for (int r = r0; r < r1; ++r) {
      const int j = dat.lap_idx[r];
      if (j >= 0 && !seen[j]) {
        seen[j] = 1;
        touched.push_back(j);
      }
    }

    const double* U_p = dat.U + static_cast<std::size_t>(p) * D * n_t;

    for (int idx_r = 0; idx_r < n_r; ++idx_r) {
      const int r = r0 + idx_r;
      double eta_base = dat.offset[r];
      const double* xr = p_fix > 0 ? (dat.X + static_cast<std::size_t>(r) * p_fix) : nullptr;
      for (int m = 0; m < p_fix; ++m) eta_base += xr[m] * beta[m];
      const int j = dat.lap_idx[r];
      const double cr = dat.lap_coef[r];
      if (j >= 0) eta_base += cr * psi[j];

      for (int t = 0; t < n_t; ++t) eta_v[t] = eta_base;
      const double* zr = dat.Z + static_cast<std::size_t>(r) * D;
      for (int d = 0; d < D; ++d) {
        const double zsd = zr[d] * s[d];
        if (zsd == 0.0) continue;
        const double* u_pd = U_p + static_cast<std::size_t>(d) * n_t;
        for (int t = 0; t < n_t; ++t) eta_v[t] += zsd * u_pd[t];
      }

      const double yr = dat.y[r];
      const double ycr = dat.y_const[r];
      double* l1r = l1_rows.data() + static_cast<std::size_t>(idx_r) * n_t;
      double* l2r = l2_rows.data() + static_cast<std::size_t>(idx_r) * n_t;
      double* l3r = l3_rows.data() + static_cast<std::size_t>(idx_r) * n_t;
      double* dj = j >= 0 ? d_u.colptr(j) : nullptr;
      const double wjj_cr2 = j >= 0 ? W_diag[j] * cr * cr : 0.0;

      for (int t = 0; t < n_t; ++t) {
        double l0, l1, l2, l3;
        row_derivs(fam, yr, ycr, eta_v[t], inv_var_e, log_sig_e, l0, l1, l2, l3);
        a[t] += l0;
        l1r[t] = l1;
        l2r[t] = l2;
        l3r[t] = l3;
        if (j >= 0) {
          dj[t] += cr * l1;
          tau[t] += wjj_cr2 * l2;
        }
      }

      for (int m = 0; m < p_fix; ++m) {
        const double xrm = xr[m];
        if (xrm == 0.0) continue;
        double* fm = f_u.colptr(m);
        for (int t = 0; t < n_t; ++t) fm[t] += xrm * l1r[t];
      }
      for (int d = 0; d < D; ++d) {
        const double zrd = zr[d];
        if (zrd == 0.0) continue;
        const double* u_pd = U_p + static_cast<std::size_t>(d) * n_t;
        double* fd = f_u.colptr(p_fix + d);
        for (int t = 0; t < n_t; ++t) fd[t] += (zrd * u_pd[t]) * l1r[t];
      }
      if (has_sig_e) {
        double* fe = f_u.colptr(P_eta);
        for (int t = 0; t < n_t; ++t) {
          const double diff = yr - eta_v[t];
          fe[t] += diff * diff * inv_var_e - 1.0;
        }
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

    for (int j : touched) {
      double* dj = d_u.colptr(j);
      double gb = 0.0;
      for (int t = 0; t < n_t; ++t) gb += pi[t] * dj[t];
      for (int t = 0; t < n_t; ++t) dj[t] -= gb;
    }
    for (int q = 0; q < P_tot; ++q) {
      double* fq = f_u.colptr(q);
      double fb = 0.0;
      for (int t = 0; t < n_t; ++t) fb += pi[t] * fq[t];
      ga.dJ_dphi[q] -= fb;
      for (int t = 0; t < n_t; ++t) fq[t] -= fb;
    }

    wd_u = d_u * W;
    for (int t = 0; t < n_t; ++t) kappa[t] = 0.0;
    for (int j : touched) {
      const double* dj = d_u.colptr(j);
      const double* wdj = wd_u.colptr(j);
      for (int t = 0; t < n_t; ++t) kappa[t] += dj[t] * wdj[t];
    }

    for (int j : touched) {
      const double* dj = d_u.colptr(j);
      double acc = 0.0;
      for (int t = 0; t < n_t; ++t) acc += pi[t] * (tau[t] + kappa[t]) * dj[t];
      ga.T_psi[j] -= acc;
    }
    for (int q = 0; q < P_tot; ++q) {
      const double* fq = f_u.colptr(q);
      double acc = 0.0;
      for (int t = 0; t < n_t; ++t) acc += pi[t] * (tau[t] + kappa[t]) * fq[t];
      ga.T_phi[q] -= acc;
    }

    for (int q = 0; q < P_tot; ++q) {
      const double* fq = f_u.colptr(q);
      for (int j : touched) {
        const double* dj = d_u.colptr(j);
        double acc = 0.0;
        for (int t = 0; t < n_t; ++t) acc += pi[t] * fq[t] * dj[t];
        ga.J_phi_psi(q, j) -= acc;
      }
    }

    for (int idx_r = 0; idx_r < n_r; ++idx_r) {
      const int r = r0 + idx_r;
      const int j = dat.lap_idx[r];
      if (j < 0) continue;
      const double cr = dat.lap_coef[r];
      const double cr2 = cr * cr;
      const double wjj = W_diag[j];
      const double* l1r = l1_rows.data() + static_cast<std::size_t>(idx_r) * n_t;
      const double* l2r = l2_rows.data() + static_cast<std::size_t>(idx_r) * n_t;
      const double* l3r = l3_rows.data() + static_cast<std::size_t>(idx_r) * n_t;
      const double* wdj = wd_u.colptr(j);

      double sum_t2_psi = 0.0, sum_t4_psi = 0.0;
      for (int t = 0; t < n_t; ++t) {
        sum_t2_psi += pi[t] * l3r[t];
        sum_t4_psi += pi[t] * wdj[t] * l2r[t];
      }
      ga.T_psi[j] -= (wjj * cr2 * cr) * sum_t2_psi + (2.0 * cr2) * sum_t4_psi;

      const double* xr = p_fix > 0 ? (dat.X + static_cast<std::size_t>(r) * p_fix) : nullptr;
      double sum_l2 = 0.0;
      for (int t = 0; t < n_t; ++t) sum_l2 += pi[t] * l2r[t];
      for (int m = 0; m < p_fix; ++m) {
        const double xrm = xr[m];
        if (xrm == 0.0) continue;
        ga.T_phi[m] -= xrm * ((wjj * cr2) * sum_t2_psi + (2.0 * cr) * sum_t4_psi);
        ga.J_phi_psi(m, j) -= (cr * xrm) * sum_l2;
      }

      const double* zr = dat.Z + static_cast<std::size_t>(r) * D;
      for (int d = 0; d < D; ++d) {
        const double zrd = zr[d];
        if (zrd == 0.0) continue;
        const double* u_pd = U_p + static_cast<std::size_t>(d) * n_t;
        double s_t2 = 0.0, s_t4 = 0.0, s_j = 0.0;
        for (int t = 0; t < n_t; ++t) {
          const double pu = pi[t] * u_pd[t];
          s_t2 += pu * l3r[t];
          s_t4 += pu * wdj[t] * l2r[t];
          s_j += pu * l2r[t];
        }
        ga.T_phi[p_fix + d] -= zrd * ((wjj * cr2) * s_t2 + (2.0 * cr) * s_t4);
        ga.J_phi_psi(p_fix + d, j) -= (cr * zrd) * s_j;
      }

      if (has_sig_e) {
        double s_t4_e = 0.0, s_j_e = 0.0;
        for (int t = 0; t < n_t; ++t) {
          s_t4_e += pi[t] * wdj[t] * l1r[t];
          s_j_e += pi[t] * l1r[t];
        }
        ga.T_phi[P_eta] += 2.0 * wjj * cr2 * sum_l2 + 4.0 * cr * s_t4_e;
        ga.J_phi_psi(P_eta, j) += 2.0 * cr * s_j_e;
      }
    }

    for (int j : touched) seen[j] = 0;
  }
}

// 在收斂的 psi_hat 與 W = H^{-1} 下，一趟 streaming（支援多執行緒）算出精確伴隨外層梯度
inline void louis_eval_outer_grad(const LouisQuadData& dat, const arma::vec& psi,
                                  const arma::mat& W,
                                  const double* beta, const double* s,
                                  const double* mu_psi, const double* log_sig_psi, double log_sig_e,
                                  int n_threads, LouisQuadResult& res) {
  const int N = dat.N;
  const int D = dat.D;
  const int k = dat.k;
  const int p_fix = dat.p_fix;
  const int fam = dat.family;
  const int P_eta = p_fix + D;
  const bool has_sig_e = (fam == 2);
  const int P_tot = P_eta + (has_sig_e ? 1 : 0);

  const double sig_e = has_sig_e ? std::exp(log_sig_e) : 1.0;
  const double inv_var_e = has_sig_e ? 1.0 / (sig_e * sig_e) : 1.0;

  arma::vec W_diag = W.diag();
  const int nt_use = std::max(1, std::min(n_threads, N / 16 > 0 ? N / 16 : 1));
  std::vector<GradAccum> gas(nt_use);

  if (nt_use == 1) {
    louis_eval_outer_grad_range(dat, 0, N, psi, W, W_diag, beta, s, inv_var_e, log_sig_e, gas[0]);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(nt_use - 1);
    for (int tid = 0; tid < nt_use; ++tid) {
      const int p0 = (tid * N) / nt_use;
      const int p1 = ((tid + 1) * N) / nt_use;
      if (tid + 1 < nt_use) {
        pool.emplace_back([&, tid, p0, p1]() {
          louis_eval_outer_grad_range(dat, p0, p1, psi, W, W_diag, beta, s, inv_var_e, log_sig_e, gas[tid]);
        });
      } else {
        louis_eval_outer_grad_range(dat, p0, p1, psi, W, W_diag, beta, s, inv_var_e, log_sig_e, gas[tid]);
      }
    }
    for (auto& th : pool) th.join();
  }

  arma::vec dJ_dphi(P_tot, arma::fill::zeros);
  arma::vec T_psi(k, arma::fill::zeros);
  arma::vec T_phi(P_tot, arma::fill::zeros);
  arma::mat J_phi_psi(P_tot, k, arma::fill::zeros);
  for (int tid = 0; tid < nt_use; ++tid) {
    dJ_dphi += gas[tid].dJ_dphi;
    T_psi += gas[tid].T_psi;
    T_phi += gas[tid].T_phi;
    J_phi_psi += gas[tid].J_phi_psi;
  }

  arma::vec v = 0.5 * (W * T_psi);
  arma::vec gr_eta = dJ_dphi + 0.5 * T_phi - J_phi_psi * v;
  if (p_fix > 0) res.gr_beta = gr_eta.head(p_fix); else res.gr_beta.reset();
  if (D > 0) res.gr_s = gr_eta.subvec(p_fix, p_fix + D - 1); else res.gr_s.reset();
  if (has_sig_e) res.gr_log_sig_e = gr_eta[P_eta];

  res.gr_mu_psi.set_size(k);
  res.gr_log_sig_psi.set_size(k);
  for (int j = 0; j < k; ++j) {
    const double sp = std::exp(log_sig_psi[j]);
    const double iv = 1.0 / (sp * sp);
    const double diff = psi[j] - mu_psi[j];
    res.gr_mu_psi[j] = (-diff + v[j]) * iv;
    res.gr_log_sig_psi[j] = (1.0 - diff * diff * iv) - W_diag[j] * iv + 2.0 * diff * v[j] * iv;
  }
}

}  // namespace detail

// 主進入點：融合內層阻尼 Newton（求 psi_hat）+ 可選精確伴隨外層梯度
inline LouisQuadResult louis_quad_solve(const LouisQuadData& dat,
                                        const arma::vec& psi_init,
                                        const double* beta, const double* s,
                                        const double* mu_psi, const double* log_sig_psi, double log_sig_e,
                                        bool need_grad = true, bool need_pi = false,
                                        double inner_tol = 1e-9, int max_iter = 50,
                                        int n_threads = 1) {
  LouisQuadResult res;
  const int k = dat.k;
  arma::vec psi = psi_init;
  if (static_cast<int>(psi.n_elem) != k) psi.zeros(k);

  arma::vec g_psi(k);
  arma::mat H(k, k), R(k, k);
  arma::mat pi_dummy;

  double j_val = detail::louis_eval_inner(dat, psi, beta, s, mu_psi, log_sig_psi, log_sig_e,
                                          true, false, n_threads, g_psi, H, pi_dummy);
  if (!std::isfinite(j_val) || !g_psi.is_finite()) return res;

  double tau = 0.0;
  bool fresh = true;
  double g_prev = std::numeric_limits<double>::infinity();
  int n_stall = 0;

  for (int it = 1; it <= max_iter; ++it) {
    const double g_max = arma::abs(g_psi).max();
    if (g_max < inner_tol) {
      if (!fresh) {
        j_val = detail::louis_eval_inner(dat, psi, beta, s, mu_psi, log_sig_psi, log_sig_e,
                                         true, need_pi, n_threads, g_psi, H, res.pi_mat);
      } else if (need_pi) {
        j_val = detail::louis_eval_inner(dat, psi, beta, s, mu_psi, log_sig_psi, log_sig_e,
                                         false, true, n_threads, g_psi, H, res.pi_mat);
      }
      if (!arma::chol(R, arma::symmatu(H))) return res;
      double log_det = 0.0;
      for (int j = 0; j < k; ++j) log_det += std::log(R(j, j));
      log_det *= 2.0;

      res.ok = true;
      res.j_val = j_val;
      res.log_det_h = log_det;
      res.fn = j_val + 0.5 * log_det - 0.5 * k * std::log(2.0 * M_PI);
      res.g_max = g_max;
      res.iters = it;
      res.psi = psi;
      res.H = H;

      if (need_grad) {
        arma::mat R_inv = arma::inv(arma::trimatu(R));
        arma::mat W = R_inv * R_inv.t();
        W = 0.5 * (W + W.t());
        detail::louis_eval_outer_grad(dat, psi, W, beta, s, mu_psi, log_sig_psi, log_sig_e, n_threads, res);
      }
      return res;
    }

    if (!fresh) {
      j_val = detail::louis_eval_inner(dat, psi, beta, s, mu_psi, log_sig_psi, log_sig_e,
                                       true, false, n_threads, g_psi, H, pi_dummy);
      fresh = true;
    }

    arma::vec step(k);
    bool got_step = false;
    double tau_try = tau;
    for (int att = 0; att < 12; ++att) {
      arma::mat H_try = H;
      if (tau_try > 0.0) {
        for (int j = 0; j < k; ++j) H_try(j, j) += tau_try * std::max(1.0, std::abs(H(j, j)));
      }
      if (arma::chol(R, arma::symmatu(H_try))) {
        step = arma::solve(arma::trimatu(R), arma::solve(arma::trimatl(R.t()), g_psi));
        if (step.is_finite() && arma::dot(step, g_psi) > 0.0) {
          got_step = true;
          tau = tau_try;
          break;
        }
      }
      tau_try = (tau_try == 0.0) ? 1e-8 : tau_try * 10.0;
    }
    if (!got_step) return res;

    const double dec = arma::dot(step, g_psi);
    const bool stalled = (tau == 0.0) &&
                         (0.5 * dec < 64.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(j_val))) &&
                         (g_max > 0.5 * g_prev);
    n_stall = stalled ? (n_stall + 1) : 0;
    if (n_stall >= 2) {
      if (!arma::chol(R, arma::symmatu(H))) return res;
      double log_det = 0.0;
      for (int j = 0; j < k; ++j) log_det += std::log(R(j, j));
      log_det *= 2.0;
      res.ok = true;
      res.j_val = j_val;
      res.log_det_h = log_det;
      res.fn = j_val + 0.5 * log_det - 0.5 * k * std::log(2.0 * M_PI);
      res.g_max = g_max;
      res.iters = it;
      res.psi = psi;
      res.H = H;
      if (need_grad) {
        arma::mat R_inv = arma::inv(arma::trimatu(R));
        arma::mat W = R_inv * R_inv.t();
        W = 0.5 * (W + W.t());
        detail::louis_eval_outer_grad(dat, psi, W, beta, s, mu_psi, log_sig_psi, log_sig_e, n_threads, res);
      }
      return res;
    }

    double lam = 1.0;
    bool improved = false;
    arma::vec psi_new(k), g_new(k);
    arma::mat H_new(k, k);
    double j_new = std::numeric_limits<double>::quiet_NaN();

    for (int half = 0; half < 25; ++half) {
      psi_new = psi - lam * step;
      const bool calc_h = (half == 0);
      j_new = detail::louis_eval_inner(dat, psi_new, beta, s, mu_psi, log_sig_psi, log_sig_e,
                                       calc_h, false, n_threads, g_new, H_new, pi_dummy);
      if (std::isfinite(j_new) && g_new.is_finite() && j_new <= j_val + 1e-10 * std::abs(j_val)) {
        improved = true;
        fresh = calc_h;
        if (calc_h) H = std::move(H_new);
        break;
      }
      lam *= 0.5;
    }
    if (!improved) {
      tau = (tau == 0.0) ? 1e-4 : tau * 100.0;
      if (tau > 1e8) return res;
      continue;
    }
    if (tau > 0.0) {
      tau *= 0.01;
      if (tau < 1e-8) tau = 0.0;
    }
    g_prev = g_max;
    psi = std::move(psi_new);
    g_psi = std::move(g_new);
    j_val = j_new;
  }

  return res;
}

}  // namespace libjaba
#endif
