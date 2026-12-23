// 給 R 測試標頭用的薄包裝。其他套件不呼叫這些，而是以 LinkingTo 直接 include 標頭
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <libjaba.hpp>
#include <libjaba/backend_r.hpp>
#include <libjaba/mvn.hpp>
#include <libjaba/louis_quad.hpp>

using B = libjaba::RBackend;

// [[Rcpp::export]]
Rcpp::NumericVector lj_rpg(Rcpp::IntegerVector n, Rcpp::NumericVector z) {
  Rcpp::NumericVector out(z.size());
  for (R_xlen_t i = 0; i < z.size(); i++) out[i] = libjaba::rpg<B>(n[i % n.size()], z[i]);
  return out;
}

// [[Rcpp::export]]
Rcpp::NumericVector lj_rtnorm(Rcpp::NumericVector mu, double sd, double lo, double hi) {
  Rcpp::NumericVector out(mu.size());
  for (R_xlen_t i = 0; i < mu.size(); i++) out[i] = libjaba::rtnorm<B>(mu[i], sd, lo, hi);
  return out;
}

// [[Rcpp::export]]
Rcpp::NumericVector lj_rinvgauss(int n, double mu, double lambda) {
  Rcpp::NumericVector out(n);
  for (int i = 0; i < n; i++) out[i] = libjaba::rinvgauss<B>(mu, lambda);
  return out;
}

// [[Rcpp::export]]
Rcpp::NumericVector lj_rinvgamma(int n, double shape, double scale) {
  Rcpp::NumericVector out(n);
  for (int i = 0; i < n; i++) out[i] = libjaba::rinvgamma<B>(shape, scale);
  return out;
}

// [[Rcpp::export]]
arma::mat lj_rmvn_prec(int n, const arma::mat& Q, const arma::vec& b) {
  arma::mat out(n, b.n_elem);
  for (int i = 0; i < n; i++) out.row(i) = libjaba::rmvn_prec<B>(Q, b).t();
  return out;
}

// 每列 r 的類別 x[r]（1..L+1）的對數機率；disc 是 1 x 1、n x 1 或 n x L
// [[Rcpp::export]]
Rcpp::NumericVector lj_ordinal_logp(int type, Rcpp::NumericVector eta, Rcpp::NumericMatrix cut,
                                    Rcpp::NumericMatrix disc, Rcpp::IntegerVector x) {
  const int n = cut.nrow(), L = cut.ncol();
  Rcpp::NumericVector out(n);
  for (int r = 0; r < n; r++) {
    const double* d = disc.nrow() == n ? &disc(r, 0) : &disc(0, 0);
    const long ds = disc.ncol() == L && disc.nrow() == n ? n : 0;
    out[r] = libjaba::ordinal_logp<B>(type, eta[r], &cut(r, 0), n, d, ds, L, x[r]);
  }
  return out;
}

// 一組題目的 log gamma_r；delta 是 J x L
// [[Rcpp::export]]
Rcpp::NumericVector lj_log_esf(Rcpp::NumericMatrix delta) {
  const int J = delta.nrow(), L = delta.ncol();
  Rcpp::NumericMatrix m(J, L);
  std::vector<double> le;
  libjaba::cml_prepare(&delta[0], &m[0], J, L, le);
  std::vector<int> items(J);
  for (int i = 0; i < J; i++) items[i] = i;
  std::vector<double> lg = libjaba::log_esf(le.data(), L, items.data(), J);
  return Rcpp::NumericVector(lg.begin(), lg.end());
}

// Rasch 家族的條件概似：patterns 是 0 起算的題目編號，counts 是各總分的人數
// [[Rcpp::export]]
double lj_cml_loglik(Rcpp::NumericMatrix delta, Rcpp::NumericMatrix m, Rcpp::List patterns, Rcpp::List counts) {
  const int J = delta.nrow(), L = delta.ncol();
  std::vector<double> le;
  double out = libjaba::cml_prepare(&delta[0], &m[0], J, L, le);
  for (int g = 0; g < patterns.size(); g++) {
    Rcpp::IntegerVector items = patterns[g];
    Rcpp::NumericVector n = counts[g];
    std::vector<double> lg = libjaba::log_esf(le.data(), L, items.begin(), items.size());
    for (int r = 0; r < n.size(); r++) if (n[r] > 0) out -= n[r] * lg[r];
  }
  return out;
}

// 對數密度，逐元素；a、b、c 是分配的參數（不用的給 0），長度和 x 相同或 1
// [[Rcpp::export]]
Rcpp::NumericVector lj_lpdf(std::string dist, Rcpp::NumericVector x, Rcpp::NumericVector a,
                            Rcpp::NumericVector b, Rcpp::NumericVector c) {
  Rcpp::NumericVector out(x.size());
  for (R_xlen_t i = 0; i < x.size(); i++) {
    const double xi = x[i], ai = a[i % a.size()], bi = b[i % b.size()], ci = c[i % c.size()];
    double v;
    if (dist == "normal") v = libjaba::lpdf_normal(xi, ai, bi);
    else if (dist == "lognormal") v = libjaba::lpdf_lognormal(xi, ai, bi);
    else if (dist == "exponential") v = libjaba::lpdf_exponential(xi, ai);
    else if (dist == "logistic") v = libjaba::lpdf_logistic(xi, ai, bi);
    else if (dist == "gamma") v = libjaba::lpdf_gamma<B>(xi, ai, bi);
    else if (dist == "invgamma") v = libjaba::lpdf_invgamma<B>(xi, ai, bi);
    else if (dist == "beta") v = libjaba::lpdf_beta<B>(xi, ai, bi);
    else if (dist == "student_t") v = libjaba::lpdf_student_t<B>(xi, ai, bi, ci);
    else if (dist == "poisson") v = libjaba::lpmf_poisson<B>(xi, ai);
    else if (dist == "binomial_logit") v = libjaba::lpmf_binomial_logit(xi, ai, bi, B::lchoose(ai, xi));
    else if (dist == "bernoulli_probit") v = libjaba::lpmf_bernoulli_probit<B>(xi, ai);
    else if (dist == "probit_latent_mean") v = libjaba::probit_latent_mean<B>(xi, ai);
    else if (dist == "log_ndtr_diff") v = libjaba::log_ndtr_diff<B>(ai, bi);
    else if (dist == "normal_trunc") v = libjaba::lpdf_normal_trunc<B>(xi, ai, bi, ci, R_PosInf);
    else if (dist == "cloglog") v = libjaba::lpmf_bernoulli_cloglog(xi, ai);
    else if (dist == "poisson_log") v = libjaba::lpmf_poisson_log<B>(xi, ai);
    else if (dist == "nbinom_log") v = libjaba::lpmf_nbinom_log<B>(xi, ai, bi);
    else Rcpp::stop("unknown distribution");
    out[i] = v;
  }
  return out;
}

#include <libjaba/backend_stream.hpp>
using SB = libjaba::StreamBackend<libjaba::PureMath>;

// 平行後端的抽樣（測試用，單緒）：stream 是批次編號
// [[Rcpp::export]]
Rcpp::NumericVector lj_stream_draw(std::string what, int n, double seed, int stream, double a, double b) {
  SB::seed((std::uint64_t) seed, (std::uint64_t) stream);
  Rcpp::NumericVector out(n);
  for (int i = 0; i < n; i++) {
    if (what == "unif") out[i] = SB::unif();
    else if (what == "norm") out[i] = SB::norm();
    else if (what == "exp") out[i] = SB::exp();
    else if (what == "gamma") out[i] = SB::gamma(a, b);
    else if (what == "pg") out[i] = libjaba::rpg1<SB>(a);
    else if (what == "tnorm") out[i] = libjaba::rtnorm<SB>(a, 1.0, b, R_PosInf);
    else Rcpp::stop("unknown");
  }
  return out;
}

// 純 C++ 後端（給多緒用）和 R 的比較
// [[Rcpp::export]]
Rcpp::NumericVector lj_pure(std::string what, Rcpp::NumericVector x, bool lower, bool log_p) {
  Rcpp::NumericVector out(x.size());
  for (R_xlen_t i = 0; i < x.size(); i++) {
    if (what == "pnorm") out[i] = libjaba::PureMath::pnorm(x[i], lower, log_p);
    else if (what == "qnorm") out[i] = libjaba::PureMath::qnorm(x[i], lower, log_p);
    else if (what == "plogis") out[i] = libjaba::PureMath::plogis(x[i], lower, log_p);
    else if (what == "dnorm") out[i] = libjaba::PureMath::dnorm(x[i], log_p);
    else Rcpp::stop("unknown");
  }
  return out;
}

// Streaming 多維求積 + Louis Hessian + 融合內層 Newton + 精確伴隨外層梯度
// 所有陣列皆零拷貝傳入（unit_ptr 與 lap_idx 為 0 起算，X/Z 為 row-major，U/base_pt 為 unit-major；
// mu_psi 與 log_sig_psi 可傳長度 1（所有 Laplace 元素共用）或長度 k（逐元素指定））
// [[Rcpp::export]]
Rcpp::List lj_louis_quad_eval(int N, int n_t, int D, int k, int p_fix, int family,
                              double log_det_sum,
                              Rcpp::IntegerVector unit_ptr,
                              Rcpp::IntegerVector lap_idx,
                              Rcpp::NumericVector lap_coef,
                              Rcpp::NumericVector y,
                              Rcpp::NumericVector y_const,
                              Rcpp::NumericVector X,
                              Rcpp::NumericVector Z,
                              Rcpp::NumericVector U,
                              Rcpp::NumericVector base_pt,
                              arma::vec psi_init,
                              Rcpp::NumericVector beta,
                              Rcpp::NumericVector s,
                              Rcpp::NumericVector mu_psi,
                              Rcpp::NumericVector log_sig_psi,
                              double log_sig_e = 0.0,
                              bool need_grad = true,
                              bool need_pi = false,
                              double inner_tol = 1e-9,
                              int max_iter = 50,
                              int n_threads = 1,
                              Rcpp::Nullable<Rcpp::NumericVector> offset = R_NilValue) {
  std::vector<double> off_zero;
  const double* off_ptr = nullptr;
  if (offset.isNotNull()) {
    Rcpp::NumericVector ov(offset);
    off_ptr = ov.begin();
  } else {
    off_zero.assign(y.size(), 0.0);
    off_ptr = off_zero.data();
  }
  std::vector<double> mu_vec(k), lsig_vec(k);
  for (int j = 0; j < k; ++j) {
    mu_vec[j] = mu_psi.size() == 1 ? mu_psi[0] : mu_psi[j];
    lsig_vec[j] = log_sig_psi.size() == 1 ? log_sig_psi[0] : log_sig_psi[j];
  }

  libjaba::LouisQuadData dat;
  dat.N = N;
  dat.n_t = n_t;
  dat.D = D;
  dat.k = k;
  dat.p_fix = p_fix;
  dat.family = family;
  dat.log_det_sum = log_det_sum;
  dat.unit_ptr = unit_ptr.begin();
  dat.lap_idx = lap_idx.begin();
  dat.lap_coef = lap_coef.begin();
  dat.y = y.begin();
  dat.y_const = y_const.begin();
  dat.offset = off_ptr;
  dat.X = p_fix > 0 ? X.begin() : nullptr;
  dat.Z = D > 0 ? Z.begin() : nullptr;
  dat.U = U.begin();
  dat.base_pt = base_pt.begin();

  libjaba::LouisQuadResult res = libjaba::louis_quad_solve(
    dat, psi_init, p_fix > 0 ? beta.begin() : nullptr, D > 0 ? s.begin() : nullptr,
    mu_vec.data(), lsig_vec.data(), log_sig_e,
    need_grad, need_pi, inner_tol, max_iter, n_threads
  );

  Rcpp::List out = Rcpp::List::create(
    Rcpp::Named("ok") = res.ok,
    Rcpp::Named("fn") = res.fn,
    Rcpp::Named("j_val") = res.j_val,
    Rcpp::Named("log_det_h") = res.log_det_h,
    Rcpp::Named("g_max") = res.g_max,
    Rcpp::Named("iters") = res.iters,
    Rcpp::Named("psi") = Rcpp::NumericVector(res.psi.begin(), res.psi.end()),
    Rcpp::Named("H") = res.H
  );
  if (need_grad && res.ok) {
    out["gr_beta"] = Rcpp::NumericVector(res.gr_beta.begin(), res.gr_beta.end());
    out["gr_s"] = Rcpp::NumericVector(res.gr_s.begin(), res.gr_s.end());
    out["gr_mu_psi_vec"] = Rcpp::NumericVector(res.gr_mu_psi.begin(), res.gr_mu_psi.end());
    out["gr_log_sig_psi_vec"] = Rcpp::NumericVector(res.gr_log_sig_psi.begin(), res.gr_log_sig_psi.end());
    out["gr_mu_psi"] = arma::accu(res.gr_mu_psi);
    out["gr_log_sig_psi"] = arma::accu(res.gr_log_sig_psi);
    if (family == 2) out["gr_log_sig_e"] = res.gr_log_sig_e;
  }
  if (need_pi && res.ok) {
    out["pi"] = res.pi_mat;
  }
  return out;
}
