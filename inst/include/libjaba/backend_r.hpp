// libjaba 的 R 後端：亂數與常態分配函數都交給 R（Rmath），所以 set.seed() 可以重現，
// 數值和 R 的 pnorm()、qnorm() 完全相同。核心標頭不含任何 R 或 Rcpp 的東西，
// 其他語言（Python、純 C++）只要另寫一個有同樣靜態函數的後端。
#ifndef LIBJABA_BACKEND_R_HPP
#define LIBJABA_BACKEND_R_HPP

#ifndef R_NO_REMAP
#define R_NO_REMAP
#endif
#include <R.h>
#include <Rmath.h>

namespace libjaba {

struct RBackend {
  static double unif() { return ::unif_rand(); }
  static double norm() { return ::norm_rand(); }
  static double exp() { return ::exp_rand(); }
  // Gamma(shape, scale)
  static double gamma(double shape, double scale) { return ::Rf_rgamma(shape, scale); }
  static double pnorm(double x, bool lower, bool log_p) { return ::Rf_pnorm5(x, 0.0, 1.0, lower, log_p); }
  static double qnorm(double p, bool lower, bool log_p) { return ::Rf_qnorm5(p, 0.0, 1.0, lower, log_p); }
  static double plogis(double x, bool lower, bool log_p) { return ::Rf_plogis(x, 0.0, 1.0, lower, log_p); }
  static double lchoose(double n, double k) { return ::Rf_lchoose(n, k); }
  static double lgamma(double x) { return ::Rf_lgammafn(x); }
  static double dnorm(double x, bool log_p) { return ::Rf_dnorm4(x, 0.0, 1.0, log_p); }
};

}  // namespace libjaba
#endif
