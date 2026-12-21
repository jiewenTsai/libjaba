// 多變量常態（需要 Armadillo）：從精確度矩陣 Q 與向量 b 抽 N(Q^-1 b, Q^-1)
#ifndef LIBJABA_MVN_HPP
#define LIBJABA_MVN_HPP

namespace libjaba {

template <class B>
arma::vec rmvn_prec(const arma::mat& Q, const arma::vec& b) {
  arma::mat U = arma::chol(arma::symmatu(Q));  // Q = U' U
  arma::vec mean = arma::solve(arma::trimatu(U), arma::solve(arma::trimatl(U.t()), b));
  arma::vec z(b.n_elem);
  for (arma::uword i = 0; i < b.n_elem; ++i) z(i) = B::norm();
  return mean + arma::solve(arma::trimatu(U), z);  // Cov = U^-1 U^-T = Q^-1
}

}  // namespace libjaba
#endif
