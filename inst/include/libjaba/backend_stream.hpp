// 平行用的亂數後端：每個執行緒一個 xoshiro256++ 狀態（thread_local），呼叫端在每一批資料開始時
// 以 (種子, 批次編號) 重設狀態。同一批永遠由同一個執行緒從頭抽到尾，所以結果只由種子與分批方式
// 決定，和執行緒數無關。分配函數（pnorm、qnorm 等純數學函數）交給樣板參數 M（例如 RBackend），
// 不用 M 的亂數。多緒時 M 用 PureMath（math_pure.hpp），worker 就完全不碰 R。
#ifndef LIBJABA_BACKEND_STREAM_HPP
#define LIBJABA_BACKEND_STREAM_HPP

#include <cmath>
#include <cstdint>

namespace libjaba {

struct Xoshiro256pp {
  std::uint64_t s[4];
  static std::uint64_t splitmix64(std::uint64_t& x) {
    std::uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  void seed(std::uint64_t seed, std::uint64_t stream) {
    std::uint64_t x = seed ^ (0xd1342543de82ef95ULL * (stream + 1));
    for (int i = 0; i < 4; i++) s[i] = splitmix64(x);
  }
  std::uint64_t next() {
    const std::uint64_t result = rotl(s[0] + s[3], 23) + s[0];
    const std::uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return result;
  }
  // (0, 1) 上的均勻分配，53 位元，不會是 0 或 1
  double unif() { return ((double) (next() >> 11) + 0.5) * 0x1.0p-53; }
};

template <class M>
struct StreamBackend {
  static Xoshiro256pp& gen() {
    static thread_local Xoshiro256pp g;
    return g;
  }
  static void seed(std::uint64_t seed, std::uint64_t stream) { gen().seed(seed, stream); }
  static double unif() { return gen().unif(); }
  static double norm() { return M::qnorm(unif(), true, false); }
  static double exp() { return -std::log(unif()); }
  // Gamma(shape, scale)：Marsaglia 與 Tsang（2000），shape < 1 時用 Gamma(shape + 1) U^(1 / shape)
  static double gamma(double shape, double scale) {
    if (shape < 1) return gamma(shape + 1, scale) * std::pow(unif(), 1.0 / shape);
    const double d = shape - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
    for (;;) {
      double x, v;
      do {
        x = norm();
        v = 1.0 + c * x;
      } while (v <= 0);
      v = v * v * v;
      const double u = unif();
      if (u < 1 - 0.0331 * x * x * x * x) return d * v * scale;
      if (std::log(u) < 0.5 * x * x + d * (1 - v + std::log(v))) return d * v * scale;
    }
  }
  static double pnorm(double x, bool lower, bool log_p) { return M::pnorm(x, lower, log_p); }
  static double qnorm(double p, bool lower, bool log_p) { return M::qnorm(p, lower, log_p); }
  static double plogis(double x, bool lower, bool log_p) { return M::plogis(x, lower, log_p); }
  static double lchoose(double n, double k) { return M::lchoose(n, k); }
  static double lgamma(double x) { return M::lgamma(x); }
  static double dnorm(double x, bool log_p) { return M::dnorm(x, log_p); }
};

}  // namespace libjaba
#endif
