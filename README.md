# libjaba

jaba 生態系共用的 C++ 核心，header-only。其他套件在 DESCRIPTION 寫 `LinkingTo: libjaba` 就能 include。

| 標頭 | 內容 |
|---|---|
| `libjaba.hpp` | 總標頭（math、rng、ordinal、esf） |
| `libjaba/math.hpp` | `log_add`、`softplus`、`pg_mean` |
| `libjaba/rng.hpp` | `rpg1`、`rpg`（Pólya–Gamma，Devroye 法）、`rtnorm`（截斷常態，尾端對數尺度）、`rinvgauss`、`rinvgamma` |
| `libjaba/mvn.hpp` | `rmvn_prec`（從精確度矩陣抽多變量常態，需要 Armadillo） |
| `libjaba/ordinal.hpp` | `ordinal_logp`：部分給分（PCM／GPCM／TPPCM）、累積 logit、累積 probit 的類別對數機率 |
| `libjaba/esf.hpp` | `log_esf`、`log_esf_mul`、`cml_prepare`：對數尺度的初等對稱函數與 Rasch 家族條件概似 |
| `libjaba/backend_r.hpp` | `RBackend`：用 R 的亂數與 Rmath |

核心標頭只依賴 C++ 標準函式庫。亂數與常態分配函數由後端以樣板參數傳入：

```cpp
#include <libjaba.hpp>
#include <libjaba/backend_r.hpp>
using B = libjaba::RBackend;
double w = libjaba::rpg1<B>(z);          // set.seed() 可以重現
```

另寫一個有 `unif()`、`norm()`、`exp()`、`gamma(shape, scale)`、`pnorm(x, lower, log_p)`、`qnorm(p, lower, log_p)`、`plogis(...)` 這些靜態函數的結構，就能在 R 以外使用（例如 Python 的 pybind11）。目前只有 R 後端。

錯誤以 C++ 例外丟出（`std::domain_error`、`std::runtime_error`），Rcpp 匯出的函數會把它轉成 R 的錯誤。

套件裡的 `lj_*` R 函數只是給測試用的包裝。測試對照：PG 的精確平均與變異數、BayesLogit；截斷常態的精確動差（含 8 與 −9 以外的尾端）；statmod 的逆高斯；psychotools 的初等對稱函數與 Rasch 條件概似。

演算法從 birtRcpp（jiewenTsai/birtRcpp）經 jaba.cond 搬來，未改動。jaba.cond 改用 libjaba 後，同一個種子的抽樣結果和改用前逐位相同。
