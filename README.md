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

演算法從 birtRcpp（jiewenTsai/birtRcpp）經 jaba 搬來，未改動。jaba 改用 libjaba 後，同一個種子的抽樣結果和改用前逐位相同。

## 安裝

```r
# install.packages("remotes")
remotes::install_github("jiewenTsai/libjaba")
```

libjaba 自己只匯出少數測試用的 R 函數。平常是別的套件在 DESCRIPTION 寫 `LinkingTo: libjaba`，在 C++ 裡 `#include <libjaba.hpp>`。

## 相關套件

| 套件 | 做什麼 |
|---|---|
| jaba.ir | 模型語言 `jaba_model()`、圖的中間表示、參數轉換、宣告層級的圖計畫。其他套件都讀它 |
| jaba | 從圖規劃條件更新，跑 Gibbs 與 ECM。它的 C++ 核心連結 libjaba |
| jaba.code | 把 jaba 的模型寫成可以單獨執行的 R 程式。訊息圖與規則可以逐條改 |
| jaba.rtmb | RTMB 引擎。每個未知數各用自己的積分方法，外層 ML、ELGM 或 MCMC |
| jaba.torch | R torch 引擎。把模型寫成 lumos 的函數模型，做 MML、MAP、Laplace、變分與抽樣 |
| lumos | float64 的 torch 原語、雙射、求積與批次引擎，jaba.torch 的底層 |
| libjaba | 這個套件。header-only 的 C++ 核心 |

## 授權

libjaba 是自由軟體，以 GNU General Public License 第 3 版或之後的版本（GPL (>= 3)）釋出，全文見 [LICENSE.md](LICENSE.md)。Copyright (C) 2026 Jie-Wen Tsai。

libjaba 有兩處改寫自別人的程式，授權都相容，聲明在 [inst/COPYRIGHTS](inst/COPYRIGHTS)。

- `math_pure.hpp` 的 pnorm 與 qnorm 移植自 R 的 nmath（R Core Team、Ross Ihaka，GPL 第 2 版以上）。演算法是 Cody（1969）與 Wichura（1988）的 AS 241。
- `rng.hpp` 的 Pólya–Gamma 抽樣器譯自 Julia 套件 PolyaGammaSamplers.jl（Iván Gutiérrez 與貢獻者，MIT）。那個套件的寫法又跟著 BayesLogit（Polson、Scott、Windle，GPL 第 3 版以上）。方法出自 Polson, Scott & Windle（2013）。
