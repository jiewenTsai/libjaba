# libjaba

English | [繁體中文](README.zh-TW.md)

libjaba is the C++ core shared by the jaba packages. It is header-only. A package writes `LinkingTo: libjaba` in its DESCRIPTION and can then include the headers.

Version: 0.4.0.

Status: under development. The interface may still change, the package is not on CRAN, and there is no paper describing it yet.

## Terms

libjaba has its own words for a few things. This README uses them as follows.

| Word here | Meaning |
|---|---|
| backend | The source of random numbers (uniform, normal, exponential, gamma) and of the normal distribution functions (`pnorm`, `qnorm`). The samplers take it as a template parameter |
| per-person quadrature | Gauss–Hermite integration over each person's latent variables |
| Laplace layer | A Laplace approximation over random effects that all persons share (items, raters, crossed effects) |
| inner Newton | Newton's method for the mode of those random effects, the inner optimization of a Laplace approximation |
| outer gradient | The gradient of the marginal log-likelihood in the parameters left after integration: fixed effects and variance components |
| block (`louis_block.hpp`) | A group of random effects of the Laplace layer that belong together, for example the parameters of one item |
| outer layer (table of related packages) | The parameters left after the latent variables are integrated out: item parameters, fixed effects, variance components |
| functional model (table of related packages) | A model given as a list of R functions (the parameters and the log joint density) |

## Installation

```r
# install.packages("remotes")
remotes::install_github("jiewenTsai/libjaba")
```

libjaba itself exports only a few R functions, for its tests. Its normal use is from another package, which writes `LinkingTo: libjaba` in its DESCRIPTION and `#include <libjaba.hpp>` in its C++ code.

## Related packages

| Package | What it does |
|---|---|
| jaba.ir | The model language `jaba_model()`, the graph intermediate representation, the transforms and the declaration-level graph plan. Every other package reads it |
| jaba.rtmb | The RTMB engine: each unknown gets its own integration method (quadrature, grid, sum, Laplace); the outer layer is fitted by ML, ELGM or MCMC |
| jaba.torch | The R torch engine. Writes a model as a lumos functional model: MML, MAP, Laplace, variational inference and sampling |
| lumos | Float64 torch primitives, bijectors, quadrature and batched engines under jaba.torch |
| jaba | Conditional updates planned from the graph: Gibbs sampling and ECM. Its C++ core links to libjaba |
| jaba.code | Writes a jaba model's sampler or ECM as plain R code; the message graph and the rules can be edited |
| libjaba | This package. Header-only C++ core (Polya-Gamma, truncated normal, ordinal responses, elementary symmetric functions) that jaba links to |

## Quick start

The core headers depend on the C++ standard library only. Random numbers and the normal distribution functions come from a backend, passed as a template parameter:

```cpp
#include <libjaba.hpp>
#include <libjaba/backend_r.hpp>
using B = libjaba::RBackend;
double w = libjaba::rpg1<B>(z);          // reproducible with set.seed()
```

The block below compiles these lines with Rcpp and compares the draw with the R entry point `lj_rpg()`. It needs a C++ compiler.

```r
library(libjaba)

Rcpp::sourceCpp(code = '
// [[Rcpp::depends(libjaba)]]
#include <Rcpp.h>
#include <libjaba.hpp>
#include <libjaba/backend_r.hpp>
using B = libjaba::RBackend;

// [[Rcpp::export]]
double one_pg(double z) {
  return libjaba::rpg1<B>(z);          // one draw of Polya-Gamma(1, z)
}')

set.seed(1)
one_pg(2)
#> [1] 0.3303931
set.seed(1)
lj_rpg(1L, 2)
#> [1] 0.3303931
```

The `lj_*` functions of the package are thin wrappers for the tests. They call the headers from R:

```r
list.files(lj_include(), recursive = TRUE)        # the installed headers
#>  [1] "libjaba.hpp"                "libjaba/backend_r.hpp"
#>  [3] "libjaba/backend_stream.hpp" "libjaba/dist.hpp"
#>  [5] "libjaba/dual.hpp"           "libjaba/esf.hpp"
#>  [7] "libjaba/louis_block.hpp"    "libjaba/louis_quad.hpp"
#>  [9] "libjaba/math.hpp"           "libjaba/math_pure.hpp"
#> [11] "libjaba/mvn.hpp"            "libjaba/ordinal.hpp"
#> [13] "libjaba/rng.hpp"            "libjaba/schur_laplace.hpp"

set.seed(1)
w <- lj_rpg(rep(1L, 1e5), rep(2, 1e5))            # 100000 draws of Polya-Gamma(1, 2)
c(mean = mean(w), exact = tanh(2 / 2) / (2 * 2))
#>      mean     exact
#> 0.1902889 0.1903985

x <- lj_rtnorm(rep(0, 1e5), 1, 8, Inf)            # N(0, 1) truncated to (8, Inf)
range(x)
#> [1] 8.000001 9.344981

delta <- matrix(c(-1, 0, 0.5, 1), 4, 1)           # the difficulties of four Rasch items
exp(lj_log_esf(delta))                            # elementary symmetric functions of order 0 to 4
#> [1] 1.0000000 4.6926919 6.5645434 3.4783821 0.6065307
eps <- exp(-delta[, 1])
c(1, sum(eps), sum(combn(eps, 2, prod)), sum(combn(eps, 3, prod)), prod(eps))   # the same by direct sums
#> [1] 1.0000000 4.6926919 6.5645434 3.4783821 0.6065307
```

## Headers

| Header | Content |
|---|---|
| `libjaba.hpp` | The umbrella header (math, rng, ordinal, esf, dist, math_pure, backend_stream) |
| `libjaba/math.hpp` | `log_add`, `softplus`, `pg_mean` |
| `libjaba/rng.hpp` | `rpg1`, `rpg` (Pólya–Gamma, Devroye's method), `rtnorm` (truncated normal, on the log scale in the tails), `rinvgauss`, `rinvgamma` |
| `libjaba/mvn.hpp` | `rmvn_prec` (a multivariate normal draw from a precision matrix; needs Armadillo) |
| `libjaba/ordinal.hpp` | `ordinal_logp`: the category log probabilities of partial credit (PCM, GPCM, TPPCM), cumulative logit and cumulative probit models |
| `libjaba/esf.hpp` | `log_esf`, `log_esf_mul`, `cml_prepare`: elementary symmetric functions on the log scale and the conditional likelihood of the Rasch family |
| `libjaba/backend_r.hpp` | `RBackend`: R's random numbers and Rmath |
| `libjaba/backend_stream.hpp` | `StreamBackend`: one xoshiro256++ state per thread. The result depends only on the seed and on how the rows are split into batches, not on the number of threads |
| `libjaba/math_pure.hpp` | `pnorm` and `qnorm` in pure C++ (no call to R), for the workers of a multi-threaded loop |
| `libjaba/dist.hpp` | Element-wise log densities of common distributions, for loops that compute the linear predictor and the likelihood in one pass |
| `libjaba/dual.hpp` | Forward-mode dual numbers on the stack. `louis_block.hpp` and `schur_laplace.hpp` use them for the outer gradient |
| `libjaba/louis_quad.hpp` | Per-person multidimensional quadrature with a shared Laplace layer: Louis Hessian, inner Newton, adjoint outer gradient (needs Armadillo) |
| `libjaba/louis_block.hpp` | The same kind of engine for several blocks: binary, count, normal, partial credit and GRM rows, at most 16 elements per block (needs Armadillo) |
| `libjaba/schur_laplace.hpp` | Laplace approximation for crossed random effects: the Hessian of the two sets of effects is solved by a Schur complement (needs Armadillo) |

The headers before `dual.hpp` are used by the Gibbs sampler and the ECM of the jaba package. The last three engines are not called by any other package at present. Only libjaba's own tests run them, through `lj_louis_quad_eval()`, `lj_louis_block_eval()` and `lj_schur_laplace_eval()` (the test files are `tests/testthat/test-louis-quad.R`, `test-louis-block.R` and `test-schur-laplace.R`). They are experimental and their interface may change.

## Backends

A struct with the static functions `unif()`, `norm()`, `exp()`, `gamma(shape, scale)`, `pnorm(x, lower, log_p)`, `qnorm(p, lower, log_p)` and `plogis(...)` is a backend, so the headers can be used outside R (from Python with pybind11, for example). `dist.hpp` also needs `dnorm(x, log_p)` and `lgamma(x)`. libjaba has two backends: `RBackend`, and `StreamBackend<M>`, which does not call R at all when `M` is `PureMath`. Both have been used and tested from R packages only.

Errors are thrown as C++ exceptions (`std::domain_error`, `std::runtime_error`). A function exported with Rcpp turns them into R errors.

## Tests

The tests compare the headers with exact results and with other packages: the exact mean and variance of the Pólya–Gamma distribution, and BayesLogit; the exact moments of the truncated normal, including tails beyond 8 and −9; the inverse Gaussian of statmod; the elementary symmetric functions and the Rasch conditional likelihood of psychotools.

## Sources

The algorithms were moved from birtRcpp (jiewenTsai/birtRcpp) through jaba, unchanged. With jaba on libjaba, the draws for a given seed are identical bit for bit to those before the move.

## Citation

There is no paper yet. `citation("libjaba")` gives the entry for the package:

```r
citation("libjaba")
#> To cite the libjaba package in publications use:
#>
#>   Tsai J (2026). _libjaba: Header-Only C++ Core of the jaba Package_. R
#>   package version 0.4.0.
#>
#> A BibTeX entry for LaTeX users is
#>
#>   @Manual{,
#>     title = {{libjaba}: Header-Only C++ Core of the jaba Package},
#>     author = {Jie-Wen Tsai},
#>     year = {2026},
#>     note = {R package version 0.4.0},
#>   }
```

## License

libjaba is free software under the GNU General Public License, version 3 or later (GPL (>= 3)); see [LICENSE.md](LICENSE.md). Copyright (C) 2026 Jie-Wen Tsai.

libjaba adapts code by other authors in two places, both under compatible licences. The notices are in [inst/COPYRIGHTS](inst/COPYRIGHTS).

- `pnorm` and `qnorm` in `math_pure.hpp` are ported from R's nmath (R Core Team and Ross Ihaka, GPL version 2 or later). The algorithms are those of Cody (1969) and AS 241 of Wichura (1988).
- The Pólya–Gamma sampler in `rng.hpp` is translated from the Julia package PolyaGammaSamplers.jl (Iván Gutiérrez and contributors, MIT). That package in turn follows BayesLogit (Polson, Scott and Windle, GPL version 3 or later). The method is that of Polson, Scott and Windle (2013).
