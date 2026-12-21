# 抽樣器：動差與外部套件對照
test_that("PG(n, z) draws have the exact mean and variance", {
  set.seed(1)
  for (z in c(0, 0.5, 3, 12)) for (n in c(1L, 3L)) {
    w <- lj_rpg(rep(n, 2e5), rep(z, 2e5))
    m <- if (z == 0) n / 4 else n * tanh(z / 2) / (2 * z)
    v <- if (z == 0) n / 24 else n * (sinh(z) - z) / (4 * z^3 * cosh(z / 2)^2)
    expect_lt(abs(mean(w) - m), 5 * sqrt(v / 2e5))
    expect_lt(abs(var(w) / v - 1), 0.03)
  }
})

test_that("PG draws match BayesLogit in distribution", {
  skip_if_not_installed("BayesLogit")
  set.seed(2)
  a <- lj_rpg(rep(1L, 2e4), rep(2, 2e4))
  b <- BayesLogit::rpg(2e4, 1, 2)
  expect_gt(suppressWarnings(stats::ks.test(a, b)$p.value), 0.001)
})

test_that("truncated normal has the exact moments, including far tails", {
  # 標準化的截斷常態：Z = (phi(a) - phi(b)) / (Phi(b) - Phi(a))，在對數尺度算，尾端也穩定
  moments <- function(a, b) {
    lz <- if (a >= 0) log(diff(exp(pnorm(c(b, a), lower.tail = FALSE, log.p = TRUE)))) else
      log(diff(exp(pnorm(c(a, b), log.p = TRUE))))
    pa <- if (is.finite(a)) exp(dnorm(a, log = TRUE) - lz) else 0
    pb <- if (is.finite(b)) exp(dnorm(b, log = TRUE) - lz) else 0
    m <- pa - pb
    v <- 1 + (if (is.finite(a)) a * pa else 0) - (if (is.finite(b)) b * pb else 0) - m^2
    c(m, v)
  }
  set.seed(3)
  cases <- list(c(0, -Inf, 0), c(0, 0, Inf), c(0, 8, Inf), c(0, -Inf, -9), c(1, -0.5, 0.3))
  for (cs in cases) {
    x <- lj_rtnorm(rep(cs[1], 1e5), 1, cs[2], cs[3])
    expect_true(all(x >= cs[2] & x <= cs[3]))
    mv <- moments(cs[2] - cs[1], cs[3] - cs[1])
    expect_lt(abs(mean(x) - cs[1] - mv[1]), 5 * sqrt(mv[2] / 1e5))
  }
})

test_that("inverse Gaussian and inverse gamma match their distributions", {
  skip_if_not_installed("statmod")
  set.seed(4)
  x <- lj_rinvgauss(2e4, 1.5, 2)
  expect_gt(stats::ks.test(x, statmod::pinvgauss, mean = 1.5, shape = 2)$p.value, 0.001)
  y <- lj_rinvgamma(2e4, 3, 2)
  expect_gt(stats::ks.test(1 / y, stats::pgamma, shape = 3, rate = 2)$p.value, 0.001)
})

test_that("multivariate normal from a precision matrix has the right moments", {
  set.seed(5)
  Q <- matrix(c(2, 0.6, 0.6, 1), 2)
  b <- c(1, -1)
  x <- lj_rmvn_prec(4e4, Q, b)
  expect_lt(max(abs(colMeans(x) - solve(Q, b))), 0.02)
  expect_lt(max(abs(stats::cov(x) - solve(Q))), 0.02)
})

test_that("a non-finite PG argument is an R error, not a crash", {
  expect_error(lj_rpg(1L, Inf), "non-finite")
})
