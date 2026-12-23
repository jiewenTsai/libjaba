# 類別對數機率與初等對稱函數：和直接公式、psychotools 對照
test_that("ordinal category log probabilities equal the formulas", {
  set.seed(6)
  n <- 40
  L <- 3
  eta <- rnorm(n)
  cut <- t(apply(matrix(rnorm(n * L), n), 1, sort))
  disc <- matrix(runif(n * L, 0.5, 2), n)
  x <- sample.int(L + 1, n, TRUE)
  pcm <- sapply(seq_len(n), \(r) { lp <- cumsum(c(0, disc[r, ] * (eta[r] - cut[r, ]))); lp[x[r]] - log(sum(exp(lp))) })
  grm <- sapply(seq_len(n), \(r) log(diff(c(0, plogis(cut[r, ] - eta[r]), 1)))[x[r]])
  gpr <- sapply(seq_len(n), \(r) log(diff(c(0, pnorm(cut[r, ] - eta[r]), 1)))[x[r]])
  expect_equal(lj_ordinal_logp(0L, eta, cut, disc, x), pcm, tolerance = 1e-12)
  expect_equal(lj_ordinal_logp(0L, eta, cut, matrix(disc[, 1]), x),
    sapply(seq_len(n), \(r) { lp <- cumsum(c(0, disc[r, 1] * (eta[r] - cut[r, ]))); lp[x[r]] - log(sum(exp(lp))) }),
    tolerance = 1e-12)
  expect_equal(lj_ordinal_logp(1L, eta, cut, matrix(1), x), grm, tolerance = 1e-12)
  expect_equal(lj_ordinal_logp(2L, eta, cut, matrix(1), x), gpr, tolerance = 1e-12)
  # 極端尾端：直接相減會是 log(0)，穩定的寫法仍是有限值
  expect_true(is.finite(lj_ordinal_logp(2L, 0, matrix(c(30, 31, 32), 1), matrix(1), 2L)))
})

test_that("elementary symmetric functions equal psychotools", {
  skip_if_not_installed("psychotools")
  set.seed(7)
  delta <- matrix(rnorm(8), 8, 1)
  ref <- psychotools::elementary_symmetric_functions(delta, order = 0)[[1]]
  expect_equal(exp(lj_log_esf(delta)), ref, tolerance = 1e-12)
  # 多類別：psychotools 用累加門檻的清單
  d2 <- matrix(rnorm(12), 4, 3)
  ref2 <- psychotools::elementary_symmetric_functions(lapply(1:4, \(i) cumsum(d2[i, ])), order = 0)[[1]]
  expect_equal(exp(lj_log_esf(d2)), ref2, tolerance = 1e-12)
  # 很多題時直接相乘會溢位，對數尺度不會
  big <- matrix(rnorm(400 * 3, 0, 3), 400, 3)
  expect_true(all(is.finite(lj_log_esf(big))))
})

test_that("conditional likelihood equals psychotools::raschmodel()", {
  skip_if_not_installed("psychotools")
  set.seed(8)
  X <- matrix(rbinom(300 * 5, 1, plogis(rnorm(300) - rep(seq(-1, 1, length.out = 5), each = 300))), 300)
  fit <- psychotools::raschmodel(X)
  delta <- matrix(c(0, coef(fit)), 5, 1)
  m <- matrix(colSums(X), 5, 1)
  counts <- list(as.numeric(tabulate(rowSums(X) + 1, 6)))
  expect_equal(lj_cml_loglik(delta, m, list(0:4), counts), as.numeric(logLik(fit)), tolerance = 1e-10)
})

test_that("esf_pattern_score matches lj_cml_loglik finite differences and flags extreme overflow cleanly", {
  set.seed(19)
  J <- 4L
  L <- 3L
  D <- matrix(rnorm(J * L, 0, 1.1), J, L)
  pats <- list(0:3, c(0L, 2L, 3L), c(1L, 3L))
  cn <- lapply(pats, \(p) as.numeric(rpois(length(p) * L + 1L, 7)))
  m <- matrix(as.numeric(rpois(J * L, 20)), J, L)
  sc <- lj_cml_score(D, m, pats, cn, TRUE)
  expect_true(sc$ok)
  expect_equal(sc$value, lj_cml_loglik(D, m, pats, cn), tolerance = 1e-10)
  eps <- 1e-5
  num_g <- vapply(seq_len(J * L), \(k) {
    Dp <- Dm <- D; Dp[k] <- D[k] + eps; Dm[k] <- D[k] - eps
    (lj_cml_loglik(Dp, m, pats, cn) - lj_cml_loglik(Dm, m, pats, cn)) / (2 * eps)
  }, numeric(1))
  expect_equal(as.vector(sc$grad), num_g, tolerance = 1e-6)
  num_info <- -vapply(seq_len(J * L), \(k) {
    Dp <- Dm <- D; Dp[k] <- D[k] + eps; Dm[k] <- D[k] - eps
    (as.vector(lj_cml_score(Dp, m, pats, cn, FALSE)$grad) -
     as.vector(lj_cml_score(Dm, m, pats, cn, FALSE)$grad)) / (2 * eps)
  }, numeric(J * L))
  expect_equal(sc$info, num_info, tolerance = 1e-6)

  # Extreme parameter spread returns ok = FALSE cleanly instead of Inf/NaN corruption
  D_ext <- matrix(c(-900, 900, -900, 900), 4, 1)
  sc_ext <- lj_cml_score(D_ext, matrix(10, 4, 1), list(0:3), list(c(0, 5, 5, 5, 0)), TRUE)
  expect_false(sc_ext$ok)
})
