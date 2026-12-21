test_that("log densities match stats::d*()", {
  set.seed(1)
  x <- rnorm(200); m <- rnorm(200); s <- rexp(200) + 0.1
  expect_equal(lj_lpdf("normal", x, m, s, 0), dnorm(x, m, s, log = TRUE), tolerance = 1e-13)
  y <- exp(x)
  expect_equal(lj_lpdf("lognormal", y, m, s, 0), dlnorm(y, m, s, log = TRUE), tolerance = 1e-13)
  expect_equal(lj_lpdf("exponential", y, s, 0, 0), dexp(y, s, log = TRUE), tolerance = 1e-13)
  expect_equal(lj_lpdf("logistic", x, m, s, 0), dlogis(x, m, s, log = TRUE), tolerance = 1e-13)
  sh <- rexp(200) + 0.2
  expect_equal(lj_lpdf("gamma", y, sh, s, 0), dgamma(y, shape = sh, scale = s, log = TRUE), tolerance = 1e-13)
  expect_equal(lj_lpdf("invgamma", y, sh, s, 0),
    dgamma(1 / y, shape = sh, rate = s, log = TRUE) - 2 * log(y), tolerance = 1e-12)
  p <- runif(200)
  expect_equal(lj_lpdf("beta", p, sh, s, 0), dbeta(p, sh, s, log = TRUE), tolerance = 1e-12)
  df <- sh * 5
  expect_equal(lj_lpdf("student_t", x, df, m, s), dt((x - m) / s, df, log = TRUE) - log(s), tolerance = 1e-12)
  k <- rpois(200, 3)
  expect_equal(lj_lpdf("poisson", k, s * 3, 0, 0), dpois(k, s * 3, log = TRUE), tolerance = 1e-13)
  n <- rep(c(1, 5), 100); kb <- pmin(k, n)
  expect_equal(lj_lpdf("binomial_logit", kb, n, m, 0), dbinom(kb, n, plogis(m), log = TRUE), tolerance = 1e-12)
  b <- rbinom(200, 1, 0.5)
  expect_equal(lj_lpdf("bernoulli_probit", b, m * 6, 0, 0), pnorm(ifelse(b == 1, m * 6, -m * 6), log.p = TRUE), tolerance = 1e-13)
  # 截斷常態平均：數值積分對照
  mean_tn <- function(y, e) if (y == 1) e + dnorm(e) / pnorm(e) else e - dnorm(e) / pnorm(-e)
  expect_equal(lj_lpdf("probit_latent_mean", b, m, 0, 0), mapply(mean_tn, b, m), tolerance = 1e-12)
  # 遠尾端仍有限
  expect_true(all(is.finite(lj_lpdf("probit_latent_mean", c(1, 0), c(-40, 40), 0, 0))))
})

test_that("tail-stable densities (ported from lumos) match R and stay finite", {
  set.seed(2)
  a <- rnorm(100) - 1; b <- a + rexp(100)
  expect_equal(lj_lpdf("log_ndtr_diff", numeric(100), a, b, 0), log(pnorm(b) - pnorm(a)), tolerance = 1e-12)
  # 遠右尾：直接相減會是 log(0)
  v <- lj_lpdf("log_ndtr_diff", 0, 30, 31, 0)
  expect_true(is.finite(v))
  expect_equal(v, pnorm(30, lower.tail = FALSE, log.p = TRUE) + log1p(-exp(pnorm(31, lower.tail = FALSE, log.p = TRUE) -
    pnorm(30, lower.tail = FALSE, log.p = TRUE))), tolerance = 1e-12)
  x <- abs(rnorm(100)) + 0.1
  expect_equal(lj_lpdf("normal_trunc", x, 0.3, 1.2, 0), dnorm(x, 0.3, 1.2, log = TRUE) - pnorm(0, 0.3, 1.2, lower.tail = FALSE, log.p = TRUE),
    tolerance = 1e-12)
  eta <- seq(-15, 6, length.out = 100)
  p <- -expm1(-exp(eta))
  expect_equal(lj_lpdf("cloglog", rep(1, 100), eta, 0, 0), log(p), tolerance = 1e-10)
  expect_equal(lj_lpdf("cloglog", rep(0, 100), eta, 0, 0), -exp(eta), tolerance = 1e-14)
  k <- rpois(100, 4); lm <- rnorm(100, 1); ls <- rnorm(100)
  expect_equal(lj_lpdf("poisson_log", k, lm, 0, 0), dpois(k, exp(lm), log = TRUE), tolerance = 1e-12)
  expect_equal(lj_lpdf("nbinom_log", k, lm, ls, 0), dnbinom(k, size = exp(ls), mu = exp(lm), log = TRUE), tolerance = 1e-11)
})
