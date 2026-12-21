# 純 C++ 後端（多緒用）和 R 的 pnorm、qnorm、plogis、dnorm 相同到捨入誤差

rel <- function(a, b) max(ifelse(a == b, 0, abs(a - b) / pmax(abs(b), 1e-300)))

test_that("pure pnorm matches R on both tails, log and not", {
  x <- c(seq(-40, 40, by = 0.0137), -1e5, 1e5, -Inf, Inf, 0, 1e-20)
  for (lower in c(TRUE, FALSE)) for (lg in c(TRUE, FALSE)) {
    expect_lt(rel(lj_pure("pnorm", x, lower, lg), pnorm(x, lower.tail = lower, log.p = lg)), 1e-14)
  }
  expect_true(is.nan(lj_pure("pnorm", NaN, TRUE, FALSE)))
})

test_that("pure qnorm matches R and inverts pnorm", {
  p <- c(1e-300, 1e-100, 1e-20, 1e-8, seq(0.001, 0.999, by = 0.0007), 1 - 1e-12)
  for (lower in c(TRUE, FALSE)) {
    expect_lt(rel(lj_pure("qnorm", p, lower, FALSE), qnorm(p, lower.tail = lower)), 1e-13)
  }
  lp <- c(-1e5, -5000, -800, -50, -5, -0.7, -1e-3, -1e-12)
  for (lower in c(TRUE, FALSE)) {
    x <- lj_pure("qnorm", lp, lower, TRUE)
    expect_lt(rel(x, qnorm(lp, lower.tail = lower, log.p = TRUE)), 1e-10)
    expect_lt(rel(pnorm(x, lower.tail = lower, log.p = TRUE), lp), 1e-12)
  }
  expect_equal(lj_pure("qnorm", c(0, 1), TRUE, FALSE), c(-Inf, Inf))
  expect_true(all(is.nan(lj_pure("qnorm", c(-0.1, 1.1), TRUE, FALSE))))
})

test_that("pure plogis and dnorm match R", {
  x <- c(seq(-800, 800, by = 0.37), -Inf, Inf)
  for (lower in c(TRUE, FALSE)) for (lg in c(TRUE, FALSE)) {
    expect_lt(rel(lj_pure("plogis", x, lower, lg), plogis(x, lower.tail = lower, log.p = lg)), 1e-14)
  }
  x <- seq(-30, 30, by = 0.013)
  expect_lt(rel(lj_pure("dnorm", x, TRUE, TRUE), dnorm(x, log = TRUE)), 1e-15)
  expect_lt(rel(lj_pure("dnorm", x, TRUE, FALSE), dnorm(x)), 1e-13)
})
