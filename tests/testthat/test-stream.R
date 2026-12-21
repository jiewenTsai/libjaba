test_that("stream backend: reproducible, distinct streams, right distributions", {
  a <- lj_stream_draw("unif", 1000, 42, 0, 0, 0)
  expect_identical(a, lj_stream_draw("unif", 1000, 42, 0, 0, 0))
  expect_false(identical(a, lj_stream_draw("unif", 1000, 42, 1, 0, 0)))
  expect_gt(ks.test(lj_stream_draw("unif", 2e4, 1, 3, 0, 0), "punif")$p.value, 1e-3)
  expect_gt(ks.test(lj_stream_draw("norm", 2e4, 1, 4, 0, 0), "pnorm")$p.value, 1e-3)
  expect_gt(ks.test(lj_stream_draw("exp", 2e4, 1, 5, 0, 0), "pexp")$p.value, 1e-3)
  for (sh in c(0.3, 1, 4.5)) {
    expect_gt(ks.test(lj_stream_draw("gamma", 2e4, 1, 6, sh, 2), "pgamma", shape = sh, scale = 2)$p.value, 1e-3)
  }
  # PG(1, z) 的精確平均 tanh(z / 2) / (2 z)
  for (z in c(0, 1.5, 6)) {
    x <- lj_stream_draw("pg", 4e4, 7, 8, z, 0)
    m <- if (z == 0) 0.25 else tanh(z / 2) / (2 * z)
    expect_lt(abs(mean(x) - m) / (sd(x) / sqrt(length(x))), 4.5)
  }
  x <- lj_stream_draw("tnorm", 2e4, 9, 9, 0.3, 0.5)
  expect_true(all(x >= 0.5))
  F <- function(q) (pnorm(q - 0.3) - pnorm(0.2)) / pnorm(-0.2)
  expect_gt(ks.test(x, F)$p.value, 1e-3)
})
