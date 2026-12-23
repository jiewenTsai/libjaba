test_that("lj_louis_quad_eval matches finite-difference gradients across Bernoulli, Poisson, Normal and 1 vs 4 threads", {
  for (fam in c(0L, 1L, 2L)) {
    set.seed(100 + fam)
    N <- 40L
    J <- 5L
    D <- 2L
    n_t <- 9L
    person <- rep(seq_len(N), J)
    item <- rep(seq_len(J), each = N)
    ord <- order(person, item)
    p_s <- person[ord]
    unit_ptr <- as.integer(c(0L, cumsum(tabulate(p_s, nbins = N))))
    lap_idx <- as.integer(item[ord] - 1L)
    lap_coef <- rep(-1.0, length(p_s))
    X <- rep(1.0, length(p_s))
    d1 <- as.numeric(item[ord] <= 3L)
    d2 <- as.numeric(item[ord] >= 3L)
    Z <- as.numeric(rbind(d1, d2))
    # Simple 3x3 grid per person
    pts <- c(-1.2, 0, 1.2)
    wts <- c(0.25, 0.5, 0.25)
    g1 <- rep(pts, each = 3L)
    g2 <- rep(pts, times = 3L)
    lw <- log(rep(wts, each = 3L) * rep(wts, times = 3L))
    U <- rep(c(g1, g2), times = N)
    base_pt <- rep(lw, times = N)
    eta0 <- 0.2 + 0.6 * d1 * rnorm(N)[p_s] + 0.5 * d2 * rnorm(N)[p_s] - rnorm(J, 0, 0.4)[item[ord]]
    y <- if (fam == 0L) rbinom(length(p_s), 1L, plogis(eta0)) else if (fam == 1L) rpois(length(p_s), exp(eta0)) else rnorm(length(p_s), eta0, 0.8)
    yc <- if (fam == 1L) -lgamma(y + 1) else numeric(length(y))

    eval_p <- function(th, need_grad = FALSE, n_threads = 1L) {
      lj_louis_quad_eval(N, n_t, D, J, 1L, fam, 0.0, unit_ptr, lap_idx, lap_coef, y, yc, X, Z, U, base_pt,
        psi_init = numeric(J), beta = th[1L], s = th[2:3], mu_psi = th[4L], log_sig_psi = th[5L],
        log_sig_e = if (fam == 2L) th[6L] else 0.0, need_grad = need_grad, inner_tol = 1e-11, n_threads = n_threads)
    }
    th0 <- c(0.15, 0.9, 0.8, 0.05, -0.3, if (fam == 2L) -0.2)
    r1 <- eval_p(th0, need_grad = TRUE, n_threads = 1L)
    r4 <- eval_p(th0, need_grad = TRUE, n_threads = 4L)
    expect_true(r1$ok)
    expect_true(r4$ok)
    expect_equal(r4$fn, r1$fn, tolerance = 1e-13)
    gr1 <- c(r1$gr_beta, r1$gr_s, r1$gr_mu_psi, r1$gr_log_sig_psi, if (fam == 2L) r1$gr_log_sig_e)
    gr4 <- c(r4$gr_beta, r4$gr_s, r4$gr_mu_psi, r4$gr_log_sig_psi, if (fam == 2L) r4$gr_log_sig_e)
    expect_equal(gr4, gr1, tolerance = 1e-12)
    # Central finite difference check on every outer parameter
    eps <- 1e-6
    fd <- numeric(length(th0))
    for (i in seq_along(th0)) {
      tp <- th0; tm <- th0
      tp[i] <- tp[i] + eps; tm[i] <- tm[i] - eps
      fd[i] <- (eval_p(tp)$fn - eval_p(tm)$fn) / (2 * eps)
    }
    expect_equal(gr1, fd, tolerance = 1e-6)
  }
})
