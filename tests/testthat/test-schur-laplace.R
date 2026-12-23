test_that("lj_schur_laplace_eval matches finite differences for 1-block and 2-block models", {
  set.seed(202)
  P <- 30L
  I <- 6L
  M <- P * I
  p_idx <- rep(seq_len(P) - 1L, times = I)
  i_idx <- rep(seq_len(I) - 1L, each = P)

  fd_check <- function(spec, phi, mu1, ls1, mu2, ls2) {
    r <- lj_schur_laplace_eval(spec, numeric(spec$P), numeric(spec$I), phi, mu1, ls1, mu2, ls2,
      need_grad = TRUE, inner_tol = 1e-11, max_iter = 80L)
    expect_true(r$ok)
    eps <- 1e-6
    eval_fn <- function(ph, m1, s1, m2, s2) {
      lj_schur_laplace_eval(spec, r$u1, r$u2, ph, m1, s1, m2, s2,
        need_grad = FALSE, inner_tol = 1e-12, max_iter = 80L)$fn
    }
    if (length(phi) > 0L) {
      fd_phi <- vapply(seq_along(phi), function(m) {
        p_hi <- phi; p_lo <- phi
        p_hi[m] <- p_hi[m] + eps; p_lo[m] <- p_lo[m] - eps
        (eval_fn(p_hi, mu1, ls1, mu2, ls2) - eval_fn(p_lo, mu1, ls1, mu2, ls2)) / (2 * eps)
      }, numeric(1))
      expect_lt(max(abs(r$gr_phi - fd_phi)), 1e-5)
    }
    # Check aggregate mu1/ls1 and mu2/ls2
    fd_m1 <- (eval_fn(phi, mu1 + eps, ls1, mu2, ls2) - eval_fn(phi, mu1 - eps, ls1, mu2, ls2)) / (2 * eps)
    fd_s1 <- (eval_fn(phi, mu1, ls1 + eps, mu2, ls2) - eval_fn(phi, mu1, ls1 - eps, mu2, ls2)) / (2 * eps)
    expect_lt(abs(sum(r$gr_mu1) - fd_m1), 1e-5)
    expect_lt(abs(sum(r$gr_ls1) - fd_s1), 1e-5)
    if (spec$I > 0L) {
      fd_m2 <- (eval_fn(phi, mu1, ls1, mu2 + eps, ls2) - eval_fn(phi, mu1, ls1, mu2 - eps, ls2)) / (2 * eps)
      fd_s2 <- (eval_fn(phi, mu1, ls1, mu2, ls2 + eps) - eval_fn(phi, mu1, ls1, mu2, ls2 - eps)) / (2 * eps)
      expect_lt(abs(sum(r$gr_mu2) - fd_m2), 1e-5)
      expect_lt(abs(sum(r$gr_ls2) - fd_s2), 1e-5)
    }
  }

  # 1. 2-block CCREM Bernoulli-logit with outer intercept + item-varying disc a[i]
  y_b <- as.numeric(rbinom(M, 1L, 0.5))
  spec_b <- list(
    P = P, I = I, M = M, fam_type = 0L, sub_fam = 0L,
    u1_idx = p_idx, u1_coef = rep(1.0, M),
    u2_idx = i_idx, u2_coef = rep(-1.0, M),
    y = y_b, y_const = numeric(M), offset = numeric(M),
    fix_ptr = seq(0L, M), fix_phi = rep(0L, M), fix_val = rep(1.0, M),
    disc_kind = rep(1L, M), disc_idx = as.integer(1L + i_idx), disc_val = numeric(M)
  )
  fd_check(spec_b, c(0.15, seq(0.8, 1.3, length.out = I)), 0.0, log(0.9), 0.1, log(0.7))

  # 2. 1-block Bernoulli-logit (I = 0)
  spec_1 <- list(
    P = P, I = 0L, M = M, fam_type = 0L, sub_fam = 0L,
    u1_idx = p_idx, u1_coef = rep(1.0, M),
    u2_idx = rep(-1L, M), u2_coef = numeric(M),
    y = y_b, y_const = numeric(M), offset = numeric(M),
    fix_ptr = seq(0L, M), fix_phi = rep(0L, M), fix_val = rep(1.0, M)
  )
  fd_check(spec_1, c(-0.2), 0.0, log(0.8), numeric(0), numeric(0))

  # 3. 2-block Poisson-log + Normal
  y_p <- as.numeric(rpois(M, 2.5))
  spec_p <- list(
    P = P, I = I, M = M, fam_type = 0L, sub_fam = 1L,
    u1_idx = p_idx, u1_coef = rep(1.0, M),
    u2_idx = i_idx, u2_coef = rep(1.0, M),
    y = y_p, y_const = -lgamma(y_p + 1), offset = numeric(M),
    fix_ptr = seq(0L, M), fix_phi = rep(0L, M), fix_val = rep(1.0, M)
  )
  fd_check(spec_p, c(0.5), 0.0, log(0.4), 0.0, log(0.3))

  y_n <- rnorm(M, 0.3, 1.2)
  spec_n <- list(
    P = P, I = I, M = M, fam_type = 0L, sub_fam = 2L, sig_e_phi = 1L, sig_e_const = 1.0,
    u1_idx = p_idx, u1_coef = rep(1.0, M),
    u2_idx = i_idx, u2_coef = rep(1.0, M),
    y = y_n, y_const = numeric(M), offset = numeric(M),
    fix_ptr = seq(0L, M), fix_phi = rep(0L, M), fix_val = rep(1.0, M)
  )
  fd_check(spec_n, c(0.3, 1.1), 0.0, log(0.6), 0.0, log(0.5))

  # 4. 2-block Ordered Logit (GRM) with shared outer cuts
  L <- 3L
  y_o <- as.numeric(sample.int(L + 1L, M, replace = TRUE))
  spec_o <- list(
    P = P, I = I, M = M, fam_type = 2L, sub_fam = L,
    u1_idx = p_idx, u1_coef = rep(1.0, M),
    u2_idx = i_idx, u2_coef = rep(1.0, M),
    y = y_o, y_const = numeric(M), offset = numeric(M),
    fix_ptr = integer(M + 1L), fix_phi = integer(0), fix_val = numeric(0),
    cut_kind = rep(1L, M * L), cut_idx = rep(0:(L - 1L), times = M), cut_val = numeric(M * L)
  )
  fd_check(spec_o, c(-1.1, 0.05, 1.2), 0.0, log(0.7), 0.0, log(0.5))
})
