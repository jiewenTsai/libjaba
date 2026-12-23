test_that("lj_louis_block_eval matches finite differences for TPPCM, GPCM, GRM, 2PL, and partly-data", {
  set.seed(101)
  N <- 24L
  J <- 4L
  n_t <- 5L
  L <- 3L
  gh <- statmod::gauss.quad.prob(n_t, "normal")
  nodes <- gh$nodes
  log_w <- log(gh$weights)
  U <- rep(nodes, N)
  # base_pt = log_w + dnorm(u, 0, 1, log = TRUE)
  base_pt <- rep(log_w + dnorm(nodes, 0, 1, log = TRUE), N)

  fd_check <- function(spec, phi, mu_psi, log_sig_psi, psi_init) {
    r1 <- lj_louis_block_eval(spec, U, base_pt, 0.0, psi_init, phi, mu_psi, log_sig_psi,
      need_grad = TRUE, need_pi = TRUE, inner_tol = 1e-11, max_iter = 80L, n_threads = 1L)
    r4 <- lj_louis_block_eval(spec, U, base_pt, 0.0, psi_init, phi, mu_psi, log_sig_psi,
      need_grad = TRUE, need_pi = FALSE, inner_tol = 1e-11, max_iter = 80L, n_threads = 4L)
    expect_true(r1$ok)
    expect_true(r4$ok)
    expect_equal(r4$fn, r1$fn, tolerance = 1e-12)
    expect_equal(r4$psi, r1$psi, tolerance = 1e-11)
    expect_equal(r4$gr_mu_psi_vec, r1$gr_mu_psi_vec, tolerance = 1e-10)
    expect_equal(r4$gr_log_sig_psi_vec, r1$gr_log_sig_psi_vec, tolerance = 1e-10)
    if (length(phi) > 0L) expect_equal(r4$gr_phi, r1$gr_phi, tolerance = 1e-10)

    eps <- 1e-6
    eval_fn <- function(ph, mp, lsp) {
      lj_louis_block_eval(spec, U, base_pt, 0.0, r1$psi, ph, mp, lsp,
        need_grad = FALSE, need_pi = FALSE, inner_tol = 1e-12, max_iter = 80L, n_threads = 1L)$fn
    }
    if (length(phi) > 0L) {
      fd_phi <- vapply(seq_along(phi), function(m) {
        p_hi <- phi; p_lo <- phi
        p_hi[m] <- p_hi[m] + eps; p_lo[m] <- p_lo[m] - eps
        (eval_fn(p_hi, mu_psi, log_sig_psi) - eval_fn(p_lo, mu_psi, log_sig_psi)) / (2 * eps)
      }, numeric(1))
      expect_lt(max(abs(r1$gr_phi - fd_phi)), 1e-5)
    }
    # Check aggregate mu_psi and log_sig_psi gradient (and a few individual elements)
    for (jj in unique(c(1L, length(mu_psi)))) {
      m_hi <- mu_psi; m_lo <- mu_psi
      m_hi[jj] <- m_hi[jj] + eps; m_lo[jj] <- m_lo[jj] - eps
      fd_m <- (eval_fn(phi, m_hi, log_sig_psi) - eval_fn(phi, m_lo, log_sig_psi)) / (2 * eps)
      expect_lt(abs(r1$gr_mu_psi_vec[jj] - fd_m), 1e-5)

      s_hi <- log_sig_psi; s_lo <- log_sig_psi
      s_hi[jj] <- s_hi[jj] + eps; s_lo[jj] <- s_lo[jj] - eps
      fd_s <- (eval_fn(phi, mu_psi, s_hi) - eval_fn(phi, mu_psi, s_lo)) / (2 * eps)
      expect_lt(abs(r1$gr_log_sig_psi_vec[jj] - fd_s), 1e-5)
    }
  }

  M <- N * J
  person <- rep(seq_len(N), each = J)
  item <- rep(seq_len(J), times = N)
  unit_ptr <- as.integer(seq(0L, M, by = J))
  row_blk <- as.integer(item - 1L)
  y_cat <- as.numeric(sample.int(L + 1L, M, replace = TRUE))
  y_bin <- as.numeric(sample(0:1, M, replace = TRUE))

  # 1. TPPCM: 6 params per item (3 log_a + 3 b), non-contiguous psi permutation
  k_tp <- J * 2L * L
  blk_ptr_tp <- as.integer(seq(0L, k_tp, by = 2L * L))
  # Interleave psi indices like jaba: log_a[J, 3] (col-major) then b[J, 3] (col-major)
  la_idx <- matrix(seq_len(J * L) - 1L, J, L)
  b_idx <- matrix(J * L + seq_len(J * L) - 1L, J, L)
  blk_psi_tp <- as.integer(unlist(lapply(seq_len(J), function(i) c(la_idx[i, ], b_idx[i, ]))))
  spec_tp <- list(
    N = N, n_t = n_t, D = 1L, k = k_tp, n_blk = J, M_in = M, M_out = 0L,
    fam_type = 1L, sub_fam = L,
    blk_ptr = blk_ptr_tp, blk_psi_idx = blk_psi_tp,
    unit_ptr = unit_ptr, row_blk = row_blk,
    y = y_cat, y_const = numeric(M), offset = numeric(M), theta_const = numeric(M),
    fix_ptr = integer(M + 1L), fix_phi = integer(0), fix_val = numeric(0),
    Z = rep(1.0, M), s_phi_idx = -1L,
    cut_kind = rep(3L, M * L),
    cut_idx = rep(as.integer(L + seq_len(L) - 1L), times = M),
    cut_val = numeric(M * L),
    sdisc_kind = rep(4L, M * L),
    sdisc_idx = rep(as.integer(seq_len(L) - 1L), times = M),
    sdisc_val = numeric(M * L)
  )
  fd_check(spec_tp, numeric(0),
    c(rep(0.1, J * L), rep(c(-0.8, 0.0, 0.8), each = J)),
    c(rep(log(0.4), J * L), rep(log(0.7), J * L)),
    numeric(k_tp))

  # 2. GPCM (shared log_a across L steps + 3 b per item) + outer s scale
  k_gp <- J * (1L + L)
  blk_ptr_gp <- as.integer(seq(0L, k_gp, by = 1L + L))
  blk_psi_gp <- seq_len(k_gp) - 1L
  spec_gp <- list(
    N = N, n_t = n_t, D = 1L, k = k_gp, n_blk = J, M_in = M, M_out = 0L,
    fam_type = 1L, sub_fam = L,
    blk_ptr = blk_ptr_gp, blk_psi_idx = blk_psi_gp,
    unit_ptr = unit_ptr, row_blk = row_blk,
    y = y_cat, y_const = numeric(M), offset = numeric(M), theta_const = numeric(M),
    fix_ptr = integer(M + 1L), fix_phi = integer(0), fix_val = numeric(0),
    Z = rep(1.0, M), s_phi_idx = 0L,
    cut_kind = rep(3L, M * L),
    cut_idx = rep(as.integer(1:L), times = M),
    cut_val = numeric(M * L),
    sdisc_kind = rep(4L, M * L),
    sdisc_idx = rep(0L, M * L),
    sdisc_val = numeric(M * L)
  )
  fd_check(spec_gp, c(1.15), rep(0.0, k_gp), rep(log(0.6), k_gp), numeric(k_gp))

  # 3. GRM: random log_a per item + outer ordered cuts c_cut[J, L]
  # phi = c_cut[1, 1:L], c_cut[2, 1:L], ...
  phi_grm <- as.numeric(t(matrix(rep(c(-1.2, 0.1, 1.3), each = J), J, L) + rnorm(J * L, 0, 0.05)))
  cut_phi_idx <- as.integer(unlist(lapply(item, function(i) (i - 1L) * L + seq_len(L) - 1L)))
  spec_grm <- list(
    N = N, n_t = n_t, D = 1L, k = J, n_blk = J, M_in = M, M_out = 0L,
    fam_type = 2L, sub_fam = L,
    blk_ptr = seq(0L, J), blk_psi_idx = seq_len(J) - 1L,
    unit_ptr = unit_ptr, row_blk = row_blk,
    y = y_cat, y_const = numeric(M), offset = numeric(M), theta_const = numeric(M),
    fix_ptr = integer(M + 1L), fix_phi = integer(0), fix_val = numeric(0),
    Z = rep(1.0, M), s_phi_idx = -1L,
    disc_kind = rep(4L, M), disc_idx = rep(0L, M), disc_val = numeric(M),
    cut_kind = rep(1L, M * L), cut_idx = cut_phi_idx, cut_val = numeric(M * L)
  )
  fd_check(spec_grm, phi_grm, rep(0.0, J), rep(log(0.5), J), numeric(J))

  # 4. 2PL random (la, b) + out-of-unit partly-data rows + outer fixed intercept
  M_out <- 2L * J
  M_tot <- M + M_out
  row_blk_2 <- as.integer(c(item - 1L, rep(seq_len(J) - 1L, 2L)))
  y_2 <- as.numeric(sample(0:1, M_tot, replace = TRUE))
  th_obs <- c(numeric(M), rep(c(0.7, -0.9), each = J))
  Z_2 <- c(rep(1.0, M), numeric(M_out))
  spec_2pl <- list(
    N = N, n_t = n_t, D = 1L, k = 2L * J, n_blk = J, M_in = M, M_out = M_out,
    fam_type = 0L, sub_fam = 0L,
    const_ll = sum(dnorm(c(0.7, -0.9), 0, 1, log = TRUE)),
    blk_ptr = as.integer(seq(0L, 2L * J, by = 2L)), blk_psi_idx = seq_len(2L * J) - 1L,
    unit_ptr = unit_ptr, row_blk = row_blk_2,
    y = y_2, y_const = numeric(M_tot), offset = numeric(M_tot), theta_const = th_obs,
    fix_ptr = seq(0L, M_tot), fix_phi = rep(0L, M_tot), fix_val = rep(1.0, M_tot),
    Z = Z_2, s_phi_idx = -1L,
    disc_kind = rep(4L, M_tot), disc_idx = rep(0L, M_tot), disc_val = numeric(M_tot),
    lin_ptr = seq(0L, M_tot), lin_slot = rep(1L, M_tot), lin_coef = rep(-1.0, M_tot)
  )
  fd_check(spec_2pl, c(0.25), rep(0.0, 2L * J), rep(log(0.6), 2L * J), numeric(2L * J))

  # 5. 2PL item-varying outer a[item] + random b[item]
  spec_2pl_out <- list(
    N = N, n_t = n_t, D = 1L, k = J, n_blk = J, M_in = M, M_out = 0L,
    fam_type = 0L, sub_fam = 0L,
    blk_ptr = seq(0L, J), blk_psi_idx = seq_len(J) - 1L,
    unit_ptr = unit_ptr, row_blk = row_blk,
    y = y_bin, y_const = numeric(M), offset = numeric(M), theta_const = numeric(M),
    fix_ptr = integer(M + 1L), fix_phi = integer(0), fix_val = numeric(0),
    Z = rep(1.0, M), s_phi_idx = -1L,
    disc_kind = rep(1L, M), disc_idx = as.integer(item - 1L), disc_val = numeric(M),
    lin_ptr = seq(0L, M), lin_slot = rep(0L, M), lin_coef = rep(-1.0, M)
  )
  fd_check(spec_2pl_out, c(0.8, 1.2, 0.9, 1.4), rep(0.1, J), rep(log(0.7), J), numeric(J))
})
