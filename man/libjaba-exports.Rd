\name{libjaba-exports}
\alias{libjaba-exports}
\alias{lj_include}
\alias{lj_rpg}
\alias{lj_rtnorm}
\alias{lj_rinvgauss}
\alias{lj_rinvgamma}
\alias{lj_rmvn_prec}
\alias{lj_ordinal_logp}
\alias{lj_log_esf}
\alias{lj_cml_loglik}
\alias{lj_lpdf}
\alias{lj_stream_draw}
\alias{lj_pure}
\alias{lj_louis_quad_eval}
\alias{lj_louis_block_eval}
\alias{lj_schur_laplace_eval}
\title{R Entry Points to the C++ Headers}
\description{
\pkg{libjaba} is a header-only C++ library. Other packages use it through \code{LinkingTo: libjaba} and \code{#include <libjaba.hpp>}. The R functions listed here call the headers so that the tests of this package can check them from R. They are not meant for data analysis, and their arguments may change between versions.
}
\details{
\code{lj_include()} gives the path of the installed headers.

\code{lj_rpg()}, \code{lj_rtnorm()}, \code{lj_rinvgauss()}, \code{lj_rinvgamma()} and \code{lj_rmvn_prec()} draw from the samplers of \code{rng.hpp} and \code{mvn.hpp} with R's random numbers. \code{lj_stream_draw()} draws with the per-thread generator of \code{backend_stream.hpp}.

\code{lj_ordinal_logp()} gives the log-probability of a category (\code{ordinal.hpp}), \code{lj_log_esf()} and \code{lj_cml_loglik()} the elementary symmetric functions and the conditional likelihood of the Rasch family (\code{esf.hpp}), \code{lj_lpdf()} the log-densities of \code{dist.hpp}, and \code{lj_pure()} the pure C++ \code{pnorm} and \code{qnorm} of \code{math_pure.hpp}.

\code{lj_louis_quad_eval()}, \code{lj_louis_block_eval()} and \code{lj_schur_laplace_eval()} evaluate the three experimental Laplace engines (\code{louis_quad.hpp}, \code{louis_block.hpp}, \code{schur_laplace.hpp}).
}
\keyword{internal}
