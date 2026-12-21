#' Test wrappers for the libjaba headers
#'
#' Thin R wrappers around the C++ headers in `inst/include`, used by the tests.
#' Packages use the headers directly with `LinkingTo: libjaba`.
#'
#' @name libjaba
NULL

#' @describeIn libjaba Path of the include directory.
lj_include <- function() system.file("include", package = "libjaba")
