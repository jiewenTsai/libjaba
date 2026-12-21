// libjaba：jaba 生態系共用的 C++ 核心（header-only）。
// 核心標頭只依賴標準函式庫；亂數與常態分配函數由後端提供（R 用 libjaba/backend_r.hpp）。
// libjaba/mvn.hpp 另外需要 Armadillo，要用時先 include RcppArmadillo.h 或 armadillo。
#ifndef LIBJABA_HPP
#define LIBJABA_HPP

#define LIBJABA_VERSION "0.3.0"

#include "libjaba/math.hpp"
#include "libjaba/rng.hpp"
#include "libjaba/ordinal.hpp"
#include "libjaba/esf.hpp"
#include "libjaba/dist.hpp"
#include "libjaba/math_pure.hpp"
#include "libjaba/backend_stream.hpp"

#endif
