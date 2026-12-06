// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include "../bm25_scorer.h"

namespace zvec::fts {

inline bool SupportsExactFloatBounds() {
#if defined(__FAST_MATH__) || defined(_M_FP_FAST) || FLT_EVAL_METHOD != 0 || \
    (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
  return false;
#else
  return std::numeric_limits<float>::is_iec559 &&
         std::numeric_limits<float>::digits == 24 &&
         std::numeric_limits<double>::digits >= 53 &&
         std::fegetround() == FE_TONEAREST;
#endif
}

template <typename F, typename U, U kInf>
inline F BumpPosUp(F x, U ulps = 1) {
  if (!std::isfinite(x)) {
    return std::numeric_limits<F>::infinity();
  }
  U bits = 0;
  if (x > F{0}) {
    std::memcpy(&bits, &x, sizeof(bits));
  }
  bits = (bits >= kInf - ulps) ? kInf : (bits + ulps);
  std::memcpy(&x, &bits, sizeof(x));
  return x;
}

inline float BumpFloatUp(float x, uint32_t ulps = 1) {
  return BumpPosUp<float, uint32_t, 0x7F800000u>(x, ulps);
}
inline double BumpDoubleUp(double x) {
  return BumpPosUp<double, uint64_t, 0x7FF0000000000000ULL>(x, 1);
}

class ScoreUpperBound {
 public:
  void add(float value) {
    if (!std::isfinite(value) || value < 0.0f) {
      sum_ = std::numeric_limits<double>::infinity();
    } else if (value > 0.0f && std::isfinite(sum_)) {
      sum_ = BumpDoubleUp(sum_ + static_cast<double>(value));
      ++terms_;
    }
  }
  float value() const {
    if (!std::isfinite(sum_)) {
      return std::numeric_limits<float>::infinity();
    }
    if (sum_ == 0.0) {
      return 0.0f;
    }
    const double s = BumpDoubleUp(
        sum_ * (1.0 + terms_ * (static_cast<double>(FLT_EPSILON) * 0.5)));
    return s >= FLT_MAX ? std::numeric_limits<float>::infinity()
                        : BumpFloatUp(static_cast<float>(s));
  }

 private:
  double sum_{0.0};
  uint32_t terms_{0};
};

inline float ScaleBoundUp(float unit_max, float boost) {
  if (boost == 1.0f) {
    return unit_max;
  }
  if (!SupportsExactFloatBounds() || !std::isfinite(unit_max) ||
      !std::isfinite(boost) || boost < 0.0f) {
    return std::numeric_limits<float>::infinity();
  }
  if (boost == 0.0f || unit_max <= 0.0f) {
    return 0.0f;
  }
  const double g = BumpDoubleUp(static_cast<double>(unit_max) * boost *
                                (1.0 + static_cast<double>(FLT_EPSILON)));
  return g >= FLT_MAX ? std::numeric_limits<float>::infinity()
                      : BumpFloatUp(static_cast<float>(g));
}

inline float BlockScoreUpperBound(const BM25Scorer &scorer, uint64_t df,
                                  uint32_t max_tf, uint32_t min_doc_len,
                                  float boost) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  const auto p = scorer.params();
  if (!SupportsExactFloatBounds() || !std::isfinite(boost) || boost < 0.0f ||
      !(p.k1 >= 0.0f) || !(p.b >= 0.0f && p.b <= 1.0f)) {
    return kInf;
  }
  const auto snap = scorer.stats();
  const float idf = (max_tf == 0 || boost == 0.0f || snap.total_docs == 0)
                        ? 0.0f
                        : scorer.idf(df);
  if (idf <= 0.0f) {
    return 0.0f;
  }
  const float w = boost * idf;
  const float avg = snap.avg_doc_len();
  if (!std::isfinite(w) || !(avg > 0.0f) || !std::isfinite(avg)) {
    return kInf;
  }
  const float raw = BM25Scorer::score_payload(w, max_tf, min_doc_len, p, avg);
  return std::isfinite(raw) ? BumpFloatUp(raw, 2) : kInf;
}

inline float ConservativeTermScore(const BM25Scorer &scorer, uint64_t df,
                                   float boost) {
  return BlockScoreUpperBound(scorer, df, UINT32_MAX, 0, boost);
}

}  // namespace zvec::fts
