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

#include <cstdint>
#include <functional>
#include <optional>
#include <queue>
#include <string>
#include <vector>
#include "db/index/common/index_filter.h"

namespace zvec::fts {

constexpr size_t kMaxQueryTerms = 1024;

/*! Single document in FTS query results.
 *
 *  Note: `doc_id` here is the GLOBAL doc_id (or segment-local inside a
 *  segment search before adding segment min_doc_id). */
struct FtsResult {
  uint64_t doc_id{0};
  float score{0.0f};

  bool operator>(const FtsResult &other) const {
    return score > other.score;
  }
};

struct FtsDocumentLength {
  bool present{false};
  uint32_t length{0};
};

struct FtsTopK {
  std::priority_queue<FtsResult, std::vector<FtsResult>,
                      std::greater<FtsResult>>
      heap;
  uint32_t topk{0};
  float threshold{0.0f};
  bool full{false};

  explicit FtsTopK(uint32_t k) : topk(k) {}

  bool push(uint32_t doc, float score) {
    if (!(score > 0.0f)) {
      return false;
    }
    if (!full) {
      heap.push({doc, score});
      if (heap.size() == topk) {
        full = true;
        threshold = heap.top().score;
        return true;
      }
      return false;
    }
    if (score > threshold) {
      heap.pop();
      heap.push({doc, score});
      if (heap.top().score > threshold) {
        threshold = heap.top().score;
        return true;
      }
    }
    return false;
  }

  std::vector<FtsResult> drain() {
    std::vector<FtsResult> out(heap.size());
    for (auto it = out.rbegin(); it != out.rend(); ++it) {
      *it = heap.top();
      heap.pop();
    }
    return out;
  }
};

/*! FTS query parameters passed to FtsColumnIndexer::search(). */
struct FtsQueryParams {
  uint32_t topk{10};
  // Optional filter: returns true if a doc should be EXCLUDED.
  // Wraps zvec::IndexFilter for push-down filtering inside the search loop.
  IndexFilter::Ptr filter{nullptr};
  // Candidate-driven (brute-force) mode: ascending segment-local doc_ids;
  // nullopt means no candidate restriction, while a present empty vector
  // means no document can match. Filled by the planner via
  // DocFilter::get_bf_by_keys_and_update when an invert result is highly
  // selective.
  std::optional<std::vector<uint64_t>> candidate_ids;
};

/*! Per-segment statistics needed by the FTS reducer for doc_id remapping.
 *  - min_doc_id / max_doc_id: GLOBAL doc_id range used to order segments and
 *    reject overlapping inputs.  Gaps are valid after compaction deletes.
 *  - doc_count: number of FTS LOCAL doc_ids in the source segment; the posting
 *    list domain is [0, doc_count).  For fresh (non-merged) segments this
 *    equals max_doc_id - min_doc_id + 1, and the local-to-global mapping is
 *    `global = min_doc_id + local`.
 */
struct FtsSegmentStats {
  uint64_t min_doc_id{0};
  uint64_t max_doc_id{0};
  uint64_t doc_count{0};
};

struct FtsIndexParams {
  // Supported tokenizers: standard, ngram, jieba, whitespace.
  std::string tokenizer_name{"standard"};
  // Supported filters: code, lowercase, ascii_folding, stemmer.
  std::vector<std::string> filters{"lowercase"};
  std::string extra_params;
};

}  // namespace zvec::fts
