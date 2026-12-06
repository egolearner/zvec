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

#include "fts_disjunction_iterator.h"
#include <algorithm>
#include "fts_score_bound.h"

namespace zvec::fts {

namespace {

template <typename EntryT>
inline void sift_forward(std::vector<EntryT> &vec, size_t idx) {
  EntryT elem = vec[idx];
  const uint32_t elem_doc = elem.iter->cached_doc_id_;
  size_t pos = idx;
  const size_t end = vec.size();
  while (pos + 1 < end && vec[pos + 1].iter->cached_doc_id_ < elem_doc) {
    vec[pos] = vec[pos + 1];
    ++pos;
  }
  vec[pos] = elem;
}

}  // namespace

DisjunctionIterator::DisjunctionIterator(
    std::vector<DocIteratorPtr> sub_iterators)
    : sub_iterators_(std::move(sub_iterators)) {
  total_cost_ = 0;
  ScoreUpperBound total;
  postings_.reserve(sub_iterators_.size());
  for (size_t i = 0; i < sub_iterators_.size(); ++i) {
    auto &iter = sub_iterators_[i];
    total_cost_ += iter->cost();
    total.add(iter->cached_max_score_);
    iter->next_doc();
    if (!iter->status().ok() && status_.ok()) {
      status_ = iter->status();
    }
    postings_.push_back(Entry{iter.get(), i});
  }
  resort_postings();
  total_max_score_ = total.value();
  cached_max_score_ = total_max_score_;
}

void DisjunctionIterator::set_min_competitive_score(float min_score) {
  min_competitive_score_ = min_score;
  has_threshold_ = true;
}

void DisjunctionIterator::resort_postings() {
  std::sort(postings_.begin(), postings_.end(),
            [](const Entry &a, const Entry &b) {
              return a.iter->cached_doc_id_ < b.iter->cached_doc_id_;
            });
}

uint32_t DisjunctionIterator::next_doc() {
  return next_doc_impl(nullptr);
}

uint32_t DisjunctionIterator::next_doc(const zvec::IndexFilter *filter) {
  return next_doc_impl(filter);
}

uint32_t DisjunctionIterator::next_doc_impl(const zvec::IndexFilter *filter) {
  if (!status_.ok()) {
    cached_doc_id_ = NO_MORE_DOCS;
    return NO_MORE_DOCS;
  }
  for (const auto &e : matching_iterators_) {
    e.iter->next_doc();
    if (!e.iter->status().ok()) {
      status_ = e.iter->status();
      cached_doc_id_ = NO_MORE_DOCS;
      return NO_MORE_DOCS;
    }
  }
  matching_iterators_.clear();
  resort_postings();

  const size_t n = postings_.size();
  while (true) {
    if (n == 0 || postings_[0].iter->cached_doc_id_ == NO_MORE_DOCS) {
      cached_doc_id_ = NO_MORE_DOCS;
      return NO_MORE_DOCS;
    }

    // 1. Find WAND pivot using upward-rounded upper bounds.
    ScoreUpperBound partial;
    size_t pivot_idx = 0;
    bool found_pivot = false;
    for (; pivot_idx < n; ++pivot_idx) {
      if (postings_[pivot_idx].iter->cached_doc_id_ == NO_MORE_DOCS) {
        break;
      }
      partial.add(postings_[pivot_idx].iter->cached_max_score_);
      if (!has_threshold_ || partial.value() > min_competitive_score_) {
        found_pivot = true;
        break;
      }
    }
    if (!found_pivot) {
      cached_doc_id_ = NO_MORE_DOCS;
      return NO_MORE_DOCS;
    }

    const uint32_t pivot_doc = postings_[pivot_idx].iter->cached_doc_id_;
    // Extend pivot_idx across all ties at pivot_doc so postings_[i].doc >
    // pivot_doc strictly holds for every i > pivot_idx.
    while (pivot_idx + 1 < n &&
           postings_[pivot_idx + 1].iter->cached_doc_id_ == pivot_doc) {
      ++pivot_idx;
    }

    // 2. Block-Max WAND pruning (Ding & Suel 2011) BEFORE aligning sub-lists.
    //    Only iterators in [0..pivot_idx] can match any doc in
    //    [pivot_doc, next_after - 1].
    if (has_threshold_ && min_competitive_score_ > 0.0f) {
      ScoreUpperBound bm_sum;
      uint32_t min_block_end =
          (pivot_idx + 1 < n &&
           postings_[pivot_idx + 1].iter->cached_doc_id_ != NO_MORE_DOCS)
              ? (postings_[pivot_idx + 1].iter->cached_doc_id_ - 1)
              : NO_MORE_DOCS;
      for (size_t i = 0; i <= pivot_idx; ++i) {
        const auto info = postings_[i].iter->block_max_info_for(pivot_doc);
        if (!postings_[i].iter->status().ok()) {
          status_ = postings_[i].iter->status();
          cached_doc_id_ = NO_MORE_DOCS;
          return NO_MORE_DOCS;
        }
        bm_sum.add(info.block_max_score);
        if (info.block_last_doc < min_block_end) {
          min_block_end = info.block_last_doc;
        }
      }
      if (bm_sum.value() <= min_competitive_score_) {
        if (min_block_end == NO_MORE_DOCS) {
          cached_doc_id_ = NO_MORE_DOCS;
          return NO_MORE_DOCS;
        }
        const uint32_t skip_target = min_block_end + 1;
        for (size_t i = 0; i <= pivot_idx; ++i) {
          if (postings_[i].iter->cached_doc_id_ < skip_target) {
            postings_[i].iter->advance(skip_target);
            if (!postings_[i].iter->status().ok()) {
              status_ = postings_[i].iter->status();
              cached_doc_id_ = NO_MORE_DOCS;
              return NO_MORE_DOCS;
            }
          }
        }
        resort_postings();
        continue;
      }
    }

    // 3. Check alignment at pivot_doc.
    if (postings_[0].iter->cached_doc_id_ == pivot_doc) {
      if (filter && filter->is_filtered(pivot_doc)) {
        for (size_t i = 0; i <= pivot_idx; ++i) {
          postings_[i].iter->next_doc();
          if (!postings_[i].iter->status().ok()) {
            status_ = postings_[i].iter->status();
            cached_doc_id_ = NO_MORE_DOCS;
            return NO_MORE_DOCS;
          }
        }
        resort_postings();
        continue;
      }
      for (size_t i = 0; i <= pivot_idx; ++i) {
        matching_iterators_.push_back(postings_[i]);
      }
      // Restore original AST clause order for deterministic FP32 score sum.
      if (matching_iterators_.size() > 1) {
        std::sort(matching_iterators_.begin(), matching_iterators_.end(),
                  [](const Entry &a, const Entry &b) {
                    return a.orig_idx < b.orig_idx;
                  });
      }
      cached_doc_id_ = pivot_doc;
      return pivot_doc;
    }

    // 4. Advance the iterator with the smallest doc_id toward pivot_doc.
    postings_[0].iter->advance(pivot_doc);
    if (!postings_[0].iter->status().ok()) {
      status_ = postings_[0].iter->status();
      cached_doc_id_ = NO_MORE_DOCS;
      return NO_MORE_DOCS;
    }
    sift_forward(postings_, 0);
  }
}

uint32_t DisjunctionIterator::advance(uint32_t target) {
  matching_iterators_.clear();
  if (!status_.ok()) {
    cached_doc_id_ = NO_MORE_DOCS;
    return NO_MORE_DOCS;
  }
  for (auto &e : postings_) {
    if (e.iter->cached_doc_id_ < target) {
      e.iter->advance(target);
      if (!e.iter->status().ok()) {
        status_ = e.iter->status();
        cached_doc_id_ = NO_MORE_DOCS;
        return NO_MORE_DOCS;
      }
    }
  }
  resort_postings();
  if (postings_.empty() || postings_[0].iter->cached_doc_id_ == NO_MORE_DOCS) {
    cached_doc_id_ = NO_MORE_DOCS;
    return NO_MORE_DOCS;
  }
  const uint32_t doc = postings_[0].iter->cached_doc_id_;
  for (size_t i = 0; i < postings_.size(); ++i) {
    if (postings_[i].iter->cached_doc_id_ == doc) {
      matching_iterators_.push_back(postings_[i]);
    } else {
      break;
    }
  }
  if (matching_iterators_.size() > 1) {
    std::sort(
        matching_iterators_.begin(), matching_iterators_.end(),
        [](const Entry &a, const Entry &b) { return a.orig_idx < b.orig_idx; });
  }
  cached_doc_id_ = doc;
  return doc;
}

bool DisjunctionIterator::matches() {
  for (const auto &e : matching_iterators_) {
    if (e.iter->matches()) {
      return true;
    }
    if (!e.iter->status().ok()) {
      status_ = e.iter->status();
      return false;
    }
  }
  return false;
}

float DisjunctionIterator::score() {
  float total = 0.0f;
  for (const auto &e : matching_iterators_) {
    if (e.iter->matches()) {
      total += e.iter->score();
    }
    if (!e.iter->status().ok()) {
      status_ = e.iter->status();
      return 0.0f;
    }
  }
  return total;
}

uint64_t DisjunctionIterator::cost() const {
  return total_cost_;
}

float DisjunctionIterator::max_score() const {
  return total_max_score_;
}

}  // namespace zvec::fts
