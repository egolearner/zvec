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

#include "fts_phrase_iterator.h"
#include <algorithm>

namespace zvec::fts {

PhraseDocIterator::PhraseDocIterator(DocIteratorPtr conjunction,
                                     std::vector<FtsReadPosting *> postings)
    : conjunction_(std::move(conjunction)),
      postings_(std::move(postings)),
      pos_bufs_(postings_.size()) {
  cached_max_score_ = conjunction_->cached_max_score_;
}

uint32_t PhraseDocIterator::next_doc() {
  cached_doc_id_ = conjunction_->next_doc();
  return cached_doc_id_;
}

uint32_t PhraseDocIterator::next_doc(const zvec::IndexFilter *filter) {
  cached_doc_id_ = conjunction_->next_doc(filter);
  return cached_doc_id_;
}

uint32_t PhraseDocIterator::advance(uint32_t target) {
  cached_doc_id_ = conjunction_->advance(target);
  return cached_doc_id_;
}

bool PhraseDocIterator::matches() {
  if (cached_doc_id_ == NO_MORE_DOCS || !status_.ok()) {
    return false;
  }
  if (cached_doc_id_ == cached_matches_doc_id_) {
    return cached_matches_result_;
  }
  cached_matches_doc_id_ = cached_doc_id_;
  cached_matches_result_ = verify_phrase_positions();
  return cached_matches_result_;
}

float PhraseDocIterator::score() {
  return conjunction_->score();
}

uint64_t PhraseDocIterator::cost() const {
  return conjunction_->cost();
}

float PhraseDocIterator::max_score() const {
  return conjunction_->max_score();
}

bool PhraseDocIterator::verify_phrase_positions() {
  const size_t n = postings_.size();
  if (n == 0) {
    return false;
  }
  if (n == 1) {
    return true;
  }
  auto s = postings_[0]->decode_current_positions(&pos_bufs_[0]);
  if (!s.ok()) {
    status_ = s;
    return false;
  }
  if (pos_bufs_[0].empty()) {
    return false;
  }
  std::vector<bool> decoded(n, false);
  decoded[0] = true;
  std::vector<size_t> cursors(n, 0);

  for (uint32_t anchor : pos_bufs_[0]) {
    if (anchor > UINT32_MAX - (n - 1)) {
      break;
    }
    bool all_ok = true;
    for (size_t k = 1; k < n; ++k) {
      if (!decoded[k]) {
        s = postings_[k]->decode_current_positions(&pos_bufs_[k]);
        if (!s.ok()) {
          status_ = s;
          return false;
        }
        decoded[k] = true;
      }
      const auto &vec = pos_bufs_[k];
      const uint32_t want = anchor + static_cast<uint32_t>(k);
      size_t &ci = cursors[k];
      if (vec.size() - ci <= 16) {
        while (ci < vec.size() && vec[ci] < want) {
          ++ci;
        }
      } else {
        auto it = std::lower_bound(vec.begin() + static_cast<ptrdiff_t>(ci),
                                   vec.end(), want);
        ci = static_cast<size_t>(it - vec.begin());
      }
      if (ci >= vec.size() || vec[ci] != want) {
        all_ok = false;
        break;
      }
    }
    if (all_ok) {
      return true;
    }
  }
  return false;
}

}  // namespace zvec::fts
