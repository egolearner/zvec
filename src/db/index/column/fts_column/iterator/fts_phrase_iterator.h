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
#include <vector>
#include "fts_doc_iterator.h"
#include "../fts_reader.h"

namespace zvec::fts {

/*! Phrase document iterator (two-phase).
 *  Wraps a ConjunctionIterator over the phrase's TermDocIterators and reuses
 *  their already-positioned FtsReadPosting cursors to check position adjacency.
 */
class PhraseDocIterator : public DocIterator {
 public:
  // `postings` holds non-owning pointers (owned by `conjunction`) in phrase
  // slot order; repeated phrase terms may point to distinct or shared cursors.
  PhraseDocIterator(DocIteratorPtr conjunction,
                    std::vector<FtsReadPosting *> postings);

  uint32_t next_doc() override;
  uint32_t next_doc(const zvec::IndexFilter *filter) override;
  uint32_t advance(uint32_t target) override;
  bool matches() override;
  float score() override;
  uint64_t cost() const override;
  float max_score() const override;
  Status status() const override {
    return status_.ok() ? conjunction_->status() : status_;
  }
  void set_min_competitive_score(float min_score) override {
    conjunction_->set_min_competitive_score(min_score);
  }

 private:
  bool verify_phrase_positions();

  DocIteratorPtr conjunction_;
  std::vector<FtsReadPosting *> postings_;
  std::vector<std::vector<uint32_t>> pos_bufs_;
  uint32_t cached_matches_doc_id_{NO_MORE_DOCS};
  bool cached_matches_result_{false};
  Status status_;
};

}  // namespace zvec::fts
