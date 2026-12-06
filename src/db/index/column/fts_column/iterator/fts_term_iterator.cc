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

#include "fts_term_iterator.h"
#include <limits>

namespace zvec::fts {

TermDocIterator::TermDocIterator(FtsReadTerm::Ptr term,
                                 FtsReadPosting::Ptr posting,
                                 BM25ScorerPtr scorer, float boost)
    : term_(std::move(term)),
      posting_(std::move(posting)),
      scorer_(std::move(scorer)),
      df_(term_ ? term_->df() : 0),
      max_score_val_(term_ ? term_->max_score(boost) : 0.0f),
      idf_weight_(scorer_ && df_ > 0 ? scorer_->idf(df_) : 0.0f),
      boost_(boost) {
  cached_max_score_ = max_score_val_;
  cached_doc_id_ = NO_MORE_DOCS;
}

uint32_t TermDocIterator::next_doc() {
  if (!posting_ || !status_.ok()) {
    return cached_doc_id_ = NO_MORE_DOCS;
  }
  auto r = posting_->next();
  if (!r) {
    status_ = r.error();
    return cached_doc_id_ = NO_MORE_DOCS;
  }
  return cached_doc_id_ = *r;
}

uint32_t TermDocIterator::advance(uint32_t target) {
  if (!posting_ || !status_.ok()) {
    return cached_doc_id_ = NO_MORE_DOCS;
  }
  auto r = posting_->advance(target);
  if (!r) {
    status_ = r.error();
    return cached_doc_id_ = NO_MORE_DOCS;
  }
  return cached_doc_id_ = *r;
}

float TermDocIterator::score() {
  if (!posting_ || cached_doc_id_ == NO_MORE_DOCS || !status_.ok()) {
    return 0.0f;
  }
  auto p = posting_->payload();
  if (!p) {
    status_ = p.error();
    return 0.0f;
  }
  return scorer_->score_with_idf(idf_weight_, p->tf, p->length, boost_);
}

DocIterator::BlockMaxInfo TermDocIterator::block_max_info_for(
    uint32_t target) const {
  if (!posting_ || !status_.ok()) {
    return {0.0f, NO_MORE_DOCS};
  }
  auto b = posting_->bound(target, boost_);
  if (!b) {
    status_ = b.error();
    return {std::numeric_limits<float>::infinity(), NO_MORE_DOCS};
  }
  return {b->score, b->last_doc};
}

}  // namespace zvec::fts
