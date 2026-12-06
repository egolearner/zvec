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

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>
#include <zvec/db/status.h>
#include "db/common/rocksdb_context.h"
#include "bm25_scorer.h"
#include "fts_query_ast.h"
#include "fts_segment_file.h"
#include "fts_types.h"

namespace zvec::fts {

struct FtsReadPayload {
  uint32_t tf{1};
  uint32_t length{1};
};

struct FtsPostingBound {
  float score{0.0f};
  uint32_t last_doc{UINT32_MAX};
};

class FtsReadPosition {
 public:
  using Ptr = std::unique_ptr<FtsReadPosition>;
  virtual ~FtsReadPosition() = default;
  virtual Result<std::optional<uint32_t>> next() = 0;
  virtual Result<std::optional<uint32_t>> seek_ge(uint32_t target) = 0;
};

class VectorPositionCursor final : public FtsReadPosition {
 public:
  explicit VectorPositionCursor(std::vector<uint32_t> positions)
      : positions_(std::move(positions)) {}
  Result<std::optional<uint32_t>> next() override {
    if (idx_ >= positions_.size()) {
      return std::optional<uint32_t>{};
    }
    return std::optional<uint32_t>{positions_[idx_++]};
  }
  Result<std::optional<uint32_t>> seek_ge(uint32_t target) override {
    while (idx_ < positions_.size() && positions_[idx_] < target) {
      ++idx_;
    }
    if (idx_ >= positions_.size()) {
      return std::optional<uint32_t>{};
    }
    return std::optional<uint32_t>{positions_[idx_]};
  }

 private:
  std::vector<uint32_t> positions_;
  size_t idx_{0};
};

class FtsReadPosting {
 public:
  using Ptr = std::unique_ptr<FtsReadPosting>;
  virtual ~FtsReadPosting() = default;
  virtual Result<uint32_t> next() = 0;
  virtual Result<uint32_t> advance(uint32_t target) = 0;
  virtual Result<FtsReadPayload> payload() = 0;
  virtual Result<FtsPostingBound> bound(uint32_t target, float boost) = 0;
  virtual Status decode_current_positions(std::vector<uint32_t> *out) = 0;
};

class FtsReadTerm {
 public:
  using Ptr = std::shared_ptr<FtsReadTerm>;
  virtual ~FtsReadTerm() = default;
  virtual uint64_t df() const = 0;
  virtual uint32_t max_tf() const {
    return UINT32_MAX;
  }
  virtual uint32_t min_doc_len() const {
    return 0;
  }
  virtual float max_score(float boost) const = 0;
  virtual Result<FtsReadPosting::Ptr> postings(float boost = 1.0f) const = 0;
  virtual Result<FtsReadPosting::Ptr> postings_with_scorer(
      const BM25Scorer *override_scorer, uint64_t override_df,
      float boost) const {
    (void)override_scorer;
    (void)override_df;
    return postings(boost);
  }
  virtual Result<FtsReadPosition::Ptr> positions(uint32_t doc) const = 0;
  virtual Status collect_topk(const BM25Scorer &scorer, uint64_t df,
                              float boost, uint32_t base_doc,
                              const IndexFilter *filter, FtsTopK *topk) const;
};

class FtsSegmentReader {
 public:
  using Ptr = std::shared_ptr<FtsSegmentReader>;
  virtual ~FtsSegmentReader() = default;
  virtual BM25ScorerPtr scorer() const = 0;
  virtual bool may_contain_term(std::string_view /*term*/) const {
    return true;
  }
  virtual Result<FtsReadTerm::Ptr> lookup(std::string_view term) const = 0;
  virtual Result<std::vector<FtsReadTerm::Ptr>> lookup_many(
      const std::vector<std::string_view> &terms) const;
  virtual Result<std::optional<std::vector<FtsResult>>> try_fast_search(
      const FtsAstNode & /*ast*/, const FtsQueryParams & /*params*/) const {
    return std::optional<std::vector<FtsResult>>{};
  }
};

FtsSegmentReader::Ptr OpenCustomFtsReader(FtsFieldReader::Pointer field);

struct LegacyFtsSource {
  RocksdbContext *context{nullptr};
  std::shared_ptr<RocksdbContext> owner;
  rocksdb::ColumnFamilyHandle *postings{nullptr}, *positions{nullptr};
  rocksdb::ColumnFamilyHandle *frequencies{nullptr}, *max_tf{nullptr};
  rocksdb::ColumnFamilyHandle *lengths{nullptr};
};

class LegacyFtsReader final
    : public FtsSegmentReader,
      public std::enable_shared_from_this<LegacyFtsReader> {
 public:
  using Ptr = std::shared_ptr<LegacyFtsReader>;
  static Ptr Create(LegacyFtsSource source, BM25ScorerPtr scorer);

  BM25ScorerPtr scorer() const override {
    return scorer_;
  }
  Result<FtsReadTerm::Ptr> lookup(std::string_view term) const override;
  Result<std::vector<FtsReadTerm::Ptr>> lookup_many(
      const std::vector<std::string_view> &terms) const override;
  void reset_side_cfs();
  static bool DecodeLegacyPositions(std::string_view bytes,
                                    std::vector<uint32_t> *out);

 private:
  LegacyFtsReader(LegacyFtsSource source, BM25ScorerPtr scorer)
      : source_(std::move(source)), scorer_(std::move(scorer)) {}
  Result<FtsReadTerm::Ptr> decode_value(
      std::string_view term, std::shared_ptr<rocksdb::PinnableSlice> val) const;

  LegacyFtsSource source_;
  BM25ScorerPtr scorer_;
  mutable std::atomic<uint64_t> side_users_{0};
  std::atomic<bool> side_dropped_{false};
};

}  // namespace zvec::fts
