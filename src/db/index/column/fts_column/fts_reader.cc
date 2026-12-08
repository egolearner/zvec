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

#include "fts_reader.h"
#include <chrono>
#include <cstring>
#include <thread>
#include <roaring/roaring.h>
#include "iterator/fts_score_bound.h"
#include "posting/bitpacked_posting_list.h"
#include "fts_format.h"
#include "fts_utils.h"

namespace zvec::fts {

Status FtsReadTerm::collect_topk(const BM25Scorer &scorer, uint64_t df,
                                 float boost, uint32_t base_doc,
                                 const IndexFilter *filter,
                                 FtsTopK *topk) const {
  FTS_ASSIGN_OR_STATUS(p, postings_with_scorer(&scorer, df, boost));
  const float idf = scorer.stats().total_docs > 0 ? scorer.idf(df) : 0.0f;
  const float w = idf > 0.0f ? boost * idf : 0.0f;
  if (w <= 0.0f) {
    return Status::OK();
  }
  const auto params = scorer.params();
  const float avg_dl = scorer.stats().avg_doc_len();
  auto d = p->next();
  while (d && *d != UINT32_MAX) {
    if (topk->full) {
      FTS_ASSIGN_OR_STATUS(b, p->bound(*d, boost));
      if (b.score <= topk->threshold) {
        if (b.last_doc == UINT32_MAX) {
          return Status::OK();
        }
        d = p->advance(b.last_doc + 1);
        continue;
      }
    }
    if (!filter || !filter->is_filtered(base_doc + *d)) {
      FTS_ASSIGN_OR_STATUS(pl, p->payload());
      topk->push(base_doc + *d, BM25Scorer::score_payload(w, pl.tf, pl.length,
                                                          params, avg_dl));
    }
    d = p->next();
  }
  return d ? Status::OK() : d.error();
}

Result<std::vector<FtsReadTerm::Ptr>> FtsSegmentReader::lookup_many(
    const std::vector<std::string_view> &terms) const {
  std::vector<FtsReadTerm::Ptr> out;
  out.reserve(terms.size());
  for (auto t : terms) {
    FTS_ASSIGN(r, lookup(t));
    out.push_back(std::move(r));
  }
  return out;
}

namespace {

class CustomPosting final : public FtsReadPosting {
 public:
  CustomPosting(FtsFieldReader::Pointer field, const format::TermMeta &meta,
                float boost, const BM25Scorer *ov, uint64_t ov_df)
      : field_(std::move(field)) {
    cur_.init(field_.get(), meta, boost, ov, ov_df);
  }
  Result<uint32_t> next() override {
    const uint32_t d = cur_.next();
    FTS_TRY_RES(cur_.status());
    return d;
  }
  Result<uint32_t> advance(uint32_t target) override {
    const uint32_t d = cur_.advance(target);
    FTS_TRY_RES(cur_.status());
    return d;
  }
  Result<FtsReadPayload> payload() override {
    const uint32_t d = cur_.doc_id();
    if (d == UINT32_MAX) {
      return tl::make_unexpected(Status::InvalidArgument("Cursor at EOF"));
    }
    return FtsReadPayload{cur_.tf(), cur_.doc_length(d)};
  }
  Result<FtsPostingBound> bound(uint32_t target, float) override {
    const auto b = cur_.block_max_at(target);
    FTS_TRY_RES(cur_.status());
    return FtsPostingBound{b.max_score, b.last_doc};
  }
  Status decode_current_positions(std::vector<uint32_t> *out) override {
    if (!cur_.decode_positions(out)) {
      return cur_.status().ok()
                 ? Status::InternalError("Position decode failed")
                 : cur_.status();
    }
    return Status::OK();
  }

 private:
  FtsFieldReader::Pointer field_;
  FtsSealedPostingCursor cur_;
};

class CustomTerm final : public FtsReadTerm {
 public:
  CustomTerm(FtsFieldReader::Pointer field, format::TermMeta meta)
      : field_(std::move(field)), meta_(meta) {}
  uint64_t df() const override {
    return meta_.df;
  }
  uint32_t max_tf() const override {
    return meta_.max_tf;
  }
  uint32_t min_doc_len() const override {
    if (meta_.mode == format::TermMode::kSingletonUnit) {
      auto d = field_->document(meta_.inline_doc);
      return d ? d->length : 0u;
    }
    return meta_.min_doc_len;
  }
  float max_score(float boost) const override {
    if (meta_.mode == format::TermMode::kSingletonUnit) {
      auto d = field_->document(meta_.inline_doc);
      const float idf = (d && d->present) ? field_->scorer()->idf(1) : 0.0f;
      return idf > 0.0f
                 ? field_->scorer()->score_with_idf(idf, 1u, d->length, boost)
                 : 0.0f;
    }
    if (field_->params_match_persisted() && SupportsExactFloatBounds()) {
      return ScaleBoundUp(meta_.max_score, boost);
    }
    return BlockScoreUpperBound(*field_->scorer(), meta_.df, meta_.max_tf,
                                meta_.min_doc_len, boost);
  }
  Result<FtsReadPosting::Ptr> postings(float boost) const override {
    return FtsReadPosting::Ptr(
        new CustomPosting(field_, meta_, boost, nullptr, 0));
  }
  Result<FtsReadPosting::Ptr> postings_with_scorer(const BM25Scorer *ov,
                                                   uint64_t ov_df,
                                                   float boost) const override {
    return FtsReadPosting::Ptr(
        new CustomPosting(field_, meta_, boost, ov, ov_df));
  }
  Result<FtsReadPosition::Ptr> positions(uint32_t doc) const override {
    FtsSealedPostingCursor cur;
    cur.init(field_.get(), meta_, 1.0f);
    if (cur.advance(doc) != doc) {
      FTS_TRY_RES(cur.status());
      return FtsReadPosition::Ptr(new VectorPositionCursor({}));
    }
    std::vector<uint32_t> vals;
    if (!cur.decode_positions(&vals)) {
      return tl::make_unexpected(
          cur.status().ok() ? Status::InternalError("Position decode failed")
                            : cur.status());
    }
    return FtsReadPosition::Ptr(new VectorPositionCursor(std::move(vals)));
  }
  Status collect_topk(const BM25Scorer &scorer, uint64_t df, float boost,
                      uint32_t base_doc, const IndexFilter *filter,
                      FtsTopK *topk) const override {
    return field_->collect_single_term(meta_, &scorer, df, boost, base_doc,
                                       filter, topk);
  }

 private:
  FtsFieldReader::Pointer field_;
  format::TermMeta meta_;
};

class CustomSegmentReader final : public FtsSegmentReader {
 public:
  explicit CustomSegmentReader(FtsFieldReader::Pointer field)
      : field_(std::move(field)) {}
  BM25ScorerPtr scorer() const override {
    return field_->scorer();
  }
  bool may_contain_term(std::string_view term) const override {
    return field_->may_contain_term(term);
  }
  Result<FtsReadTerm::Ptr> lookup(std::string_view term) const override {
    format::TermMeta meta;
    FTS_ASSIGN(found, field_->lookup(term, &meta));
    return found ? FtsReadTerm::Ptr(std::make_shared<CustomTerm>(field_, meta))
                 : FtsReadTerm::Ptr{};
  }
  Result<std::optional<std::vector<FtsResult>>> try_fast_search(
      const FtsAstNode &ast, const FtsQueryParams &params) const override {
    return field_->search_fast(ast, params);
  }

 private:
  FtsFieldReader::Pointer field_;
};

Status ReadLegacyPositions(const LegacyFtsSource &src, const std::string &term,
                           uint32_t doc, std::vector<uint32_t> *out) {
  out->clear();
  if (!src.context || !src.context->db_ || !src.positions) {
    return Status::OK();
  }
  rocksdb::PinnableSlice val;
  auto rs = src.context->db_->Get(src.context->read_opts_, src.positions,
                                  make_doc_term_key(term, doc), &val);
  if (rs.IsNotFound()) {
    return Status::OK();
  }
  if (!rs.ok()) {
    return Status::InternalError("RocksDB positions read failed: ",
                                 rs.ToString());
  }
  return LegacyFtsReader::DecodeLegacyPositions({val.data(), val.size()}, out)
             ? Status::OK()
             : Status::InternalError("Malformed legacy FTS positions");
}

class LegacyBitPackedPosting final : public FtsReadPosting {
 public:
  LegacyBitPackedPosting(std::shared_ptr<const LegacyFtsSource> src,
                         std::string term,
                         std::shared_ptr<rocksdb::PinnableSlice> raw)
      : src_(std::move(src)),
        term_(std::move(term)),
        raw_(std::move(raw)),
        opened_(iter_.open(raw_->data(), raw_->size()) == 0) {}
  Result<uint32_t> next() override {
    if (!opened_) {
      return tl::make_unexpected(
          Status::InternalError("Invalid legacy BitPacked posting list"));
    }
    return iter_.next_doc();
  }
  Result<uint32_t> advance(uint32_t target) override {
    if (!opened_) {
      return tl::make_unexpected(
          Status::InternalError("Invalid legacy BitPacked posting list"));
    }
    return iter_.advance(target);
  }
  Result<FtsReadPayload> payload() override {
    return FtsReadPayload{iter_.term_freq(), iter_.doc_len()};
  }
  Result<FtsPostingBound> bound(uint32_t target, float boost) override {
    auto info = iter_.block_max_info_for(target);
    return FtsPostingBound{ScaleBoundUp(info.block_max_score, boost),
                           info.block_last_doc};
  }
  Status decode_current_positions(std::vector<uint32_t> *out) override {
    return ReadLegacyPositions(*src_, term_, iter_.doc_id(), out);
  }

 private:
  std::shared_ptr<const LegacyFtsSource> src_;
  std::string term_;
  std::shared_ptr<rocksdb::PinnableSlice> raw_;
  BitPackedPostingIterator iter_;
  bool opened_{false};
};

class LegacyRoaringPosting final : public FtsReadPosting {
 public:
  LegacyRoaringPosting(std::shared_ptr<const LegacyFtsSource> src,
                       std::string term, std::shared_ptr<roaring_bitmap_t> bm,
                       const std::atomic<bool> *dropped,
                       std::atomic<uint64_t> *users, BM25ScorerPtr scorer)
      : src_(std::move(src)),
        term_(std::move(term)),
        bm_(std::move(bm)),
        dropped_(dropped),
        users_(users),
        scorer_(std::move(scorer)),
        df_(roaring_bitmap_get_cardinality(bm_.get())) {
    roaring_init_iterator(bm_.get(), &it_);
  }
  Result<uint32_t> next() override {
    if (!started_) {
      started_ = true;
    } else if (it_.has_value) {
      roaring_advance_uint32_iterator(&it_);
    }
    return cur_doc_ = it_.has_value ? it_.current_value : UINT32_MAX;
  }
  Result<uint32_t> advance(uint32_t target) override {
    if (started_ && cur_doc_ >= target) {
      return cur_doc_;
    }
    started_ = true;
    roaring_move_uint32_iterator_equalorlarger(&it_, target);
    return cur_doc_ = it_.has_value ? it_.current_value : UINT32_MAX;
  }
  Result<FtsReadPayload> payload() override {
    uint32_t tf = 1;
    uint32_t dl = 1;
    users_->fetch_add(1, std::memory_order_acq_rel);
    if (!dropped_->load(std::memory_order_acquire) && src_->context &&
        src_->context->db_) {
      auto get_u32 = [&](rocksdb::ColumnFamilyHandle *cf, const std::string &k,
                         uint32_t *out) {
        std::string v;
        if (cf &&
            src_->context->db_->Get(src_->context->read_opts_, cf, k, &v)
                .ok() &&
            v.size() >= 4) {
          std::memcpy(out, v.data(), 4);
        }
      };
      get_u32(src_->frequencies, make_doc_term_key(term_, cur_doc_), &tf);
      if (src_->lengths) {
        std::string k(sizeof(uint32_t), '\0');
        std::memcpy(k.data(), &cur_doc_, sizeof(uint32_t));
        get_u32(src_->lengths, k, &dl);
      }
    }
    users_->fetch_sub(1, std::memory_order_acq_rel);
    return FtsReadPayload{tf, dl};
  }
  Result<FtsPostingBound> bound(uint32_t, float boost) override {
    return FtsPostingBound{ConservativeTermScore(*scorer_, df_, boost),
                           UINT32_MAX};
  }
  Status decode_current_positions(std::vector<uint32_t> *out) override {
    return ReadLegacyPositions(*src_, term_, cur_doc_, out);
  }

 private:
  std::shared_ptr<const LegacyFtsSource> src_;
  std::string term_;
  std::shared_ptr<roaring_bitmap_t> bm_;
  roaring_uint32_iterator_t it_{};
  const std::atomic<bool> *dropped_;
  std::atomic<uint64_t> *users_;
  BM25ScorerPtr scorer_;
  uint64_t df_{0};
  uint32_t cur_doc_{UINT32_MAX};
  bool started_{false};
};

class LegacyTerm final : public FtsReadTerm {
 public:
  LegacyTerm(std::shared_ptr<const LegacyFtsSource> src, std::string term,
             std::shared_ptr<rocksdb::PinnableSlice> raw,
             std::shared_ptr<roaring_bitmap_t> bm, uint64_t df, float unit_max,
             const std::atomic<bool> *dropped, std::atomic<uint64_t> *users,
             BM25ScorerPtr scorer)
      : src_(std::move(src)),
        term_(std::move(term)),
        raw_(std::move(raw)),
        bm_(std::move(bm)),
        df_(df),
        unit_max_(unit_max),
        dropped_(dropped),
        users_(users),
        scorer_(std::move(scorer)) {}
  uint64_t df() const override {
    return df_;
  }
  float max_score(float boost) const override {
    return raw_ ? ScaleBoundUp(unit_max_, boost)
                : ConservativeTermScore(*scorer_, df_, boost);
  }
  Result<FtsReadPosting::Ptr> postings(float) const override {
    if (raw_) {
      return FtsReadPosting::Ptr(new LegacyBitPackedPosting(src_, term_, raw_));
    }
    return FtsReadPosting::Ptr(
        new LegacyRoaringPosting(src_, term_, bm_, dropped_, users_, scorer_));
  }
  Result<FtsReadPosition::Ptr> positions(uint32_t doc) const override {
    std::vector<uint32_t> vals;
    FTS_TRY_RES(ReadLegacyPositions(*src_, term_, doc, &vals));
    return FtsReadPosition::Ptr(new VectorPositionCursor(std::move(vals)));
  }

 private:
  std::shared_ptr<const LegacyFtsSource> src_;
  std::string term_;
  std::shared_ptr<rocksdb::PinnableSlice> raw_;
  std::shared_ptr<roaring_bitmap_t> bm_;
  uint64_t df_{0};
  float unit_max_{0.0f};
  const std::atomic<bool> *dropped_;
  std::atomic<uint64_t> *users_;
  BM25ScorerPtr scorer_;
};

}  // namespace

FtsSegmentReader::Ptr OpenCustomFtsReader(FtsFieldReader::Pointer field) {
  return field ? std::make_shared<CustomSegmentReader>(std::move(field))
               : nullptr;
}

LegacyFtsReader::Ptr LegacyFtsReader::Create(LegacyFtsSource source,
                                             BM25ScorerPtr scorer) {
  return Ptr(new LegacyFtsReader(std::move(source), std::move(scorer)));
}

void LegacyFtsReader::reset_side_cfs() {
  side_dropped_.store(true, std::memory_order_release);
  while (side_users_.load(std::memory_order_acquire) > 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  source_.frequencies = source_.max_tf = source_.lengths = nullptr;
}

bool LegacyFtsReader::DecodeLegacyPositions(std::string_view bytes,
                                            std::vector<uint32_t> *out) {
  out->clear();
  const auto *p = reinterpret_cast<const uint8_t *>(bytes.data());
  const auto *end = p + bytes.size();
  uint64_t pos = 0;
  for (bool first = true; p < end; first = false) {
    uint32_t delta = 0;
    p = format::DecodeVarint32(p, end, &delta);
    if (!p) {
      return false;
    }
    pos = first ? delta : (pos + delta);
    if (pos > UINT32_MAX) {
      return false;
    }
    out->push_back(static_cast<uint32_t>(pos));
  }
  return true;
}

Result<FtsReadTerm::Ptr> LegacyFtsReader::decode_value(
    std::string_view term, std::shared_ptr<rocksdb::PinnableSlice> val) const {
  auto src = std::make_shared<LegacyFtsSource>(source_);
  if (BitPackedPostingList::is_bitpacked_format(val->data(), val->size())) {
    BitPackedPostingIterator probe;
    if (probe.open(val->data(), val->size()) != 0) {
      return tl::make_unexpected(
          Status::InternalError("Malformed legacy BitPacked posting list"));
    }
    return probe.cost() == 0
               ? FtsReadTerm::Ptr{}
               : FtsReadTerm::Ptr(std::make_shared<LegacyTerm>(
                     std::move(src), std::string(term), std::move(val), nullptr,
                     probe.cost(), probe.max_score(), &side_dropped_,
                     &side_users_, scorer_));
  }
  roaring_bitmap_t *raw =
      roaring_bitmap_portable_deserialize_safe(val->data(), val->size());
  if (!raw) {
    return tl::make_unexpected(
        Status::InternalError("Malformed legacy Roaring posting list"));
  }
  std::shared_ptr<roaring_bitmap_t> bm(raw, roaring_bitmap_free);
  const uint64_t df = roaring_bitmap_get_cardinality(bm.get());
  return df == 0
             ? FtsReadTerm::Ptr{}
             : FtsReadTerm::Ptr(std::make_shared<LegacyTerm>(
                   std::move(src), std::string(term), nullptr, std::move(bm),
                   df, 0.0f, &side_dropped_, &side_users_, scorer_));
}

Result<FtsReadTerm::Ptr> LegacyFtsReader::lookup(std::string_view term) const {
  if (!source_.context || !source_.context->db_ || !source_.postings) {
    return FtsReadTerm::Ptr{};
  }
  auto val = std::make_shared<rocksdb::PinnableSlice>();
  auto rs =
      source_.context->db_->Get(source_.context->read_opts_, source_.postings,
                                {term.data(), term.size()}, val.get());
  if (rs.IsNotFound()) {
    return FtsReadTerm::Ptr{};
  }
  if (!rs.ok()) {
    return tl::make_unexpected(Status::InternalError(
        "RocksDB posting lookup failed: ", rs.ToString()));
  }
  return decode_value(term, std::move(val));
}

Result<std::vector<FtsReadTerm::Ptr>> LegacyFtsReader::lookup_many(
    const std::vector<std::string_view> &terms) const {
  std::vector<FtsReadTerm::Ptr> out(terms.size());
  if (terms.empty() || !source_.context || !source_.context->db_ ||
      !source_.postings) {
    return out;
  }
  if (terms.size() == 1) {
    FTS_ASSIGN(r, lookup(terms[0]));
    out[0] = std::move(r);
    return out;
  }
  std::vector<rocksdb::Slice> keys;
  keys.reserve(terms.size());
  for (auto t : terms) {
    keys.emplace_back(t.data(), t.size());
  }
  std::vector<rocksdb::PinnableSlice> vals(terms.size());
  std::vector<rocksdb::Status> statuses(terms.size());
  source_.context->db_->MultiGet(source_.context->read_opts_, source_.postings,
                                 terms.size(), keys.data(), vals.data(),
                                 statuses.data());
  for (size_t i = 0; i < terms.size(); ++i) {
    if (statuses[i].IsNotFound()) {
      continue;
    }
    if (!statuses[i].ok()) {
      return tl::make_unexpected(Status::InternalError(
          "RocksDB MultiGet failed: ", statuses[i].ToString()));
    }
    FTS_ASSIGN(dec,
               decode_value(terms[i], std::make_shared<rocksdb::PinnableSlice>(
                                          std::move(vals[i]))));
    out[i] = std::move(dec);
  }
  return out;
}

}  // namespace zvec::fts
