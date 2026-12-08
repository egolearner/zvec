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

#include "fts_merge.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <queue>
#include "db/common/constants.h"
#include "fts_reader.h"
#include "fts_utils.h"

namespace zvec::fts {
namespace {

bool ParsePosKey(const rocksdb::Slice &k, std::string_view *term,
                 uint32_t *doc) {
  if (k.size() < 5 || k.data()[k.size() - 5] != '\0') {
    return false;
  }
  *term = std::string_view(k.data(), k.size() - 5);
  *doc = decode_uint32_big_endian(k.data() + k.size() - 4);
  return true;
}

class CustomFieldSource final : public FtsFieldSource {
 public:
  explicit CustomFieldSource(FtsFieldReader::Pointer field)
      : field_(std::move(field)), scan_(field_.get()) {
    const auto &m = field_->metadata();
    stats_ = {field_->row_count(), m.present_count, m.scoring_doc_count,
              m.total_tokens};
  }
  const FtsSourceStats &stats() const override {
    return stats_;
  }
  const format::FieldMetadata &metadata() const override {
    return field_->metadata();
  }
  Result<FtsDocumentLength> document(uint32_t row) override {
    return field_->document(row);
  }
  bool try_copy_all_present_lengths(uint32_t *dst) override {
    return !field_->metadata().has_presence_bitmap &&
           field_->copy_doc_lengths(dst);
  }
  Result<bool> next_term(std::string_view *out) override {
    if (!scan_.next(out, &cur_meta_)) {
      FTS_TRY_RES(scan_.status());
      return false;
    }
    return true;
  }
  Status emit_postings(const FtsPostingCallback &cb) override {
    return emit_impl(cb);
  }
  Status emit_to_writer(FtsFieldWriter *w, uint32_t off) override {
    return emit_impl([&](uint32_t d, uint32_t tf, const uint32_t *p) {
      return w->add_posting(off + d, tf, p);
    });
  }
  Result<bool> try_emit_raw_blocks(FtsFieldWriter *writer,
                                   uint32_t doc_offset) override {
    if (cur_meta_.mode == format::TermMode::kSingletonUnit) {
      return false;
    }
    cur_.init(field_.get(), cur_meta_, 1.0f);
    alignas(64) uint32_t docs[format::kBlockDocs];
    alignas(64) uint32_t tfs[format::kBlockDocs];
    for (uint32_t b = 0; b < cur_.num_blocks(); ++b) {
      uint32_t cnt = 0;
      const uint8_t *rp = nullptr;
      size_t rlen = 0;
      if (!cur_.read_block(b, docs, tfs, &cnt, &rp, &rlen, &raw_pos_buf_)) {
        return tl::make_unexpected(
            cur_.status().ok() ? Status::InternalError("Raw FTS block error")
                               : cur_.status());
      }
      if (doc_offset > 0) {
        for (uint32_t i = 0; i < cnt; ++i) {
          docs[i] += doc_offset;
        }
      }
      FTS_TRY_RES(writer->add_raw_block(docs, tfs, cnt, rp, rlen));
    }
    return true;
  }

 private:
  template <typename Fn>
  Status emit_impl(Fn &&fn) {
    if (cur_meta_.mode == format::TermMode::kSingletonUnit) {
      const uint32_t p0 = cur_meta_.inline_pos;
      return fn(cur_meta_.inline_doc, 1u, &p0);
    }
    cur_.init(field_.get(), cur_meta_, 1.0f);
    alignas(64) uint32_t docs[format::kBlockDocs];
    alignas(64) uint32_t tfs[format::kBlockDocs];
    uint32_t starts[format::kBlockDocs];
    for (uint32_t b = 0; b < cur_.num_blocks(); ++b) {
      uint32_t cnt = 0;
      const uint8_t *rp = nullptr;
      size_t rlen = 0;
      if (!cur_.read_block(b, docs, tfs, &cnt, &rp, &rlen, &raw_pos_buf_) ||
          !DecodeBlockAllPositions(rp, rlen, tfs, cnt, &pos_buf_, starts)) {
        return cur_.status().ok()
                   ? Status::InternalError("Failed to decode FTS block pos")
                   : cur_.status();
      }
      for (uint32_t i = 0; i < cnt; ++i) {
        FTS_TRY(fn(docs[i], tfs[i], pos_buf_.data() + starts[i]));
      }
    }
    return cur_.status();
  }

  FtsFieldReader::Pointer field_;
  FtsFieldScan scan_;
  FtsSealedPostingCursor cur_;  // Reused across all terms (zero alloc!).
  FtsSourceStats stats_{};
  format::TermMeta cur_meta_{};
  std::vector<uint32_t> pos_buf_;
  std::vector<uint8_t> raw_pos_buf_;
};

class ActiveFieldSource final : public FtsFieldSource {
 public:
  ActiveFieldSource(FtsActiveBuffer::Ptr buf, uint32_t fi)
      : buf_(std::move(buf)), fi_(fi), iter_(buf_->open_frozen_iter(fi)) {
    meta_.name = buf_->field_name(fi);
    meta_.analysis_identity = buf_->field_analysis_identity(fi);
    meta_.present_count = meta_.scoring_doc_count = buf_->present_count(fi);
    meta_.total_tokens = buf_->total_tokens(fi);
    stats_ = {buf_->rows(), meta_.present_count, meta_.scoring_doc_count,
              meta_.total_tokens};
  }
  const FtsSourceStats &stats() const override {
    return stats_;
  }
  const format::FieldMetadata &metadata() const override {
    return meta_;
  }
  Result<FtsDocumentLength> document(uint32_t row) override {
    return buf_->document(fi_, row);
  }
  Result<bool> next_term(std::string_view *out) override {
    return iter_->next(out);
  }
  Status emit_postings(const FtsPostingCallback &cb) override {
    return iter_->emit_postings(cb);
  }
  Status emit_to_writer(FtsFieldWriter *w, uint32_t off) override {
    return iter_->emit_to_writer(w, off);
  }

 private:
  FtsActiveBuffer::Ptr buf_;
  uint32_t fi_{0};
  std::unique_ptr<FtsActiveBuffer::FrozenTermIter> iter_;
  format::FieldMetadata meta_;
  FtsSourceStats stats_{};
};

// Streams directly from RocksDB `$POS` CF (key = term + '\0' + be32(doc_id)).
// Automatically recovers empty terms and handles embedded NUL ordering.
class LegacyFieldSource final : public FtsFieldSource {
 public:
  static Result<Ptr> Open(std::shared_ptr<RocksdbContext> ctx,
                          const std::string &field_name,
                          const std::string &analysis_identity, uint32_t rows,
                          const FtsPresenceSource &presence,
                          const rocksdb::Snapshot *snapshot) {
    if (!ctx || !ctx->db_) {
      return tl::make_unexpected(
          Status::InvalidArgument("Invalid legacy RocksDB FTS context"));
    }
    auto *pos_cf = ctx->get_cf(field_name + kFtsPositionsSuffix);
    auto *stat_cf = ctx->get_cf(kFtsStatCfName);
    auto *dl_cf = ctx->get_cf(field_name + kFtsDocLenSuffix);
    if (!pos_cf || !stat_cf) {
      return tl::make_unexpected(
          Status::NotFound("Missing legacy FTS column families: ", field_name));
    }
    auto src = std::shared_ptr<LegacyFieldSource>(new LegacyFieldSource);
    src->ctx_ = std::move(ctx);
    src->ro_ = src->ctx_->read_opts_;
    src->owned_snap_ = snapshot ? nullptr : src->ctx_->db_->GetSnapshot();
    src->ro_.snapshot = snapshot ? snapshot : src->owned_snap_;
    src->meta_.name = field_name;
    src->meta_.analysis_identity = analysis_identity;

    auto read_stat = [&](const std::string &k) -> uint64_t {
      std::string v;
      return (src->ctx_->db_->Get(src->ro_, stat_cf, k, &v).ok() &&
              v.size() >= sizeof(uint64_t))
                 ? decode_uint64_value(v.data())
                 : 0;
    };
    const uint64_t stat_docs = read_stat(make_total_docs_key(field_name));
    const uint64_t stat_tokens = read_stat(make_total_tokens_key(field_name));
    src->doc_lengths_.assign(rows, 0);
    src->present_.assign(rows, 0);
    uint64_t present_cnt = 0;
    uint64_t token_sum = 0;

    if (dl_cf) {
      std::unique_ptr<rocksdb::Iterator> it(
          src->ctx_->db_->NewIterator(src->ro_, dl_cf));
      for (it->SeekToFirst(); it->Valid(); it->Next()) {
        if (it->key().size() != 4 || it->value().size() < 4) {
          return tl::make_unexpected(
              Status::InternalError("Malformed legacy $DOC_LEN entry"));
        }
        uint32_t doc = 0;
        std::memcpy(&doc, it->key().data(), sizeof(uint32_t));
        if (doc < rows) {
          uint32_t len = 0;
          std::memcpy(&len, it->value().data(), 4);
          src->doc_lengths_[doc] = len;
          src->present_[doc] = 1;
          ++present_cnt;
          token_sum += len;
        }
      }
      if (!it->status().ok()) {
        return tl::make_unexpected(
            Status::InternalError(it->status().ToString()));
      }
    } else {
      if (presence) {
        for (uint32_t r = 0; r < rows; ++r) {
          FTS_ASSIGN(p, presence());
          if (!p.has_value()) {
            return tl::make_unexpected(
                Status::InternalError("Legacy FTS presence source too short"));
          }
          if (*p) {
            src->present_[r] = 1;
            ++present_cnt;
          }
        }
      }
      std::vector<uint32_t> tmp;
      std::unique_ptr<rocksdb::Iterator> it(
          src->ctx_->db_->NewIterator(src->ro_, pos_cf));
      for (it->SeekToFirst(); it->Valid(); it->Next()) {
        std::string_view term;
        uint32_t doc = 0;
        if (!ParsePosKey(it->key(), &term, &doc) || doc >= rows ||
            !LegacyFtsReader::DecodeLegacyPositions(
                {it->value().data(), it->value().size()}, &tmp) ||
            tmp.empty()) {
          return tl::make_unexpected(
              Status::InternalError("Malformed legacy $POS entry"));
        }
        const uint32_t tf = static_cast<uint32_t>(tmp.size());
        if (src->doc_lengths_[doc] > UINT32_MAX - tf) {
          return tl::make_unexpected(
              Status::InternalError("Legacy doclen overflow"));
        }
        src->doc_lengths_[doc] += tf;
        if (!presence && !src->present_[doc]) {
          src->present_[doc] = 1;
          ++present_cnt;
        }
        token_sum += tf;
      }
      if (!it->status().ok()) {
        return tl::make_unexpected(
            Status::InternalError(it->status().ToString()));
      }
      if (!presence && stat_docs > present_cnt && stat_docs <= rows) {
        present_cnt = stat_docs;
      }
    }
    if (stat_tokens != 0 && stat_tokens != token_sum) {
      return tl::make_unexpected(
          Status::InternalError("Legacy FTS total_tokens mismatch"));
    }
    const uint64_t scoring_docs =
        dl_cf ? present_cnt : (stat_docs > 0 ? stat_docs : present_cnt);
    if (scoring_docs > rows) {
      return tl::make_unexpected(
          Status::InternalError("Legacy FTS scoring_docs exceeds row count"));
    }
    src->meta_.present_count = present_cnt;
    src->meta_.scoring_doc_count = scoring_docs;
    src->meta_.total_tokens = token_sum;
    src->stats_ = {rows, present_cnt, scoring_docs, token_sum};
    src->pos_it_.reset(src->ctx_->db_->NewIterator(src->ro_, pos_cf));
    src->pos_it_->SeekToFirst();
    return src;
  }

  ~LegacyFieldSource() override {
    pos_it_.reset();
    if (owned_snap_ && ctx_ && ctx_->db_) {
      ctx_->db_->ReleaseSnapshot(owned_snap_);
    }
  }
  const FtsSourceStats &stats() const override {
    return stats_;
  }
  const format::FieldMetadata &metadata() const override {
    return meta_;
  }
  Result<FtsDocumentLength> document(uint32_t row) override {
    if (row >= stats_.rows) {
      return tl::make_unexpected(
          Status::InvalidArgument("Legacy FTS row out of range"));
    }
    return FtsDocumentLength{present_[row] != 0, doc_lengths_[row]};
  }
  Result<bool> next_term(std::string_view *out) override {
    if (buffered_) {
      map_it_ = map_started_ ? std::next(map_it_) : buf_terms_.begin();
      map_started_ = true;
      if (map_it_ == buf_terms_.end()) {
        return false;
      }
      *out = map_it_->first;
      return true;
    }
    std::string_view t;
    uint32_t doc = 0;
    while (pos_it_->Valid() && has_cur_) {
      if (!ParsePosKey(pos_it_->key(), &t, &doc)) {
        return tl::make_unexpected(
            Status::InternalError("Malformed legacy $POS key"));
      }
      if (t != cur_term_) {
        break;
      }
      pos_it_->Next();
    }
    if (!pos_it_->Valid()) {
      if (!pos_it_->status().ok()) {
        return tl::make_unexpected(
            Status::InternalError(pos_it_->status().ToString()));
      }
      return false;
    }
    if (!ParsePosKey(pos_it_->key(), &t, &doc)) {
      return tl::make_unexpected(
          Status::InternalError("Malformed legacy $POS key"));
    }
    // Buffer remaining keys BEFORE emitting any term with embedded NUL so
    // `"a"` (doc >= 0x01000000) always precedes `"a\0"` (doc = 1).
    if (t.find('\0') != std::string_view::npos ||
        (has_cur_ && format::CompareTerms(t, cur_term_) < 0)) {
      FTS_TRY_RES(buffer_remaining());
      return next_term(out);
    }
    cur_term_.assign(t.data(), t.size());
    has_cur_ = true;
    *out = cur_term_;
    return true;
  }
  Status emit_postings(const FtsPostingCallback &cb) override {
    if (buffered_) {
      for (const auto &[doc, vals] : map_it_->second) {
        FTS_TRY(cb(doc, static_cast<uint32_t>(vals.size()), vals.data()));
      }
      return Status::OK();
    }
    while (pos_it_->Valid()) {
      std::string_view t;
      uint32_t doc = 0;
      if (!ParsePosKey(pos_it_->key(), &t, &doc)) {
        return Status::InternalError("Malformed legacy $POS key");
      }
      if (t != cur_term_) {
        break;
      }
      if (doc < stats_.rows) {
        if (!LegacyFtsReader::DecodeLegacyPositions(
                {pos_it_->value().data(), pos_it_->value().size()},
                &pos_buf_) ||
            pos_buf_.empty()) {
          return Status::InternalError("Malformed legacy $POS value");
        }
        FTS_TRY(
            cb(doc, static_cast<uint32_t>(pos_buf_.size()), pos_buf_.data()));
      }
      pos_it_->Next();
    }
    return pos_it_->status().ok()
               ? Status::OK()
               : Status::InternalError(pos_it_->status().ToString());
  }

 private:
  Status buffer_remaining() {
    buffered_ = true;
    for (; pos_it_->Valid(); pos_it_->Next()) {
      std::string_view t;
      uint32_t doc = 0;
      if (!ParsePosKey(pos_it_->key(), &t, &doc)) {
        return Status::InternalError("Malformed legacy $POS key");
      }
      if (doc < stats_.rows) {
        std::vector<uint32_t> vals;
        if (!LegacyFtsReader::DecodeLegacyPositions(
                {pos_it_->value().data(), pos_it_->value().size()}, &vals) ||
            vals.empty()) {
          return Status::InternalError("Malformed legacy $POS value");
        }
        buf_terms_[std::string(t)][doc] = std::move(vals);
      }
    }
    return pos_it_->status().ok()
               ? Status::OK()
               : Status::InternalError(pos_it_->status().ToString());
  }
  struct TermLess {
    bool operator()(const std::string &a, const std::string &b) const {
      return format::CompareTerms(a, b) < 0;
    }
  };
  std::shared_ptr<RocksdbContext> ctx_;
  const rocksdb::Snapshot *owned_snap_{nullptr};
  rocksdb::ReadOptions ro_;
  std::unique_ptr<rocksdb::Iterator> pos_it_;
  format::FieldMetadata meta_;
  FtsSourceStats stats_{};
  std::vector<uint32_t> doc_lengths_, pos_buf_;
  std::vector<uint8_t> present_;
  std::string cur_term_;
  bool has_cur_{false}, buffered_{false}, map_started_{false};
  std::map<std::string, std::map<uint32_t, std::vector<uint32_t>>, TermLess>
      buf_terms_;
  decltype(buf_terms_)::const_iterator map_it_;
};

}  // namespace

Result<FtsFieldSource::Ptr> OpenCustomFtsFieldSource(
    FtsFieldReader::Pointer field) {
  if (!field) {
    return tl::make_unexpected(Status::InvalidArgument("Null FtsFieldReader"));
  }
  return FtsFieldSource::Ptr(std::make_shared<CustomFieldSource>(field));
}

Result<FtsFieldSource::Ptr> OpenActiveFtsFieldSource(
    FtsActiveBuffer::Ptr buffer, uint32_t fi) {
  if (!buffer || !buffer->frozen() || fi >= buffer->field_count()) {
    return tl::make_unexpected(
        Status::InvalidArgument("Active buffer must be frozen for merge"));
  }
  return FtsFieldSource::Ptr(
      std::make_shared<ActiveFieldSource>(std::move(buffer), fi));
}

Result<FtsFieldSource::Ptr> OpenLegacyFtsFieldSource(
    std::shared_ptr<RocksdbContext> ctx, const std::string &field_name,
    const std::string &analysis_identity, uint32_t rows,
    const FtsPresenceSource &presence, const rocksdb::Snapshot *snapshot) {
  return LegacyFieldSource::Open(std::move(ctx), field_name, analysis_identity,
                                 rows, presence, snapshot);
}

Result<format::FieldMetadata> MergeFtsField(
    const std::vector<FtsFieldSource::Ptr> &inputs,
    const roaring::Roaring &deletions, FtsMergePolicy policy,
    format::FieldMetadata metadata, FtsContainerWriter *container,
    uint32_t field_ordinal, const std::shared_ptr<FtsTempDir> &tmp,
    BM25Params params) {
  if (!container ||
      (policy == FtsMergePolicy::kRewrite && !deletions.isEmpty())) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid MergeFtsField arguments"));
  }
  const size_t ni = inputs.size();
  std::vector<uint32_t> src_base(ni, 0), dst_base(ni, 0);
  std::vector<uint8_t> has_del(ni, 0);
  const bool any_del = !deletions.isEmpty();
  uint64_t total_in = 0;
  for (size_t i = 0; i < ni; ++i) {
    if (!inputs[i]) {
      return tl::make_unexpected(Status::InvalidArgument("Null merge input"));
    }
    src_base[i] = static_cast<uint32_t>(total_in);
    total_in += inputs[i]->stats().rows;
    if (total_in > UINT32_MAX) {
      return tl::make_unexpected(
          Status{StatusCode::RESOURCE_EXHAUSTED, "Merged FTS rows overflow"});
    }
  }
  std::vector<uint32_t> out_lengths;
  out_lengths.reserve(static_cast<size_t>(total_in));
  std::vector<uint8_t> out_pres;
  bool all_pres = true;
  uint64_t out_present = 0, out_tokens = 0, sum_scoring = 0;
  for (size_t i = 0; i < ni; ++i) {
    dst_base[i] = static_cast<uint32_t>(out_lengths.size());
    const auto &st = inputs[i]->stats();
    sum_scoring += st.scoring_doc_count;
    if (!any_del && all_pres && st.present_count == st.rows && st.rows > 0) {
      const size_t old_sz = out_lengths.size();
      out_lengths.resize(old_sz + st.rows);
      if (inputs[i]->try_copy_all_present_lengths(out_lengths.data() +
                                                  old_sz)) {
        out_present += st.present_count;
        out_tokens += st.total_tokens;
        continue;
      }
      out_lengths.resize(old_sz);
    }
    for (uint32_t r = 0; r < st.rows; ++r) {
      if (any_del && deletions.contains(src_base[i] + r)) {
        has_del[i] = 1;
        continue;
      }
      FTS_ASSIGN(dl, inputs[i]->document(r));
      const uint32_t orow = static_cast<uint32_t>(out_lengths.size());
      out_lengths.push_back(dl.present ? dl.length : 0u);
      if (!dl.present && all_pres) {
        all_pres = false;
        out_pres.assign((orow + 8) / 8, 0);
        for (uint32_t k = 0; k < orow; ++k) {
          out_pres[k >> 3] |= static_cast<uint8_t>(1u << (k & 7u));
        }
      } else if (!all_pres && (orow >> 3) >= out_pres.size()) {
        out_pres.push_back(0);
      }
      if (dl.present) {
        if (!all_pres) {
          out_pres[orow >> 3] |= static_cast<uint8_t>(1u << (orow & 7u));
        }
        ++out_present;
        out_tokens += dl.length;
      }
    }
  }
  const uint32_t out_rows = static_cast<uint32_t>(out_lengths.size());
  metadata.present_count = out_present;
  metadata.total_tokens = out_tokens;
  metadata.scoring_doc_count =
      (policy == FtsMergePolicy::kCompact)
          ? out_rows
          : (policy == FtsMergePolicy::kRewrite ? sum_scoring : out_present);
  FTS_ASSIGN(
      fw, FtsFieldWriter::Create(out_rows, std::move(metadata), params, tmp));
  FTS_TRY_RES(fw->set_documents(std::move(out_lengths), std::move(out_pres),
                                out_present, out_tokens));

  struct Head {
    size_t idx;
    std::string_view term;
  };
  auto hcmp = [](const Head &a, const Head &b) {
    const int c = format::CompareTerms(a.term, b.term);
    return c != 0 ? (c > 0) : (a.idx > b.idx);
  };
  std::priority_queue<Head, std::vector<Head>, decltype(hcmp)> pq(hcmp);
  for (size_t i = 0; i < ni; ++i) {
    std::string_view t;
    FTS_ASSIGN(ok, inputs[i]->next_term(&t));
    if (ok) {
      pq.push({i, t});
    }
  }
  std::vector<size_t> group;
  group.reserve(ni);
  std::string active;
  while (!pq.empty()) {
    group.clear();
    active.assign(pq.top().term.data(), pq.top().term.size());
    while (!pq.empty() && pq.top().term == active) {
      group.push_back(pq.top().idx);
      pq.pop();
    }
    std::sort(group.begin(), group.end());
    if (group.size() == 1 && !has_del[group[0]]) {
      const size_t si = group[0];
      FTS_TRY_RES(fw->begin_term(active));
      FTS_ASSIGN(raw, inputs[si]->try_emit_raw_blocks(fw.get(), dst_base[si]));
      if (!raw) {
        FTS_TRY_RES(inputs[si]->emit_to_writer(fw.get(), dst_base[si]));
      }
      FTS_TRY_RES(fw->end_term());
    } else {
      bool begun = false;
      for (size_t si : group) {
        if (!has_del[si]) {
          if (!begun) {
            FTS_TRY_RES(fw->begin_term(active));
            begun = true;
          }
          FTS_TRY_RES(inputs[si]->emit_to_writer(fw.get(), dst_base[si]));
          continue;
        }
        const uint32_t cb = src_base[si];
        const uint32_t db = dst_base[si];
        const uint64_t bd =
            deletions.rank(cb) - (deletions.contains(cb) ? 1 : 0);
        FTS_TRY_RES(inputs[si]->emit_postings([&](uint32_t d, uint32_t tf,
                                                  const uint32_t *p) -> Status {
          const uint32_t gr = cb + d;
          if (deletions.contains(gr)) {
            return Status::OK();
          }
          if (!begun) {
            FTS_TRY(fw->begin_term(active));
            begun = true;
          }
          return fw->add_posting(
              db + static_cast<uint32_t>(d - (deletions.rank(gr) - bd)), tf, p);
        }));
      }
      if (begun) {
        FTS_TRY_RES(fw->end_term());
      }
    }
    for (size_t si : group) {
      std::string_view nt;
      FTS_ASSIGN(ok, inputs[si]->next_term(&nt));
      if (ok) {
        pq.push({si, nt});
      }
    }
  }
  return fw->finish(container, field_ordinal);
}

}  // namespace zvec::fts
