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

#include "fts_segment_file.h"
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include "iterator/fts_score_bound.h"
#include "posting/bitpacked_simd_dispatch.h"

namespace zvec::fts {
namespace {

constexpr size_t kMaxBoundTermBytes = 256;
constexpr uint32_t kNoDlMatch = UINT32_MAX - 1;
constexpr uint32_t kEof = FtsSealedPostingCursor::kEof;

Status Corrupt(const char *msg = "Malformed FTS segment data") {
  return Status::InternalError(msg);
}

inline tl::unexpected<Status> Err(Status s) {
  return tl::make_unexpected(std::move(s));
}

inline tl::unexpected<Status> ErrCorrupt(
    const char *msg = "Malformed FTS segment data") {
  return Err(Corrupt(msg));
}

inline bool ValidBm25Params(BM25Params p) {
  return std::isfinite(p.k1) && p.k1 >= 0.0f && std::isfinite(p.b) &&
         p.b >= 0.0f && p.b <= 1.0f;
}

inline const uint8_t *SkipVarint(const uint8_t *p, const uint8_t *end) {
  if (p < end && *p < 0x80) {
    return p + 1;
  }
  for (int i = 0; i < 10 && p < end; ++i) {
    if ((*p++ & 0x80u) == 0) {
      return p;
    }
  }
  return nullptr;
}

inline const uint8_t *DecodeDictKey(const uint8_t *p, const uint8_t *end,
                                    uint64_t *shared, std::string_view *sfx) {
  uint64_t slen = 0;
  p = format::DecodeVarint(p, end, shared);
  if (p) {
    p = format::DecodeVarint(p, end, &slen);
  }
  if (!p || slen > static_cast<size_t>(end - p)) {
    return nullptr;
  }
  *sfx = std::string_view(reinterpret_cast<const char *>(p),
                          static_cast<size_t>(slen));
  return p + slen;
}

inline const uint8_t *SkipDocPos(const uint8_t *p, const uint8_t *end,
                                 uint32_t tf) {
  for (uint32_t i = 0; i < tf && p; ++i) {
    p = SkipVarint(p, end);
  }
  return p;
}

inline const uint8_t *AppendDocPos(const uint8_t *p, const uint8_t *end,
                                   uint32_t tf, std::vector<uint32_t> *out) {
  uint64_t pos = 0;
  for (uint32_t i = 0; i < tf; ++i) {
    uint32_t delta = 0;
    p = format::DecodeVarint32(p, end, &delta);
    if (!p) {
      return nullptr;
    }
    pos = (i == 0) ? delta : (pos + delta);
    if (pos > UINT32_MAX) {
      return nullptr;
    }
    out->push_back(static_cast<uint32_t>(pos));
  }
  return p;
}

bool AlignConjunction(std::vector<FtsSealedPostingCursor> &curs,
                      const std::vector<size_t> &order, uint32_t *doc,
                      Status *err) {
  for (size_t i = 1; i < order.size(); ++i) {
    const uint32_t d = curs[order[i]].advance(*doc);
    if (d == kEof) {
      *err = curs[order[i]].status();
      *doc = kEof;
      return false;
    }
    if (d != *doc) {
      *doc = curs[order[0]].advance(d);
      return false;
    }
  }
  return true;
}

}  // namespace

bool DecodeBlockDocPositions(const uint8_t *data, size_t len,
                             const uint32_t *tfs, uint32_t count,
                             uint32_t within, std::vector<uint32_t> *out) {
  if (len == 0 || within >= count || count == 0 || count > format::kBlockDocs) {
    return false;
  }
  const uint8_t *p = data + 1;
  const uint8_t *end = data + len;
  if (data[0] == 0) {
    p = SkipDocPos(p, end, within);
    uint32_t pos = 0;
    if (!p || !format::DecodeVarint32(p, end, &pos) || tfs[within] != 1) {
      return false;
    }
    out->assign(1, pos);
    return true;
  }
  if (data[0] != 1) {
    return false;
  }
  const uint32_t num_cp = (count - 1) / format::kPosCheckpointInterval;
  uint64_t cp[4]{};
  for (uint32_t c = 0; c < num_cp; ++c) {
    p = format::DecodeVarint(p, end, &cp[c]);
    if (!p) {
      return false;
    }
  }
  const uint32_t cp_idx = within / format::kPosCheckpointInterval;
  if (cp_idx > 0) {
    if (cp[cp_idx - 1] > static_cast<size_t>(end - p)) {
      return false;
    }
    p += cp[cp_idx - 1];
  }
  for (uint32_t i = cp_idx * format::kPosCheckpointInterval; i < within && p;
       ++i) {
    p = SkipDocPos(p, end, tfs[i]);
  }
  out->clear();
  out->reserve(tfs[within]);
  return p && AppendDocPos(p, end, tfs[within], out) != nullptr;
}

bool DecodeBlockAllPositions(const uint8_t *data, size_t len,
                             const uint32_t *tfs, uint32_t count,
                             std::vector<uint32_t> *vals_out,
                             uint32_t *starts_out) {
  if (len == 0 || count == 0 || count > format::kBlockDocs) {
    return false;
  }
  const uint8_t *p = data + 1;
  const uint8_t *end = data + len;
  vals_out->clear();
  if (data[0] == 0) {
    vals_out->reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
      uint32_t pos = 0;
      p = format::DecodeVarint32(p, end, &pos);
      if (!p || tfs[i] != 1) {
        return false;
      }
      starts_out[i] = i;
      vals_out->push_back(pos);
    }
    return p == end;
  }
  if (data[0] != 1) {
    return false;
  }
  const uint32_t num_cp = (count - 1) / format::kPosCheckpointInterval;
  for (uint32_t c = 0; c < num_cp && p; ++c) {
    p = SkipVarint(p, end);
  }
  for (uint32_t i = 0; i < count && p; ++i) {
    starts_out[i] = static_cast<uint32_t>(vals_out->size());
    p = AppendDocPos(p, end, tfs[i], vals_out);
  }
  return p == end;
}

// ============================================================
// FtsFieldWriter
// ============================================================

FtsFieldWriter::FtsFieldWriter(uint32_t rows, format::FieldMetadata metadata,
                               BM25Params params,
                               std::shared_ptr<FtsTempDir> tmp,
                               size_t section_mem_limit)
    : rows_(rows),
      meta_(std::move(metadata)),
      params_(params),
      scorer_(params),
      postings_(tmp, section_mem_limit),
      skips_(tmp, section_mem_limit),
      positions_(tmp, section_mem_limit),
      terms_(tmp, section_mem_limit),
      term_index_(tmp, section_mem_limit) {
  meta_.bm25_k1 = params.k1;
  meta_.bm25_b = params.b;
  meta_.term_count = 0;
  meta_.dict_block_count = 0;
  meta_.first_term.clear();
  meta_.last_term.clear();
  meta_.last_term_truncated = false;
  scorer_.update_stats(meta_.scoring_doc_count, meta_.total_tokens);
  avg_dl_ = scorer_.stats().avg_doc_len();
  blk_pos_starts_.reserve(format::kBlockDocs + 1);
  enc_buf_.reserve(1280);
  pos_buf_.reserve(1024);
  dict_entries_.reserve(format::kDictBlockTargetBytes + 256);
  dict_restarts_.reserve(8);
}

Result<std::unique_ptr<FtsFieldWriter>> FtsFieldWriter::Create(
    uint32_t row_count, format::FieldMetadata metadata, BM25Params params,
    std::shared_ptr<FtsTempDir> tmp, size_t section_mem_limit) {
  if (metadata.present_count > row_count ||
      metadata.scoring_doc_count > row_count ||
      (metadata.scoring_doc_count == 0 && metadata.total_tokens != 0) ||
      !ValidBm25Params(params)) {
    return Err(Status::InvalidArgument("Invalid FTS field writer args"));
  }
  return std::unique_ptr<FtsFieldWriter>(
      new FtsFieldWriter(row_count, std::move(metadata), params, std::move(tmp),
                         section_mem_limit));
}

Status FtsFieldWriter::set_documents(std::vector<uint32_t> lengths,
                                     std::vector<uint8_t> presence_bits,
                                     uint64_t present_count,
                                     uint64_t total_tokens) {
  if (docs_finished_ || next_row_ != 0 || lengths.size() != rows_ ||
      present_count != meta_.present_count ||
      total_tokens != meta_.total_tokens) {
    return Status::InvalidArgument("Inconsistent FTS bulk document metadata");
  }
  all_present_ = (present_count == rows_);
  if (!all_present_) {
    if (presence_bits.size() != (static_cast<size_t>(rows_) + 7) / 8) {
      return Status::InvalidArgument("Invalid FTS presence bitmap size");
    }
    presence_ = std::move(presence_bits);
  }
  doc_lengths_ = std::move(lengths);
  present_count_ = present_count;
  total_tokens_ = total_tokens;
  next_row_ = rows_;
  docs_finished_ = true;
  return Status::OK();
}

void FtsFieldWriter::encode_doc_positions(const uint32_t *positions,
                                          uint32_t tf,
                                          std::vector<uint8_t> *out) {
  for (uint32_t i = 0, prev = 0; i < tf; prev = positions[i++]) {
    format::AppendVarint((i == 0) ? positions[i] : (positions[i] - prev), out);
  }
}

void FtsFieldWriter::encode_block_positions(std::vector<uint8_t> *out) {
  out->clear();
  bool all_one = true;
  for (uint32_t i = 0; i < blk_count_; ++i) {
    if (blk_tfs_[i] != 1) {
      all_one = false;
      break;
    }
  }
  if (all_one) {
    out->push_back(0);
    for (uint32_t i = 0; i < blk_count_; ++i) {
      format::AppendVarint(blk_pos_vals_[blk_pos_starts_[i]], out);
    }
    return;
  }
  out->push_back(1);
  streams_buf_.clear();
  uint64_t cp[4]{};
  uint32_t num_cp = 0;
  for (uint32_t i = 0; i < blk_count_; ++i) {
    if (i > 0 && (i % format::kPosCheckpointInterval) == 0) {
      cp[num_cp++] = streams_buf_.size();
    }
    encode_doc_positions(blk_pos_vals_.data() + blk_pos_starts_[i], blk_tfs_[i],
                         &streams_buf_);
  }
  for (uint32_t c = 0; c < num_cp; ++c) {
    format::AppendVarint(cp[c], out);
  }
  out->insert(out->end(), streams_buf_.begin(), streams_buf_.end());
}

Status FtsFieldWriter::emit_block(const uint32_t *docs, const uint32_t *tfs,
                                  uint32_t count, const uint8_t *raw_pos,
                                  size_t raw_pos_len, bool update_totals) {
  uint32_t b_max_tf = 0;
  uint32_t b_min_dl = UINT32_MAX;
  float b_max_norm = 0.0f;
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t dl = doc_lengths_[docs[i]];
    const uint32_t tf = tfs[i];
    b_max_tf = std::max(b_max_tf, tf);
    b_min_dl = std::min(b_min_dl, dl);
    if (update_totals) {
      term_total_tf_ += tf;
    }
    b_max_norm =
        std::max(b_max_norm, BM25Scorer::tf_norm(tf, dl, params_, avg_dl_));
  }
  if (update_totals) {
    term_df_ += count;
    term_max_tf_ = std::max(term_max_tf_, b_max_tf);
    term_min_dl_ = std::min(term_min_dl_, b_min_dl);
    last_doc_ = docs[count - 1];
  }
  term_max_norm_ = std::max(term_max_norm_, b_max_norm);

  enc_buf_.clear();
  if (count == format::kBlockDocs) {
    format::EncodePackedBlock128(docs, tfs, &enc_buf_);
  } else {
    format::EncodeVarintBlock(docs, tfs, count, &enc_buf_);
  }
  const uint64_t post_off = postings_.size();
  FTS_TRY(postings_.append(enc_buf_));
  const uint64_t pos_off = positions_.size();
  FTS_TRY(positions_.append(raw_pos, raw_pos_len));
  term_pos_end_ = positions_.size();

  format::SkipEntry sk{docs[0],  docs[count - 1],
                       0.0f,     b_max_tf,
                       b_min_dl, static_cast<uint32_t>(enc_buf_.size()),
                       post_off, pos_off};
  term_skips_.push_back(sk);
  term_skip_norms_.push_back(b_max_norm);
  single_post_off_ = post_off;
  single_post_len_ = sk.post_len;
  single_pos_off_ = pos_off;
  single_pos_len_ = raw_pos_len;
  return Status::OK();
}

Status FtsFieldWriter::flush_posting_block() {
  if (blk_count_ == 0) {
    return Status::OK();
  }
  encode_block_positions(&pos_buf_);
  FTS_TRY(emit_block(blk_docs_, blk_tfs_, blk_count_, pos_buf_.data(),
                     pos_buf_.size(), /*update_totals=*/false));
  blk_count_ = 0;
  blk_pos_vals_.clear();
  blk_pos_starts_.clear();
  return Status::OK();
}

Status FtsFieldWriter::begin_term(std::string_view term) {
  if (!docs_finished_ || in_term_ || finished_) {
    return Status::InvalidArgument("Invalid FTS begin_term state");
  }
  if (has_prev_term_ && format::CompareTerms(prev_term_, term) >= 0) {
    return Status::InvalidArgument("FTS terms must be strictly sorted");
  }
  cur_term_.assign(term.data(), term.size());
  in_term_ = true;
  term_df_ = term_total_tf_ = term_pos_end_ = 0;
  term_max_tf_ = last_doc_ = blk_count_ = 0;
  term_min_dl_ = UINT32_MAX;
  term_max_norm_ = 0.0f;
  blk_pos_vals_.clear();
  blk_pos_starts_.clear();
  term_skips_.clear();
  term_skip_norms_.clear();
  return Status::OK();
}

Status FtsFieldWriter::add_posting(uint32_t doc, uint32_t tf,
                                   const uint32_t *positions) {
  if (!in_term_ || doc >= rows_ || tf == 0 || !positions ||
      (term_df_ > 0 && doc <= last_doc_)) {
    return Status::InvalidArgument("Invalid FTS posting order or payload");
  }
  if (!all_present_ && (presence_[doc >> 3] & (1u << (doc & 7u))) == 0) {
    return Status::InvalidArgument("FTS posting references absent row");
  }
  for (uint32_t i = 1; i < tf; ++i) {
    if (positions[i] < positions[i - 1]) {
      return Status::InvalidArgument("Unsorted FTS positions");
    }
  }
  if (blk_count_ == format::kBlockDocs) {
    FTS_TRY(flush_posting_block());
  }
  blk_docs_[blk_count_] = doc;
  blk_tfs_[blk_count_] = tf;
  blk_pos_starts_.push_back(static_cast<uint32_t>(blk_pos_vals_.size()));
  blk_pos_vals_.insert(blk_pos_vals_.end(), positions, positions + tf);
  ++blk_count_;
  ++term_df_;
  term_total_tf_ += tf;
  term_max_tf_ = std::max(term_max_tf_, tf);
  term_min_dl_ = std::min(term_min_dl_, doc_lengths_[doc]);
  last_doc_ = doc;
  return Status::OK();
}

Status FtsFieldWriter::add_raw_block(const uint32_t *docs, const uint32_t *tfs,
                                     uint32_t count, const uint8_t *raw_pos,
                                     size_t raw_pos_len) {
  if (!in_term_ || blk_count_ != 0 || count == 0 ||
      count > format::kBlockDocs || !docs || !tfs ||
      (!raw_pos && raw_pos_len > 0) || (term_df_ > 0 && docs[0] <= last_doc_) ||
      docs[count - 1] >= rows_) {
    return Status::InvalidArgument("Invalid FTS raw block");
  }
  return emit_block(docs, tfs, count, raw_pos, raw_pos_len,
                    /*update_totals=*/true);
}

Status FtsFieldWriter::flush_dict_block() {
  if (dict_count_ == 0) {
    return Status::OK();
  }
  dict_blk_buf_.clear();
  format::AppendU16(static_cast<uint16_t>(dict_count_), &dict_blk_buf_);
  format::AppendU16(static_cast<uint16_t>(dict_restarts_.size()),
                    &dict_blk_buf_);
  for (uint32_t off : dict_restarts_) {
    format::AppendU32(off, &dict_blk_buf_);
  }
  dict_blk_buf_.insert(dict_blk_buf_.end(), dict_entries_.begin(),
                       dict_entries_.end());
  const uint64_t blk_off = terms_.size();
  FTS_TRY(terms_.append(dict_blk_buf_));
  uint8_t fbuf[format::kFenceEntryBytes];
  format::EncodeFenceEntry({format::TermPrefixBE64(dict_first_term_), blk_off,
                            static_cast<uint32_t>(dict_blk_buf_.size())},
                           fbuf);
  FTS_TRY(term_index_.append(fbuf, sizeof(fbuf)));
  ++meta_.dict_block_count;
  dict_count_ = 0;
  dict_entries_.clear();
  dict_restarts_.clear();
  dict_first_term_.clear();
  dict_prev_term_.clear();
  return Status::OK();
}

Status FtsFieldWriter::end_term() {
  if (!in_term_) {
    return Status::InvalidArgument("No active FTS term");
  }
  in_term_ = false;
  if (term_df_ == 0 || term_df_ > UINT32_MAX) {
    return Status::InvalidArgument("FTS term must contain at least one doc");
  }
  format::TermMeta tm;
  tm.df = static_cast<uint32_t>(term_df_);
  tm.total_tf = term_total_tf_;
  tm.max_tf = term_max_tf_;
  tm.min_doc_len = term_min_dl_;
  const float idf = meta_.scoring_doc_count > 0
                        ? std::max(0.0f, scorer_.idf(term_df_))
                        : 0.0f;

  if (term_df_ == 1 && term_total_tf_ == 1 && term_skips_.empty()) {
    tm.mode = format::TermMode::kSingletonUnit;
    tm.inline_doc = blk_docs_[0];
    tm.inline_pos = blk_pos_vals_[0];
  } else {
    FTS_TRY(flush_posting_block());
    tm.max_score = idf * term_max_norm_;
    if (term_df_ < format::kBlockDocs) {
      tm.mode = format::TermMode::kShortVarint;
      tm.post_off = single_post_off_;
      tm.post_len = single_post_len_;
      tm.pos_off = single_pos_off_;
      tm.pos_len = single_pos_len_;
    } else {
      tm.mode = format::TermMode::kPackedBlocks;
      tm.skip_off = skips_.size();
      tm.num_blocks = static_cast<uint32_t>(term_skips_.size());
      enc_buf_.resize(term_skips_.size() * format::kSkipEntryBytes + 8);
      for (size_t i = 0; i < term_skips_.size(); ++i) {
        term_skips_[i].max_score = idf * term_skip_norms_[i];
        format::EncodeSkipEntry(term_skips_[i],
                                enc_buf_.data() + i * format::kSkipEntryBytes);
      }
      format::PutU64(
          enc_buf_.data() + term_skips_.size() * format::kSkipEntryBytes,
          term_pos_end_);
      FTS_TRY(skips_.append(enc_buf_));
    }
  }

  enc_buf_.clear();
  format::EncodeTermMeta(tm, &enc_buf_);
  const bool oversized = cur_term_.size() > format::kDictBlockTargetBytes;
  if (dict_count_ > 0 &&
      (dict_count_ >= format::kDictBlockTerms || oversized ||
       dict_entries_.size() + cur_term_.size() + enc_buf_.size() + 32 >
           format::kDictBlockTargetBytes)) {
    FTS_TRY(flush_dict_block());
  }
  size_t shared = 0;
  if ((dict_count_ % format::kDictRestartInterval) == 0) {
    dict_restarts_.push_back(static_cast<uint32_t>(dict_entries_.size()));
    if (dict_count_ == 0) {
      dict_first_term_ = cur_term_;
    }
  } else {
    const size_t limit = std::min(dict_prev_term_.size(), cur_term_.size());
    while (shared < limit && dict_prev_term_[shared] == cur_term_[shared]) {
      ++shared;
    }
  }
  const size_t suffix = cur_term_.size() - shared;
  format::AppendVarint(shared, &dict_entries_);
  format::AppendVarint(suffix, &dict_entries_);
  if (suffix > 0) {
    const auto *sp =
        reinterpret_cast<const uint8_t *>(cur_term_.data() + shared);
    dict_entries_.insert(dict_entries_.end(), sp, sp + suffix);
  }
  dict_entries_.insert(dict_entries_.end(), enc_buf_.begin(), enc_buf_.end());
  dict_prev_term_ = cur_term_;
  ++dict_count_;

  if (meta_.term_count == 0) {
    meta_.first_term.assign(cur_term_.data(),
                            std::min(cur_term_.size(), kMaxBoundTermBytes));
  }
  meta_.last_term_truncated = cur_term_.size() > kMaxBoundTermBytes;
  meta_.last_term.assign(cur_term_.data(),
                         std::min(cur_term_.size(), kMaxBoundTermBytes));
  ++meta_.term_count;
  prev_term_.swap(cur_term_);
  has_prev_term_ = true;
  return oversized ? flush_dict_block() : Status::OK();
}

Result<format::FieldMetadata> FtsFieldWriter::finish(
    FtsContainerWriter *container, uint32_t field_ordinal) {
  if (!container || !docs_finished_ || in_term_ || finished_) {
    return Err(Status::InvalidArgument("Invalid FTS field finish state"));
  }
  FTS_TRY_RES(flush_dict_block());
  finished_ = true;
  meta_.has_presence_bitmap = !all_present_;
  const std::string pfx = "field." + std::to_string(field_ordinal) + ".";
  FTS_TRY_RES(container->write_section(
      pfx + "doclen", rows_ > 0 ? doc_lengths_.data() : nullptr,
      static_cast<size_t>(rows_) * sizeof(uint32_t)));
  if (!all_present_) {
    FTS_TRY_RES(container->write_section(pfx + "presence", presence_.data(),
                                         presence_.size()));
  }
  FTS_TRY_RES(term_index_.write_to(container, pfx + "term_index"));
  FTS_TRY_RES(terms_.write_to(container, pfx + "terms"));
  FTS_TRY_RES(skips_.write_to(container, pfx + "skips"));
  FTS_TRY_RES(postings_.write_to(container, pfx + "postings"));
  FTS_TRY_RES(positions_.write_to(container, pfx + "positions"));
  return meta_;
}

// ============================================================
// FtsSealedPostingCursor
// ============================================================

void FtsSealedPostingCursor::init(const FtsFieldReader *reader,
                                  const format::TermMeta &meta, float boost,
                                  const BM25Scorer *override_scorer,
                                  uint64_t override_df) {
  reader_ = reader;
  meta_ = meta;
  boost_ = boost;
  override_scorer_ = override_scorer;
  override_df_ = override_df;
  row_count_ = reader->row_count_;
  mmap_doclens_ = reader->mmap_doclens_;
  postings_view_ = reader->postings_view_.cursor_copy();
  skips_view_ = reader->skips_view_.cursor_copy();
  positions_view_ = reader->positions_view_.cursor_copy();
  doclen_view_ = reader->doclen_view_.cursor_copy();

  const BM25Scorer &sc = override_scorer ? *override_scorer : *reader->scorer_;
  const uint64_t df = override_scorer ? override_df : meta.df;
  params_ = sc.params();
  avg_dl_ = sc.stats().avg_doc_len();
  const float idf = sc.stats().total_docs > 0 ? sc.idf(df) : 0.0f;
  weight_ = idf > 0.0f ? (boost * idf) : 0.0f;
  use_persisted_bounds_ =
      (!override_scorer && reader->params_match_ && SupportsExactFloatBounds());

  mmap_skips_ = nullptr;
  num_blocks_ =
      (meta.mode == format::TermMode::kPackedBlocks) ? meta.num_blocks : 1u;
  if (meta.mode == format::TermMode::kPackedBlocks && skips_view_.is_mmap() &&
      format::ValidRange(meta.skip_off,
                         uint64_t{num_blocks_} * format::kSkipEntryBytes + 8,
                         skips_view_.size())) {
    mmap_skips_ = skips_view_.mmap_data() + meta.skip_off;
  }
  if (meta.mode == format::TermMode::kSingletonUnit) {
    term_max_ =
        (meta.inline_doc < row_count_ && weight_ > 0.0f)
            ? BM25Scorer::score_payload(
                  weight_, 1u, doc_length(meta.inline_doc), params_, avg_dl_)
            : 0.0f;
  } else if (use_persisted_bounds_) {
    term_max_ = ScaleBoundUp(meta.max_score, boost);
  } else {
    term_max_ =
        BlockScoreUpperBound(sc, df, meta.max_tf, meta.min_doc_len, boost);
  }
  cur_blk_ = UINT32_MAX;
  blk_count_ = within_ = bm_skip_idx_ = bm_max_tf_ = 0;
  cur_doc_ = kEof;
  tf_data_ = nullptr;
  tf_bits_ = 0;
  tfs_all_one_ = started_ = eof_ = bm_valid_ = false;
  tfs_decoded_ = true;
  status_ = Status::OK();
}

void FtsSealedPostingCursor::ensure_tfs_decoded() const {
  if (tfs_decoded_) {
    return;
  }
  if (tfs_all_one_) {
    std::fill_n(blk_tfs_, blk_count_, 1u);
  } else {
    format::DecodePackedTfs128(tf_data_, tf_bits_, blk_tfs_);
  }
  tfs_decoded_ = true;
}

uint32_t FtsSealedPostingCursor::doc_length(uint32_t doc) {
  if (mmap_doclens_) {
    return mmap_doclens_[doc];
  }
  const uint8_t *p = doclen_view_.read(uint64_t{doc} * 4, 4, &len_scratch_);
  return p ? format::GetU32(p) : 0;
}

float FtsSealedPostingCursor::current_score() {
  if (weight_ <= 0.0f) {
    return 0.0f;
  }
  const uint32_t dl = doc_length(cur_doc_);
  const uint32_t t = tf();
  return !override_scorer_
             ? weight_ * reader_->tf_norm_fast(t, dl)
             : BM25Scorer::score_payload(weight_, t, dl, params_, avg_dl_);
}

bool FtsSealedPostingCursor::set_corrupt() {
  status_ = Corrupt();
  eof_ = true;
  cur_doc_ = kEof;
  return false;
}

uint32_t FtsSealedPostingCursor::set_eof() {
  eof_ = true;
  cur_doc_ = kEof;
  return kEof;
}

bool FtsSealedPostingCursor::read_skip(uint32_t idx, format::SkipEntry *out) {
  if (idx >= num_blocks_) {
    return set_corrupt();
  }
  const uint8_t *p =
      mmap_skips_
          ? (mmap_skips_ + static_cast<size_t>(idx) * format::kSkipEntryBytes)
          : skips_view_.read(
                meta_.skip_off + uint64_t{idx} * format::kSkipEntryBytes,
                format::kSkipEntryBytes, &skip_scratch_);
  if (!p) {
    return set_corrupt();
  }
  *out = format::DecodeSkipEntry(p);
  return true;
}

bool FtsSealedPostingCursor::find_skip_ge(uint32_t lo, uint32_t target,
                                          uint32_t *idx_out,
                                          format::SkipEntry *sk_out,
                                          bool *found_out) {
  *found_out = false;
  uint32_t step = 1;
  uint32_t hi = lo;
  format::SkipEntry sk;
  while (hi < num_blocks_) {
    if (!read_skip(hi, &sk)) {
      return false;
    }
    if (sk.last_doc >= target) {
      break;
    }
    lo = hi + 1;
    hi = (step < num_blocks_ - hi) ? (hi + step) : num_blocks_;
    step <<= 1;
  }
  if (lo >= num_blocks_) {
    return true;
  }
  hi = std::min(hi, num_blocks_);
  while (lo < hi) {
    const uint32_t mid = lo + ((hi - lo) >> 1);
    if (!read_skip(mid, &sk)) {
      return false;
    }
    if (sk.last_doc < target) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo >= num_blocks_) {
    return true;
  }
  if (sk_out && !read_skip(lo, sk_out)) {
    return false;
  }
  *idx_out = lo;
  *found_out = true;
  return true;
}

uint64_t FtsSealedPostingCursor::skip_pos_end(uint32_t idx) {
  if (idx + 1 < num_blocks_) {
    format::SkipEntry next;
    return read_skip(idx + 1, &next) ? next.pos_off : UINT64_MAX;
  }
  const uint8_t *p =
      mmap_skips_
          ? (mmap_skips_ +
             static_cast<size_t>(num_blocks_) * format::kSkipEntryBytes)
          : skips_view_.read(meta_.skip_off + uint64_t{num_blocks_} *
                                                  format::kSkipEntryBytes,
                             8, &skip_scratch_);
  return p ? format::GetU64(p) : UINT64_MAX;
}

float FtsSealedPostingCursor::compute_skip_bound(
    const format::SkipEntry &s) const {
  if (use_persisted_bounds_) {
    return ScaleBoundUp(s.max_score, boost_);
  }
  const BM25Scorer &sc =
      override_scorer_ ? *override_scorer_ : *reader_->scorer_;
  return BlockScoreUpperBound(sc, override_scorer_ ? override_df_ : meta_.df,
                              s.max_tf, s.min_doc_len, boost_);
}

bool FtsSealedPostingCursor::load_block(uint32_t idx) {
  if (meta_.mode == format::TermMode::kSingletonUnit) {
    if (idx != 0 || meta_.inline_doc >= row_count_) {
      return set_corrupt();
    }
    blk_docs_[0] = meta_.inline_doc;
    blk_tfs_[0] = 1u;
    tfs_all_one_ = tfs_decoded_ = true;
    blk_count_ = 1;
    cur_blk_ = within_ = 0;
    return true;
  }
  if (meta_.mode == format::TermMode::kShortVarint) {
    const uint8_t *p = (idx == 0)
                           ? postings_view_.read(meta_.post_off, meta_.post_len,
                                                 &post_scratch_)
                           : nullptr;
    uint32_t cnt = 0;
    if (!p ||
        !format::DecodeVarintBlock(p, meta_.post_len, blk_docs_, blk_tfs_,
                                   &cnt) ||
        cnt != meta_.df || blk_docs_[cnt - 1] >= row_count_) {
      return set_corrupt();
    }
    tfs_all_one_ = (p[1] == 1u);
    tfs_decoded_ = true;
    blk_count_ = cnt;
    cur_blk_ = within_ = 0;
    return true;
  }
  format::SkipEntry sk;
  if (!read_skip(idx, &sk)) {
    return false;
  }
  const uint8_t *p =
      postings_view_.read(sk.post_off, sk.post_len, &post_scratch_);
  if (!p) {
    return set_corrupt();
  }
  const uint32_t expected = (idx + 1 < num_blocks_)
                                ? format::kBlockDocs
                                : (meta_.df - idx * format::kBlockDocs);
  if (expected == format::kBlockDocs) {
    if (!format::DecodePackedDocs128(p, sk.post_len, blk_docs_, &tf_data_,
                                     &tf_bits_)) {
      return set_corrupt();
    }
    tfs_all_one_ = (tf_bits_ == 0);
    tfs_decoded_ = false;
    blk_count_ = format::kBlockDocs;
  } else {
    uint32_t cnt = 0;
    if (!format::DecodeVarintBlock(p, sk.post_len, blk_docs_, blk_tfs_, &cnt) ||
        cnt != expected) {
      return set_corrupt();
    }
    tfs_all_one_ = (p[1] == 1u);
    tfs_decoded_ = true;
    blk_count_ = cnt;
  }
  if (blk_docs_[0] != sk.first_doc ||
      blk_docs_[blk_count_ - 1] != sk.last_doc || sk.last_doc >= row_count_) {
    return set_corrupt();
  }
  cur_blk_ = idx;
  within_ = 0;
  return true;
}

uint32_t FtsSealedPostingCursor::next() {
  if (eof_) {
    return kEof;
  }
  if (!started_) {
    started_ = true;
    return load_block(0) ? (cur_doc_ = blk_docs_[0]) : kEof;
  }
  if (++within_ < blk_count_) {
    return cur_doc_ = blk_docs_[within_];
  }
  if (cur_blk_ + 1 >= num_blocks_) {
    return set_eof();
  }
  return load_block(cur_blk_ + 1) ? (cur_doc_ = blk_docs_[0]) : kEof;
}

uint32_t FtsSealedPostingCursor::advance(uint32_t target) {
  if (eof_) {
    return kEof;
  }
  if (started_ && cur_doc_ >= target) {
    return cur_doc_;
  }
  auto seek_in_block = [&](uint32_t from) -> uint32_t {
    const size_t pos =
        simd::get_dispatch().find_first_ge(blk_docs_, blk_count_, target, from);
    if (pos >= blk_count_) {
      return set_eof();
    }
    within_ = static_cast<uint32_t>(pos);
    return cur_doc_ = blk_docs_[within_];
  };
  if (meta_.mode != format::TermMode::kPackedBlocks) {
    if (!started_) {
      started_ = true;
      if (!load_block(0)) {
        return kEof;
      }
    }
    return (blk_docs_[blk_count_ - 1] < target) ? set_eof()
                                                : seek_in_block(within_);
  }
  if (started_ && target <= blk_docs_[blk_count_ - 1]) {
    return seek_in_block(within_);
  }
  uint32_t lo = started_ ? (cur_blk_ + 1) : 0;
  if (bm_valid_ && bm_skip_idx_ > lo && bm_start_ <= target) {
    lo = bm_skip_idx_;
  }
  uint32_t idx = 0;
  bool found = false;
  if (!find_skip_ge(lo, target, &idx, nullptr, &found)) {
    return kEof;
  }
  if (!found) {
    return set_eof();
  }
  started_ = true;
  return load_block(idx) ? seek_in_block(0) : kEof;
}

FtsSealedPostingCursor::BlockBound FtsSealedPostingCursor::block_max_at(
    uint32_t target) {
  if (eof_) {
    return {0.0f, kEof, 0u};
  }
  if (bm_valid_ && target >= bm_start_ && target <= bm_last_) {
    return {bm_max_, bm_last_, bm_max_tf_};
  }
  if (meta_.mode == format::TermMode::kSingletonUnit) {
    if (target < meta_.inline_doc) {
      return {0.0f, meta_.inline_doc - 1, 0u};
    }
    return target == meta_.inline_doc
               ? BlockBound{term_max_, meta_.inline_doc, 1u}
               : BlockBound{0.0f, kEof, 0u};
  }
  if (meta_.mode == format::TermMode::kShortVarint) {
    if (!started_) {
      return {term_max_, kEof, meta_.max_tf};
    }
    if (target > blk_docs_[blk_count_ - 1]) {
      return {0.0f, kEof, 0u};
    }
    if (target < blk_docs_[0]) {
      return {0.0f, blk_docs_[0] - 1, 0u};
    }
    return {term_max_, blk_docs_[blk_count_ - 1], meta_.max_tf};
  }
  uint32_t lo = (bm_valid_ && target >= bm_start_) ? bm_skip_idx_ : 0;
  if (started_ && cur_blk_ > lo) {
    lo = cur_blk_;
  }
  uint32_t idx = 0;
  format::SkipEntry sk;
  bool found = false;
  if (!find_skip_ge(lo, target, &idx, &sk, &found)) {
    return {std::numeric_limits<float>::infinity(), kEof, UINT32_MAX};
  }
  bm_valid_ = true;
  if (!found) {
    bm_skip_idx_ = num_blocks_;
    bm_start_ = target;
    bm_last_ = kEof;
    bm_max_ = 0.0f;
    bm_max_tf_ = 0u;
    return {0.0f, kEof, 0u};
  }
  bm_skip_idx_ = idx;
  if (target < sk.first_doc) {
    bm_start_ = target;
    bm_last_ = sk.first_doc - 1;
    bm_max_ = 0.0f;
    bm_max_tf_ = 0u;
  } else {
    bm_start_ = sk.first_doc;
    bm_last_ = sk.last_doc;
    bm_max_ = compute_skip_bound(sk);
    bm_max_tf_ = sk.max_tf;
  }
  return {bm_max_, bm_last_, bm_max_tf_};
}

bool FtsSealedPostingCursor::decode_positions(std::vector<uint32_t> *out) {
  if (!started_ || eof_) {
    return false;
  }
  if (meta_.mode == format::TermMode::kSingletonUnit) {
    out->assign(1, meta_.inline_pos);
    return true;
  }
  uint64_t pos_off = meta_.pos_off;
  uint64_t pos_len = meta_.pos_len;
  if (meta_.mode == format::TermMode::kPackedBlocks) {
    format::SkipEntry sk;
    if (!read_skip(cur_blk_, &sk)) {
      return false;
    }
    const uint64_t end_off = skip_pos_end(cur_blk_);
    if (end_off == UINT64_MAX || end_off < sk.pos_off) {
      return set_corrupt();
    }
    pos_off = sk.pos_off;
    pos_len = end_off - sk.pos_off;
  }
  const uint8_t *p = positions_view_.read(pos_off, static_cast<size_t>(pos_len),
                                          &pos_scratch_);
  ensure_tfs_decoded();
  return (p && DecodeBlockDocPositions(p, static_cast<size_t>(pos_len),
                                       blk_tfs_, blk_count_, within_, out))
             ? true
             : set_corrupt();
}

bool FtsSealedPostingCursor::seek_position_ge(uint32_t target, uint32_t *found,
                                              std::vector<uint32_t> *cache,
                                              uint32_t *cache_doc,
                                              size_t *cache_idx) {
  if (*cache_doc != cur_doc_) {
    if (!decode_positions(cache)) {
      return false;
    }
    *cache_doc = cur_doc_;
    *cache_idx = 0;
  }
  const size_t n = cache->size();
  size_t i = *cache_idx;
  if (n - i <= 16) {
    while (i < n && (*cache)[i] < target) {
      ++i;
    }
  } else {
    i = static_cast<size_t>(
        std::lower_bound(cache->begin() + static_cast<ptrdiff_t>(i),
                         cache->end(), target) -
        cache->begin());
  }
  *cache_idx = i;
  if (i >= n) {
    return false;
  }
  *found = (*cache)[i];
  return true;
}

bool FtsSealedPostingCursor::read_block(uint32_t blk_idx, uint32_t *docs_out,
                                        uint32_t *tfs_out, uint32_t *count_out,
                                        const uint8_t **raw_pos_out,
                                        size_t *raw_pos_len_out,
                                        std::vector<uint8_t> *pos_scratch) {
  if (!load_block(blk_idx)) {
    return false;
  }
  ensure_tfs_decoded();
  std::memcpy(docs_out, blk_docs_, blk_count_ * sizeof(uint32_t));
  std::memcpy(tfs_out, blk_tfs_, blk_count_ * sizeof(uint32_t));
  *count_out = blk_count_;
  uint64_t off = 0;
  uint64_t len = 0;
  if (meta_.mode == format::TermMode::kShortVarint) {
    off = meta_.pos_off;
    len = meta_.pos_len;
  } else if (meta_.mode == format::TermMode::kPackedBlocks) {
    format::SkipEntry sk;
    if (!read_skip(blk_idx, &sk)) {
      return false;
    }
    const uint64_t end_off = skip_pos_end(blk_idx);
    if (end_off == UINT64_MAX || end_off < sk.pos_off) {
      return set_corrupt();
    }
    off = sk.pos_off;
    len = end_off - sk.pos_off;
  } else {
    *raw_pos_out = nullptr;
    *raw_pos_len_out = 0;
    return true;
  }
  const uint8_t *p =
      positions_view_.read(off, static_cast<size_t>(len), pos_scratch);
  if (!p) {
    return set_corrupt();
  }
  *raw_pos_out = p;
  *raw_pos_len_out = static_cast<size_t>(len);
  return true;
}

// ============================================================
// FtsFieldScan & FtsFieldReader
// ============================================================

FtsFieldScan::FtsFieldScan(const FtsFieldReader *reader)
    : reader_(reader),
      terms_view_(reader->terms_view_.cursor_copy()),
      index_view_(reader->term_index_view_.cursor_copy()) {}

bool FtsFieldScan::load_dict_block(uint64_t idx) {
  format::FenceEntry f;
  const uint8_t *blk =
      reader_->read_fence(idx, &index_view_, &f, &idx_scratch_)
          ? terms_view_.read(f.block_off, f.block_len, &blk_scratch_)
          : nullptr;
  if (!blk || f.block_len < 4) {
    status_ = Corrupt("Corrupt FTS dictionary block");
    return false;
  }
  const uint16_t cnt = format::GetU16(blk);
  const uint16_t nr = format::GetU16(blk + 2);
  const size_t hdr = 4 + size_t{nr} * 4;
  if (cnt == 0 || nr == 0 || hdr > f.block_len) {
    status_ = Corrupt("Corrupt FTS dictionary block header");
    return false;
  }
  cur_p_ = blk + hdr;
  cur_end_ = blk + f.block_len;
  remaining_in_block_ = cnt;
  cur_term_.clear();
  return true;
}

bool FtsFieldScan::next(std::string_view *term_out,
                        format::TermMeta *meta_out) {
  if (!status_.ok()) {
    return false;
  }
  if (remaining_in_block_ == 0 &&
      (next_block_ >= reader_->meta_.dict_block_count ||
       !load_dict_block(next_block_++))) {
    return false;
  }
  uint64_t shared = 0;
  std::string_view sfx;
  cur_p_ = DecodeDictKey(cur_p_, cur_end_, &shared, &sfx);
  if (!cur_p_ || shared > cur_term_.size()) {
    status_ = Corrupt("Corrupt FTS dictionary entry");
    return false;
  }
  cur_term_.resize(static_cast<size_t>(shared));
  cur_term_.append(sfx.data(), sfx.size());
  cur_p_ = format::DecodeTermMeta(cur_p_, cur_end_, meta_out);
  if (!cur_p_) {
    status_ = Corrupt("Corrupt FTS inline term metadata");
    return false;
  }
  --remaining_in_block_;
  *term_out = cur_term_;
  return true;
}

Result<FtsFieldReader::Pointer> FtsFieldReader::Open(
    FtsContainerReader::Pointer container, uint32_t field_ordinal,
    BM25Params params) {
  if (!container || field_ordinal >= container->metadata().fields.size() ||
      container->metadata().row_count > UINT32_MAX ||
      !ValidBm25Params(params)) {
    return Err(Status::InvalidArgument("Invalid FTS field reader args"));
  }
  Pointer r(new FtsFieldReader);
  r->container_ = std::move(container);
  r->meta_ = r->container_->metadata().fields[field_ordinal];
  r->row_count_ = static_cast<uint32_t>(r->container_->metadata().row_count);
  r->scorer_ = std::make_shared<BM25Scorer>(params);
  r->scorer_->update_stats(r->meta_.scoring_doc_count, r->meta_.total_tokens);
  r->avg_dl_ = r->scorer_->stats().avg_doc_len();
  r->params_match_ =
      (params.k1 == r->meta_.bm25_k1 && params.b == r->meta_.bm25_b);

  const std::string pfx = "field." + std::to_string(field_ordinal) + ".";
  auto open_sec = [&](const char *sfx, FtsSectionView *dst) -> Status {
    auto res = r->container_->open_section(pfx + sfx);
    if (!res) {
      return res.error();
    }
    *dst = std::move(*res);
    return Status::OK();
  };
  for (auto [name, dst] :
       std::array<std::pair<const char *, FtsSectionView *>, 6>{
           {{"doclen", &r->doclen_view_},
            {"term_index", &r->term_index_view_},
            {"terms", &r->terms_view_},
            {"skips", &r->skips_view_},
            {"postings", &r->postings_view_},
            {"positions", &r->positions_view_}}}) {
    FTS_TRY_RES(open_sec(name, dst));
  }
  if (r->doclen_view_.size() != uint64_t{r->row_count_} * sizeof(uint32_t) ||
      r->term_index_view_.size() !=
          r->meta_.dict_block_count * format::kFenceEntryBytes) {
    return ErrCorrupt("FTS section size mismatch");
  }
  if (r->doclen_view_.is_mmap() &&
      reinterpret_cast<uintptr_t>(r->doclen_view_.mmap_data()) % 4 == 0) {
    r->mmap_doclens_ =
        reinterpret_cast<const uint32_t *>(r->doclen_view_.mmap_data());
  }
  if (r->meta_.has_presence_bitmap) {
    FTS_TRY_RES(open_sec("presence", &r->presence_view_));
    if (r->presence_view_.size() != (uint64_t{r->row_count_} + 7) / 8) {
      return ErrCorrupt("FTS presence section size mismatch");
    }
    r->mmap_presence_ = r->presence_view_.mmap_data();
  }
  const uint64_t nb = r->meta_.dict_block_count;
  if (nb > 0) {
    r->fence_stride_ = nb <= format::kMaxInMemoryFences
                           ? 1
                           : (nb + format::kMaxInMemoryFences - 1) /
                                 format::kMaxInMemoryFences;
    const size_t nc =
        static_cast<size_t>((nb + r->fence_stride_ - 1) / r->fence_stride_);
    r->fences_.resize(nc);
    std::vector<uint8_t> raw;
    const uint8_t *base = nullptr;
    if (r->fence_stride_ == 1) {
      if (r->term_index_view_.is_mmap()) {
        base = r->term_index_view_.mmap_data();
      } else {
        raw.resize(static_cast<size_t>(r->term_index_view_.size()));
        if (!r->term_index_view_.copy_to(0, raw.size(), raw.data())) {
          return ErrCorrupt("Failed to read FTS term_index");
        }
        base = raw.data();
      }
    }
    uint8_t entry[format::kFenceEntryBytes];
    for (size_t i = 0; i < nc; ++i) {
      const uint8_t *ep = base ? (base + i * format::kFenceEntryBytes) : entry;
      if (!base && !r->term_index_view_.copy_to(uint64_t{i} * r->fence_stride_ *
                                                    format::kFenceEntryBytes,
                                                sizeof(entry), entry)) {
        return ErrCorrupt("Failed to sample FTS fences");
      }
      r->fences_[i] = format::DecodeFenceEntry(ep);
    }
  }
  for (uint32_t dl = 0; dl < kLutDl; ++dl) {
    r->dl_norm_lut_[dl] =
        params.k1 *
        (1.0f - params.b + params.b * static_cast<float>(dl) / r->avg_dl_);
    r->tf_norm_lut_[0][dl] = 0.0f;
    for (uint32_t tf = 1; tf < kLutTf; ++tf) {
      r->tf_norm_lut_[tf][dl] = BM25Scorer::tf_norm(tf, dl, params, r->avg_dl_);
    }
  }
  return r;
}

bool FtsFieldReader::may_contain_term(std::string_view term) const {
  if (meta_.term_count == 0 ||
      format::CompareTerms(term, meta_.first_term) < 0) {
    return false;
  }
  if (!meta_.last_term_truncated) {
    return format::CompareTerms(term, meta_.last_term) <= 0;
  }
  const size_t n = std::min(term.size(), meta_.last_term.size());
  return format::CompareTerms(term.substr(0, n), meta_.last_term) <= 0;
}

bool FtsFieldReader::read_fence(uint64_t idx, FtsSectionView *idx_view,
                                format::FenceEntry *out,
                                std::vector<uint8_t> *scratch) const {
  if (idx >= meta_.dict_block_count) {
    return false;
  }
  if (fence_stride_ == 1) {
    *out = fences_[static_cast<size_t>(idx)];
    return true;
  }
  const uint8_t *p = idx_view->read(idx * format::kFenceEntryBytes,
                                    format::kFenceEntryBytes, scratch);
  if (!p) {
    return false;
  }
  *out = format::DecodeFenceEntry(p);
  return true;
}

Result<int> FtsFieldReader::compare_block_first_term(
    const format::FenceEntry &fence, std::string_view target,
    FtsSectionView *terms_view, std::vector<uint8_t> *scratch) const {
  const uint8_t *blk =
      terms_view->read(fence.block_off, fence.block_len, scratch);
  if (!blk || fence.block_len < 8) {
    return ErrCorrupt("Corrupt FTS dict block");
  }
  const uint16_t nr = format::GetU16(blk + 2);
  const size_t hdr = 4 + size_t{nr} * 4;
  uint64_t shared = 0;
  std::string_view first;
  if (nr == 0 || hdr > fence.block_len ||
      !DecodeDictKey(blk + hdr, blk + fence.block_len, &shared, &first) ||
      shared != 0) {
    return ErrCorrupt("Corrupt FTS dict first term");
  }
  return format::CompareTerms(first, target);
}

Result<bool> FtsFieldReader::search_dict_block(const uint8_t *blk, size_t len,
                                               std::string_view target,
                                               format::TermMeta *out) const {
  if (len < 8) {
    return ErrCorrupt("Truncated FTS dict block");
  }
  const uint16_t count = format::GetU16(blk);
  const uint16_t nr = format::GetU16(blk + 2);
  const size_t hdr = 4 + size_t{nr} * 4;
  if (count == 0 || nr == 0 || hdr > len) {
    return ErrCorrupt("Malformed FTS dict block header");
  }
  const uint8_t *entries = blk + hdr;
  const uint8_t *end = blk + len;
  const size_t elen = len - hdr;

  uint32_t r_lo = 0;
  uint32_t r_hi = nr;
  while (r_lo + 1 < r_hi) {
    const uint32_t mid = r_lo + ((r_hi - r_lo) >> 1);
    const uint32_t off = format::GetU32(blk + 4 + mid * 4);
    uint64_t shared = 0;
    std::string_view key;
    const uint8_t *rp = (off < elen)
                            ? DecodeDictKey(entries + off, end, &shared, &key)
                            : nullptr;
    if (!rp || shared != 0) {
      return ErrCorrupt("Corrupt FTS restart entry");
    }
    const int cmp = format::CompareTerms(key, target);
    if (cmp == 0) {
      if (!format::DecodeTermMeta(rp, end, out)) {
        return ErrCorrupt("Corrupt FTS term metadata");
      }
      return true;
    }
    (cmp < 0 ? r_lo : r_hi) = mid;
  }
  const uint32_t start_off = format::GetU32(blk + 4 + r_lo * 4);
  if (start_off >= elen) {
    return ErrCorrupt("FTS dict restart out of bounds");
  }
  const uint8_t *p = entries + start_off;
  const uint32_t lim =
      std::min<uint32_t>(format::kDictRestartInterval,
                         count - r_lo * format::kDictRestartInterval);
  size_t matched = 0;
  const auto *tb = reinterpret_cast<const uint8_t *>(target.data());
  format::TermMeta skip;
  for (uint32_t i = 0; i < lim; ++i) {
    uint64_t shared = 0;
    std::string_view sfx;
    p = DecodeDictKey(p, end, &shared, &sfx);
    if (!p) {
      return ErrCorrupt("Corrupt FTS dict entry");
    }
    if (shared < matched) {
      return false;
    }
    if (shared == matched) {
      const auto *sb = reinterpret_cast<const uint8_t *>(sfx.data());
      const size_t rem = target.size() - matched;
      const size_t cn = std::min(sfx.size(), rem);
      size_t k = 0;
      while (k < cn && sb[k] == tb[matched + k]) {
        ++k;
      }
      if (k == sfx.size() && k == rem) {
        if (!format::DecodeTermMeta(p, end, out)) {
          return ErrCorrupt("Corrupt FTS term metadata");
        }
        return true;
      }
      if (k == rem || (k < sfx.size() && sb[k] > tb[matched + k])) {
        return false;
      }
      matched += k;
    }
    p = format::DecodeTermMeta(p, end, &skip);
    if (!p) {
      return ErrCorrupt("Corrupt FTS term metadata");
    }
  }
  return false;
}

Result<bool> FtsFieldReader::lookup(std::string_view term,
                                    format::TermMeta *out) const {
  if (!may_contain_term(term) || fences_.empty()) {
    return false;
  }
  const uint64_t tpfx = format::TermPrefixBE64(term);
  FtsSectionView tv = terms_view_.cursor_copy();
  std::vector<uint8_t> scratch;
  auto fence_le = [&](const format::FenceEntry &fe) -> Result<bool> {
    if (fe.prefix_be64 != tpfx) {
      return fe.prefix_be64 < tpfx;
    }
    FTS_ASSIGN(c, compare_block_first_term(fe, term, &tv, &scratch));
    return c <= 0;
  };
  size_t lo = 0;
  size_t hi = fences_.size();
  while (lo + 1 < hi) {
    const size_t mid = lo + ((hi - lo) >> 1);
    FTS_ASSIGN(le, fence_le(fences_[mid]));
    (le ? lo : hi) = mid;
  }
  format::FenceEntry tf = fences_[lo];
  if (fence_stride_ > 1) {
    FtsSectionView iv = term_index_view_.cursor_copy();
    std::vector<uint8_t> is;
    uint64_t blo = uint64_t{lo} * fence_stride_;
    uint64_t bhi = std::min(meta_.dict_block_count, blo + fence_stride_);
    while (blo + 1 < bhi) {
      const uint64_t mid = blo + ((bhi - blo) >> 1);
      format::FenceEntry mf;
      if (!read_fence(mid, &iv, &mf, &is)) {
        return ErrCorrupt("Failed to read FTS fence");
      }
      FTS_ASSIGN(le, fence_le(mf));
      if (le) {
        blo = mid;
        tf = mf;
      } else {
        bhi = mid;
      }
    }
  }
  const uint8_t *blk = tv.read(tf.block_off, tf.block_len, &scratch);
  return blk ? search_dict_block(blk, tf.block_len, term, out)
             : ErrCorrupt("Failed to read FTS dict block");
}

bool FtsFieldReader::is_present(uint32_t row, FtsSectionView *pv) const {
  if (!meta_.has_presence_bitmap) {
    return row < row_count_;
  }
  if (mmap_presence_) {
    return (mmap_presence_[row >> 3] & (1u << (row & 7u))) != 0;
  }
  std::vector<uint8_t> s;
  const uint8_t *p = pv->read(row >> 3, 1, &s);
  return p && ((*p & (1u << (row & 7u))) != 0);
}

uint32_t FtsFieldReader::doc_length(uint32_t row, FtsSectionView *lv) const {
  if (mmap_doclens_) {
    return mmap_doclens_[row];
  }
  std::vector<uint8_t> s;
  const uint8_t *p = lv->read(uint64_t{row} * 4, 4, &s);
  return p ? format::GetU32(p) : 0;
}

Result<FtsDocumentLength> FtsFieldReader::document(uint32_t row) const {
  if (row >= row_count_) {
    return Err(Status::InvalidArgument("FTS row outside segment"));
  }
  FtsSectionView pv = presence_view_.cursor_copy();
  FtsSectionView lv = doclen_view_.cursor_copy();
  const bool present = is_present(row, &pv);
  return FtsDocumentLength{present, present ? doc_length(row, &lv) : 0u};
}

// ============================================================
// Direct Zero-Virtual Top-K Search Fast Paths
// ============================================================

Result<std::optional<std::vector<FtsResult>>> FtsFieldReader::search_fast(
    const FtsAstNode &ast, const FtsQueryParams &params) const {
  if (params.candidate_ids.has_value() || ast.must_not) {
    return std::optional<std::vector<FtsResult>>{};
  }
  if (params.topk == 0 || meta_.term_count == 0 ||
      meta_.scoring_doc_count == 0) {
    return std::optional<std::vector<FtsResult>>{std::vector<FtsResult>{}};
  }
  auto wrap = [](Result<std::vector<FtsResult>> r)
      -> Result<std::optional<std::vector<FtsResult>>> {
    if (!r) {
      return Err(r.error());
    }
    return std::optional<std::vector<FtsResult>>{std::move(*r)};
  };
  if (ast.type() == FtsNodeType::TERM) {
    return wrap(search_single_term(static_cast<const TermNode &>(ast), params));
  }
  if (ast.type() == FtsNodeType::PHRASE) {
    return wrap(search_phrase(static_cast<const PhraseNode &>(ast), params));
  }
  if (ast.type() == FtsNodeType::OR) {
    const auto &on = static_cast<const OrNode &>(ast);
    if (on.children.size() > kMaxQueryTerms) {
      return Err(Status{StatusCode::RESOURCE_EXHAUSTED, "FTS term limit"});
    }
    for (const auto &ch : on.children) {
      if (!ch || ch->type() != FtsNodeType::TERM || ch->must_not) {
        return std::optional<std::vector<FtsResult>>{};
      }
    }
    return wrap(search_or_maxscore(on, params));
  }
  if (ast.type() == FtsNodeType::AND) {
    const auto &an = static_cast<const AndNode &>(ast);
    if (an.children.size() > kMaxQueryTerms) {
      return Err(Status{StatusCode::RESOURCE_EXHAUSTED, "FTS term limit"});
    }
    for (const auto &ch : an.children) {
      if (!ch || ch->type() != FtsNodeType::TERM || ch->must_not ||
          ch->should) {
        return std::optional<std::vector<FtsResult>>{};
      }
    }
    return wrap(search_and_terms(an, params));
  }
  return std::optional<std::vector<FtsResult>>{};
}

Status FtsFieldReader::collect_single_term(const format::TermMeta &meta,
                                           const BM25Scorer *override_scorer,
                                           uint64_t override_df, float boost,
                                           uint32_t base_doc,
                                           const IndexFilter *filter,
                                           FtsTopK *topk) const {
  FtsSealedPostingCursor cur;
  cur.init(this, meta, boost, override_scorer, override_df);
  if (cur.weight_ <= 0.0f ||
      (topk->full && cur.term_max_score() <= topk->threshold)) {
    return Status::OK();
  }
  const float w = cur.weight_;
  const auto p = cur.params_;
  const float avg = cur.avg_dl_;
  const bool use_lut = !override_scorer;
  auto score_tf = [&](uint32_t t, uint32_t dl) {
    return use_lut ? (w * tf_norm_fast(t, dl))
                   : BM25Scorer::score_payload(w, t, dl, p, avg);
  };
  if (meta.mode == format::TermMode::kPackedBlocks) {
    uint32_t max_dl = UINT32_MAX;
    auto update_dl = [&]() {
      if (!topk->full || !(avg > 0.0f) || !ValidBm25Params(p) ||
          score_tf(1u, kLutDl - 1) > topk->threshold) {
        max_dl = UINT32_MAX;
        return;
      }
      if (!(score_tf(1u, 0) > topk->threshold)) {
        max_dl = kNoDlMatch;
        return;
      }
      uint32_t lo = 0;
      uint32_t hi = kLutDl;
      while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (score_tf(1u, mid) > topk->threshold) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      max_dl = lo - 1;
    };
    if (topk->full) {
      update_dl();
    }
    for (uint32_t b = 0; b < cur.num_blocks_; ++b) {
      format::SkipEntry sk;
      if (!cur.read_skip(b, &sk)) {
        return cur.status();
      }
      if (topk->full && cur.compute_skip_bound(sk) <= topk->threshold) {
        continue;
      }
      if (!cur.load_block(b)) {
        return cur.status();
      }
      const bool all1 = cur.tfs_all_one_;
      if (all1 && max_dl == kNoDlMatch) {
        continue;
      }
      if (!all1) {
        cur.ensure_tfs_decoded();
      }
      for (uint32_t i = 0; i < cur.blk_count_; ++i) {
        const uint32_t d = cur.blk_docs_[i];
        const uint32_t gd = base_doc + d;
        if (filter && filter->is_filtered(gd)) {
          continue;
        }
        const uint32_t t = all1 ? 1u : cur.blk_tfs_[i];
        const uint32_t dl =
            mmap_doclens_ ? mmap_doclens_[d] : cur.doc_length(d);
        if (topk->full && t == 1 && (max_dl == kNoDlMatch || dl > max_dl)) {
          continue;
        }
        if (topk->push(gd, score_tf(t, dl))) {
          update_dl();
        }
      }
    }
    return Status::OK();
  }
  for (uint32_t d = cur.next(); d != kEof; d = cur.next()) {
    if (!filter || !filter->is_filtered(base_doc + d)) {
      topk->push(base_doc + d, cur.current_score());
    }
  }
  return cur.status();
}

Result<std::vector<FtsResult>> FtsFieldReader::search_single_term(
    const TermNode &node, const FtsQueryParams &params) const {
  if (!std::isfinite(node.boost) || node.boost < 0.0f) {
    return Err(Status::InvalidArgument("Invalid term boost"));
  }
  format::TermMeta tm;
  auto found = lookup(node.term, &tm);
  if (!found) {
    return Err(found.error());
  }
  if (!*found) {
    return std::vector<FtsResult>{};
  }
  FtsTopK topk(params.topk);
  FTS_TRY_RES(collect_single_term(tm, nullptr, 0, node.boost, 0,
                                  params.filter.get(), &topk));
  return topk.drain();
}

Result<std::vector<FtsResult>> FtsFieldReader::search_or_maxscore(
    const OrNode &node, const FtsQueryParams &params) const {
  const size_t raw_n = node.children.size();
  std::vector<FtsSealedPostingCursor> curs(raw_n);
  size_t n = 0;
  for (size_t i = 0; i < raw_n; ++i) {
    const auto &tn = static_cast<const TermNode &>(*node.children[i]);
    if (!std::isfinite(tn.boost) || tn.boost < 0.0f) {
      return Err(Status::InvalidArgument("Invalid term boost"));
    }
    format::TermMeta tm;
    auto found = lookup(tn.term, &tm);
    if (!found) {
      return Err(found.error());
    }
    if (!*found) {
      continue;
    }
    curs[n].init(this, tm, tn.boost);
    if (curs[n].next() == kEof) {
      FTS_TRY_RES(curs[n].status());
      continue;
    }
    ++n;
  }
  if (n == 0) {
    return std::vector<FtsResult>{};
  }
  if (n == 1) {
    FtsTopK topk(params.topk);
    FTS_TRY_RES(collect_single_term(curs[0].meta_, nullptr, 0, curs[0].boost_,
                                    0, params.filter.get(), &topk));
    return topk.drain();
  }

  struct Slot {
    uint32_t orig{0}, doc{kEof}, ne_end{0}, ne_max_tf{0};
    float weight{0.0f}, max_score{0.0f}, prefix_ub{0.0f}, ne_bm{0.0f};
  };
  Slot s_slots[16];
  float s_osc[16]{};
  uint8_t s_ohas[16]{};
  uint32_t s_touched[16];
  std::vector<Slot> v_slots(n > 16 ? n : 0);
  std::vector<float> v_osc(n > 16 ? n : 0, 0.0f);
  std::vector<uint8_t> v_ohas(n > 16 ? n : 0, 0);
  std::vector<uint32_t> v_touched(n > 16 ? n : 0);
  Slot *slots = n <= 16 ? s_slots : v_slots.data();
  float *osc = n <= 16 ? s_osc : v_osc.data();
  uint8_t *ohas = n <= 16 ? s_ohas : v_ohas.data();
  uint32_t *touched = n <= 16 ? s_touched : v_touched.data();
  for (size_t i = 0; i < n; ++i) {
    slots[i].orig = static_cast<uint32_t>(i);
    slots[i].doc = curs[i].doc_id();
    slots[i].weight = curs[i].weight_;
    slots[i].max_score = curs[i].term_max_score();
  }
  std::stable_sort(slots, slots + n, [](const Slot &a, const Slot &b) {
    return a.max_score < b.max_score;
  });
  {
    ScoreUpperBound ub;
    for (size_t i = 0; i < n; ++i) {
      ub.add(slots[i].max_score);
      slots[i].prefix_ub = ub.value();
    }
  }

  const IndexFilter *filter = params.filter.get();
  const bool exact_fp = SupportsExactFloatBounds() && avg_dl_ > 0.0f &&
                        ValidBm25Params(scorer_->params());
  const double eps_factor =
      exact_fp ? (1.0 + static_cast<double>(4 * n + 4) * FLT_EPSILON)
               : std::numeric_limits<double>::infinity();
  auto cannot_beat = [&](double ub, float th) {
    return exact_fp && (ub * eps_factor <= static_cast<double>(th));
  };

  FtsTopK topk(params.topk);
  size_t first_ess = 0;
  uint32_t comp_until = 0;
  uint32_t ne_valid_until = 0;
  bool has_comp = false;
  bool ne_valid = false;

  auto push_hit = [&](uint32_t doc, float total) {
    if (topk.push(doc, total)) {
      while (first_ess < n && slots[first_ess].prefix_ub <= topk.threshold) {
        ++first_ess;
      }
      has_comp = false;
      ne_valid = false;
    }
  };

  auto refresh_ne = [&](uint32_t doc) {
    uint32_t end = kEof;
    for (size_t j = 0; j < first_ess; ++j) {
      auto &sl = slots[j];
      if (sl.doc > doc) {
        sl.ne_bm = 0.0f;
        sl.ne_max_tf = 0u;
        sl.ne_end = sl.doc - 1;
      } else if (!ne_valid || doc > sl.ne_end) {
        const auto bb = curs[sl.orig].block_max_at(doc);
        sl.ne_bm = bb.max_score;
        sl.ne_max_tf = bb.max_tf;
        sl.ne_end = bb.last_doc;
      }
      end = std::min(end, sl.ne_end);
    }
    ne_valid_until = end;
    ne_valid = true;
  };

  auto compute_win_max_dl = [&](float ew) -> uint32_t {
    if (!exact_fp || !topk.full) {
      return UINT32_MAX;
    }
    auto ub_at = [&](uint32_t dl) {
      double s = static_cast<double>(ew * tf_norm_fast(1u, dl));
      for (size_t j = 0; j < first_ess; ++j) {
        if (slots[j].ne_max_tf > 0) {
          s += static_cast<double>(slots[j].weight *
                                   tf_norm_fast(slots[j].ne_max_tf, dl));
        }
      }
      return s;
    };
    if (!cannot_beat(ub_at(kLutDl - 1), topk.threshold)) {
      return UINT32_MAX;
    }
    if (cannot_beat(ub_at(0), topk.threshold)) {
      return kNoDlMatch;
    }
    uint32_t lo = 0;
    uint32_t hi = kLutDl;
    while (lo < hi) {
      const uint32_t mid = (lo + hi) >> 1;
      if (!cannot_beat(ub_at(mid), topk.threshold)) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo - 1;
  };

  auto finish_candidate = [&](uint32_t doc, uint32_t dl, double csum,
                              size_t nt) -> Status {
    bool pruned =
        topk.full && first_ess > 0 &&
        cannot_beat(csum + slots[first_ess - 1].prefix_ub, topk.threshold);
    double rem_ub = 0.0;
    if (!pruned && topk.full && first_ess > 0) {
      if (!ne_valid || doc > ne_valid_until) {
        refresh_ne(doc);
      }
      for (size_t j = 0; j < first_ess; ++j) {
        if (slots[j].ne_max_tf > 0) {
          const float b =
              slots[j].weight * tf_norm_fast(slots[j].ne_max_tf, dl);
          rem_ub += static_cast<double>(std::min(b, slots[j].ne_bm));
        }
      }
      pruned = cannot_beat(csum + rem_ub, topk.threshold);
    }
    if (!pruned && first_ess > 0) {
      for (size_t j = first_ess; j-- > 0;) {
        auto &sl = slots[j];
        if (topk.full && sl.ne_max_tf > 0) {
          const float b = sl.weight * tf_norm_fast(sl.ne_max_tf, dl);
          rem_ub -= static_cast<double>(std::min(b, sl.ne_bm));
        }
        if (sl.doc > doc || (topk.full && sl.ne_max_tf == 0)) {
          continue;
        }
        auto &c = curs[sl.orig];
        sl.doc = c.advance(doc);
        FTS_TRY(c.status());
        if (sl.doc == doc) {
          const float sc = sl.weight * tf_norm_fast(c.tf(), dl);
          osc[sl.orig] = sc;
          ohas[sl.orig] = 1;
          touched[nt++] = sl.orig;
          csum += static_cast<double>(sc);
        }
        if (topk.full && j > 0 && cannot_beat(csum + rem_ub, topk.threshold)) {
          pruned = true;
          break;
        }
      }
    }
    if (!pruned) {
      float total = 0.0f;
      if (nt == 1) {
        total = osc[touched[0]];
      } else if (nt == 2) {
        const uint32_t a = touched[0];
        const uint32_t b = touched[1];
        total = (a < b) ? (osc[a] + osc[b]) : (osc[b] + osc[a]);
      } else if (nt <= 8) {
        std::sort(touched, touched + nt);
        for (size_t t = 0; t < nt; ++t) {
          total += osc[touched[t]];
        }
      } else {
        for (size_t o = 0; o < n; ++o) {
          if (ohas[o]) {
            total += osc[o];
          }
        }
      }
      push_hit(doc, total);
    }
    for (size_t t = 0; t < nt; ++t) {
      ohas[touched[t]] = 0;
    }
    return Status::OK();
  };

  // Unified fast scanner whenever a single essential clause `ai` is strictly
  // below all other essential clauses (`doc <= limit`).
  auto scan_single_active = [&](size_t ai, uint32_t limit) -> Status {
    const size_t start_fe = first_ess;
    auto &sl = slots[ai];
    auto &ecur = curs[sl.orig];
    const float ew = sl.weight;
    const uint32_t eorig = sl.orig;
    while (first_ess == start_fe && sl.doc <= limit && sl.doc != kEof) {
      if (first_ess > 0 && (!ne_valid || sl.doc > ne_valid_until)) {
        refresh_ne(sl.doc);
      }
      const auto ebb = ecur.block_max_at(sl.doc);
      uint32_t win_end = std::min(ebb.last_doc, limit);
      if (first_ess > 0) {
        win_end = std::min(win_end, ne_valid_until);
      }
      double win_ub = static_cast<double>(ebb.max_score);
      for (size_t j = 0; j < first_ess; ++j) {
        win_ub += static_cast<double>(slots[j].ne_bm);
      }
      uint32_t win_max_dl = cannot_beat(win_ub, topk.threshold)
                                ? kNoDlMatch
                                : compute_win_max_dl(ew);
      if (win_max_dl == kNoDlMatch &&
          (ecur.tfs_all_one_ || cannot_beat(win_ub, topk.threshold))) {
        sl.doc = (win_end == kEof) ? kEof : ecur.advance(win_end + 1);
        FTS_TRY(ecur.status());
        continue;
      }
      const uint32_t cnt = ecur.blk_count_;
      const uint32_t *docs = ecur.blk_docs_;
      uint32_t pos = ecur.within_;
      const bool all1 = ecur.tfs_all_one_;
      if (!all1) {
        ecur.ensure_tfs_decoded();
      }
      const uint32_t *tfs = ecur.blk_tfs_;
      for (; pos < cnt && docs[pos] <= win_end; ++pos) {
        const uint32_t d = docs[pos];
        const uint32_t t = all1 ? 1u : tfs[pos];
        const uint32_t dl =
            mmap_doclens_ ? mmap_doclens_[d] : ecur.doc_length(d);
        if (t == 1 && (win_max_dl == kNoDlMatch || dl > win_max_dl)) {
          continue;
        }
        const float sc = ew * tf_norm_fast(t, dl);
        osc[eorig] = sc;
        ohas[eorig] = 1;
        touched[0] = eorig;
        const float prev_th = topk.threshold;
        FTS_TRY(finish_candidate(d, dl, sc, 1));
        if (topk.threshold != prev_th ||
            (first_ess > 0 && (!ne_valid || d > ne_valid_until))) {
          if (first_ess != start_fe) {
            ++pos;
            break;
          }
          if (first_ess > 0 && (!ne_valid || d > ne_valid_until)) {
            refresh_ne(d);
            win_end = std::min({ebb.last_doc, limit, ne_valid_until});
          }
          win_max_dl = compute_win_max_dl(ew);
          if (all1 && win_max_dl == kNoDlMatch) {
            ++pos;
            break;
          }
        }
      }
      if (pos < cnt) {
        ecur.within_ = pos;
        ecur.cur_doc_ = sl.doc = docs[pos];
      } else {
        ecur.within_ = cnt - 1;
        sl.doc = ecur.next();
        FTS_TRY(ecur.status());
      }
    }
    return Status::OK();
  };

  // L1-resident 2048-doc NEON TAAT when all clauses are essential & dense.
  constexpr uint32_t kWinSize = 2048;
  alignas(64) float acc[kWinSize];
  alignas(64) uint32_t bp_dl[kWinSize];
  uint64_t total_df = 0;
  for (size_t i = 0; i < n; ++i) {
    total_df += curs[i].df();
  }
  const bool allow_taat = !filter && n <= 64 &&
                          total_df >= std::max<uint64_t>(512, row_count_ / 32);

  while (first_ess < n) {
    if (first_ess == 0 && allow_taat) {
      uint32_t min_d = kEof;
      for (size_t i = 0; i < n; ++i) {
        min_d = std::min(min_d, slots[i].doc);
      }
      if (min_d == kEof) {
        break;
      }
      const uint32_t w_begin = min_d & ~(kWinSize - 1);
      const uint32_t w_end = std::min(row_count_, w_begin + kWinSize);
      const uint32_t w_len = w_end - w_begin;
      if (topk.full) {
        double w_ub = 0.0;
        uint32_t safe_end = kEof;
        for (size_t i = 0; i < n; ++i) {
          const uint32_t cd = slots[i].doc;
          if (cd >= w_end) {
            safe_end = std::min(safe_end, cd - 1);
            continue;
          }
          const auto bb = curs[slots[i].orig].block_max_at(min_d);
          if (bb.last_doc >= w_end - 1) {
            w_ub += static_cast<double>(bb.max_score);
            safe_end = std::min(safe_end, bb.last_doc);
          } else {
            w_ub += static_cast<double>(slots[i].max_score);
            safe_end = w_end - 1;
          }
        }
        if (cannot_beat(w_ub, topk.threshold)) {
          if (safe_end == kEof) {
            break;
          }
          const uint32_t skip_to = safe_end + 1;
          for (size_t i = 0; i < n; ++i) {
            if (slots[i].doc < skip_to) {
              auto &c = curs[slots[i].orig];
              slots[i].doc = c.advance(skip_to);
              FTS_TRY_RES(c.status());
            }
          }
          continue;
        }
      }
      const uint32_t *wdl = mmap_doclens_ ? (mmap_doclens_ + w_begin) : bp_dl;
      if (!mmap_doclens_ && !curs[0].doclen_view_.copy_to(
                                uint64_t{w_begin} * 4, size_t{w_len} * 4,
                                reinterpret_cast<uint8_t *>(bp_dl))) {
        std::fill_n(bp_dl, w_len, 0u);
      }
      const float *tf1 = tf_norm_lut_[1];
      std::memset(acc, 0, sizeof(float) * w_len);
      for (size_t o = 0; o < n; ++o) {
        auto &cur = curs[o];
        const float w = cur.weight_;
        if (w <= 0.0f) {
          if (cur.doc_id() < w_end) {
            cur.advance(w_end);
          }
          continue;
        }
        while (cur.doc_id() < w_end) {
          const uint32_t cnt = cur.blk_count_;
          const uint32_t *docs = cur.blk_docs_;
          uint32_t pos = cur.within_;
          if (cur.tfs_all_one_) {
            for (; pos < cnt && docs[pos] < w_end; ++pos) {
              const uint32_t off = docs[pos] - w_begin;
              const uint32_t dl = wdl[off];
              const float sc =
                  (dl < kLutDl) ? (w * tf1[dl]) : (w * tf_norm_fast(1u, dl));
              acc[off] = acc[off] + sc;
            }
          } else {
            cur.ensure_tfs_decoded();
            const uint32_t *tfs = cur.blk_tfs_;
            for (; pos < cnt && docs[pos] < w_end; ++pos) {
              const uint32_t off = docs[pos] - w_begin;
              acc[off] = acc[off] + w * tf_norm_fast(tfs[pos], wdl[off]);
            }
          }
          if (pos < cnt) {
            cur.within_ = pos;
            cur.cur_doc_ = docs[pos];
          } else {
            cur.within_ = cnt - 1;
            cur.next();
            FTS_TRY_RES(cur.status());
          }
        }
      }
      uint32_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
      for (; i + 16 <= w_len; i += 16) {
        const float32x4_t vt = vdupq_n_f32(topk.full ? topk.threshold : 0.0f);
        const uint32x4_t any =
            vorrq_u32(vorrq_u32(vcgtq_f32(vld1q_f32(acc + i), vt),
                                vcgtq_f32(vld1q_f32(acc + i + 4), vt)),
                      vorrq_u32(vcgtq_f32(vld1q_f32(acc + i + 8), vt),
                                vcgtq_f32(vld1q_f32(acc + i + 12), vt)));
        if (vmaxvq_u32(any) == 0) {
          continue;
        }
        for (uint32_t k = 0; k < 16; ++k) {
          if (acc[i + k] > (topk.full ? topk.threshold : 0.0f)) {
            push_hit(w_begin + i + k, acc[i + k]);
          }
        }
      }
#endif
      for (; i < w_len; ++i) {
        if (acc[i] > (topk.full ? topk.threshold : 0.0f)) {
          push_hit(w_begin + i, acc[i]);
        }
      }
      for (size_t k = 0; k < n; ++k) {
        slots[k].doc = curs[slots[k].orig].doc_id();
      }
      continue;
    }

    // Find minimum and second-minimum doc across essential clauses.
    uint32_t doc = kEof;
    uint32_t second = kEof;
    size_t best_i = first_ess;
    for (size_t i = first_ess; i < n; ++i) {
      const uint32_t cd = slots[i].doc;
      if (cd < doc) {
        second = doc;
        doc = cd;
        best_i = i;
      } else if (cd < second) {
        second = cd;
      }
    }
    if (doc == kEof) {
      break;
    }
    if (topk.full && !filter && doc < second) {
      const uint32_t limit = (second == kEof) ? kEof : (second - 1);
      FTS_TRY_RES(scan_single_active(best_i, limit));
      continue;
    }
    if (topk.full && (!has_comp || doc > comp_until)) {
      if (first_ess > 0 && (!ne_valid || doc > ne_valid_until)) {
        refresh_ne(doc);
      }
      double w_ub = 0.0;
      uint32_t safe_end = first_ess > 0 ? ne_valid_until : kEof;
      for (size_t j = 0; j < first_ess; ++j) {
        w_ub += static_cast<double>(slots[j].ne_bm);
      }
      for (size_t i = first_ess; i < n; ++i) {
        if (slots[i].doc > doc) {
          safe_end = std::min(safe_end, slots[i].doc - 1);
          continue;
        }
        const auto bb = curs[slots[i].orig].block_max_at(doc);
        w_ub += static_cast<double>(bb.max_score);
        safe_end = std::min(safe_end, bb.last_doc);
      }
      if (cannot_beat(w_ub, topk.threshold)) {
        if (safe_end == kEof) {
          break;
        }
        for (size_t i = first_ess; i < n; ++i) {
          if (slots[i].doc <= safe_end) {
            auto &c = curs[slots[i].orig];
            slots[i].doc = c.advance(safe_end + 1);
            FTS_TRY_RES(c.status());
          }
        }
        continue;
      }
      comp_until = safe_end;
      has_comp = true;
    }
    if (filter && filter->is_filtered(doc)) {
      for (size_t i = first_ess; i < n; ++i) {
        if (slots[i].doc == doc) {
          auto &c = curs[slots[i].orig];
          slots[i].doc = c.next();
          FTS_TRY_RES(c.status());
        }
      }
      continue;
    }
    const uint32_t dl = mmap_doclens_
                            ? mmap_doclens_[doc]
                            : curs[slots[first_ess].orig].doc_length(doc);
    size_t nt = 0;
    double csum = 0.0;
    for (size_t i = first_ess; i < n; ++i) {
      if (slots[i].doc == doc) {
        auto &sl = slots[i];
        auto &c = curs[sl.orig];
        const float sc = sl.weight * tf_norm_fast(c.tf(), dl);
        osc[sl.orig] = sc;
        ohas[sl.orig] = 1;
        touched[nt++] = sl.orig;
        csum += static_cast<double>(sc);
        sl.doc = c.next();
        FTS_TRY_RES(c.status());
      }
    }
    FTS_TRY_RES(finish_candidate(doc, dl, csum, nt));
  }
  return topk.drain();
}

Result<std::vector<FtsResult>> FtsFieldReader::search_and_terms(
    const AndNode &node, const FtsQueryParams &params) const {
  const size_t n = node.children.size();
  if (n == 0) {
    return std::vector<FtsResult>{};
  }
  std::vector<FtsSealedPostingCursor> curs(n);
  for (size_t i = 0; i < n; ++i) {
    const auto &tn = static_cast<const TermNode &>(*node.children[i]);
    if (!std::isfinite(tn.boost) || tn.boost < 0.0f) {
      return Err(Status::InvalidArgument("Invalid term boost"));
    }
    format::TermMeta tm;
    auto found = lookup(tn.term, &tm);
    if (!found) {
      return Err(found.error());
    }
    if (!*found) {
      return std::vector<FtsResult>{};
    }
    curs[i].init(this, tm, tn.boost);
  }
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return curs[a].df() < curs[b].df(); });
  ScoreUpperBound ub;
  for (size_t idx : order) {
    ub.add(curs[idx].term_max_score());
  }
  const float max_possible = ub.value();
  const IndexFilter *filter = params.filter.get();
  FtsTopK topk(params.topk);
  auto &lead = curs[order[0]];
  Status err;
  for (uint32_t doc = lead.next(); doc != kEof;) {
    if (topk.full && max_possible <= topk.threshold) {
      break;
    }
    if (filter && filter->is_filtered(doc)) {
      doc = lead.next();
      continue;
    }
    if (!AlignConjunction(curs, order, &doc, &err)) {
      FTS_TRY_RES(err);
      continue;
    }
    float total = 0.0f;
    for (size_t i = 0; i < n; ++i) {
      total += curs[order[i]].current_score();
    }
    topk.push(doc, total);
    doc = lead.next();
  }
  FTS_TRY_RES(lead.status());
  return topk.drain();
}

Result<std::vector<FtsResult>> FtsFieldReader::search_phrase(
    const PhraseNode &node, const FtsQueryParams &params) const {
  const size_t m = node.terms.size();
  if (m == 0) {
    return std::vector<FtsResult>{};
  }
  if (!std::isfinite(node.boost) || node.boost < 0.0f) {
    return Err(Status::InvalidArgument("Invalid phrase boost"));
  }
  if (m > kMaxQueryTerms) {
    return Err(Status{StatusCode::RESOURCE_EXHAUSTED, "FTS phrase term limit"});
  }
  if (m == 1) {
    TermNode tn(node.terms[0], node.boost);
    return search_single_term(tn, params);
  }
  std::vector<format::TermMeta> uniq_meta;
  std::vector<std::string_view> uniq_terms;
  std::vector<uint32_t> uniq_count;
  std::vector<size_t> slot_to_uniq(m);
  for (size_t i = 0; i < m; ++i) {
    size_t u = 0;
    while (u < uniq_terms.size() && uniq_terms[u] != node.terms[i]) {
      ++u;
    }
    if (u == uniq_terms.size()) {
      format::TermMeta tm;
      auto res = lookup(node.terms[i], &tm);
      if (!res) {
        return Err(res.error());
      }
      if (!*res) {
        return std::vector<FtsResult>{};
      }
      uniq_terms.push_back(node.terms[i]);
      uniq_meta.push_back(tm);
      uniq_count.push_back(1);
    } else {
      ++uniq_count[u];
    }
    slot_to_uniq[i] = u;
  }
  const size_t nu = uniq_meta.size();
  std::vector<FtsSealedPostingCursor> curs(nu);
  for (size_t u = 0; u < nu; ++u) {
    curs[u].init(this, uniq_meta[u], node.boost);
  }
  std::vector<size_t> order(nu);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return curs[a].df() < curs[b].df(); });
  std::vector<size_t> score_slots(m);
  std::iota(score_slots.begin(), score_slots.end(), 0);
  std::sort(score_slots.begin(), score_slots.end(), [&](size_t a, size_t b) {
    return curs[slot_to_uniq[a]].df() < curs[slot_to_uniq[b]].df();
  });
  std::vector<std::vector<uint32_t>> pos_cache(nu);
  std::vector<uint32_t> anchor_pos, pos_doc(nu, UINT32_MAX);
  std::vector<size_t> pos_idx(nu, 0);
  const IndexFilter *filter = params.filter.get();
  FtsTopK topk(params.topk);
  auto &lead = curs[order[0]];
  Status err;
  for (uint32_t doc = lead.next(); doc != kEof;) {
    if (filter && filter->is_filtered(doc)) {
      doc = lead.next();
      continue;
    }
    if (!AlignConjunction(curs, order, &doc, &err)) {
      FTS_TRY_RES(err);
      continue;
    }
    float total = 0.0f;
    for (size_t s = 0; s < m; ++s) {
      total += curs[slot_to_uniq[score_slots[s]]].current_score();
    }
    if (total <= 0.0f || (topk.full && total <= topk.threshold)) {
      doc = lead.next();
      continue;
    }
    const size_t u0 = slot_to_uniq[0];
    if (!curs[u0].decode_positions(&anchor_pos)) {
      return Err(curs[u0].status());
    }
    std::fill(pos_doc.begin(), pos_doc.end(), UINT32_MAX);
    std::fill(pos_idx.begin(), pos_idx.end(), 0);
    pos_cache[u0] = anchor_pos;
    pos_doc[u0] = doc;
    bool matched = false;
    for (uint32_t p0 : anchor_pos) {
      if (p0 > UINT32_MAX - (m - 1)) {
        break;
      }
      bool ok = true;
      for (size_t k = 1; k < m; ++k) {
        const size_t uk = slot_to_uniq[k];
        if (uniq_count[uk] > 1) {
          pos_idx[uk] = 0;
        }
        uint32_t got = 0;
        const uint32_t want = p0 + static_cast<uint32_t>(k);
        if (!curs[uk].seek_position_ge(want, &got, &pos_cache[uk], &pos_doc[uk],
                                       &pos_idx[uk]) ||
            got != want) {
          FTS_TRY_RES(curs[uk].status());
          ok = false;
          break;
        }
      }
      if (ok) {
        matched = true;
        break;
      }
    }
    if (matched) {
      topk.push(doc, total);
    }
    doc = lead.next();
  }
  FTS_TRY_RES(lead.status());
  return topk.drain();
}

Status FtsFieldReader::verify() const {
  std::vector<uint32_t> accum_tf(row_count_, 0);
  FtsSectionView pv = presence_view_.cursor_copy();
  FtsSectionView lv = doclen_view_.cursor_copy();
  uint64_t present = 0;
  uint64_t tokens = 0;
  for (uint32_t r = 0; r < row_count_; ++r) {
    const bool p = is_present(r, &pv);
    const uint32_t l = doc_length(r, &lv);
    if (!p && l != 0) {
      return Corrupt("Absent FTS row has non-zero doclen");
    }
    if (p) {
      ++present;
      tokens += l;
    }
  }
  if (present != meta_.present_count || tokens != meta_.total_tokens) {
    return Corrupt("FTS document counts mismatch metadata");
  }
  FtsFieldScan scan(this);
  std::string_view term;
  format::TermMeta tm;
  std::string prev;
  bool has_prev = false;
  uint64_t terms_seen = 0;
  std::vector<uint32_t> pos;
  while (scan.next(&term, &tm)) {
    if (has_prev && format::CompareTerms(prev, term) >= 0) {
      return Corrupt("Unsorted FTS dictionary term");
    }
    prev.assign(term.data(), term.size());
    has_prev = true;
    ++terms_seen;
    FtsSealedPostingCursor cur;
    cur.init(this, tm, 1.0f);
    uint32_t df = 0;
    uint32_t last_doc = 0;
    uint64_t ttf = 0;
    for (uint32_t d = cur.next(); d != kEof; d = cur.next()) {
      const uint32_t tf = cur.tf();
      const uint32_t dl = doc_length(d, &lv);
      if (d >= row_count_ || (df > 0 && d <= last_doc) || !is_present(d, &pv) ||
          tf == 0 || accum_tf[d] > dl || tf > dl - accum_tf[d] ||
          !cur.decode_positions(&pos) || pos.size() != tf) {
        return Corrupt("Invalid FTS posting or positions");
      }
      for (size_t i = 1; i < pos.size(); ++i) {
        if (pos[i] < pos[i - 1]) {
          return Corrupt("Unsorted FTS positions in segment");
        }
      }
      const float sc = cur.current_score();
      if (params_match_ &&
          (sc > cur.term_max_score() || sc > cur.block_max_at(d).max_score)) {
        return Corrupt("FTS max_score underestimated");
      }
      accum_tf[d] += tf;
      last_doc = d;
      ++df;
      ttf += tf;
    }
    FTS_TRY(cur.status());
    if (df != tm.df || ttf != tm.total_tf) {
      return Corrupt("FTS term df/tf mismatch");
    }
  }
  FTS_TRY(scan.status());
  if (terms_seen != meta_.term_count) {
    return Corrupt("FTS term_count mismatch");
  }
  for (uint32_t r = 0; r < row_count_; ++r) {
    if (is_present(r, &pv) && accum_tf[r] != doc_length(r, &lv)) {
      return Corrupt("FTS row TF total does not equal doclen");
    }
  }
  return Status::OK();
}

}  // namespace zvec::fts
