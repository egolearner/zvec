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
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <zvec/db/status.h>
#include "bm25_scorer.h"
#include "fts_container.h"
#include "fts_format.h"
#include "fts_query_ast.h"
#include "fts_types.h"

namespace zvec::fts {

// Single-pass streaming writer for one field inside an FtsContainerWriter.
class FtsFieldWriter {
 public:
  static Result<std::unique_ptr<FtsFieldWriter>> Create(
      uint32_t row_count, format::FieldMetadata metadata, BM25Params params,
      std::shared_ptr<FtsTempDir> tmp = {},
      size_t section_mem_limit = FtsSectionBuffer::kDefaultMemLimit);

  Status set_documents(std::vector<uint32_t> lengths,
                       std::vector<uint8_t> presence_bits,
                       uint64_t present_count, uint64_t total_tokens);

  Status begin_term(std::string_view term);
  Status add_posting(uint32_t doc, uint32_t tf, const uint32_t *positions);
  Status add_raw_block(const uint32_t *docs, const uint32_t *tfs,
                       uint32_t count, const uint8_t *raw_pos,
                       size_t raw_pos_len);
  Status end_term();

  Result<format::FieldMetadata> finish(FtsContainerWriter *container,
                                       uint32_t field_ordinal);

  uint64_t spilled_bytes() const {
    return postings_.spilled_written_bytes() + skips_.spilled_written_bytes() +
           positions_.spilled_written_bytes() + terms_.spilled_written_bytes() +
           term_index_.spilled_written_bytes();
  }

 private:
  FtsFieldWriter(uint32_t rows, format::FieldMetadata metadata,
                 BM25Params params, std::shared_ptr<FtsTempDir> tmp,
                 size_t section_mem_limit);
  Status emit_block(const uint32_t *docs, const uint32_t *tfs, uint32_t count,
                    const uint8_t *raw_pos, size_t raw_pos_len,
                    bool update_totals);
  Status flush_posting_block();
  Status flush_dict_block();
  void encode_doc_positions(const uint32_t *positions, uint32_t tf,
                            std::vector<uint8_t> *out);
  void encode_block_positions(std::vector<uint8_t> *out);

  uint32_t rows_{0};
  format::FieldMetadata meta_;
  BM25Params params_;
  BM25Scorer scorer_;
  float avg_dl_{1.0f};
  std::vector<uint32_t> doc_lengths_;
  std::vector<uint8_t> presence_;
  bool all_present_{true};
  uint32_t next_row_{0};
  uint64_t present_count_{0};
  uint64_t total_tokens_{0};
  bool docs_finished_{false};

  FtsSectionBuffer postings_, skips_, positions_, terms_, term_index_;

  bool in_term_{false};
  bool has_prev_term_{false};
  bool finished_{false};
  std::string cur_term_, prev_term_;
  uint64_t term_df_{0}, term_total_tf_{0}, term_pos_end_{0};
  uint32_t term_max_tf_{0}, term_min_dl_{UINT32_MAX}, last_doc_{0};
  float term_max_norm_{0.0f};
  alignas(64) uint32_t blk_docs_[format::kBlockDocs]{};
  alignas(64) uint32_t blk_tfs_[format::kBlockDocs]{};
  uint32_t blk_count_{0};
  std::vector<uint32_t> blk_pos_vals_, blk_pos_starts_;
  std::vector<format::SkipEntry> term_skips_;
  std::vector<float> term_skip_norms_;
  uint64_t single_post_off_{0}, single_pos_off_{0}, single_pos_len_{0};
  uint32_t single_post_len_{0};

  std::vector<uint8_t> dict_entries_, enc_buf_, pos_buf_, dict_blk_buf_;
  std::vector<uint8_t> streams_buf_;
  std::vector<uint32_t> dict_restarts_;
  std::string dict_first_term_, dict_prev_term_;
  uint32_t dict_count_{0};
};

class FtsFieldReader;

// Value-type posting cursor over one term in FtsFieldReader.
class FtsSealedPostingCursor {
 public:
  static constexpr uint32_t kEof = UINT32_MAX;
  struct BlockBound {
    float max_score{0.0f};
    uint32_t last_doc{kEof};
    uint32_t max_tf{0};
  };

  FtsSealedPostingCursor() = default;
  void init(const FtsFieldReader *reader, const format::TermMeta &meta,
            float boost = 1.0f, const BM25Scorer *override_scorer = nullptr,
            uint64_t override_df = 0);

  uint32_t next();
  uint32_t advance(uint32_t target);
  uint32_t doc_id() const {
    return cur_doc_;
  }
  uint32_t tf() const {
    if (tfs_all_one_) {
      return 1u;
    }
    if (!tfs_decoded_) {
      ensure_tfs_decoded();
    }
    return blk_tfs_[within_];
  }
  uint32_t df() const {
    return meta_.df;
  }
  float term_max_score() const {
    return term_max_;
  }
  float weight() const {
    return weight_;
  }
  uint32_t num_blocks() const {
    return num_blocks_;
  }
  const Status &status() const {
    return status_;
  }
  uint32_t doc_length(uint32_t doc);
  float current_score();
  BlockBound block_max_at(uint32_t target);
  bool decode_positions(std::vector<uint32_t> *out);
  bool seek_position_ge(uint32_t target, uint32_t *found,
                        std::vector<uint32_t> *cache, uint32_t *cache_doc,
                        size_t *cache_idx);
  bool read_block(uint32_t blk_idx, uint32_t *docs_out, uint32_t *tfs_out,
                  uint32_t *count_out, const uint8_t **raw_pos_out,
                  size_t *raw_pos_len_out, std::vector<uint8_t> *pos_scratch);

 private:
  friend class FtsFieldReader;
  bool read_skip(uint32_t idx, format::SkipEntry *out);
  bool find_skip_ge(uint32_t lo, uint32_t target, uint32_t *idx_out,
                    format::SkipEntry *sk_out, bool *found_out);
  uint64_t skip_pos_end(uint32_t idx);
  bool load_block(uint32_t idx);
  void ensure_tfs_decoded() const;
  float compute_skip_bound(const format::SkipEntry &s) const;
  bool set_corrupt();
  uint32_t set_eof();

  const FtsFieldReader *reader_{nullptr};
  format::TermMeta meta_{};
  const BM25Scorer *override_scorer_{nullptr};
  uint64_t override_df_{0};
  float boost_{1.0f}, weight_{0.0f}, term_max_{0.0f}, avg_dl_{1.0f};
  BM25Params params_{};
  bool use_persisted_bounds_{true};
  FtsSectionView postings_view_, skips_view_, positions_view_, doclen_view_;
  const uint32_t *mmap_doclens_{nullptr};
  const uint8_t *mmap_skips_{nullptr};
  uint32_t row_count_{0};

  alignas(64) uint32_t blk_docs_[format::kBlockDocs]{};
  alignas(64) mutable uint32_t blk_tfs_[format::kBlockDocs]{};
  const uint8_t *tf_data_{nullptr};
  uint8_t tf_bits_{0};
  bool tfs_all_one_{false};
  mutable bool tfs_decoded_{true};
  uint32_t num_blocks_{0}, cur_blk_{UINT32_MAX}, blk_count_{0}, within_{0};
  uint32_t cur_doc_{kEof};
  bool started_{false}, eof_{false};

  uint32_t bm_skip_idx_{0}, bm_start_{0}, bm_last_{0}, bm_max_tf_{0};
  float bm_max_{0.0f};
  bool bm_valid_{false};
  std::vector<uint8_t> post_scratch_, skip_scratch_, pos_scratch_, len_scratch_;
  Status status_;
};

// Sequential term scanner over a field's dictionary (used by k-way merge).
class FtsFieldScan {
 public:
  explicit FtsFieldScan(const FtsFieldReader *reader);
  bool next(std::string_view *term_out, format::TermMeta *meta_out);
  const Status &status() const {
    return status_;
  }

 private:
  bool load_dict_block(uint64_t idx);

  const FtsFieldReader *reader_{nullptr};
  FtsSectionView terms_view_, index_view_;
  std::vector<uint8_t> blk_scratch_, idx_scratch_;
  const uint8_t *cur_p_{nullptr}, *cur_end_{nullptr};
  uint64_t next_block_{0};
  uint32_t remaining_in_block_{0};
  std::string cur_term_;
  Status status_;
};

// Immutable single-field reader backed by FtsContainerReader.
class FtsFieldReader : public std::enable_shared_from_this<FtsFieldReader> {
 public:
  using Pointer = std::shared_ptr<FtsFieldReader>;

  static Result<Pointer> Open(FtsContainerReader::Pointer container,
                              uint32_t field_ordinal, BM25Params params = {});

  const format::FieldMetadata &metadata() const {
    return meta_;
  }
  const FtsContainerReader::Pointer &container() const {
    return container_;
  }
  uint32_t row_count() const {
    return row_count_;
  }
  const BM25ScorerPtr &scorer() const {
    return scorer_;
  }
  float avg_doc_len() const {
    return avg_dl_;
  }
  bool params_match_persisted() const {
    return params_match_;
  }
  bool may_contain_term(std::string_view term) const;
  Result<bool> lookup(std::string_view term, format::TermMeta *out) const;
  Result<FtsDocumentLength> document(uint32_t row) const;
  bool copy_doc_lengths(uint32_t *dst) const {
    return doclen_view_.copy_to(0, uint64_t{row_count_} * sizeof(uint32_t),
                                reinterpret_cast<uint8_t *>(dst));
  }
  bool is_present(uint32_t row, FtsSectionView *pres_view) const;
  uint32_t doc_length(uint32_t row, FtsSectionView *len_view) const;
  Result<std::optional<std::vector<FtsResult>>> search_fast(
      const FtsAstNode &ast, const FtsQueryParams &params) const;
  Status collect_single_term(const format::TermMeta &meta,
                             const BM25Scorer *override_scorer,
                             uint64_t override_df, float boost,
                             uint32_t base_doc, const IndexFilter *filter,
                             FtsTopK *topk) const;
  Status verify() const;

 private:
  friend class FtsSealedPostingCursor;
  friend class FtsFieldScan;
  FtsFieldReader() = default;

  static constexpr uint32_t kLutTf = 8;
  static constexpr uint32_t kLutDl = 256;

  float tf_norm_fast(uint32_t tf, uint32_t dl) const {
    if (tf < kLutTf && dl < kLutDl) {
      return tf_norm_lut_[tf][dl];
    }
    const auto p = scorer_->params();
    if (dl < kLutDl) {
      const float tff = static_cast<float>(tf);
      return tff * (p.k1 + 1.0f) / (tff + dl_norm_lut_[dl]);
    }
    return BM25Scorer::tf_norm(tf, dl, p, avg_dl_);
  }

  bool read_fence(uint64_t idx, FtsSectionView *idx_view,
                  format::FenceEntry *out, std::vector<uint8_t> *scratch) const;
  Result<int> compare_block_first_term(const format::FenceEntry &fence,
                                       std::string_view target,
                                       FtsSectionView *terms_view,
                                       std::vector<uint8_t> *scratch) const;
  Result<bool> search_dict_block(const uint8_t *blk, size_t len,
                                 std::string_view target,
                                 format::TermMeta *out) const;
  Result<std::vector<FtsResult>> search_single_term(
      const TermNode &node, const FtsQueryParams &params) const;
  Result<std::vector<FtsResult>> search_or_maxscore(
      const OrNode &node, const FtsQueryParams &params) const;
  Result<std::vector<FtsResult>> search_and_terms(
      const AndNode &node, const FtsQueryParams &params) const;
  Result<std::vector<FtsResult>> search_phrase(
      const PhraseNode &node, const FtsQueryParams &params) const;

  FtsContainerReader::Pointer container_;
  format::FieldMetadata meta_;
  uint32_t row_count_{0};
  BM25ScorerPtr scorer_;
  float avg_dl_{1.0f};
  bool params_match_{true};
  FtsSectionView doclen_view_, presence_view_, terms_view_, term_index_view_;
  FtsSectionView postings_view_, skips_view_, positions_view_;
  const uint32_t *mmap_doclens_{nullptr};
  const uint8_t *mmap_presence_{nullptr};
  alignas(64) float tf_norm_lut_[kLutTf][kLutDl]{};
  alignas(64) float dl_norm_lut_[kLutDl]{};
  std::vector<format::FenceEntry> fences_;
  uint64_t fence_stride_{1};
};

bool DecodeBlockDocPositions(const uint8_t *data, size_t len,
                             const uint32_t *tfs, uint32_t count,
                             uint32_t within, std::vector<uint32_t> *out);
bool DecodeBlockAllPositions(const uint8_t *data, size_t len,
                             const uint32_t *tfs, uint32_t count,
                             std::vector<uint32_t> *vals_out,
                             uint32_t *starts_out);

}  // namespace zvec::fts
