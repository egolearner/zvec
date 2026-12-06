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
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "tokenizer/tokenizer_factory.h"
#include "fts_container.h"
#include "fts_format.h"
#include "fts_reader.h"
#include "fts_segment_file.h"

namespace zvec::fts {

class FtsRun;
class FtsActiveBuffer;

std::string MakeFtsAnalysisIdentity(const FieldSchema &field);

struct FtsWritingSchema {
  using Ptr = std::shared_ptr<const FtsWritingSchema>;
  struct FieldInfo {
    std::string name, analysis_identity;
    PreparedTokenizerPipeline pipeline;
  };
  static Result<Ptr> Open(const FieldSchemaPtrList &fields);
  std::vector<FieldInfo> fields;
};

class PreparedFtsDocument {
 public:
  struct TermPosting {
    uint32_t text_off{0}, text_len{0}, pos_off{0}, tf{0};
    uint64_t hash{0};
  };
  struct FieldData {
    bool present{false};
    uint32_t token_count{0};
    std::string text_arena;
    std::vector<TermPosting> terms;
    std::vector<uint32_t> positions;
  };
  PreparedFtsDocument() = default;
  PreparedFtsDocument(const PreparedFtsDocument &) = delete;
  PreparedFtsDocument &operator=(const PreparedFtsDocument &) = delete;

 private:
  friend class FtsActiveBuffer;
  friend class FtsWritingIndex;
  std::vector<FieldData> fields_;
  std::shared_ptr<FtsRun> spilled_run_;
  bool applied_{false};
};

class FtsActiveBuffer : public std::enable_shared_from_this<FtsActiveBuffer> {
 public:
  using Ptr = std::shared_ptr<FtsActiveBuffer>;
  using FieldValues = std::vector<std::optional<std::string_view>>;

  static Result<Ptr> Create(FtsWritingSchema::Ptr schema, size_t active_bytes);
  static Result<Ptr> Create(const FieldSchemaPtrList &fields,
                            size_t active_bytes);
  ~FtsActiveBuffer();

  Result<std::unique_ptr<PreparedFtsDocument>> prepare(
      const FieldValues &values,
      std::unique_ptr<PreparedFtsDocument> reuse = {}) const;
  bool apply(PreparedFtsDocument &doc);
  void freeze();
  bool frozen() const {
    return frozen_;
  }
  uint32_t rows() const {
    return rows_;
  }
  size_t memory_used() const;
  size_t memory_limit() const {
    return active_bytes_;
  }
  size_t field_count() const;
  FtsDocumentLength document(uint32_t field_idx, uint32_t row) const;
  uint64_t present_count(uint32_t field_idx) const;
  uint64_t total_tokens(uint32_t field_idx) const;
  const std::string &field_name(uint32_t field_idx) const;
  const std::string &field_analysis_identity(uint32_t field_idx) const;

  Result<format::FieldMetadata> write_field(
      uint32_t field_idx, format::FieldMetadata metadata,
      FtsContainerWriter *container, uint32_t ordinal,
      const std::shared_ptr<FtsTempDir> &tmp = {},
      BM25Params params = {}) const;
  Result<FtsSegmentReader::Ptr> reader(uint32_t field_idx,
                                       BM25Params params = {}) const;

  struct FrozenTermIter {
    virtual ~FrozenTermIter() = default;
    virtual bool next(std::string_view *term_out) = 0;
    virtual Status emit_postings(
        const std::function<Status(uint32_t, uint32_t, const uint32_t *)>
            &cb) = 0;
    virtual Status emit_to_writer(FtsFieldWriter *writer,
                                  uint32_t doc_offset) = 0;
  };
  std::unique_ptr<FrozenTermIter> open_frozen_iter(uint32_t field_idx) const;

 private:
  struct Impl;
  FtsActiveBuffer(std::unique_ptr<Impl> impl, size_t active_bytes);
  std::unique_ptr<Impl> impl_;
  size_t active_bytes_{0};
  uint32_t rows_{0};
  bool frozen_{false};
};

Result<format::Metadata> WriteSpilledSingleDocument(
    const FtsWritingSchema &schema, const FtsActiveBuffer::FieldValues &values,
    const std::string &dest_path, const std::shared_ptr<FtsTempDir> &tmp,
    uint64_t segment_id, uint32_t block_id, uint32_t parent_begin,
    uint64_t generation, const format::Identity &writer_id, size_t chunk_bytes,
    format::Digest *out_digest);

}  // namespace zvec::fts
