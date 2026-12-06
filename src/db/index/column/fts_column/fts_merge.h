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
#include <roaring.hh>
#include <zvec/db/status.h>
#include "db/common/rocksdb_context.h"
#include "bm25_scorer.h"
#include "fts_active_buffer.h"
#include "fts_container.h"
#include "fts_format.h"
#include "fts_segment_file.h"
#include "fts_types.h"

namespace zvec::fts {

enum class FtsMergePolicy {
  kCompact,       // Multi-segment compaction: scoring_doc_count = alive rows.
  kRewrite,       // Single-segment rewrite/seal: preserves scoring_doc_count.
  kCoalesceRuns,  // Adjacent writing-run merge: sums non-NULL present counts.
};

struct FtsSourceStats {
  uint32_t rows{0};
  uint64_t present_count{0}, scoring_doc_count{0}, total_tokens{0};
};

using FtsPostingCallback =
    std::function<Status(uint32_t doc, uint32_t tf, const uint32_t *positions)>;

class FtsFieldSource {
 public:
  using Ptr = std::shared_ptr<FtsFieldSource>;
  virtual ~FtsFieldSource() = default;
  virtual const FtsSourceStats &stats() const = 0;
  virtual const format::FieldMetadata &metadata() const = 0;
  virtual Result<FtsDocumentLength> document(uint32_t row) = 0;
  virtual bool try_copy_all_present_lengths(uint32_t * /*dst*/) {
    return false;
  }
  virtual Result<bool> next_term(std::string_view *term_out) = 0;
  virtual Status emit_postings(const FtsPostingCallback &cb) = 0;
  virtual Status emit_to_writer(FtsFieldWriter *writer, uint32_t doc_offset) {
    return emit_postings([&](uint32_t d, uint32_t tf, const uint32_t *p) {
      return writer->add_posting(doc_offset + d, tf, p);
    });
  }
  virtual Result<bool> try_emit_raw_blocks(FtsFieldWriter * /*writer*/,
                                           uint32_t /*doc_offset*/) {
    return false;
  }
};

using FtsPresenceSource = std::function<Result<std::optional<bool>>()>;

Result<FtsFieldSource::Ptr> OpenCustomFtsFieldSource(
    FtsFieldReader::Pointer field);
Result<FtsFieldSource::Ptr> OpenActiveFtsFieldSource(
    FtsActiveBuffer::Ptr buffer, uint32_t field_idx);
Result<FtsFieldSource::Ptr> OpenLegacyFtsFieldSource(
    std::shared_ptr<RocksdbContext> ctx, const std::string &field_name,
    const std::string &analysis_identity, uint32_t rows,
    const FtsPresenceSource &presence = {},
    const rocksdb::Snapshot *snapshot = nullptr);

Result<format::FieldMetadata> MergeFtsField(
    const std::vector<FtsFieldSource::Ptr> &inputs,
    const roaring::Roaring &deletions, FtsMergePolicy policy,
    format::FieldMetadata metadata, FtsContainerWriter *container,
    uint32_t field_ordinal, const std::shared_ptr<FtsTempDir> &tmp = {},
    BM25Params params = {});

}  // namespace zvec::fts
