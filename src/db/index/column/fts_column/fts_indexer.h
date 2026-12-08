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

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
#include <roaring.hh>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "db/common/durable_file.h"
#include "db/common/rocksdb_context.h"
#include "db/index/common/meta.h"
#include "fts_column_indexer.h"
#include "fts_container.h"
#include "fts_file_lifetime.h"
#include "fts_merge.h"
#include "fts_writing_index.h"

namespace zvec {

class Doc;

// Manages the per-segment FTS RocksDB instance and all FtsColumnIndexers.
// Analogous to InvertedIndexer for scalar invert indexes.
class FtsIndexer {
 public:
  using Ptr = std::shared_ptr<FtsIndexer>;

  FtsIndexer(const std::string &working_dir) : working_dir_(working_dir) {}

  ~FtsIndexer();

  // Create a new fts.rocksdb or open an existing one. Returns nullptr on
  // failure.
  static Ptr CreateAndOpen(
      const std::string &working_dir, const FieldSchemaPtrList &fts_fields,
      bool create, bool read_only = false,
      const fts::FtsRetirementQueue::Pointer &retirement = {});

  struct CustomTarget {
    std::string segment_path;
    SegmentID segment_id{0};
    BlockMeta block;
    bool enable_mmap{false};
  };

  static Result<Ptr> OpenCustom(
      const CustomTarget &target, const FieldSchemaPtrList &fields,
      const fts::FtsRetirementQueue::Pointer &retirement = {});

  static Result<Ptr> AdoptCustom(const CustomTarget &target,
                                 const FieldSchemaPtrList &fields,
                                 fts::FtsSealResult sealed);

  using FieldBuilder = std::function<Result<fts::format::FieldMetadata>(
      fts::format::FieldMetadata, fts::FtsContainerWriter *, uint32_t)>;
  static Result<Ptr> PrepareGeneration(
      const CustomTarget &target, const FieldSchemaPtrList &fields,
      const fts::FtsRetirementQueue::Pointer &retirement,
      const FieldBuilder &build, bool verify_output = false,
      const DurableFile::Hook &hook = {});

  using OpenMergeSource = std::function<Result<fts::FtsFieldSource::Ptr>(
      size_t segment, const FieldSchema::Ptr &field)>;
  static Result<Ptr> PrepareMerged(
      const CustomTarget &target, const FieldSchemaPtrList &fields,
      size_t segment_count, const OpenMergeSource &open_source,
      const roaring::Roaring &deletions, fts::FtsMergePolicy policy,
      const fts::FtsRetirementQueue::Pointer &retirement,
      bool verify_output = false, const DurableFile::Hook &hook = {});

  // Convert this legacy RocksDB FtsIndexer (mutable or sealed) into a custom
  // .zfts generation without mutating source CFs.
  Result<Ptr> prepare_custom(
      const CustomTarget &target, const FieldSchemaPtrList &fields,
      const fts::FtsRetirementQueue::Pointer &retirement,
      const std::function<fts::FtsPresenceSource(const std::string &)>
          &presence_factory = {},
      bool verify_output = false, const DurableFile::Hook &hook = {}) const;

  Result<fts::FtsFieldSource::Ptr> open_source(
      const FieldSchema &field, uint32_t rows,
      const fts::FtsPresenceSource &presence = {}) const;

  bool is_custom() const {
    return custom_block_.has_value();
  }
  const std::optional<BlockMeta> &custom_block() const {
    return custom_block_;
  }
  const fts::FtsContainerReader::Pointer &container() const {
    return container_;
  }
  void preserve_files() {
    if (file_owner_) {
      file_owner_->preserve();
    }
  }
  void retire_files() {
    if (file_owner_) {
      file_owner_->retire();
    }
  }

  // Get FtsColumnIndexer by field name.
  fts::FtsColumnIndexerPtr get(const std::string &field_name) const;

  // Flush all indexers and the underlying RocksDB.
  Status flush();

  // Close all indexers and the underlying RocksDB.
  Status close();

  // Create a RocksDB checkpoint (hard-link snapshot) to snapshot_path.
  Status create_snapshot(const std::string &snapshot_path);

  // Add a new FTS field's CFs and open its FtsColumnIndexer.
  Status create_field_indexer(const FieldSchema &field);

  // Remove a field's CFs and stat keys from the RocksDB.
  Status remove_field_indexer(const std::string &field_name);

  // Resolve the pipelines this document needs before its write becomes durable.
  Status prepare_write(const Doc &doc) const;

  // Insert a document's text into a specific field's indexer.
  Status insert(const std::string &field_name, uint32_t seg_doc_id,
                const std::string &text);

  // Seal a single field: flush + convert_postings_to_bitpacked + drop side CFs.
  Status seal(const std::string &field_name);

  // Seal all fields (used by dump path).
  Status seal_all();

  const std::string &working_dir() const {
    return working_dir_;
  }

  bool empty() const {
    return indexers_.empty();
  }

  bool has_field(const std::string &field_name) const {
    return indexers_.find(field_name) != indexers_.end();
  }

 private:
  friend class FtsSealRetryTest;

  Status open(const FieldSchemaPtrList &fts_fields, bool create,
              bool read_only);

  std::string working_dir_;
  fts::FtsFileOwner::Pointer file_owner_;
  fts::FtsContainerReader::Pointer container_;
  std::optional<BlockMeta> custom_block_;
  std::shared_ptr<RocksdbContext> fts_ctx_;
  std::unordered_map<std::string, fts::FtsColumnIndexerPtr> indexers_;
};

}  // namespace zvec
