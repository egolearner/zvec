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
#include <future>
#include <memory>
#include <shared_mutex>
#include <string>
#include <vector>
#include <zvec/db/schema.h>
#include <zvec/db/status.h>
#include "db/common/durable_file.h"
#include "db/index/common/meta.h"
#include "fts_active_buffer.h"
#include "fts_container.h"
#include "fts_file_lifetime.h"
#include "fts_format.h"
#include "fts_reader.h"
#include "fts_segment_file.h"

namespace zvec::fts {

constexpr size_t kMaxWritingRuns = FtsWritingDescriptor::kMaxRuns;

class FtsRun {
 public:
  using Ptr = std::shared_ptr<FtsRun>;
  static Result<Ptr> Open(const std::string &segment_dir, bool mmap,
                          uint64_t segment_id, uint32_t block_id,
                          const FtsRunDescriptor &desc,
                          const FtsRetirementQueue::Pointer &retirement);
  static Result<Ptr> Adopt(std::string path,
                           FtsContainerReader::Pointer container,
                           FtsRunDescriptor desc, FtsFileOwner::Pointer owner,
                           bool synced);
  const FtsRunDescriptor &descriptor() const {
    return desc_;
  }
  const std::string &path() const {
    return path_;
  }
  uint32_t begin() const {
    return desc_.parent_begin;
  }
  uint32_t rows() const {
    return desc_.rows;
  }
  bool synced() const {
    return synced_.load(std::memory_order_acquire);
  }
  void mark_synced() {
    synced_.store(true, std::memory_order_release);
  }
  const FtsFileOwner::Pointer &owner() const {
    return owner_;
  }
  const FtsContainerReader::Pointer &container() const {
    return container_;
  }
  const FtsFieldReader::Pointer &field(size_t i) const {
    return fields_[i];
  }
  size_t field_count() const {
    return fields_.size();
  }

 private:
  FtsRun() = default;
  std::string path_;
  FtsRunDescriptor desc_;
  FtsFileOwner::Pointer owner_;
  FtsContainerReader::Pointer container_;
  std::vector<FtsFieldReader::Pointer> fields_;
  std::atomic<bool> synced_{false};
};

Result<FtsSegmentReader::Ptr> OpenWritingFtsReader(
    std::vector<FtsSegmentReader::Ptr> inputs, std::vector<uint32_t> row_counts,
    BM25Params params = {});

struct FtsWritingOptions {
  size_t active_bytes{64u << 20};
  size_t soft_runs{8};
  size_t hard_runs{kMaxWritingRuns};
  uint64_t max_uncheckpointed_bytes{UINT64_C(4) << 30};
  uint64_t max_retired_bytes{UINT64_C(4) << 30};
  size_t spill_chunk_bytes{16u << 20};
};

struct FtsSealResult {
  std::string path;
  FtsBaseDescriptor descriptor;
  FtsContainerReader::Pointer container;
  FtsFileOwner::Pointer owner;
  std::vector<FtsFieldReader::Pointer> fields;
};

Result<FtsSealResult> PublishSealedFtsContainer(
    const std::string &staged, const std::string &directory, uint32_t block_id,
    uint64_t generation, bool mmap, const format::Metadata &meta,
    const format::Digest &digest, const FtsRetirementQueue::Pointer &retirement,
    bool verify_output, const DurableFile::Hook &hook);

class FtsWritingIndex {
 public:
  using Ptr = std::unique_ptr<FtsWritingIndex>;
  using Fields = FtsActiveBuffer::FieldValues;

  static Result<Ptr> Open(std::string directory, uint32_t segment_id,
                          uint32_t block_id, bool mmap,
                          const CollectionSchema &schema,
                          FtsRetirementQueue::Pointer retirement,
                          FtsWritingOptions options = {},
                          const FtsWritingDescriptor *checkpoint = nullptr);
  ~FtsWritingIndex();

  Result<std::unique_ptr<PreparedFtsDocument>> prepare(const Fields &values);
  void cancel(std::unique_ptr<PreparedFtsDocument> doc);
  Status apply(PreparedFtsDocument &doc);
  Result<FtsSegmentReader::Ptr> field_reader(const std::string &field) const;
  Status flush();
  Result<FtsWritingDescriptor> checkpoint(uint64_t wal_epoch);
  void preserve_checkpoint();
  void publish_checkpoint();
  void retire_checkpoint();
  Result<FtsSealResult> seal(uint32_t target_block_id, uint64_t generation,
                             bool verify_output = false,
                             const DurableFile::Hook &hook = {});
  Result<format::FieldMetadata> finish_single_field(
      format::FieldMetadata identity, FtsContainerWriter *writer,
      uint32_t ordinal);

  uint32_t rows() const;
  uint32_t block_id() const {
    return block_id_;
  }
  const format::Identity &writer_id() const {
    return writer_id_;
  }
  const format::Digest &schema_identity() const {
    return schema_id_;
  }
  bool needs_checkpoint(uint64_t wal_bytes) const;
  size_t flush_count() const {
    return flush_count_;
  }
  size_t merge_count() const {
    return merge_count_;
  }
  uint64_t run_file_bytes() const;
  size_t run_count() const;

 private:
  FtsWritingIndex() = default;
  uint64_t next_generation() {
    return next_gen_.fetch_add(1, std::memory_order_relaxed);
  }
  Status freeze_and_start_flush();
  Status publish_flush();
  Status maybe_schedule_merge();
  Status publish_merge();
  Status drain_for_new_run();
  Result<FtsRun::Ptr> install_run(const std::string &staged,
                                  const format::Metadata &meta,
                                  const format::Digest &digest, uint64_t fsize,
                                  uint32_t parent_begin, uint32_t rows) const;
  Result<FtsRun::Ptr> write_run(
      uint32_t parent_begin, uint32_t rows, uint64_t generation,
      const std::function<Result<format::FieldMetadata>(
          uint32_t, FtsContainerWriter *, const std::shared_ptr<FtsTempDir> &)>
          &write_field_fn) const;
  Result<format::FieldMetadata> merge_live_field(
      uint32_t fi, bool has_active, format::FieldMetadata fm,
      FtsContainerWriter *cw, uint32_t ordinal,
      const std::shared_ptr<FtsTempDir> &tmp) const;

  mutable std::shared_mutex roots_mtx_;
  std::string directory_;
  uint32_t segment_id_{0}, block_id_{0}, active_begin_{0};
  bool mmap_{false};
  FieldSchemaPtrList fields_;
  FtsWritingSchema::Ptr schema_;
  FtsWritingOptions options_;
  FtsRetirementQueue::Pointer retirement_;
  format::Identity writer_id_{};
  format::Digest schema_id_{};
  std::atomic<uint64_t> next_gen_{1};
  FtsActiveBuffer::Ptr active_, frozen_;
  std::vector<FtsRun::Ptr> runs_, committed_, pending_ckpt_;
  size_t merge_first_{0}, merge_size_{0}, flush_count_{0}, merge_count_{0};
  std::unique_ptr<PreparedFtsDocument> reusable_doc_;
  std::future<Result<FtsRun::Ptr>> flush_job_, merge_job_;
};

}  // namespace zvec::fts
