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

#include <cstdio>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <zvec/core/framework/index_dumper.h>
#include <zvec/core/framework/index_storage.h>
#include <zvec/db/status.h>
#include "fts_file_lifetime.h"
#include "fts_format.h"

namespace zvec::fts {

class FtsContainerWriter;

class FtsTempDir {
 public:
  static Result<std::shared_ptr<FtsTempDir>> Create(const std::string &parent);
  ~FtsTempDir();
  FtsTempDir(const FtsTempDir &) = delete;
  FtsTempDir &operator=(const FtsTempDir &) = delete;

  const std::string &path() const {
    return path_;
  }
  std::string next_file(std::string_view suffix = "");

 private:
  explicit FtsTempDir(std::string path) : path_(std::move(path)) {}
  std::string path_;
  uint64_t next_id_{0};
};

// In-RAM section staging up to `memory_limit`, spilling to a temp file beyond.
class FtsSectionBuffer {
 public:
  static constexpr size_t kDefaultMemLimit = 16u << 20;

  explicit FtsSectionBuffer(std::shared_ptr<FtsTempDir> tmp = {},
                            size_t memory_limit = kDefaultMemLimit)
      : tmp_(std::move(tmp)), memory_limit_(memory_limit) {}
  ~FtsSectionBuffer();
  FtsSectionBuffer(const FtsSectionBuffer &) = delete;
  FtsSectionBuffer &operator=(const FtsSectionBuffer &) = delete;

  uint64_t size() const {
    return size_;
  }
  uint64_t spilled_written_bytes() const {
    return spilled_written_;
  }
  Status append(const void *data, size_t len);
  Status append(const std::vector<uint8_t> &buf) {
    return append(buf.data(), buf.size());
  }
  Status write_to(FtsContainerWriter *writer, const std::string &section);

 private:
  Status spill();
  std::shared_ptr<FtsTempDir> tmp_;
  size_t memory_limit_;
  std::vector<uint8_t> mem_;
  std::FILE *file_{nullptr};
  std::string spill_path_;
  uint64_t size_{0}, spilled_written_{0};
};

class FtsContainerWriter {
 public:
  static Result<std::unique_ptr<FtsContainerWriter>> Create(
      const std::string &path);
  ~FtsContainerWriter();
  FtsContainerWriter(const FtsContainerWriter &) = delete;
  FtsContainerWriter &operator=(const FtsContainerWriter &) = delete;

  Status begin_section(const std::string &name);
  Status append(const void *data, size_t len);
  Status end_section();
  Status write_section(const std::string &name, const void *data, size_t len);
  Status finish(format::Metadata metadata,
                format::Digest *out_digest = nullptr);
  uint64_t file_size() const {
    return file_size_;
  }

 private:
  explicit FtsContainerWriter(core::IndexDumper::Pointer dumper);
  Status flush_buf();
  static constexpr size_t kWriteBufBytes = 64 * 1024;
  static constexpr size_t kSectionAlign = 4096;

  core::IndexDumper::Pointer dumper_;
  std::string path_, active_name_;
  std::vector<uint8_t> buf_;
  std::vector<format::SectionMetadata> sections_;
  uint64_t active_len_{0}, file_size_{0};
  uint32_t active_crc_{0};
  bool in_section_{false}, finished_{false};
};

// Lightweight section view: raw pointer in mmap mode, 1-slot 4 KiB pinned page
// in BufferPool mode.
class FtsSectionView {
 public:
  FtsSectionView() = default;
  FtsSectionView(const uint8_t *mmap_base, uint64_t size)
      : mmap_base_(mmap_base), size_(size) {}
  FtsSectionView(core::IndexStorage::Segment *segment, uint64_t size)
      : segment_(segment),
        size_(size),
        page_bias_(segment ? (segment->data_offset() & 4095ULL) : 0) {}

  FtsSectionView cursor_copy() const {
    return mmap_base_ ? FtsSectionView(mmap_base_, size_)
                      : FtsSectionView(segment_, size_);
  }
  bool is_mmap() const {
    return mmap_base_ != nullptr;
  }
  const uint8_t *mmap_data() const {
    return mmap_base_;
  }
  uint64_t size() const {
    return size_;
  }
  bool valid() const {
    return mmap_base_ != nullptr || segment_ != nullptr || size_ == 0;
  }
  const uint8_t *read(uint64_t offset, size_t len,
                      std::vector<uint8_t> *scratch) {
    if (len == 0 || !format::ValidRange(offset, len, size_)) {
      return nullptr;
    }
    if (mmap_base_) {
      return mmap_base_ + offset;
    }
    if (offset >= cache_start_ && offset + len <= cache_end_) {
      return static_cast<const uint8_t *>(cache_block_.data()) +
             (offset - cache_start_);
    }
    return read_paged(offset, len, scratch);
  }
  bool copy_to(uint64_t offset, size_t len, uint8_t *dst) const;
  void release() {
    cache_block_.reset();
    cache_start_ = cache_end_ = 0;
  }

 private:
  const uint8_t *read_paged(uint64_t offset, size_t len,
                            std::vector<uint8_t> *scratch);
  const uint8_t *mmap_base_{nullptr};
  core::IndexStorage::Segment *segment_{nullptr};
  uint64_t size_{0}, page_bias_{0}, cache_start_{0}, cache_end_{0};
  core::IndexStorage::MemoryBlock cache_block_;
};

class FtsContainerReader
    : public std::enable_shared_from_this<FtsContainerReader> {
 public:
  using Pointer = std::shared_ptr<FtsContainerReader>;

  static Result<Pointer> Open(const std::string &path, bool enable_mmap,
                              FtsFileOwner::Pointer file_owner = {});
  bool is_mmap() const {
    return enable_mmap_;
  }
  uint64_t file_size() const {
    return file_size_;
  }
  const format::Metadata &metadata() const {
    return metadata_;
  }
  const format::Digest &metadata_digest() const {
    return metadata_digest_;
  }
  const FtsFileOwner::Pointer &file_owner() const {
    return file_owner_;
  }
  const format::SectionMetadata *find_section(std::string_view name) const;
  Result<FtsSectionView> open_section(std::string_view name) const;
  Status verify_all() const;

 private:
  FtsContainerReader() = default;
  // file_owner_ MUST be declared before storage_ & pinned_ for deferred unlink.
  FtsFileOwner::Pointer file_owner_;
  core::IndexStorage::Pointer storage_;
  struct PinnedSection {
    core::IndexStorage::Segment::Pointer segment;
    core::IndexStorage::MemoryBlock mmap_block;
    const uint8_t *mmap_base{nullptr};
    uint64_t length{0};
    uint32_t crc32c{0};
  };
  format::Metadata metadata_;
  format::Digest metadata_digest_{};
  std::unordered_map<std::string_view, size_t> section_index_;
  std::vector<PinnedSection> pinned_;
  uint64_t file_size_{0};
  bool enable_mmap_{false};
};

}  // namespace zvec::fts
