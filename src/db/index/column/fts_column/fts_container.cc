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

#include "fts_container.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#if !defined(_WIN32) && !defined(_WIN64)
#include <sys/stat.h>
#endif
#include <zvec/ailego/hash/crc32c.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_factory.h>

namespace zvec::fts {
namespace {
constexpr const char *kMetaSectionName = "zfts.meta";
namespace fs = std::filesystem;
}  // namespace

Result<std::shared_ptr<FtsTempDir>> FtsTempDir::Create(
    const std::string &parent) {
  static std::atomic<uint64_t> seq{1};
  std::error_code ec;
  const auto root = ailego::FileHelper::PathFromUtf8(parent);
  fs::create_directories(root, ec);
  if (ec) {
    return tl::make_unexpected(
        Status::InternalError("Failed to create FTS temp root: ", parent));
  }
#if !defined(_WIN32) && !defined(_WIN64)
  ::chmod(root.c_str(), 0700);
#endif
  for (int i = 0; i < 64; ++i) {
    const auto dir =
        root /
        ("job." + std::to_string(seq.fetch_add(1, std::memory_order_relaxed)));
    if (fs::create_directory(dir, ec) && !ec) {
#if !defined(_WIN32) && !defined(_WIN64)
      ::chmod(dir.c_str(), 0700);
#endif
      return std::shared_ptr<FtsTempDir>(new FtsTempDir(dir.u8string()));
    }
    ec.clear();
  }
  return tl::make_unexpected(
      Status::InternalError("Failed to create unique FTS temp directory"));
}

FtsTempDir::~FtsTempDir() {
  if (!path_.empty()) {
    std::error_code ec;
    fs::remove_all(ailego::FileHelper::PathFromUtf8(path_), ec);
  }
}

std::string FtsTempDir::next_file(std::string_view suffix) {
  std::string name = "f." + std::to_string(next_id_++);
  name.append(suffix);
  return (ailego::FileHelper::PathFromUtf8(path_) / name).u8string();
}

FtsSectionBuffer::~FtsSectionBuffer() {
  if (file_) {
    std::fclose(file_);
  }
  if (!spill_path_.empty()) {
    std::error_code ec;
    fs::remove(ailego::FileHelper::PathFromUtf8(spill_path_), ec);
  }
}

Status FtsSectionBuffer::spill() {
  if (!tmp_) {
    return Status{StatusCode::RESOURCE_EXHAUSTED,
                  "FTS section buffer exceeded memory without temp directory"};
  }
  spill_path_ = tmp_->next_file(".spill");
#if defined(_WIN32) || defined(_WIN64)
  file_ =
      ::_wfopen(ailego::FileHelper::PathFromUtf8(spill_path_).c_str(), L"w+b");
#else
  file_ = std::fopen(spill_path_.c_str(), "w+b");
#endif
  if (!file_) {
    return Status::InternalError("Failed to open FTS spill file");
  }
  if (!mem_.empty()) {
    if (std::fwrite(mem_.data(), 1, mem_.size(), file_) != mem_.size()) {
      return Status::InternalError("Failed to write FTS spill file");
    }
    spilled_written_ += mem_.size();
    std::vector<uint8_t>().swap(mem_);
  }
  return Status::OK();
}

Status FtsSectionBuffer::append(const void *data, size_t len) {
  if (len == 0) {
    return Status::OK();
  }
  if (!file_ && mem_.size() + len > memory_limit_ && tmp_) {
    FTS_TRY(spill());
  }
  if (file_) {
    if (std::fwrite(data, 1, len, file_) != len) {
      return Status::InternalError("Failed to append FTS spill file");
    }
    spilled_written_ += len;
  } else {
    const auto *p = static_cast<const uint8_t *>(data);
    mem_.insert(mem_.end(), p, p + len);
  }
  size_ += len;
  return Status::OK();
}

Status FtsSectionBuffer::write_to(FtsContainerWriter *writer,
                                  const std::string &section) {
  FTS_TRY(writer->begin_section(section));
  if (!file_) {
    if (!mem_.empty()) {
      FTS_TRY(writer->append(mem_.data(), mem_.size()));
      std::vector<uint8_t>().swap(mem_);
    }
  } else {
    if (std::fseek(file_, 0, SEEK_SET) != 0) {
      return Status::InternalError("Failed to rewind FTS spill file");
    }
    std::vector<uint8_t> chunk(64 * 1024);
    for (uint64_t rem = size_; rem > 0;) {
      const size_t w =
          static_cast<size_t>(std::min<uint64_t>(rem, chunk.size()));
      if (std::fread(chunk.data(), 1, w, file_) != w) {
        return Status::InternalError("Failed to read FTS spill file");
      }
      FTS_TRY(writer->append(chunk.data(), w));
      rem -= w;
    }
    std::fclose(file_);
    file_ = nullptr;
    std::error_code ec;
    fs::remove(ailego::FileHelper::PathFromUtf8(spill_path_), ec);
    spill_path_.clear();
  }
  return writer->end_section();
}

FtsContainerWriter::FtsContainerWriter(core::IndexDumper::Pointer dumper)
    : dumper_(std::move(dumper)) {
  buf_.reserve(kWriteBufBytes);
}

FtsContainerWriter::~FtsContainerWriter() {
  if (dumper_ && !finished_) {
    dumper_->close();
  }
}

Result<std::unique_ptr<FtsContainerWriter>> FtsContainerWriter::Create(
    const std::string &path) {
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ailego::Params params;
  if (!dumper || dumper->init(params) != 0 || dumper->create(path) != 0) {
    return tl::make_unexpected(
        Status::InternalError("Failed to create FTS container file: ", path));
  }
  auto cw = std::unique_ptr<FtsContainerWriter>(
      new FtsContainerWriter(std::move(dumper)));
  cw->path_ = path;
  return cw;
}

Status FtsContainerWriter::flush_buf() {
  if (!buf_.empty() &&
      dumper_->write(buf_.data(), buf_.size()) != buf_.size()) {
    return Status::InternalError("Failed to write FTS container bytes");
  }
  buf_.clear();
  return Status::OK();
}

Status FtsContainerWriter::begin_section(const std::string &name) {
  if (finished_ || in_section_ || name.empty()) {
    return Status::InvalidArgument("Invalid FTS container section state");
  }
  active_name_ = name;
  active_len_ = 0;
  active_crc_ = 0;
  in_section_ = true;
  return Status::OK();
}

Status FtsContainerWriter::append(const void *data, size_t len) {
  if (!in_section_ || finished_) {
    return Status::InvalidArgument("FTS container has no active section");
  }
  if (len == 0) {
    return Status::OK();
  }
  active_crc_ = ailego::Crc32c::Hash(data, len, active_crc_);
  active_len_ += len;
  const auto *p = static_cast<const uint8_t *>(data);
  if (buf_.size() + len > kWriteBufBytes) {
    FTS_TRY(flush_buf());
    if (len >= kWriteBufBytes) {
      return dumper_->write(data, len) == len
                 ? Status::OK()
                 : Status::InternalError("Failed to write FTS container bytes");
    }
  }
  buf_.insert(buf_.end(), p, p + len);
  return Status::OK();
}

Status FtsContainerWriter::end_section() {
  if (!in_section_ || finished_) {
    return Status::InvalidArgument("No active FTS section to close");
  }
  const size_t pad =
      (kSectionAlign - static_cast<size_t>(active_len_ % kSectionAlign)) %
      kSectionAlign;
  if (pad > 0) {
    static const uint8_t kZeros[kSectionAlign]{};
    if (buf_.size() + pad > kWriteBufBytes) {
      FTS_TRY(flush_buf());
    }
    buf_.insert(buf_.end(), kZeros, kZeros + pad);
  }
  FTS_TRY(flush_buf());
  if (dumper_->append(active_name_, static_cast<size_t>(active_len_), pad,
                      active_crc_) != 0) {
    return Status::InternalError("Failed to append FTS section header");
  }
  if (active_name_ != kMetaSectionName) {
    sections_.push_back({active_name_, active_len_, active_crc_});
  }
  in_section_ = false;
  return Status::OK();
}

Status FtsContainerWriter::write_section(const std::string &name,
                                         const void *data, size_t len) {
  FTS_TRY(begin_section(name));
  FTS_TRY(append(data, len));
  return end_section();
}

Status FtsContainerWriter::finish(format::Metadata metadata,
                                  format::Digest *out_digest) {
  if (finished_ || in_section_) {
    return Status::InvalidArgument("Invalid FTS container finish state");
  }
  metadata.sections = sections_;
  FTS_ASSIGN_OR_STATUS(encoded, format::EncodeMetadata(metadata));
  if (out_digest) {
    *out_digest = format::ComputeSha256(encoded);
  }
  FTS_TRY(write_section(kMetaSectionName, encoded.data(), encoded.size()));
  if (dumper_->close() != 0) {
    return Status::InternalError("Failed to close FTS container dumper");
  }
  std::error_code ec;
  file_size_ = fs::file_size(ailego::FileHelper::PathFromUtf8(path_), ec);
  if (ec) {
    return Status::InternalError("Failed to stat FTS container: ", path_);
  }
  finished_ = true;
  return Status::OK();
}

const uint8_t *FtsSectionView::read_paged(uint64_t offset, size_t len,
                                          std::vector<uint8_t> *scratch) {
  if (!segment_) {
    return nullptr;
  }
  const uint64_t abs_start = page_bias_ + offset;
  const uint64_t abs_page = abs_start & ~4095ULL;
  if (abs_start + len - abs_page <= 4096ULL) {
    const uint64_t s0 = abs_page >= page_bias_ ? (abs_page - page_bias_) : 0;
    const uint64_t s1 =
        std::min<uint64_t>(size_, abs_page + 4096ULL - page_bias_);
    const size_t want = static_cast<size_t>(s1 - s0);
    cache_block_.reset();
    if (segment_->read_borrowed_immutable(static_cast<size_t>(s0), cache_block_,
                                          want) == want &&
        cache_block_.data() != nullptr) {
      cache_start_ = s0;
      cache_end_ = s1;
      return static_cast<const uint8_t *>(cache_block_.data()) + (offset - s0);
    }
    cache_start_ = cache_end_ = 0;
    return nullptr;
  }
  if (!scratch) {
    return nullptr;
  }
  scratch->resize(len);
  return segment_->fetch(static_cast<size_t>(offset), scratch->data(), len) ==
                 len
             ? scratch->data()
             : nullptr;
}

bool FtsSectionView::copy_to(uint64_t offset, size_t len, uint8_t *dst) const {
  if (len == 0) {
    return true;
  }
  if (!format::ValidRange(offset, len, size_)) {
    return false;
  }
  if (mmap_base_) {
    std::memcpy(dst, mmap_base_ + offset, len);
    return true;
  }
  return segment_ &&
         segment_->fetch(static_cast<size_t>(offset), dst, len) == len;
}

Result<FtsContainerReader::Pointer> FtsContainerReader::Open(
    const std::string &path, bool enable_mmap,
    FtsFileOwner::Pointer file_owner) {
  auto storage = core::IndexFactory::CreateStorage(
      enable_mmap ? "MMapFileReadStorage" : "BufferReadStorage");
  ailego::Params params;
  if (!storage || storage->init(params) != 0 ||
      storage->open(path, false) != 0) {
    return tl::make_unexpected(
        Status::InternalError("Failed to open FTS container: ", path));
  }
  size_t fsize = 0;
  ailego::FileHelper::GetFileSize(path.c_str(), &fsize);
  auto mseg = storage->get(kMetaSectionName);
  if (!mseg || mseg->data_size() == 0 ||
      mseg->data_size() > format::kMetadataBudget) {
    return tl::make_unexpected(
        Status::InternalError("Missing or oversized FTS metadata section"));
  }
  std::string mbytes(mseg->data_size(), '\0');
  if (mseg->fetch(0, mbytes.data(), mbytes.size()) != mbytes.size() ||
      (mseg->data_crc() != 0 &&
       ailego::Crc32c::Hash(mbytes.data(), mbytes.size(), 0) !=
           mseg->data_crc())) {
    return tl::make_unexpected(
        Status::InternalError("Corrupt FTS metadata section"));
  }
  FTS_ASSIGN(meta, format::DecodeMetadata(mbytes));
  Pointer r(new FtsContainerReader);
  r->file_owner_ = std::move(file_owner);
  r->storage_ = std::move(storage);
  r->metadata_ = std::move(meta);
  r->metadata_digest_ = format::ComputeSha256(mbytes);
  r->file_size_ = fsize;
  r->enable_mmap_ = enable_mmap;
  if (r->file_owner_) {
    r->file_owner_->register_bytes(fsize);
  }
  r->pinned_.reserve(r->metadata_.sections.size());
  for (size_t i = 0; i < r->metadata_.sections.size(); ++i) {
    const auto &sm = r->metadata_.sections[i];
    auto seg = r->storage_->get(sm.name);
    if (!seg || seg->data_size() != sm.length) {
      return tl::make_unexpected(
          Status::InternalError("FTS section missing/truncated: ", sm.name));
    }
    PinnedSection ps{std::move(seg), {}, nullptr, sm.length, sm.crc32c};
    if (enable_mmap && sm.length > 0) {
      if (ps.segment->read(0, ps.mmap_block, static_cast<size_t>(sm.length)) !=
              sm.length ||
          !ps.mmap_block.data()) {
        return tl::make_unexpected(
            Status::InternalError("Failed to map FTS section: ", sm.name));
      }
      ps.mmap_base = static_cast<const uint8_t *>(ps.mmap_block.data());
    }
    r->pinned_.push_back(std::move(ps));
    if (!r->section_index_.emplace(sm.name, i).second) {
      return tl::make_unexpected(
          Status::InternalError("Duplicate FTS section: ", sm.name));
    }
  }
  return r;
}

const format::SectionMetadata *FtsContainerReader::find_section(
    std::string_view name) const {
  auto it = section_index_.find(name);
  return it == section_index_.end() ? nullptr : &metadata_.sections[it->second];
}

Result<FtsSectionView> FtsContainerReader::open_section(
    std::string_view name) const {
  auto it = section_index_.find(name);
  if (it == section_index_.end()) {
    return tl::make_unexpected(
        Status::NotFound("FTS section not found: ", std::string(name)));
  }
  const auto &ps = pinned_[it->second];
  return ps.mmap_base ? FtsSectionView(ps.mmap_base, ps.length)
                      : FtsSectionView(ps.segment.get(), ps.length);
}

Status FtsContainerReader::verify_all() const {
  std::vector<uint8_t> buf;
  for (size_t i = 0; i < pinned_.size(); ++i) {
    const auto &ps = pinned_[i];
    uint32_t crc = 0;
    if (ps.mmap_base) {
      crc =
          ailego::Crc32c::Hash(ps.mmap_base, static_cast<size_t>(ps.length), 0);
    } else if (ps.length > 0) {
      buf.resize(64 * 1024);
      for (uint64_t off = 0; off < ps.length;) {
        const size_t w = static_cast<size_t>(
            std::min<uint64_t>(ps.length - off, buf.size()));
        if (ps.segment->fetch(static_cast<size_t>(off), buf.data(), w) != w) {
          return Status::InternalError("Failed to read FTS section");
        }
        crc = ailego::Crc32c::Hash(buf.data(), w, crc);
        off += w;
      }
    }
    if (crc != ps.crc32c) {
      return Status::InternalError("FTS section CRC32C mismatch: ",
                                   metadata_.sections[i].name);
    }
  }
  return Status::OK();
}

}  // namespace zvec::fts
