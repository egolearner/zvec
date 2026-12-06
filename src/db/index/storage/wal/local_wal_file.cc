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

#include "local_wal_file.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#ifndef _MSC_VER
#include <unistd.h>
#endif
#include <zvec/ailego/hash/crc32c.h>
#include <zvec/ailego/logger/logger.h>
#include "db/common/error_code.h"
#include "db/common/file_helper.h"
#include "db/common/typedef.h"

#define MAX_RECORD_SIZE 4194304  // 4Mb

namespace zvec {

namespace {

inline void PutU32(char *dst, uint32_t v) {
  std::memcpy(dst, &v, sizeof(v));
}

inline uint32_t GetU32(const char *src) {
  uint32_t v = 0;
  std::memcpy(&v, src, sizeof(v));
  return v;
}

bool HasZeroPrefixMismatch(const uint8_t *actual, const uint8_t *expected,
                           size_t len) {
  size_t i = 0;
  while (i < len && actual[i] == expected[i]) {
    ++i;
  }
  while (i < len) {
    if (actual[i] != 0) {
      return false;
    }
    ++i;
  }
  return true;
}

}  // namespace

int LocalWalFile::append(std::string &&data) {
  CHECK_STATUS(read_only_, false);
  WalRecord record;
  record.length_ = data.size();
  record.crc_ = ailego::Crc32c::Hash(
      reinterpret_cast<const void *>(data.data()), record.length_, 0);
  record.content_ = std::forward<std::string>(data);

  if (write_record(record) < 0) {
    WLOG_ERROR("Wal write record error. record.length_[%zu]",
               (size_t)record.length_);
    return -1;
  }
  // if max_docs_wal_flush_ is 0, no need flush
  if (max_docs_wal_flush_ != 0 && docs_count_ >= max_docs_wal_flush_) {
    if (!file_.flush()) {
      WLOG_ERROR("Wal flush error. docs_count_[%zu] max_docs_wal_flush_[%zu]",
                 (size_t)docs_count_, (size_t)max_docs_wal_flush_);
    }
    docs_count_ = 0;
  }
  return 0;
}

std::string LocalWalFile::next() {
  WalRecord record;
  int rc = read_record(record);
  if (rc > 0) {
    uint32_t tmp_crc = ailego::Crc32c::Hash(
        reinterpret_cast<const void *>(record.content_.data()), record.length_,
        0);
    if (tmp_crc == record.crc_) {
      return std::move(record.content_);
    } else {
      read_error_ = "WAL record CRC mismatch";
      WLOG_ERROR(
          "Wal next error. record.length_[%zu] crc_[%zu] != tmp_crc[%zu]",
          (size_t)record.length_, (size_t)record.crc_, (size_t)tmp_crc);
    }
  }
  // end of file or read error
  return std::string();
}

int LocalWalFile::open(const WalOptions &wal_option) {
  CHECK_STATUS(opened_, false);
  if (wal_option.read_only && wal_option.create_new) {
    WLOG_ERROR("Cannot create a read-only WAL file");
    return -1;
  }
  read_error_.clear();
  if (wal_option.create_new) {
    if (FileHelper::FileExists(wal_path_)) {
      WLOG_ERROR("Wal open error. file already exist create_new[%d]",
                 wal_option.create_new);
      return -1;
    }

    if (!file_.create(wal_path_, false)) {
      WLOG_ERROR("Wal create error. create_new[%d]", wal_option.create_new);
      return -1;
    }

    header_ = WalHeader{};
    header_.wal_version =
        wal_option.use_completion_marker ? kMarkedWalVersion : 0U;

    // write wal header
    int write_size = file_.write((const void *)&header_, sizeof(header_));
    if (write_size != sizeof(header_)) {
      WLOG_ERROR("Wal write header error. create_new[%d]",
                 wal_option.create_new);
      return -1;
    }
    file_bytes_.store(sizeof(header_), std::memory_order_relaxed);
  } else {
    if (!FileHelper::FileExists(wal_path_)) {
      WLOG_ERROR("Wal open error. file is not exist create_new[%d]",
                 wal_option.create_new);
      return -1;
    }

    if (!file_.open(wal_path_.c_str(), wal_option.read_only)) {
      WLOG_ERROR("Wal open error. create_new[%d]", wal_option.create_new);
      return -1;
    }

    // Load header version so subsequent appends keep matching frame format.
    if (file_.size() >= sizeof(header_)) {
      WalHeader hdr{};
      if (file_.read(&hdr, sizeof(hdr)) == sizeof(hdr)) {
        header_ = hdr;
      }
    }
    // Appends start at the end; prepare_for_read() rewinds readers.
    file_.seek(0, ailego::File::Origin::End);
    file_bytes_.store(file_.size(), std::memory_order_relaxed);
  }

  max_docs_wal_flush_ = wal_option.max_docs_wal_flush;
  read_only_ = wal_option.read_only;
  opened_ = true;

  WLOG_INFO("Wal open success. create_new[%d]", wal_option.create_new);
  return 0;
}

int LocalWalFile::close() {
  CHECK_STATUS(opened_, true);
  file_.close();
  WLOG_INFO("Wal close success");
  opened_ = false;
  return 0;
}

int LocalWalFile::remove() {
  CHECK_STATUS(read_only_, false);
  if (opened_) {
    close();
  }
  if (FileHelper::FileExists(wal_path_)) {
    FileHelper::RemoveFile(wal_path_);
    WLOG_INFO("Wal remove success.");
  }
  return 0;
}

int LocalWalFile::flush() {
  CHECK_STATUS(opened_, true);
  CHECK_STATUS(read_only_, false);
  if (!file_.flush()) {
    WLOG_ERROR("Wal flush error.");
    return -1;
  }
  return 0;
}

int LocalWalFile::prepare_for_read() {
  CHECK_STATUS(opened_, true);
  read_error_.clear();
  if (!file_.seek(0, ailego::File::Origin::Begin)) {
    read_error_ = "WAL seek failed";
    return -1;
  }
  int read_size = file_.read((void *)&header_, sizeof(header_));
  if (read_size != sizeof(header_)) {
    read_error_ = "WAL truncated header";
    WLOG_ERROR("Wal read header error.");
    return -1;
  }
  if (header_.wal_version != 0UL && header_.wal_version != kMarkedWalVersion) {
    read_error_ = "WAL unsupported version";
    WLOG_ERROR("Wal version not support error.");
    return -1;
  }
  read_offset_ = sizeof(header_);
  return 0;
}

bool LocalWalFile::is_zero_tail(uint64_t from_offset, uint64_t total_size) {
  if (from_offset >= total_size) {
    return true;
  }
  if (!file_.seek(static_cast<ssize_t>(from_offset),
                  ailego::File::Origin::Begin)) {
    return false;
  }
  std::array<uint8_t, 4096> buf{};
  uint64_t remaining = total_size - from_offset;
  while (remaining > 0) {
    const size_t chunk =
        static_cast<size_t>(std::min<uint64_t>(remaining, buf.size()));
    const size_t got = file_.read(buf.data(), chunk);
    if (got != chunk) {
      return false;
    }
    for (size_t i = 0; i < got; ++i) {
      if (buf[i] != 0) {
        return false;
      }
    }
    remaining -= got;
  }
  return true;
}

bool LocalWalFile::truncate_tail(uint64_t valid_offset) {
  if (read_only_) {
    return true;
  }
  file_.close();
  std::error_code ec;
  std::filesystem::resize_file(ailego::FileHelper::PathFromUtf8(wal_path_),
                               valid_offset, ec);
  if (ec || !file_.open(wal_path_.c_str(), false)) {
    read_error_ = "WAL failed to truncate torn tail";
    return false;
  }
  file_.seek(static_cast<ssize_t>(valid_offset), ailego::File::Origin::Begin);
  file_bytes_.store(valid_offset, std::memory_order_relaxed);
  read_offset_ = valid_offset;
  return true;
}

//! Return 1 if success or -1 if write error
int LocalWalFile::write_record(WalRecord &record) {
  CHECK_STATUS(opened_, true);

  std::lock_guard<std::mutex> lock(file_mutex_);
  const bool marked = (header_.wal_version == kMarkedWalVersion);
  const size_t header_bytes = marked ? 12U : 8U;
  const size_t trailer_bytes = marked ? 4U : 0U;
  const size_t total = header_bytes + record.length_ + trailer_bytes;

  // Coalesce the full WAL frame into a single write() syscall.
  write_buf_.resize(total);
  char *out = write_buf_.data();
  PutU32(out, record.length_);
  if (marked) {
    PutU32(out + 4, ~record.length_);
    PutU32(out + 8, record.crc_);
  } else {
    PutU32(out + 4, record.crc_);
  }
  if (record.length_ > 0) {
    std::memcpy(out + header_bytes, record.content_.data(), record.length_);
  }
  if (marked) {
    PutU32(out + header_bytes + record.length_, kFrameTrailer);
  }

  const size_t written = file_.write(out, total);
  if (written != total) {
    WLOG_ERROR("Wal write error. expected[%zu] written[%zu]", total, written);
    return -1;
  }
  file_bytes_.fetch_add(total, std::memory_order_relaxed);
  docs_count_++;
  return 1;
}

//! Return 1 if success or 0 if eof or -1 if read error
int LocalWalFile::read_record(WalRecord &record) {
  CHECK_STATUS(opened_, true);

  const uint64_t frame_start = read_offset_;
  const uint64_t total_size = file_.size();
  if (frame_start >= total_size) {
    return 0;
  }

  if (header_.wal_version == kMarkedWalVersion) {
    char hdr[12]{};
    const size_t got_hdr = file_.read(hdr, sizeof(hdr));
    if (got_hdr == 0) {
      return 0;
    }
    if (got_hdr < sizeof(hdr)) {
      if (is_zero_tail(frame_start + got_hdr, total_size)) {
        // Check if partial length / ~length prefix is consistent.
        uint32_t len = GetU32(hdr);
        uint32_t expected_inv = ~len;
        if (got_hdr <= 4 ||
            HasZeroPrefixMismatch(
                reinterpret_cast<const uint8_t *>(hdr + 4),
                reinterpret_cast<const uint8_t *>(&expected_inv),
                std::min<size_t>(got_hdr - 4, 4))) {
          return truncate_tail(frame_start) ? 0 : -1;
        }
      }
      read_error_ = "WAL truncated v1 frame header";
      return -1;
    }

    const uint32_t len = GetU32(hdr);
    const uint32_t inv_len = GetU32(hdr + 4);
    const uint32_t crc = GetU32(hdr + 8);
    if (inv_len != ~len) {
      // Torn length / ~length prefix followed strictly by zeroes to EOF.
      const uint32_t expected_inv = ~len;
      const bool valid_len_prefix =
          (len == 0 && inv_len == 0 && crc == 0) ||
          (crc == 0 &&
           HasZeroPrefixMismatch(
               reinterpret_cast<const uint8_t *>(hdr + 4),
               reinterpret_cast<const uint8_t *>(&expected_inv), 4));
      if (valid_len_prefix && is_zero_tail(frame_start + 12, total_size)) {
        return truncate_tail(frame_start) ? 0 : -1;
      }
      read_error_ = "WAL corrupted v1 frame length";
      return -1;
    }
    if (len == 0 || len > MAX_RECORD_SIZE) {
      read_error_ = "WAL invalid v1 record length";
      return -1;
    }

    const uint64_t frame_bytes = uint64_t{12} + len + 4;
    if (total_size - frame_start < frame_bytes) {
      // Incomplete trailing frame without completion marker: truncate safely.
      return truncate_tail(frame_start) ? 0 : -1;
    }

    record.length_ = len;
    record.crc_ = crc;
    record.content_.resize(len);
    if (file_.read(record.content_.data(), len) != len) {
      read_error_ = "WAL failed to read v1 payload";
      return -1;
    }
    uint8_t trailer_bytes[4]{};
    if (file_.read(trailer_bytes, 4) != 4) {
      read_error_ = "WAL failed to read v1 trailer";
      return -1;
    }
    const uint32_t trailer =
        GetU32(reinterpret_cast<const char *>(trailer_bytes));
    if (trailer != kFrameTrailer) {
      const uint32_t expected_trailer = kFrameTrailer;
      if (HasZeroPrefixMismatch(
              trailer_bytes,
              reinterpret_cast<const uint8_t *>(&expected_trailer), 4) &&
          is_zero_tail(frame_start + frame_bytes, total_size)) {
        return truncate_tail(frame_start) ? 0 : -1;
      }
      read_error_ = "WAL invalid v1 completion marker";
      return -1;
    }
    read_offset_ = frame_start + frame_bytes;
    return 1;
  }

  // Legacy v0 WAL frame format: [length: u32][crc: u32][payload].
  int read_size = 0;
  read_size =
      file_.read(reinterpret_cast<void *>(&record.length_), LENGTH_SIZE);
  if (read_size == 0) {
    WLOG_INFO("Wal read finished. end of file");
    return 0;
  }
  if (read_size != LENGTH_SIZE) {
    read_error_ = "WAL truncated v0 length";
    WLOG_ERROR("Wal read error. record.length_ error read_size[%d]", read_size);
    return -1;
  }

  read_size = file_.read(reinterpret_cast<void *>(&record.crc_), CRC_SIZE);
  if (read_size != CRC_SIZE) {
    read_error_ = "WAL truncated v0 crc";
    WLOG_ERROR("Wal read error. record.crc_ error read_size[%d]", read_size);
    return -1;
  }

  // resize may crash if record.length_ very large
  if (record.length_ <= 0 || record.length_ > MAX_RECORD_SIZE) {
    read_error_ = "WAL invalid v0 length";
    WLOG_ERROR("Wal read error. record.length_ value error read_size[%d]",
               read_size);
    return -1;
  }

  record.content_.resize(record.length_);
  read_size = file_.read((void *)const_cast<char *>(record.content_.data()),
                         record.length_);
  if (read_size != (int)record.length_) {
    read_error_ = "WAL truncated v0 payload";
    WLOG_ERROR("Wal read error. record.content_ error read_size[%d]",
               read_size);
    return -1;
  }
  read_offset_ = frame_start + 8 + record.length_;
  return 1;
}

};  // namespace zvec
