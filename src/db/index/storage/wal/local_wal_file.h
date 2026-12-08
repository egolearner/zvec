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
#include <condition_variable>
#include <deque>
#include <fstream>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <zvec/ailego/io/file.h>
#include "wal_file.h"

namespace zvec {

/*
 * Wal Header info
 */
struct WalHeader {
  uint64_t wal_version{0U};
  uint64_t reserved_[7];
};

static_assert(sizeof(WalHeader) % 64 == 0,
              "Wal Header must be aligned with 64 bytes");

class WalRecord {
 public:
  uint32_t length_;
  uint32_t crc_;
  std::string content_;
};

class LocalWalFile : public WalFile {
 public:
  LocalWalFile(const LocalWalFile &) = delete;
  LocalWalFile &operator=(const LocalWalFile &) = delete;

  //! Constructor
  LocalWalFile(const std::string &wal_path) : wal_path_(wal_path) {}

  //! Destructor
  ~LocalWalFile() override {
    if (opened_) {
      close();
    }
  }

 public:
  int append(std::string &&data) override;
  int prepare_for_read() override;
  std::string next() override;

 public:
  int open(const WalOptions &wal_option) override;

  int close() override;

  int flush() override;

  int remove() override;

  bool has_record() override {
    return file_.size() > sizeof(header_);
  }

  uint64_t file_size() const override {
    return file_bytes_.load(std::memory_order_relaxed);
  }

  bool has_read_error() const override {
    return !read_error_.empty();
  }

  const std::string &last_read_error() const override {
    return read_error_;
  }

 private:
  int write_record(WalRecord &record);
  int read_record(WalRecord &record);
  bool is_zero_tail(uint64_t from_offset, uint64_t total_size);
  bool truncate_tail(uint64_t valid_offset);

 private:
  ailego::File file_;
  const static int32_t LENGTH_SIZE{4};
  const static int32_t CRC_SIZE{4};
  static constexpr uint64_t kMarkedWalVersion = 1U;
  static constexpr uint32_t kFrameTrailer = 0x5A564543U;

 private:
  std::string wal_path_{};
  std::mutex file_mutex_;
  std::string write_buf_;
  uint32_t max_docs_wal_flush_{0};
  std::atomic<uint64_t> docs_count_{0UL};
  std::atomic<uint64_t> file_bytes_{0UL};
  WalHeader header_{};
  uint64_t read_offset_{0};
  std::string read_error_;

  bool opened_{false};
  bool read_only_{false};
};


};  // namespace zvec
