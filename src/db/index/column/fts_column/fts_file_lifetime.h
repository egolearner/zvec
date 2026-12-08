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
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <zvec/db/status.h>

namespace zvec::fts {

class FtsRetirementQueue;

// Reference-counted owner pinning an immutable FTS file/dir until readers drop.
class FtsFileOwner {
 public:
  using Pointer = std::shared_ptr<FtsFileOwner>;
  enum class Charge { kIncludeUncheckpointed, kRetiredOnly };

  ~FtsFileOwner();
  FtsFileOwner(const FtsFileOwner &) = delete;
  FtsFileOwner &operator=(const FtsFileOwner &) = delete;

  void preserve() noexcept;
  void retire() noexcept;
  void register_bytes(uint64_t bytes,
                      Charge charge = Charge::kIncludeUncheckpointed);
  const std::string &path() const {
    return entry_.front().path;
  }

 private:
  friend class FtsRetirementQueue;
  struct Entry {
    std::string path;
    bool directory{false}, retired{false}, charged_uncheckpointed{false};
    uint64_t bytes{0};
  };
  FtsFileOwner(std::string path, bool directory, bool candidate);

  std::shared_ptr<FtsRetirementQueue> queue_;
  Pointer parent_;
  std::list<Entry> entry_;
  uint64_t file_bytes_{0};
  std::atomic<bool> remove_{false};
};

// Defers unlink of retired FTS files until writer maintenance; shared per dir.
class FtsRetirementQueue
    : public std::enable_shared_from_this<FtsRetirementQueue> {
 public:
  using Pointer = std::shared_ptr<FtsRetirementQueue>;
  using Hook = std::function<Status(const std::string &)>;

  static Pointer Create(Hook before_remove = {});
  static Pointer ForDirectory(const std::string &path);

  FtsFileOwner::Pointer track(std::string path, bool directory, bool candidate);
  size_t retry();
  size_t pending() const;
  uint64_t uncheckpointed_bytes() const {
    return uncheckpointed_bytes_.load(std::memory_order_relaxed);
  }
  uint64_t retired_bytes() const {
    return retired_bytes_.load(std::memory_order_relaxed);
  }

 private:
  friend class FtsFileOwner;
  explicit FtsRetirementQueue(Hook hook) : hook_(std::move(hook)) {}
  void release(FtsFileOwner *owner);
  void uncharge_uncheckpointed(FtsFileOwner::Entry &e);
  bool overlaps_removing(const std::string &path, bool directory) const;

  struct Tracked {
    std::weak_ptr<FtsFileOwner> owner;
    FtsFileOwner *identity{nullptr};
    bool directory{false};
  };
  Hook hook_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::list<FtsFileOwner::Entry> pending_, removing_;
  std::unordered_map<std::string, Tracked> owners_;
  std::atomic<uint64_t> uncheckpointed_bytes_{0}, retired_bytes_{0};
};

}  // namespace zvec::fts
