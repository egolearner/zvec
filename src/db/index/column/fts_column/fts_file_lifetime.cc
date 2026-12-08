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

#include "fts_file_lifetime.h"
#include <filesystem>
#include <zvec/ailego/utility/file_helper.h>

namespace zvec::fts {
namespace {

std::string NormalizePath(const std::string &path) {
  std::error_code ec;
  auto p = ailego::FileHelper::PathFromUtf8(path).lexically_normal();
  auto abs = std::filesystem::weakly_canonical(p, ec);
  return (ec ? p : abs).u8string();
}

bool PathsOverlap(const std::string &a, bool a_dir, const std::string &b,
                  bool b_dir) {
  auto parent = [](const std::string &d, const std::string &c) {
    return c.size() > d.size() && c.compare(0, d.size(), d) == 0 &&
           (c[d.size()] == '/' || c[d.size()] == '\\' || d.back() == '/' ||
            d.back() == '\\');
  };
  return a == b || (a_dir && parent(a, b)) || (b_dir && parent(b, a));
}

}  // namespace

FtsFileOwner::FtsFileOwner(std::string path, bool directory, bool candidate)
    : remove_(candidate) {
  entry_.push_back(Entry{std::move(path), directory, false, false, 0});
}

FtsFileOwner::~FtsFileOwner() {
  if (queue_) {
    queue_->release(this);
  }
}

void FtsRetirementQueue::uncharge_uncheckpointed(FtsFileOwner::Entry &e) {
  if (e.charged_uncheckpointed) {
    uncheckpointed_bytes_.fetch_sub(e.bytes, std::memory_order_relaxed);
    e.charged_uncheckpointed = false;
  }
}

void FtsFileOwner::preserve() noexcept {
  remove_.store(false, std::memory_order_release);
  if (queue_) {
    std::lock_guard lock(queue_->mutex_);
    queue_->uncharge_uncheckpointed(entry_.front());
  }
}

void FtsFileOwner::retire() noexcept {
  remove_.store(true, std::memory_order_release);
  if (!queue_) {
    return;
  }
  std::lock_guard lock(queue_->mutex_);
  auto &e = entry_.front();
  queue_->uncharge_uncheckpointed(e);
  if (!e.retired && file_bytes_ > 0) {
    e.bytes = file_bytes_;
    e.retired = true;
    queue_->retired_bytes_.fetch_add(e.bytes, std::memory_order_relaxed);
  }
}

void FtsFileOwner::register_bytes(uint64_t bytes, Charge charge) {
  if (!queue_ || bytes == 0) {
    return;
  }
  std::lock_guard lock(queue_->mutex_);
  if (file_bytes_ != 0) {
    return;
  }
  file_bytes_ = bytes;
  auto &e = entry_.front();
  e.bytes = bytes;
  if (charge == Charge::kIncludeUncheckpointed &&
      remove_.load(std::memory_order_acquire) && !e.retired) {
    e.charged_uncheckpointed = true;
    queue_->uncheckpointed_bytes_.fetch_add(bytes, std::memory_order_relaxed);
  } else if (e.retired) {
    queue_->retired_bytes_.fetch_add(bytes, std::memory_order_relaxed);
  }
}

FtsRetirementQueue::Pointer FtsRetirementQueue::Create(Hook before_remove) {
  return Pointer(new FtsRetirementQueue(std::move(before_remove)));
}

FtsRetirementQueue::Pointer FtsRetirementQueue::ForDirectory(
    const std::string &path) {
  static std::mutex reg_mtx;
  static std::unordered_map<std::string, std::weak_ptr<FtsRetirementQueue>> reg;
  const std::string key = NormalizePath(path);
  std::lock_guard lock(reg_mtx);
  auto &weak = reg[key];
  if (auto existing = weak.lock()) {
    return existing;
  }
  auto created = Create();
  weak = created;
  return created;
}

bool FtsRetirementQueue::overlaps_removing(const std::string &path,
                                           bool directory) const {
  for (const auto &e : removing_) {
    if (PathsOverlap(path, directory, e.path, e.directory)) {
      return true;
    }
  }
  return false;
}

FtsFileOwner::Pointer FtsRetirementQueue::track(std::string path,
                                                bool directory,
                                                bool candidate) {
  const std::string key = NormalizePath(path);
  std::unique_lock lock(mutex_);
  cv_.wait(lock, [&] { return !overlaps_removing(key, directory); });
  for (auto it = pending_.begin(); it != pending_.end();) {
    if (PathsOverlap(key, directory, it->path, it->directory)) {
      if (it->retired) {
        retired_bytes_.fetch_sub(it->bytes, std::memory_order_relaxed);
      }
      it = pending_.erase(it);
    } else {
      ++it;
    }
  }
  if (auto found = owners_.find(key); found != owners_.end()) {
    if (auto existing = found->second.owner.lock()) {
      if (!candidate) {
        existing->remove_.store(false, std::memory_order_release);
      }
      return existing;
    }
    owners_.erase(found);
  }
  FtsFileOwner::Pointer owner(new FtsFileOwner(key, directory, candidate));
  owner->queue_ = shared_from_this();
  const auto parent =
      ailego::FileHelper::PathFromUtf8(key).parent_path().u8string();
  if (!parent.empty() && parent != key) {
    if (auto pit = owners_.find(parent);
        pit != owners_.end() && pit->second.directory) {
      owner->parent_ = pit->second.owner.lock();
    }
  }
  owners_[key] = Tracked{owner, owner.get(), directory};
  return owner;
}

void FtsRetirementQueue::release(FtsFileOwner *owner) {
  std::lock_guard lock(mutex_);
  auto &e = owner->entry_.front();
  if (auto it = owners_.find(e.path);
      it != owners_.end() && it->second.identity == owner) {
    owners_.erase(it);
  }
  uncharge_uncheckpointed(e);
  if (owner->remove_.load(std::memory_order_acquire)) {
    if (!e.retired && owner->file_bytes_ > 0) {
      e.bytes = owner->file_bytes_;
      e.retired = true;
      retired_bytes_.fetch_add(e.bytes, std::memory_order_relaxed);
    }
    pending_.splice(pending_.end(), owner->entry_);
  } else if (e.retired) {
    retired_bytes_.fetch_sub(e.bytes, std::memory_order_relaxed);
    e.retired = false;
  }
}

size_t FtsRetirementQueue::retry() {
  size_t removed = 0;
  std::unique_lock lock(mutex_);
  std::list<FtsFileOwner::Entry> batch;
  batch.splice(batch.end(), pending_);
  while (!batch.empty()) {
    removing_.splice(removing_.end(), batch, batch.begin());
    auto node = std::prev(removing_.end());
    const std::string target = node->path;
    const bool is_dir = node->directory;
    lock.unlock();

    Status s = hook_ ? hook_(target) : Status::OK();
    if (s.ok()) {
      std::error_code ec;
      const auto native = ailego::FileHelper::PathFromUtf8(target);
      if (is_dir) {
        std::filesystem::remove_all(native, ec);
      } else {
        std::filesystem::remove(native, ec);
      }
      if (ec) {
        s = Status::InternalError(ec.message());
      }
    }
    lock.lock();
    if (s.ok()) {
      if (node->retired) {
        retired_bytes_.fetch_sub(node->bytes, std::memory_order_relaxed);
      }
      removing_.erase(node);
      ++removed;
    } else {
      pending_.splice(pending_.end(), removing_, node);
    }
    cv_.notify_all();
  }
  return removed;
}

size_t FtsRetirementQueue::pending() const {
  std::lock_guard lock(mutex_);
  return pending_.size();
}

}  // namespace zvec::fts
