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

#include <filesystem>
#include <string>
#include <string_view>
#include "db/common/durable_file.h"
#include "db/common/file_helper.h"
#include "db/index/common/meta.h"

namespace zvec {

// Manages isolated scalar RocksDB snapshot directories (`fts.scalar.<id>/db`)
// so recovery only removes unpublished directories bearing the owner marker.
struct ScalarIndexDirectory {
  static constexpr std::string_view kPrefix = "fts.scalar.";
  static constexpr const char *kOwner = ".zvec-scalar-v1";

  static ScalarIndexDirectory ForBlock(const std::string &segment,
                                       const BlockMeta &block) {
    if (!block.managed_scalar_directory_) {
      const auto db = FileHelper::MakeInvertIndexPath(segment, block.id());
      return {db, db};
    }
    auto root = FileHelper::MakeManagedScalarParentPath(segment, block.id());
    return {root, FileHelper::MakeManagedScalarIndexPath(segment, block.id())};
  }

  Status reserve() const {
    if (root == db) {
      return Status::OK();
    }
    auto path = ailego::FileHelper::PathFromUtf8(root);
    std::error_code ec;
    if (!std::filesystem::create_directory(path, ec)) {
      return Status::InternalError("Cannot reserve scalar directory: ", root,
                                   ": ", ec.message());
    }
    ailego::File marker;
    if (!marker.create_exclusive((path / kOwner).u8string().c_str())) {
      std::filesystem::remove(path, ec);
      return Status::InternalError("Cannot mark scalar directory: ", root);
    }
    marker.close();
    auto status = DurableFile::SyncDirectory(root);
    if (!status.ok()) {
      std::filesystem::remove(path / kOwner, ec);
      std::filesystem::remove(path, ec);
    }
    return status;
  }

  std::string root;
  std::string db;
};

}  // namespace zvec
