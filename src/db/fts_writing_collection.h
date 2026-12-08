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
#include <zvec/db/collection.h>
#include "db/common/durable_file.h"

namespace zvec::internal {
// Reference backend for comparisons and legacy migration fixtures.
Result<Collection::Ptr> CreateLegacyFtsCollection(
    const std::string &path, const CollectionSchema &schema,
    const CollectionOptions &options);
Status MigrateFtsWritingCollection(Collection &collection);
// Called after each applied WAL record during recovery, before open returns.
Result<Collection::Ptr> OpenWithWalReplayObserver(
    const std::string &path, const CollectionOptions &options,
    const std::function<void(uint64_t)> &on_replayed);
Status SnapshotFtsWritingCollection(Collection &collection,
                                    const std::string &destination,
                                    const DurableFile::Hook &hook = {});
}  // namespace zvec::internal
