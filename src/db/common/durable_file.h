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
#include <string>
#include <string_view>
#include <zvec/db/status.h>

namespace zvec {

// Internal durable publication boundary called under the database writer lock.
// Hooks provide instance-local fault injection prior to each I/O stage.
class DurableFile {
 public:
  enum class Stage { kWrite, kFileSync, kRename, kDirectorySync, kOpenReader };
  using Hook = std::function<Status(Stage, const std::string &)>;
  struct Outcome {
    Status status;
    // True if the rename may already be visible; callers must retain both
    // generations and stop dependent writes until reopen resolves authority.
    bool renamed{false};
  };

  static Outcome Replace(const std::string &destination,
                         std::string_view contents, const Hook &hook = {});
  static Outcome PublishPrepared(const std::string &prepared,
                                 const std::string &destination,
                                 const Hook &hook = {});
  static Outcome PublishNew(const std::string &prepared,
                            const std::string &destination,
                            const Hook &hook = {});
  static Status InstallNew(const std::string &prepared,
                           const std::string &destination);
  static Status Sync(const std::string &path);
  static Status SyncDirectory(const std::string &path);

 private:
  static Outcome Publish(const std::string &prepared,
                         const std::string &destination, const Hook &hook,
                         bool replace);
};

}  // namespace zvec
