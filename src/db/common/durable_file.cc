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

#include "durable_file.h"
#include <filesystem>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/utility/file_helper.h>

#if defined(_WIN32) || defined(_WIN64)
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#endif

namespace zvec {
namespace {

Status IoError(const char *op, const std::string &path) {
  return {StatusCode::UNAVAILABLE, std::string(op) + " failed for " + path};
}

Status Before(const DurableFile::Hook &hook, DurableFile::Stage stage,
              const std::string &path) {
  return hook ? hook(stage, path) : Status::OK();
}

#if !defined(_WIN32) && !defined(_WIN64)
Status SyncPath(const std::string &path, int flags) {
  const auto native = ailego::FileHelper::PathFromUtf8(path);
  int fd = -1;
  do {
    fd = ::open(native.c_str(), O_RDONLY | O_CLOEXEC | flags);
  } while (fd < 0 && errno == EINTR);
  if (fd < 0) {
    return IoError("Open for sync", path);
  }
  int rc = 0;
  do {
    rc = ::fsync(fd);
  } while (rc < 0 && errno == EINTR);
  const int saved = errno;
  ::close(fd);
  if (rc != 0) {
#if defined(__ANDROID__)
    if ((flags & O_DIRECTORY) != 0 &&
        (saved == EINVAL || saved == EROFS || saved == EPERM)) {
      return Status::OK();
    }
#endif
    (void)saved;
    return IoError("Sync", path);
  }
  return Status::OK();
}
#endif

}  // namespace

DurableFile::Outcome DurableFile::Replace(const std::string &destination,
                                          std::string_view contents,
                                          const Hook &hook) {
  auto status = Before(hook, Stage::kWrite, destination);
  if (!status.ok()) {
    return {status, false};
  }
  const std::string pending = destination + ".pending";
  ailego::File file;
  if (!file.create(pending, 0) ||
      file.write(contents.data(), contents.size()) != contents.size()) {
    return {IoError("Write", pending), false};
  }
  file.close();
  return PublishPrepared(pending, destination, hook);
}

DurableFile::Outcome DurableFile::PublishPrepared(
    const std::string &prepared, const std::string &destination,
    const Hook &hook) {
  return Publish(prepared, destination, hook, true);
}

DurableFile::Outcome DurableFile::PublishNew(const std::string &prepared,
                                             const std::string &destination,
                                             const Hook &hook) {
  return Publish(prepared, destination, hook, false);
}

Status DurableFile::InstallNew(const std::string &prepared,
                               const std::string &destination) {
  if (ailego::FileHelper::RenameNoReplace(prepared, destination)) {
    return Status::OK();
  }
#if !defined(_WIN32) && !defined(_WIN64)
  std::error_code ec;
  std::filesystem::create_hard_link(
      ailego::FileHelper::PathFromUtf8(prepared),
      ailego::FileHelper::PathFromUtf8(destination), ec);
  if (!ec) {
    return Status::OK();
  }
#endif
  return IoError("Publish new file", destination);
}

DurableFile::Outcome DurableFile::Publish(const std::string &prepared,
                                          const std::string &destination,
                                          const Hook &hook, bool replace) {
  const auto src = ailego::FileHelper::PathFromUtf8(prepared);
  const auto dst = ailego::FileHelper::PathFromUtf8(destination);
  if (src == dst || (replace && src.parent_path() != dst.parent_path())) {
    return {Status::InvalidArgument("Invalid publication paths"), false};
  }
  auto status = Before(hook, Stage::kFileSync, destination);
  if (status.ok()) {
    status = Sync(prepared);
  }
  if (!status.ok()) {
    return {status, false};
  }
  status = Before(hook, Stage::kRename, destination);
  if (!status.ok()) {
    return {status, false};
  }
  if (!replace) {
    status = InstallNew(prepared, destination);
    if (!status.ok()) {
      return {status, false};
    }
  } else {
#if defined(_WIN32) || defined(_WIN64)
    if (!::MoveFileExW(src.c_str(), dst.c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
      return {IoError("Rename", destination), true};
    }
#else
    std::error_code ec;
    std::filesystem::rename(src, dst, ec);
    if (ec) {
      return {IoError("Rename", destination), false};
    }
#endif
  }
  status = Before(hook, Stage::kDirectorySync, destination);
  if (!status.ok()) {
    return {status, true};
  }
  const auto parent =
      dst.has_parent_path() ? dst.parent_path() : std::filesystem::path(".");
  status = SyncDirectory(parent.u8string());
  return {status, true};
}

Status DurableFile::SyncDirectory(const std::string &path) {
#if defined(_WIN32) || defined(_WIN64)
  const auto native = ailego::FileHelper::PathFromUtf8(path);
  HANDLE dir = ::CreateFileW(
      native.c_str(), GENERIC_WRITE | FILE_READ_ATTRIBUTES,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
      OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
  if (dir == INVALID_HANDLE_VALUE) {
    return IoError("Open directory", path);
  }
  BY_HANDLE_FILE_INFORMATION info{};
  wchar_t fs_name[MAX_PATH]{};
  Status status;
  if (!::GetFileInformationByHandle(dir, &info) ||
      !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
      !::GetVolumeInformationByHandleW(dir, nullptr, 0, nullptr, nullptr,
                                       nullptr, fs_name, MAX_PATH)) {
    status = IoError("Inspect directory", path);
  } else if (::CompareStringOrdinal(fs_name, -1, L"NTFS", -1, TRUE) !=
             CSTR_EQUAL) {
    status =
        Status::NotSupported("FTS directory synchronization requires NTFS");
  } else if (!::FlushFileBuffers(dir)) {
    status = IoError("Directory sync", path);
  }
  ::CloseHandle(dir);
  return status;
#else
  return SyncPath(path, O_DIRECTORY);
#endif
}

Status DurableFile::Sync(const std::string &path) {
#if defined(_WIN32) || defined(_WIN64)
  ailego::File file;
  if (!file.open(path, false) || !file.flush()) {
    return IoError("File sync", path);
  }
  return Status::OK();
#else
  return SyncPath(path, 0);
#endif
}

}  // namespace zvec
