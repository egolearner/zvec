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

#include "version_manager.h"
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_set>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/pattern/expected.hpp>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/ailego/utility/string_helper.h>
#include <zvec/db/status.h>
#include "db/common/file_helper.h"
#include "db/common/typedef.h"
#include "db/index/common/manifest_codec.h"
#include "db/index/common/scalar_index_directory.h"
#include "db/index/common/type_helper.h"

namespace zvec {
namespace {

std::string MakeManifestCurrentPath(const std::string &dir) {
  return ailego::FileHelper::PathJoin(
      dir, std::string(GetFileName(FileID::MANIFEST_FILE)) + ".current");
}

bool ParseStrictUint64(std::string_view s, uint64_t *out) {
  if (s.empty()) {
    return false;
  }
  uint64_t v = 0;
  for (char c : s) {
    if (c < '0' || c > '9') {
      return false;
    }
    const uint64_t d = static_cast<uint64_t>(c - '0');
    if (v > (UINT64_MAX - d) / 10) {
      return false;
    }
    v = v * 10 + d;
  }
  *out = v;
  return true;
}

Status WriteStagedFile(const std::string &path, std::string_view bytes) {
  ailego::File f;
  if (!f.create(path.c_str(), bytes.size())) {
    return Status::InternalError("Failed to create staged file: ", path);
  }
  if (!bytes.empty() && f.write(bytes.data(), bytes.size()) != bytes.size()) {
    f.close();
    FileHelper::RemoveFile(path);
    return Status::InternalError("Failed to write staged file: ", path);
  }
  f.close();
  return Status::OK();
}

bool SegmentUsesCustomFts(const SegmentMeta &meta) {
  for (const auto &b : meta.persisted_blocks()) {
    if (b.fts_base_.has_value() || b.fts_writing_.has_value() ||
        b.managed_scalar_directory_) {
      return true;
    }
  }
  return false;
}

bool ParseEpochWalName(std::string_view name, uint64_t *epoch) {
  constexpr std::string_view kPre = "fts.wal.";
  constexpr std::string_view kSuf = ".wal";
  if (name.size() <= kPre.size() + kSuf.size() ||
      name.substr(0, kPre.size()) != kPre ||
      name.substr(name.size() - kSuf.size()) != kSuf) {
    return false;
  }
  return ParseStrictUint64(
      name.substr(kPre.size(), name.size() - kPre.size() - kSuf.size()), epoch);
}

bool IsFtsZftsName(std::string_view name) {
  constexpr std::string_view kSuf = ".zfts";
  if (name.size() <= kSuf.size() ||
      name.substr(name.size() - kSuf.size()) != kSuf) {
    return false;
  }
  std::string_view body = name.substr(0, name.size() - kSuf.size());
  if (body.substr(0, 8) == "fts.run.") {
    body.remove_prefix(8);
  } else if (body.substr(0, 4) == "fts.") {
    body.remove_prefix(4);
  } else {
    return false;
  }
  const size_t dot = body.find('.');
  if (dot == std::string_view::npos) {
    return false;
  }
  uint64_t a = 0;
  uint64_t b = 0;
  return ParseStrictUint64(body.substr(0, dot), &a) &&
         ParseStrictUint64(body.substr(dot + 1), &b);
}

bool IsManagedScalarDirName(std::string_view name) {
  constexpr std::string_view kPre = ScalarIndexDirectory::kPrefix;
  if (name.size() <= kPre.size() || name.substr(0, kPre.size()) != kPre) {
    return false;
  }
  uint64_t id = 0;
  return ParseStrictUint64(name.substr(kPre.size()), &id);
}

}  // namespace

bool Version::uses_custom_fts() const {
  if (use_fts_runs_ || prefer_sealed_fts_ || requires_commit_record_ ||
      writing_protocol_ != 0) {
    return true;
  }
  if (writing_segment_meta_ && SegmentUsesCustomFts(*writing_segment_meta_)) {
    return true;
  }
  for (const auto &kv : persisted_segment_metas_map_) {
    if (kv.second && SegmentUsesCustomFts(*kv.second)) {
      return true;
    }
  }
  return false;
}

Version Version::clone() const {
  Version out;
  if (schema_) {
    out.schema_ = std::make_shared<CollectionSchema>(*schema_);
  }
  out.enable_mmap_ = enable_mmap_;
  for (const auto &kv : persisted_segment_metas_map_) {
    if (kv.second) {
      out.persisted_segment_metas_map_[kv.first] =
          std::make_shared<SegmentMeta>(*kv.second);
    }
  }
  if (writing_segment_meta_) {
    out.writing_segment_meta_ =
        std::make_shared<SegmentMeta>(*writing_segment_meta_);
  }
  out.id_map_path_suffix_ = id_map_path_suffix_;
  out.delete_snapshot_path_suffix_ = delete_snapshot_path_suffix_;
  out.next_segment_id_ = next_segment_id_;
  out.use_fts_runs_ = use_fts_runs_;
  out.prefer_sealed_fts_ = prefer_sealed_fts_;
  out.requires_commit_record_ = requires_commit_record_;
  out.writing_protocol_ = writing_protocol_;
  return out;
}

Status Version::Load(const std::string &path, Version *version) {
  std::ifstream ifs;
  ailego::FileHelper::OpenIfstream(ifs, path, std::ios::binary);
  if (!ifs.is_open()) {
    LOG_ERROR("Failed to open file: %s", path.c_str());
    return Status::InternalError("Failed to open file");
  }

  // Manifests are small (kilobytes), so reading the whole file at once keeps
  // the decoder simple.
  std::ostringstream buffer;
  buffer << ifs.rdbuf();
  const std::string encoded = buffer.str();

  ManifestData manifest;
  auto status = ManifestCodec::Decode(encoded, &manifest);
  if (!status.ok()) {
    LOG_ERROR("Failed to parse manifest from file: %s", path.c_str());
    return Status::InternalError("Failed to parse manifest");
  }

  version->set_schema(*manifest.schema);

  version->set_enable_mmap(manifest.enable_mmap);

  for (auto &meta : manifest.persisted_segment_metas) {
    version->add_persisted_segment_meta(meta);
  }

  if (manifest.writing_segment_meta) {
    version->reset_writing_segment_meta(manifest.writing_segment_meta);
  }

  version->set_id_map_path_suffix(manifest.id_map_path_suffix);
  version->set_delete_snapshot_path_suffix(
      manifest.delete_snapshot_path_suffix);

  version->set_next_segment_id(manifest.next_segment_id);
  version->set_use_fts_runs(manifest.use_fts_runs);
  version->set_prefer_sealed_fts(manifest.prefer_sealed_fts);
  version->set_requires_commit_record(manifest.requires_commit_record);
  version->set_writing_protocol(manifest.writing_protocol);

  return Status::OK();
}

Status Version::Save(const std::string &path, const Version &version) {
  std::ofstream ofs;
  ailego::FileHelper::OpenOfstream(ofs, path, std::ios::binary);
  if (!ofs.is_open()) {
    LOG_ERROR("Failed to open file: %s, err: %s", path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return Status::InternalError("Failed to open file: %s", path.c_str());
  }

  ManifestData manifest;
  manifest.schema = std::make_shared<CollectionSchema>(version.schema());
  manifest.enable_mmap = version.enable_mmap();
  manifest.persisted_segment_metas = version.persisted_segment_metas();
  manifest.writing_segment_meta = version.writing_segment_meta();
  manifest.id_map_path_suffix = version.id_map_path_suffix();
  manifest.delete_snapshot_path_suffix = version.delete_snapshot_path_suffix();
  manifest.next_segment_id = version.next_segment_id();
  manifest.use_fts_runs = version.use_fts_runs();
  manifest.prefer_sealed_fts = version.prefer_sealed_fts();
  manifest.requires_commit_record = version.requires_commit_record();
  manifest.writing_protocol = version.writing_protocol();

  std::string encoded;
  auto status = ManifestCodec::Encode(manifest, &encoded);
  if (!status.ok()) {
    LOG_ERROR("Failed to serialize manifest to file: %s", path.c_str());
    return Status::InternalError("Failed to serialize manifest to file");
  }

  ofs.write(encoded.data(), static_cast<std::streamsize>(encoded.size()));
  if (!ofs.good()) {
    LOG_ERROR("Failed to serialize manifest to file: %s", path.c_str());
    return Status::InternalError("Failed to serialize manifest to file");
  }

  return Status::OK();
}

std::string Version::to_string() const {
  std::ostringstream oss;
  oss << "Version{" << "schema:" << (schema_ ? schema_->to_string() : "null")
      << ",persisted_segment_metas:[";

  size_t i = 0;
  for (const auto &pair : persisted_segment_metas_map_) {
    if (i > 0) oss << ",";
    oss << pair.second->to_string();
    ++i;
  }

  oss << "],writing_segment_meta:";
  if (writing_segment_meta_) {
    oss << writing_segment_meta_->to_string();
  } else {
    oss << "null";
  }

  oss << ",id_map_path_suffix:" << id_map_path_suffix_
      << ",delete_snapshot_path_suffix:" << delete_snapshot_path_suffix_
      << ",next_segment_id:" << next_segment_id_
      << ",enable_mmap:" << enable_mmap_ << "}";
  return oss.str();
}

std::string Version::to_string_formatted(int indent_level) const {
  std::ostringstream oss;
  oss << indent(indent_level) << "Version{\n"
      << indent(indent_level + 1) << "schema: ";

  if (schema_) {
    oss << "\n" << schema_->to_string_formatted(indent_level + 2) << "\n";
  } else {
    oss << "null\n";
  }

  oss << indent(indent_level + 1) << "persisted_segment_metas: [\n";

  size_t i = 0;
  for (const auto &pair : persisted_segment_metas_map_) {
    oss << pair.second->to_string_formatted(indent_level + 2);
    if (i < persisted_segment_metas_map_.size() - 1) {
      oss << ",";
    }
    oss << "\n";
    ++i;
  }

  oss << "\n"
      << indent(indent_level + 1) << "],\n"
      << indent(indent_level + 1) << "writing_segment_meta: ";

  if (writing_segment_meta_) {
    oss << "\n"
        << writing_segment_meta_->to_string_formatted(indent_level + 2) << "\n";
  } else {
    oss << "null\n";
  }

  oss << indent(indent_level + 1)
      << "id_map_path_suffix: " << id_map_path_suffix_ << ",\n"
      << indent(indent_level + 1)
      << "delete_snapshot_path_suffix: " << delete_snapshot_path_suffix_
      << ",\n"
      << indent(indent_level + 1) << "next_segment_id: " << next_segment_id_
      << "\n"
      << indent(indent_level + 1) << "enable_mmap: " << enable_mmap_ << "\n"
      << indent(indent_level) << "}";
  return oss.str();
}

Result<VersionManager::Ptr> VersionManager::Recovery(const std::string &path) {
  namespace fs = std::filesystem;
  auto u8path = ailego::FileHelper::PathFromUtf8(path);
  if (!fs::exists(u8path)) {
    LOG_ERROR("VersionManager::Recovery: path %s does not exist", path.c_str());
    return tl::make_unexpected(
        Status::NotFound("path ", path, " does not exist"));
  }
  if (!fs::is_directory(u8path)) {
    LOG_ERROR("VersionManager::Recovery: path %s is not a directory",
              path.c_str());
    return tl::make_unexpected(
        Status::InvalidArgument("path", path, " is not a directory"));
  }

  std::string prefix = GetFileName(FileID::MANIFEST_FILE);
  std::string manifest_pattern = "^" + prefix + R"(\.(\d+)$)";
  std::regex regex(manifest_pattern);
  std::smatch match;

  uint64_t max_id = UINT64_MAX;
  std::string version_path;
  bool has_current = false;

  const std::string cur_ptr_path = MakeManifestCurrentPath(path);
  auto cur_u8 = ailego::FileHelper::PathFromUtf8(cur_ptr_path);
  if (fs::exists(cur_u8)) {
    std::ifstream ifs;
    ailego::FileHelper::OpenIfstream(ifs, cur_ptr_path, std::ios::binary);
    if (!ifs.is_open()) {
      return tl::make_unexpected(
          Status::InternalError("Failed to open manifest.current"));
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string raw = ss.str();
    while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r')) {
      raw.pop_back();
    }
    if (!ParseStrictUint64(raw, &max_id)) {
      return tl::make_unexpected(
          Status::InternalError("Malformed manifest.current"));
    }
    version_path =
        FileHelper::MakeFilePath(path, FileID::MANIFEST_FILE, max_id);
    if (!fs::is_regular_file(ailego::FileHelper::PathFromUtf8(version_path))) {
      return tl::make_unexpected(
          Status::NotFound("Referenced manifest file missing: ", version_path));
    }
    has_current = true;
  } else {
    for (const auto &entry : fs::directory_iterator(u8path)) {
      if (entry.is_regular_file()) {
        std::string filename = entry.path().filename().u8string();
        if (std::regex_match(filename, match, regex)) {
          uint64_t id = std::stoull(match[1].str());
          if (id > max_id || max_id == UINT64_MAX) {
            max_id = id;
            version_path = entry.path().u8string();
          }
        }
      }
    }
  }

  if (max_id == UINT64_MAX) {
    LOG_ERROR("Failed to find the version file in collction_path(%s)",
              path.c_str());
    return tl::make_unexpected(
        Status::NotFound("Failed to find the version file"));
  }

  Version version;
  auto s = Version::Load(version_path, &version);
  CHECK_RETURN_STATUS_EXPECTED(s);

  VersionManager::Ptr manager = VersionManager::Ptr(
      new VersionManager(path, version, max_id + 1, has_current));

  return manager;
}

Result<VersionManager::Ptr> VersionManager::Create(
    const std::string &path, const Version &initial_version) {
  VersionManager::Ptr manager =
      VersionManager::Ptr(new VersionManager(path, initial_version));
  return manager;
}

VersionManager::VersionManager(const std::string &path,
                               const Version &initial_version,
                               uint64_t version_id, bool has_current_pointer)
    : path_(path),
      current_version_(initial_version),
      version_id_(version_id),
      has_current_pointer_(has_current_pointer),
      fts_retirement_(fts::FtsRetirementQueue::ForDirectory(path)) {}

Version VersionManager::get_current_version() {
  std::lock_guard lock(mtx_);
  return current_version_;
}

Status VersionManager::apply(const Version &version) {
  std::lock_guard lock(mtx_);
  current_version_ = version;
  return Status::OK();
}

Status VersionManager::reset_writing_segment_meta(SegmentMeta::Ptr meta) {
  std::lock_guard lock(mtx_);
  current_version_.reset_writing_segment_meta(meta);
  return Status::OK();
}

Status VersionManager::add_persisted_segment_meta(SegmentMeta::Ptr meta) {
  std::lock_guard lock(mtx_);
  return current_version_.add_persisted_segment_meta(meta);
}

Status VersionManager::remove_persisted_segment_meta(SegmentID id) {
  std::lock_guard lock(mtx_);
  return current_version_.remove_persisted_segment_meta(id);
}

Status VersionManager::flush() {
  Version snapshot;
  bool use_durable = false;
  {
    std::lock_guard lock(mtx_);
    use_durable = has_current_pointer_ || current_version_.uses_custom_fts();
    if (use_durable) {
      snapshot = current_version_.clone();
    } else {
      std::string current_path;
      if (version_id_ != 0) {
        current_path = FileHelper::MakeFilePath(path_, FileID::MANIFEST_FILE,
                                                version_id_ - 1);
      }
      auto s = Version::Save(
          FileHelper::MakeFilePath(path_, FileID::MANIFEST_FILE, version_id_++),
          current_version_);
      CHECK_RETURN_STATUS(s);
      if (!current_path.empty()) {
        FileHelper::RemoveFile(current_path);
      }
      return Status::OK();
    }
  }
  return commit(snapshot);
}

Status VersionManager::commit(const Version &candidate,
                              const DurableFile::Hook &hook) {
  std::lock_guard lock(mtx_);
  if (requires_recovery_.load(std::memory_order_acquire)) {
    return Status::FailedPrecondition(
        "Collection requires recovery after uncertain manifest commit");
  }
  const std::string cur_ptr = MakeManifestCurrentPath(path_);
  // When upgrading a legacy collection that has an existing manifest.<prev>
  // but no manifest.current yet, anchor manifest.current to <prev> first so an
  // interrupted custom manifest publish cannot hijack recovery.
  if (!has_current_pointer_ && version_id_ > 0 && candidate.uses_custom_fts()) {
    auto res = DurableFile::Replace(cur_ptr, std::to_string(version_id_ - 1));
    if (!res.status.ok()) {
      return res.status;
    }
    has_current_pointer_ = true;
  }

  uint64_t next_id = version_id_;
  while (FileHelper::FileExists(
      FileHelper::MakeFilePath(path_, FileID::MANIFEST_FILE, next_id))) {
    ++next_id;
  }
  const std::string target_manifest =
      FileHelper::MakeFilePath(path_, FileID::MANIFEST_FILE, next_id);
  const std::string staged_manifest = target_manifest + ".tmp";

  ManifestData md;
  md.schema = std::make_shared<CollectionSchema>(candidate.schema());
  md.enable_mmap = candidate.enable_mmap();
  md.persisted_segment_metas = candidate.persisted_segment_metas();
  md.writing_segment_meta = candidate.writing_segment_meta();
  md.id_map_path_suffix = candidate.id_map_path_suffix();
  md.delete_snapshot_path_suffix = candidate.delete_snapshot_path_suffix();
  md.next_segment_id = candidate.next_segment_id();
  md.use_fts_runs = candidate.use_fts_runs();
  md.prefer_sealed_fts = candidate.prefer_sealed_fts();
  md.requires_commit_record =
      candidate.requires_commit_record() || candidate.uses_custom_fts();
  md.writing_protocol = candidate.writing_protocol();

  std::string encoded;
  auto s = ManifestCodec::Encode(md, &encoded);
  if (!s.ok()) {
    return s;
  }
  s = WriteStagedFile(staged_manifest, encoded);
  if (!s.ok()) {
    return s;
  }
  auto pub = DurableFile::PublishNew(staged_manifest, target_manifest, hook);
  if (!pub.status.ok()) {
    if (pub.renamed) {
      FileHelper::RemoveFile(target_manifest);
    } else {
      FileHelper::RemoveFile(staged_manifest);
    }
    return pub.status;
  }

  auto swap = DurableFile::Replace(cur_ptr, std::to_string(next_id), hook);
  if (!swap.status.ok()) {
    if (swap.renamed) {
      requires_recovery_.store(true, std::memory_order_release);
    } else {
      FileHelper::RemoveFile(target_manifest);
    }
    return swap.status;
  }

  const bool had_prev = version_id_ > 0;
  const std::string prev_manifest =
      had_prev ? FileHelper::MakeFilePath(path_, FileID::MANIFEST_FILE,
                                          version_id_ - 1)
               : std::string();
  current_version_ = candidate.clone();
  current_version_.set_requires_commit_record(md.requires_commit_record);
  version_id_ = next_id + 1;
  has_current_pointer_ = true;
  if (had_prev && prev_manifest != target_manifest) {
    FileHelper::RemoveFile(prev_manifest);
  }
  return Status::OK();
}

Status VersionManager::reclaim_unreferenced_files() {
  namespace fs = std::filesystem;
  Version snapshot;
  uint64_t live_manifest_id = 0;
  bool has_cur = false;
  {
    std::lock_guard lock(mtx_);
    snapshot = current_version_.clone();
    live_manifest_id = version_id_ > 0 ? version_id_ - 1 : 0;
    has_cur = has_current_pointer_;
  }
  if (fts_retirement_) {
    fts_retirement_->retry();
  }

  std::error_code ec;
  const auto root_u8 = ailego::FileHelper::PathFromUtf8(path_);
  if (has_cur && fs::is_directory(root_u8, ec)) {
    const std::string prefix = std::string(GetFileName(FileID::MANIFEST_FILE));
    const std::string live_name =
        prefix + "." + std::to_string(live_manifest_id);
    for (const auto &entry : fs::directory_iterator(root_u8, ec)) {
      auto st = entry.symlink_status(ec);
      if (ec || fs::is_symlink(st) || !fs::is_regular_file(st)) {
        continue;
      }
      const std::string name = entry.path().filename().u8string();
      if (name.rfind(prefix + ".", 0) != 0 || name == prefix + ".current" ||
          name == live_name) {
        continue;
      }
      std::string_view rest(name.data() + prefix.size() + 1,
                            name.size() - prefix.size() - 1);
      uint64_t id = 0;
      const bool is_tmp =
          rest.size() > 4 && rest.substr(rest.size() - 4) == ".tmp";
      if (is_tmp || ParseStrictUint64(rest, &id)) {
        fs::remove(entry.path(), ec);
      }
    }
  }

  auto cleanup_segment = [&](const SegmentMeta &seg, bool is_writing) {
    const std::string seg_dir = FileHelper::MakeSegmentPath(path_, seg.id());
    const auto seg_u8 = ailego::FileHelper::PathFromUtf8(seg_dir);
    if (!fs::is_directory(seg_u8, ec)) {
      return;
    }
    // Clean .fts-tmp staging dir if it is a real directory.
    const auto tmp_u8 =
        ailego::FileHelper::PathFromUtf8(FileHelper::MakeFtsTmpDir(seg_dir));
    auto tmp_st = fs::symlink_status(tmp_u8, ec);
    if (!ec && !fs::is_symlink(tmp_st) && fs::is_directory(tmp_st)) {
      fs::remove_all(tmp_u8, ec);
    }

    std::unordered_set<std::string> keep_files;
    std::unordered_set<std::string> keep_scalar_dirs;
    bool has_writing_epoch = false;
    uint64_t min_wal_epoch = 0;
    for (const auto &b : seg.persisted_blocks()) {
      if (b.fts_base_.has_value()) {
        keep_files.insert(ailego::FileHelper::PathFromUtf8(
                              FileHelper::MakeFtsCustomPath(
                                  seg_dir, b.id(), b.fts_base_->generation))
                              .filename()
                              .u8string());
      }
      if (b.fts_writing_.has_value()) {
        has_writing_epoch = true;
        min_wal_epoch = b.fts_writing_->wal_epoch;
        for (const auto &r : b.fts_writing_->runs) {
          keep_files.insert(
              ailego::FileHelper::PathFromUtf8(
                  FileHelper::MakeFtsRunPath(seg_dir, b.id(), r.generation))
                  .filename()
                  .u8string());
        }
      }
      if (b.managed_scalar_directory_) {
        keep_scalar_dirs.insert(std::string(ScalarIndexDirectory::kPrefix) +
                                std::to_string(b.id()));
      }
    }

    auto retire_entry = [&](const fs::path &p, bool is_dir) {
      if (fts_retirement_) {
        auto own = fts_retirement_->track(p.u8string(), is_dir, false);
        if (own) {
          own->retire();
        }
      } else if (is_dir) {
        fs::remove_all(p, ec);
      } else {
        fs::remove(p, ec);
      }
    };

    for (const auto &entry : fs::directory_iterator(seg_u8, ec)) {
      auto st = entry.symlink_status(ec);
      if (ec || fs::is_symlink(st)) {
        continue;
      }
      const std::string name = entry.path().filename().u8string();
      if (fs::is_regular_file(st)) {
        if (IsFtsZftsName(name) && keep_files.count(name) == 0) {
          retire_entry(entry.path(), false);
          continue;
        }
        uint64_t epoch = 0;
        if (ParseEpochWalName(name, &epoch)) {
          if (!is_writing || (has_writing_epoch && epoch < min_wal_epoch)) {
            retire_entry(entry.path(), false);
          }
        }
      } else if (fs::is_directory(st) && IsManagedScalarDirName(name) &&
                 keep_scalar_dirs.count(name) == 0) {
        auto marker = entry.path() / ScalarIndexDirectory::kOwner;
        auto mst = fs::symlink_status(marker, ec);
        if (!ec && !fs::is_symlink(mst) && fs::is_regular_file(mst)) {
          retire_entry(entry.path(), true);
        }
      }
    }
  };

  for (const auto &seg : snapshot.persisted_segment_metas()) {
    if (seg) {
      cleanup_segment(*seg, false);
    }
  }
  if (snapshot.writing_segment_meta()) {
    cleanup_segment(*snapshot.writing_segment_meta(), true);
  }
  if (fts_retirement_) {
    fts_retirement_->retry();
  }
  return Status::OK();
}


}  // namespace zvec