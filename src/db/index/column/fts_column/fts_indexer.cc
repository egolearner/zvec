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

#include "fts_indexer.h"
#include <atomic>
#include <filesystem>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/doc.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "fts_rocksdb_merge.h"
#include "fts_utils.h"

namespace zvec {

FtsIndexer::~FtsIndexer() {
  close();
}

FtsIndexer::Ptr FtsIndexer::CreateAndOpen(
    const std::string &working_dir, const FieldSchemaPtrList &fts_fields,
    bool create, bool read_only,
    const fts::FtsRetirementQueue::Pointer &retirement) {
  auto indexer = std::make_shared<FtsIndexer>(working_dir);
  if (retirement) {
    indexer->file_owner_ = retirement->track(working_dir, true, create);
  }
  auto s = indexer->open(fts_fields, create, read_only);
  if (!s.ok()) {
    return nullptr;
  }
  if (create && indexer->file_owner_) {
    indexer->file_owner_->preserve();
  }
  return indexer;
}

Result<FtsIndexer::Ptr> FtsIndexer::AdoptCustom(
    const CustomTarget &target, const FieldSchemaPtrList &fields,
    fts::FtsSealResult sealed) {
  if (sealed.fields.size() != fields.size()) {
    return tl::make_unexpected(
        Status::InternalError("Custom FTS field count mismatch"));
  }
  auto indexer = std::make_shared<FtsIndexer>(sealed.path);
  indexer->file_owner_ = std::move(sealed.owner);
  indexer->container_ = std::move(sealed.container);
  BlockMeta bm = target.block;
  bm.fts_base_ = sealed.descriptor;
  bm.fts_writing_.reset();
  indexer->custom_block_ = std::move(bm);
  for (size_t i = 0; i < fields.size(); ++i) {
    const auto &fm = sealed.fields[i]->metadata();
    if (fm.name != fields[i]->name() ||
        fm.analysis_identity != fts::MakeFtsAnalysisIdentity(*fields[i])) {
      return tl::make_unexpected(
          Status::InternalError("Custom FTS field schema mismatch: ", fm.name));
    }
    auto col = std::make_shared<fts::FtsColumnIndexer>();
    FTS_TRY_RES(
        col->open_reader(sealed.fields[i]).has_value()
            ? Status::OK()
            : Status::InternalError("Failed to open custom FTS reader"));
    indexer->indexers_[fm.name] = std::move(col);
  }
  return indexer;
}

Result<FtsIndexer::Ptr> FtsIndexer::OpenCustom(
    const CustomTarget &target, const FieldSchemaPtrList &fields,
    const fts::FtsRetirementQueue::Pointer &retirement) {
  if (!target.block.fts_base_.has_value()) {
    return tl::make_unexpected(
        Status::InvalidArgument("BlockMeta has no custom FTS base descriptor"));
  }
  const auto &desc = *target.block.fts_base_;
  if (desc.minimum_reader_version > fts::format::kContainerVersion ||
      desc.format_version != fts::format::kContainerVersion ||
      desc.required_features != 0) {
    return tl::make_unexpected(
        Status::NotSupported("Unsupported custom FTS base version/features"));
  }
  std::string path = FileHelper::MakeFtsCustomPath(
      target.segment_path, target.block.id(), desc.generation);
  auto owner = retirement ? retirement->track(path, false, false) : nullptr;
  FTS_ASSIGN(cw,
             fts::FtsContainerReader::Open(path, target.enable_mmap, owner));
  const auto &m = cw->metadata();
  if (m.parent_row_begin.has_value() || m.base_id != desc.base_id ||
      m.generation != desc.generation || m.block_id != target.block.id() ||
      m.segment_id != target.segment_id || m.row_count != desc.row_count ||
      cw->metadata_digest() != desc.metadata_digest ||
      m.fields.size() != fields.size()) {
    return tl::make_unexpected(Status::InternalError(
        "Custom FTS container metadata mismatch: ", path));
  }
  std::vector<fts::FtsFieldReader::Pointer> frs;
  frs.reserve(fields.size());
  for (uint32_t i = 0; i < fields.size(); ++i) {
    FTS_ASSIGN(fr, fts::FtsFieldReader::Open(cw, i));
    frs.push_back(std::move(fr));
  }
  return AdoptCustom(
      target, fields,
      {std::move(path), desc, std::move(cw), std::move(owner), std::move(frs)});
}

Result<FtsIndexer::Ptr> FtsIndexer::PrepareGeneration(
    const CustomTarget &target, const FieldSchemaPtrList &fields,
    const fts::FtsRetirementQueue::Pointer &retirement,
    const FieldBuilder &build, bool verify_output,
    const DurableFile::Hook &hook) {
  static std::atomic<uint64_t> gen_seq{1};
  uint64_t gen =
      target.block.fts_base_ && target.block.fts_base_->generation > 0
          ? target.block.fts_base_->generation + 1
          : gen_seq.fetch_add(1, std::memory_order_relaxed);
  while (FileHelper::FileExists(FileHelper::MakeFtsCustomPath(
      target.segment_path, target.block.id(), gen))) {
    ++gen;
  }
  FTS_ASSIGN(tmp, fts::FtsTempDir::Create(
                      FileHelper::MakeFtsTmpDir(target.segment_path)));
  const std::string staged = tmp->next_file(".zfts");
  FTS_ASSIGN(cw, fts::FtsContainerWriter::Create(staged));
  fts::format::Metadata meta;
  meta.base_id = fts::format::NewIdentity();
  meta.generation = gen;
  meta.block_id = target.block.id();
  meta.segment_id = target.segment_id;
  meta.row_count = target.block.doc_count();
  for (uint32_t i = 0; i < fields.size(); ++i) {
    fts::format::FieldMetadata fm;
    fm.id = fts::format::NewIdentity();
    fm.name = fields[i]->name();
    fm.analysis_identity = fts::MakeFtsAnalysisIdentity(*fields[i]);
    FTS_ASSIGN(built, build(std::move(fm), cw.get(), i));
    meta.fields.push_back(std::move(built));
  }
  fts::format::Digest digest{};
  FTS_TRY_RES(cw->finish(meta, &digest));
  cw.reset();
  FTS_ASSIGN(sealed, fts::PublishSealedFtsContainer(
                         staged, target.segment_path, target.block.id(), gen,
                         target.enable_mmap, meta, digest, retirement,
                         verify_output, hook));
  return AdoptCustom(target, fields, std::move(sealed));
}

Result<FtsIndexer::Ptr> FtsIndexer::PrepareMerged(
    const CustomTarget &target, const FieldSchemaPtrList &fields,
    size_t segment_count, const OpenMergeSource &open_source,
    const roaring::Roaring &deletions, fts::FtsMergePolicy policy,
    const fts::FtsRetirementQueue::Pointer &retirement, bool verify_output,
    const DurableFile::Hook &hook) {
  FTS_ASSIGN(tmp, fts::FtsTempDir::Create(
                      FileHelper::MakeFtsTmpDir(target.segment_path)));
  return PrepareGeneration(
      target, fields, retirement,
      [&](fts::format::FieldMetadata fm, fts::FtsContainerWriter *cw,
          uint32_t ord) -> Result<fts::format::FieldMetadata> {
        std::vector<fts::FtsFieldSource::Ptr> inputs;
        inputs.reserve(segment_count);
        for (size_t s = 0; s < segment_count; ++s) {
          FTS_ASSIGN(src, open_source(s, fields[ord]));
          inputs.push_back(std::move(src));
        }
        return fts::MergeFtsField(inputs, deletions, policy, std::move(fm), cw,
                                  ord, tmp);
      },
      verify_output, hook);
}

Result<fts::FtsFieldSource::Ptr> FtsIndexer::open_source(
    const FieldSchema &field, uint32_t rows,
    const fts::FtsPresenceSource &presence) const {
  auto col = get(field.name());
  if (!col) {
    return tl::make_unexpected(
        Status::NotFound("FTS field not found: ", field.name()));
  }
  return col->custom_field()
             ? fts::OpenCustomFtsFieldSource(col->custom_field())
             : fts::OpenLegacyFtsFieldSource(
                   fts_ctx_, field.name(), fts::MakeFtsAnalysisIdentity(field),
                   rows, presence);
}

Result<FtsIndexer::Ptr> FtsIndexer::prepare_custom(
    const CustomTarget &target, const FieldSchemaPtrList &fields,
    const fts::FtsRetirementQueue::Pointer &retirement,
    const std::function<fts::FtsPresenceSource(const std::string &)>
        &presence_factory,
    bool verify_output, const DurableFile::Hook &hook) const {
  if (!fts_ctx_ || !fts_ctx_->db_) {
    return tl::make_unexpected(
        Status::InvalidArgument("prepare_custom requires legacy RocksDB FTS"));
  }
  std::shared_ptr<const rocksdb::Snapshot> snap(
      fts_ctx_->db_->GetSnapshot(),
      [ctx = fts_ctx_](const rocksdb::Snapshot *s) {
        if (s && ctx->db_) {
          ctx->db_->ReleaseSnapshot(s);
        }
      });
  roaring::Roaring empty_del;
  return PrepareMerged(
      target, fields, 1,
      [&](size_t, const FieldSchema::Ptr &f) {
        return fts::OpenLegacyFtsFieldSource(
            fts_ctx_, f->name(), fts::MakeFtsAnalysisIdentity(*f),
            target.block.doc_count(),
            presence_factory ? presence_factory(f->name())
                             : fts::FtsPresenceSource{},
            snap.get());
      },
      empty_del, fts::FtsMergePolicy::kRewrite, retirement, verify_output,
      hook);
}

Status FtsIndexer::open(const FieldSchemaPtrList &fts_fields, bool create,
                        bool read_only) {
  if (fts_fields.empty()) {
    return Status::OK();
  }

  // Collect CF names and per-CF merge operators.
  std::vector<std::string> cf_names;
  std::unordered_map<std::string, std::shared_ptr<rocksdb::MergeOperator>>
      per_cf_merge_ops;

  for (const auto &field : fts_fields) {
    const auto &name = field->name();
    cf_names.push_back(name);
    cf_names.push_back(name + kFtsPositionsSuffix);

    per_cf_merge_ops[name] = std::make_shared<fts::FtsPostingsMerge>();
    per_cf_merge_ops[name + kFtsMaxTfSuffix] =
        std::make_shared<fts::FtsMaxTfMerge>();

    if (create) {
      cf_names.push_back(name + kFtsTfSuffix);
      cf_names.push_back(name + kFtsMaxTfSuffix);
      cf_names.push_back(name + kFtsDocLenSuffix);
    }
  }
  cf_names.push_back(kFtsStatCfName);

  fts_ctx_ = std::make_shared<RocksdbContext>();
  Status s;

  if (create) {
    s = fts_ctx_->create(RocksdbContext::Args{working_dir_, cf_names, nullptr,
                                              per_cf_merge_ops, true});
  } else {
    // Auto-discover existing CFs via ListColumnFamilies (empty column_names).
    s = fts_ctx_->open(
        RocksdbContext::Args{working_dir_, {}, nullptr, per_cf_merge_ops, true},
        read_only);
  }
  if (!s.ok()) {
    LOG_ERROR("FtsIndexer: failed to %s RocksDB at [%s]: %s",
              create ? "create" : "open", working_dir_.c_str(),
              s.message().c_str());
    fts_ctx_.reset();
    return s;
  }

  auto *stat_cf = fts_ctx_->get_cf(kFtsStatCfName);

  for (const auto &field : fts_fields) {
    const auto &name = field->name();
    auto *postings_cf = fts_ctx_->get_cf(name);
    auto *positions_cf = fts_ctx_->get_cf(name + kFtsPositionsSuffix);
    auto *term_freq_cf = fts_ctx_->get_cf(name + kFtsTfSuffix);
    auto *max_tf_cf = fts_ctx_->get_cf(name + kFtsMaxTfSuffix);
    auto *doc_len_cf = fts_ctx_->get_cf(name + kFtsDocLenSuffix);

    auto indexer = std::make_shared<fts::FtsColumnIndexer>();
    auto ret = indexer->open(field, fts_ctx_.get(), postings_cf, positions_cf,
                             term_freq_cf, max_tf_cf, doc_len_cf, stat_cf);
    if (!ret.has_value()) {
      LOG_ERROR("FtsIndexer: FtsColumnIndexer::open failed for field[%s]: %s",
                name.c_str(), ret.error().message().c_str());
      return Status::InternalError("FtsIndexer: open field failed: ", name, " ",
                                   ret.error().message());
    }

    if (!term_freq_cf) {
      // $TF is removed first when sealing; this field cannot accept writes.
      indexer->reset_side_cfs();
    }
    indexers_[name] = indexer;
  }

  return Status::OK();
}

fts::FtsColumnIndexerPtr FtsIndexer::get(const std::string &field_name) const {
  auto it = indexers_.find(field_name);
  return it != indexers_.end() ? it->second : nullptr;
}

Status FtsIndexer::flush() {
  for (const auto &[name, indexer] : indexers_) {
    auto ret = indexer->flush();
    if (!ret.has_value()) {
      return Status::InternalError("FtsIndexer: flush failed: ", name, " ",
                                   ret.error().message());
    }
  }
  if (fts_ctx_) {
    auto s = fts_ctx_->flush();
    if (!s.ok()) {
      return s;
    }
  }
  return Status::OK();
}

Status FtsIndexer::close() {
  indexers_.clear();
  container_.reset();
  if (fts_ctx_) {
    auto s = fts_ctx_->close();
    fts_ctx_.reset();
    file_owner_.reset();
    return s;
  }
  file_owner_.reset();
  return Status::OK();
}

Status FtsIndexer::create_snapshot(const std::string &snapshot_path) {
  if (custom_block_.has_value()) {
    std::error_code ec;
    const auto src = ailego::FileHelper::PathFromUtf8(working_dir_);
    const auto dst = ailego::FileHelper::PathFromUtf8(snapshot_path);
    std::filesystem::create_directories(dst.parent_path(), ec);
    if (ec) {
      return Status::InternalError("Failed to create FTS snapshot parent dir");
    }
    std::filesystem::copy_file(src, dst, std::filesystem::copy_options::none,
                               ec);
    if (ec) {
      return Status::InternalError("Failed to copy custom FTS snapshot: ",
                                   ec.message());
    }
    return DurableFile::Sync(snapshot_path);
  }
  if (fts_ctx_ && !fts_ctx_->read_only()) {
    auto s = flush();
    if (!s.ok()) {
      LOG_ERROR("FtsIndexer: flush failed during snapshot");
      return s;
    }
  }
  auto s = fts_ctx_->create_checkpoint(snapshot_path);
  if (!s.ok()) {
    LOG_ERROR("FtsIndexer: create_checkpoint to [%s] failed: %s",
              snapshot_path.c_str(), s.message().c_str());
  }
  return s;
}

Status FtsIndexer::create_field_indexer(const FieldSchema &field) {
  if (field.index_type() != IndexType::FTS) {
    return Status::InvalidArgument(
        "FtsIndexer::create_field_indexer: not FTS field");
  }

  const auto &name = field.name();
  if (indexers_.find(name) != indexers_.end()) {
    return Status::InvalidArgument(
        "FtsIndexer::create_field_indexer: field already exists: ", name);
  }

  // Register merge operators before creating CFs.
  fts_ctx_->per_cf_merge_ops_[name] = std::make_shared<fts::FtsPostingsMerge>();
  fts_ctx_->per_cf_merge_ops_[name + kFtsMaxTfSuffix] =
      std::make_shared<fts::FtsMaxTfMerge>();

  // Create all CFs for this field.
  std::vector<std::string> cf_names = {
      name, name + kFtsPositionsSuffix, name + kFtsTfSuffix,
      name + kFtsMaxTfSuffix, name + kFtsDocLenSuffix};

  for (const auto &cf_name : cf_names) {
    auto s = fts_ctx_->create_cf(cf_name);
    if (!s.ok()) {
      LOG_ERROR("FtsIndexer::create_field_indexer: create_cf[%s] failed: %s",
                cf_name.c_str(), s.message().c_str());
      return s;
    }
  }

  // Open FtsColumnIndexer on the new CFs.
  auto *postings_cf = fts_ctx_->get_cf(name);
  auto *positions_cf = fts_ctx_->get_cf(name + kFtsPositionsSuffix);
  auto *term_freq_cf = fts_ctx_->get_cf(name + kFtsTfSuffix);
  auto *max_tf_cf = fts_ctx_->get_cf(name + kFtsMaxTfSuffix);
  auto *doc_len_cf = fts_ctx_->get_cf(name + kFtsDocLenSuffix);
  auto *stat_cf = fts_ctx_->get_cf(kFtsStatCfName);

  auto field_schema = std::make_shared<FieldSchema>(field);
  auto indexer = std::make_shared<fts::FtsColumnIndexer>();
  auto ret =
      indexer->open(field_schema, fts_ctx_.get(), postings_cf, positions_cf,
                    term_freq_cf, max_tf_cf, doc_len_cf, stat_cf);
  if (!ret.has_value()) {
    LOG_ERROR(
        "FtsIndexer::create_field_indexer: FtsColumnIndexer::open failed: %s",
        ret.error().message().c_str());
    return Status::InternalError("FtsIndexer::create_field_indexer: open: ",
                                 ret.error().message());
  }

  indexers_[name] = indexer;
  return Status::OK();
}

Status FtsIndexer::remove_field_indexer(const std::string &field_name) {
  auto it = indexers_.find(field_name);
  if (it != indexers_.end()) {
    indexers_.erase(it);
  }

  // Drop all CFs belonging to this field.
  fts_ctx_->drop_cf(field_name);
  fts_ctx_->drop_cf(field_name + kFtsPositionsSuffix);
  fts_ctx_->drop_cf(field_name + kFtsTfSuffix);
  fts_ctx_->drop_cf(field_name + kFtsMaxTfSuffix);
  fts_ctx_->drop_cf(field_name + kFtsDocLenSuffix);

  // Remove per-field stat keys.
  auto *stat_cf = fts_ctx_->get_cf(kFtsStatCfName);
  if (stat_cf) {
    auto rs = fts_ctx_->db_->Delete(fts_ctx_->write_opts_, stat_cf,
                                    fts::make_total_docs_key(field_name));
    if (!rs.ok()) {
      LOG_ERROR(
          "FtsIndexer::remove_field_indexer: delete total_docs key "
          "failed for field[%s]: %s",
          field_name.c_str(), rs.ToString().c_str());
      return Status::InternalError("delete total_docs key failed");
    }
    rs = fts_ctx_->db_->Delete(fts_ctx_->write_opts_, stat_cf,
                               fts::make_total_tokens_key(field_name));
    if (!rs.ok()) {
      LOG_ERROR(
          "FtsIndexer::remove_field_indexer: delete total_tokens key "
          "failed for field[%s]: %s",
          field_name.c_str(), rs.ToString().c_str());
      return Status::InternalError("delete total_tokens key failed");
    }
  }

  return Status::OK();
}

Status FtsIndexer::prepare_write(const Doc &doc) const {
  if (doc.get_operator() == Operator::DELETE) {
    return Status::OK();
  }
  for (const auto &[name, indexer] : indexers_) {
    if (doc.has_value(name)) {
      auto pipeline = indexer->write_pipeline();
      if (!pipeline) {
        return pipeline.error();
      }
    }
  }
  return Status::OK();
}

Status FtsIndexer::insert(const std::string &field_name, uint32_t seg_doc_id,
                          const std::string &text) {
  auto it = indexers_.find(field_name);
  if (it == indexers_.end()) {
    return Status::NotFound("FtsIndexer::insert: field not found: ",
                            field_name);
  }
  auto ret = it->second->insert(seg_doc_id, text);
  if (!ret.has_value()) {
    return Status::InternalError("FtsIndexer::insert failed: ", field_name, " ",
                                 ret.error().message());
  }
  return Status::OK();
}

Status FtsIndexer::seal(const std::string &field_name) {
  auto it = indexers_.find(field_name);
  if (it == indexers_.end()) {
    return Status::NotFound("FtsIndexer::seal: field not found: ", field_name);
  }

  auto &indexer = it->second;

  auto ret = indexer->flush();
  if (!ret.has_value()) {
    return Status::InternalError("FtsIndexer::seal flush failed: ", field_name,
                                 " ", ret.error().message());
  }

  ret = indexer->convert_postings_to_bitpacked();
  if (!ret.has_value()) {
    return Status::InternalError("FtsIndexer::seal convert failed: ",
                                 field_name, " ", ret.error().message());
  }

  // Drop $TF first: its absence identifies completed conversion on recovery.
  indexer->reset_side_cfs();
  for (const auto &suffix : {kFtsTfSuffix, kFtsMaxTfSuffix, kFtsDocLenSuffix}) {
    if (auto status = fts_ctx_->drop_cf(field_name + suffix); !status.ok()) {
      return status;
    }
  }

  return Status::OK();
}

Status FtsIndexer::seal_all() {
  // Flush all indexers first.
  for (const auto &[name, indexer] : indexers_) {
    auto ret = indexer->flush();
    if (!ret.has_value()) {
      return Status::InternalError("FtsIndexer::seal_all flush failed: ", name,
                                   " ", ret.error().message());
    }
  }

  // Convert all postings to bitpacked format.
  for (const auto &[name, indexer] : indexers_) {
    auto ret = indexer->convert_postings_to_bitpacked();
    if (!ret.has_value()) {
      return Status::InternalError("FtsIndexer::seal_all convert failed: ",
                                   name, " ", ret.error().message());
    }
  }

  // Reset side CFs and drop them. For each field, $TF must be dropped first
  // and any failure must stop cleanup, preserving the recovery invariant.
  for (const auto &[name, indexer] : indexers_) {
    indexer->reset_side_cfs();
  }
  for (const auto &[name, _] : indexers_) {
    for (const auto &suffix :
         {kFtsTfSuffix, kFtsMaxTfSuffix, kFtsDocLenSuffix}) {
      if (auto status = fts_ctx_->drop_cf(name + suffix); !status.ok()) {
        return status;
      }
    }
  }

  return Status::OK();
}

}  // namespace zvec
