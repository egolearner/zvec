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

#include "fts_writing_index.h"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <zvec/ailego/utility/file_helper.h>
#include "db/common/file_helper.h"
#include "db/index/common/manifest_codec.h"
#include "iterator/fts_score_bound.h"
#include "fts_merge.h"

namespace zvec::fts {
namespace {

class FtsEncoderPool {
 public:
  static FtsEncoderPool &Instance() {
    static FtsEncoderPool pool;
    return pool;
  }
  template <typename Fn>
  auto submit(Fn &&fn) -> std::future<decltype(fn())> {
    using R = decltype(fn());
    auto task = std::make_shared<std::packaged_task<R()>>(std::forward<Fn>(fn));
    auto fut = task->get_future();
    {
      std::unique_lock lock(mtx_);
      space_cv_.wait(lock, [&] { return stop_ || q_.size() < 16; });
      if (stop_) {
        lock.unlock();
        (*task)();
        return fut;
      }
      q_.emplace_back([task]() { (*task)(); });
    }
    work_cv_.notify_one();
    return fut;
  }

 private:
  FtsEncoderPool() {
    for (int i = 0; i < 2; ++i) {
      workers_.emplace_back([this]() {
        while (true) {
          std::function<void()> job;
          {
            std::unique_lock lock(mtx_);
            work_cv_.wait(lock, [&] { return stop_ || !q_.empty(); });
            if (stop_ && q_.empty()) {
              return;
            }
            job = std::move(q_.front());
            q_.pop_front();
          }
          space_cv_.notify_one();
          job();
        }
      });
    }
  }
  ~FtsEncoderPool() {
    {
      std::lock_guard lock(mtx_);
      stop_ = true;
    }
    work_cv_.notify_all();
    space_cv_.notify_all();
    for (auto &t : workers_) {
      if (t.joinable()) {
        t.join();
      }
    }
  }
  std::mutex mtx_;
  std::condition_variable work_cv_, space_cv_;
  std::deque<std::function<void()>> q_;
  std::vector<std::thread> workers_;
  bool stop_{false};
};

struct SubTermRef {
  FtsReadTerm::Ptr term;
  uint32_t base_doc{0}, end_doc{0};
};

class WritingPosting final : public FtsReadPosting {
 public:
  WritingPosting(std::vector<SubTermRef> subs, BM25ScorerPtr sc, uint64_t df,
                 float boost)
      : subs_(std::move(subs)),
        cursors_(subs_.size()),
        scorer_(std::move(sc)),
        df_(df),
        boost_(boost) {}

  Result<uint32_t> next() override {
    if (eof_) {
      return UINT32_MAX;
    }
    while (ci_ < subs_.size()) {
      FTS_TRY_RES(ensure(ci_));
      FTS_ASSIGN(d, cursors_[ci_]->next());
      if (d != UINT32_MAX) {
        return cur_doc_ = subs_[ci_].base_doc + d;
      }
      cursors_[ci_++].reset();
    }
    eof_ = true;
    return cur_doc_ = UINT32_MAX;
  }
  Result<uint32_t> advance(uint32_t target) override {
    if (eof_) {
      return UINT32_MAX;
    }
    if (cur_doc_ != UINT32_MAX && cur_doc_ >= target) {
      return cur_doc_;
    }
    if (ci_ < subs_.size() && target >= subs_[ci_].end_doc) {
      auto it = std::upper_bound(
          subs_.begin() + static_cast<ptrdiff_t>(ci_), subs_.end(), target,
          [](uint32_t t, const SubTermRef &r) { return t < r.end_doc; });
      const size_t ni = static_cast<size_t>(it - subs_.begin());
      while (ci_ < ni) {
        cursors_[ci_++].reset();
      }
    }
    while (ci_ < subs_.size()) {
      FTS_TRY_RES(ensure(ci_));
      const uint32_t base = subs_[ci_].base_doc;
      FTS_ASSIGN(d, target <= base ? cursors_[ci_]->next()
                                   : cursors_[ci_]->advance(target - base));
      if (d != UINT32_MAX) {
        return cur_doc_ = base + d;
      }
      cursors_[ci_++].reset();
    }
    eof_ = true;
    return cur_doc_ = UINT32_MAX;
  }
  Result<FtsReadPayload> payload() override {
    if (eof_ || ci_ >= cursors_.size() || !cursors_[ci_]) {
      return tl::make_unexpected(
          Status::InvalidArgument("WritingPosting at EOF"));
    }
    return cursors_[ci_]->payload();
  }
  Result<FtsPostingBound> bound(uint32_t target, float boost) override {
    if (eof_) {
      return FtsPostingBound{0.0f, UINT32_MAX};
    }
    auto it = std::upper_bound(
        subs_.begin() + static_cast<ptrdiff_t>(ci_), subs_.end(), target,
        [](uint32_t t, const SubTermRef &r) { return t < r.end_doc; });
    if (it == subs_.end()) {
      return FtsPostingBound{0.0f, UINT32_MAX};
    }
    if (target < it->base_doc) {
      return FtsPostingBound{0.0f, it->base_doc - 1};
    }
    const size_t idx = static_cast<size_t>(it - subs_.begin());
    FTS_TRY_RES(ensure(idx));
    FTS_ASSIGN(b, cursors_[idx]->bound(target - it->base_doc, boost));
    const uint32_t last =
        (b.last_doc == UINT32_MAX || b.last_doc >= it->end_doc - it->base_doc)
            ? (it->end_doc - 1)
            : (it->base_doc + b.last_doc);
    return FtsPostingBound{b.score, last};
  }
  Status decode_current_positions(std::vector<uint32_t> *out) override {
    if (eof_ || ci_ >= cursors_.size() || !cursors_[ci_]) {
      return Status::InvalidArgument("WritingPosting at EOF");
    }
    return cursors_[ci_]->decode_current_positions(out);
  }

 private:
  Status ensure(size_t idx) {
    if (!cursors_[idx]) {
      FTS_ASSIGN_OR_STATUS(
          r, subs_[idx].term->postings_with_scorer(scorer_.get(), df_, boost_));
      cursors_[idx] = std::move(r);
    }
    return Status::OK();
  }
  std::vector<SubTermRef> subs_;
  std::vector<FtsReadPosting::Ptr> cursors_;
  BM25ScorerPtr scorer_;
  uint64_t df_{0};
  float boost_{1.0f};
  size_t ci_{0};
  uint32_t cur_doc_{UINT32_MAX};
  bool eof_{false};
};

class WritingTerm final : public FtsReadTerm {
 public:
  WritingTerm(std::vector<SubTermRef> subs, BM25ScorerPtr sc, uint64_t df,
              uint32_t mtf, uint32_t mdl)
      : subs_(std::move(subs)),
        scorer_(std::move(sc)),
        df_(df),
        max_tf_(mtf),
        min_dl_(mdl) {}
  uint64_t df() const override {
    return df_;
  }
  uint32_t max_tf() const override {
    return max_tf_;
  }
  uint32_t min_doc_len() const override {
    return min_dl_;
  }
  float max_score(float boost) const override {
    return BlockScoreUpperBound(*scorer_, df_, max_tf_, min_dl_, boost);
  }
  Result<FtsReadPosting::Ptr> postings(float boost) const override {
    return FtsReadPosting::Ptr(new WritingPosting(subs_, scorer_, df_, boost));
  }
  Result<FtsReadPosition::Ptr> positions(uint32_t doc) const override {
    auto it = std::upper_bound(
        subs_.begin(), subs_.end(), doc,
        [](uint32_t d, const SubTermRef &r) { return d < r.end_doc; });
    if (it == subs_.end() || doc < it->base_doc) {
      return FtsReadPosition::Ptr(new VectorPositionCursor({}));
    }
    return it->term->positions(doc - it->base_doc);
  }
  const std::vector<SubTermRef> &subs() const {
    return subs_;
  }

 private:
  std::vector<SubTermRef> subs_;
  BM25ScorerPtr scorer_;
  uint64_t df_{0};
  uint32_t max_tf_{UINT32_MAX}, min_dl_{0};
};

class WritingSegmentReader final : public FtsSegmentReader {
 public:
  WritingSegmentReader(std::vector<FtsSegmentReader::Ptr> inputs,
                       std::vector<uint32_t> bases, std::vector<uint32_t> ends,
                       BM25ScorerPtr sc)
      : inputs_(std::move(inputs)),
        bases_(std::move(bases)),
        ends_(std::move(ends)),
        scorer_(std::move(sc)) {}
  BM25ScorerPtr scorer() const override {
    return scorer_;
  }
  Result<FtsReadTerm::Ptr> lookup(std::string_view term) const override {
    std::vector<SubTermRef> subs;
    subs.reserve(inputs_.size());
    uint64_t df = 0;
    uint32_t mtf = 0;
    uint32_t mdl = UINT32_MAX;
    for (size_t i = 0; i < inputs_.size(); ++i) {
      if (!inputs_[i]->may_contain_term(term)) {
        continue;
      }
      FTS_ASSIGN(t, inputs_[i]->lookup(term));
      if (t && t->df() > 0) {
        df += t->df();
        mtf = std::max(mtf, t->max_tf());
        mdl = std::min(mdl, t->min_doc_len());
        subs.push_back({std::move(t), bases_[i], ends_[i]});
      }
    }
    if (subs.empty()) {
      return FtsReadTerm::Ptr{};
    }
    return FtsReadTerm::Ptr(std::make_shared<WritingTerm>(
        std::move(subs), scorer_, df, mtf, mdl == UINT32_MAX ? 0u : mdl));
  }
  Result<std::optional<std::vector<FtsResult>>> try_fast_search(
      const FtsAstNode &ast, const FtsQueryParams &params) const override {
    if (params.candidate_ids.has_value() || ast.must_not ||
        ast.type() != FtsNodeType::TERM) {
      return std::optional<std::vector<FtsResult>>{};
    }
    const auto &tn = static_cast<const TermNode &>(ast);
    if (!std::isfinite(tn.boost) || tn.boost < 0.0f) {
      return tl::make_unexpected(Status::InvalidArgument("Invalid term boost"));
    }
    std::vector<FtsResult> out;
    if (params.topk == 0 || scorer_->stats().total_docs == 0) {
      return std::optional<std::vector<FtsResult>>{std::move(out)};
    }
    FTS_ASSIGN(t, lookup(tn.term));
    if (!t) {
      return std::optional<std::vector<FtsResult>>{std::move(out)};
    }
    const auto &wt = static_cast<const WritingTerm &>(*t);
    FtsTopK topk(params.topk);
    for (const auto &sub : wt.subs()) {
      FTS_TRY_RES(sub.term->collect_topk(*scorer_, wt.df(), tn.boost,
                                         sub.base_doc, params.filter.get(),
                                         &topk));
    }
    return std::optional<std::vector<FtsResult>>{topk.drain()};
  }

 private:
  std::vector<FtsSegmentReader::Ptr> inputs_;
  std::vector<uint32_t> bases_, ends_;
  BM25ScorerPtr scorer_;
};

Status CopyContainerSections(const FtsContainerReader &src,
                             FtsContainerWriter *dst) {
  std::vector<uint8_t> buf;
  for (const auto &sm : src.metadata().sections) {
    FTS_ASSIGN_OR_STATUS(view, src.open_section(sm.name));
    if (view.is_mmap()) {
      FTS_TRY(dst->write_section(sm.name, view.mmap_data(),
                                 static_cast<size_t>(sm.length)));
    } else {
      FTS_TRY(dst->begin_section(sm.name));
      if (sm.length > 0) {
        buf.resize(64 * 1024);
      }
      for (uint64_t off = 0; off < sm.length;) {
        const size_t w = static_cast<size_t>(
            std::min<uint64_t>(sm.length - off, buf.size()));
        if (!view.copy_to(off, w, buf.data())) {
          return Status::InternalError("Failed to copy FTS section: ", sm.name);
        }
        FTS_TRY(dst->append(buf.data(), w));
        off += w;
      }
      FTS_TRY(dst->end_section());
    }
  }
  return Status::OK();
}

bool ContainsRun(const std::vector<FtsRun::Ptr> &list, const std::string &p) {
  return std::any_of(list.begin(), list.end(),
                     [&](const FtsRun::Ptr &r) { return r->path() == p; });
}

}  // namespace

Result<FtsRun::Ptr> FtsRun::Adopt(std::string path,
                                  FtsContainerReader::Pointer container,
                                  FtsRunDescriptor desc,
                                  FtsFileOwner::Pointer owner, bool synced) {
  const auto &m = container->metadata();
  if (!m.parent_row_begin.has_value() ||
      *m.parent_row_begin != desc.parent_begin || m.row_count != desc.rows ||
      m.base_id != desc.id || m.generation != desc.generation ||
      container->metadata_digest() != desc.metadata_digest) {
    return tl::make_unexpected(
        Status::InternalError("FTS run metadata/descriptor mismatch"));
  }
  Ptr run(new FtsRun);
  run->path_ = std::move(path);
  run->desc_ = desc;
  run->owner_ = std::move(owner);
  run->container_ = std::move(container);
  run->synced_.store(synced, std::memory_order_relaxed);
  run->fields_.reserve(m.fields.size());
  for (uint32_t i = 0; i < m.fields.size(); ++i) {
    FTS_ASSIGN(fr, FtsFieldReader::Open(run->container_, i));
    run->fields_.push_back(std::move(fr));
  }
  return run;
}

Result<FtsRun::Ptr> FtsRun::Open(
    const std::string &segment_dir, bool mmap, uint64_t segment_id,
    uint32_t block_id, const FtsRunDescriptor &desc,
    const FtsRetirementQueue::Pointer &retirement) {
  std::string path =
      FileHelper::MakeFtsRunPath(segment_dir, block_id, desc.generation);
  auto owner = retirement ? retirement->track(path, false, false) : nullptr;
  FTS_ASSIGN(cw, FtsContainerReader::Open(path, mmap, owner));
  const auto &m = cw->metadata();
  if (m.segment_id != segment_id || m.block_id != block_id ||
      cw->file_size() != desc.file_size) {
    return tl::make_unexpected(
        Status::InternalError("FTS run identity or size mismatch: ", path));
  }
  return Adopt(std::move(path), std::move(cw), desc, std::move(owner), true);
}

Result<FtsSegmentReader::Ptr> OpenWritingFtsReader(
    std::vector<FtsSegmentReader::Ptr> inputs, std::vector<uint32_t> row_counts,
    BM25Params params) {
  if (inputs.size() != row_counts.size()) {
    return tl::make_unexpected(
        Status::InvalidArgument("Mismatched writing reader inputs/rows"));
  }
  if (inputs.size() == 1) {
    return inputs[0];
  }
  std::vector<FtsSegmentReader::Ptr> live;
  std::vector<uint32_t> bases, ends;
  uint64_t total_docs = 0, total_tokens = 0, cur = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!inputs[i]) {
      continue;
    }
    const auto st = inputs[i]->scorer()->stats();
    total_docs += st.total_docs;
    total_tokens += st.total_tokens;
    if (row_counts[i] > 0) {
      live.push_back(std::move(inputs[i]));
      bases.push_back(static_cast<uint32_t>(cur));
      cur += row_counts[i];
      ends.push_back(static_cast<uint32_t>(cur));
    }
  }
  if (live.size() == 1 && bases[0] == 0) {
    return live[0];
  }
  auto sc = std::make_shared<BM25Scorer>(params);
  sc->update_stats(total_docs, total_tokens);
  return FtsSegmentReader::Ptr(std::make_shared<WritingSegmentReader>(
      std::move(live), std::move(bases), std::move(ends), std::move(sc)));
}

Result<FtsWritingIndex::Ptr> FtsWritingIndex::Open(
    std::string directory, uint32_t segment_id, uint32_t block_id, bool mmap,
    const CollectionSchema &schema, FtsRetirementQueue::Pointer retirement,
    FtsWritingOptions options, const FtsWritingDescriptor *ckpt) {
  auto fields = schema.fts_fields();
  if (fields.empty() || fields.size() > format::kMaxFields ||
      options.soft_runs < 2 || options.soft_runs > options.hard_runs ||
      options.hard_runs > kMaxWritingRuns) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FtsWritingIndex options/schema"));
  }
  FTS_ASSIGN(ws, FtsWritingSchema::Open(fields));
  FTS_ASSIGN(active, FtsActiveBuffer::Create(ws, options.active_bytes));
  Ptr idx(new FtsWritingIndex);
  idx->directory_ = std::move(directory);
  idx->segment_id_ = segment_id;
  idx->block_id_ = block_id;
  idx->mmap_ = mmap;
  idx->fields_ = std::move(fields);
  idx->schema_ = std::move(ws);
  idx->options_ = options;
  idx->retirement_ = retirement
                         ? std::move(retirement)
                         : FtsRetirementQueue::ForDirectory(idx->directory_);
  idx->active_ = std::move(active);
  idx->schema_id_ = ManifestCodec::SchemaIdentity(schema);
  idx->writer_id_ = ckpt ? ckpt->writer_id : format::NewIdentity();

  if (ckpt) {
    if (ckpt->schema_identity != idx->schema_id_ ||
        ckpt->runs.size() > options.hard_runs ||
        ckpt->writer_id == format::Identity{} || ckpt->wal_epoch == 0) {
      return tl::make_unexpected(
          Status::InvalidArgument("Invalid FTS writing checkpoint"));
    }
    uint64_t max_gen = 0;
    for (const auto &rd : ckpt->runs) {
      if (rd.parent_begin != idx->active_begin_ || rd.rows == 0 ||
          !format::ValidRange(rd.parent_begin, rd.rows, UINT32_MAX)) {
        return tl::make_unexpected(
            Status::InvalidArgument("Invalid FTS run row coverage"));
      }
      FTS_ASSIGN(run, FtsRun::Open(idx->directory_, mmap, segment_id, block_id,
                                   rd, idx->retirement_));
      if (run->field_count() != idx->fields_.size()) {
        return tl::make_unexpected(
            Status::InvalidArgument("FTS run field count mismatch"));
      }
      for (size_t i = 0; i < idx->fields_.size(); ++i) {
        const auto &fm = run->field(i)->metadata();
        if (fm.name != idx->schema_->fields[i].name ||
            fm.analysis_identity != idx->schema_->fields[i].analysis_identity ||
            fm.id != idx->writer_id_) {
          return tl::make_unexpected(
              Status::InvalidArgument("FTS run field identity mismatch"));
        }
      }
      max_gen = std::max(max_gen, rd.generation);
      idx->active_begin_ += rd.rows;
      idx->runs_.push_back(std::move(run));
    }
    if (idx->active_begin_ != ckpt->row_frontier) {
      return tl::make_unexpected(
          Status::InvalidArgument("FTS checkpoint row frontier mismatch"));
    }
    idx->next_gen_.store(max_gen + 1, std::memory_order_relaxed);
    idx->committed_ = idx->runs_;
  }
  return idx;
}

FtsWritingIndex::~FtsWritingIndex() {
  if (flush_job_.valid()) {
    flush_job_.wait();
  }
  if (merge_job_.valid()) {
    merge_job_.wait();
  }
}

uint32_t FtsWritingIndex::rows() const {
  std::shared_lock lock(roots_mtx_);
  return active_begin_ + (frozen_ ? frozen_->rows() : 0u) + active_->rows();
}
size_t FtsWritingIndex::run_count() const {
  std::shared_lock lock(roots_mtx_);
  return runs_.size();
}
uint64_t FtsWritingIndex::run_file_bytes() const {
  std::shared_lock lock(roots_mtx_);
  uint64_t t = 0;
  for (const auto &r : runs_) {
    t += r->descriptor().file_size;
  }
  return t;
}
bool FtsWritingIndex::needs_checkpoint(uint64_t wal_bytes) const {
  return wal_bytes >= options_.max_uncheckpointed_bytes ||
         retirement_->uncheckpointed_bytes() >=
             options_.max_uncheckpointed_bytes - wal_bytes;
}

Result<FtsRun::Ptr> FtsWritingIndex::install_run(const std::string &staged,
                                                 const format::Metadata &meta,
                                                 const format::Digest &digest,
                                                 uint64_t fsize,
                                                 uint32_t parent_begin,
                                                 uint32_t rows) const {
  std::string path =
      FileHelper::MakeFtsRunPath(directory_, block_id_, meta.generation);
  auto owner = retirement_->track(path, false, true);
  FTS_TRY_RES(DurableFile::InstallNew(staged, path));
  FTS_ASSIGN(rd, FtsContainerReader::Open(path, mmap_, owner));
  return FtsRun::Adopt(
      std::move(path), std::move(rd),
      {meta.base_id, digest, meta.generation, fsize, parent_begin, rows},
      std::move(owner), false);
}

Result<FtsSealResult> PublishSealedFtsContainer(
    const std::string &staged, const std::string &directory, uint32_t block_id,
    uint64_t generation, bool mmap, const format::Metadata &meta,
    const format::Digest &digest, const FtsRetirementQueue::Pointer &retirement,
    bool verify_output, const DurableFile::Hook &hook) {
  std::string path =
      FileHelper::MakeFtsCustomPath(directory, block_id, generation);
  auto owner = retirement ? retirement->track(path, false, true) : nullptr;
  FTS_TRY_RES(DurableFile::PublishNew(staged, path, hook).status);
  if (hook) {
    FTS_TRY_RES(hook(DurableFile::Stage::kOpenReader, path));
  }
  FTS_ASSIGN(container, FtsContainerReader::Open(path, mmap, owner));
  if (verify_output) {
    FTS_TRY_RES(container->verify_all());
  }
  std::vector<FtsFieldReader::Pointer> freaders;
  freaders.reserve(meta.fields.size());
  for (uint32_t fi = 0; fi < meta.fields.size(); ++fi) {
    FTS_ASSIGN(fr, FtsFieldReader::Open(container, fi));
    if (verify_output) {
      FTS_TRY_RES(fr->verify());
    }
    freaders.push_back(std::move(fr));
  }
  FtsBaseDescriptor desc;
  desc.format_version = desc.minimum_reader_version = format::kContainerVersion;
  desc.base_id = meta.base_id;
  desc.generation = generation;
  desc.row_count = meta.row_count;
  desc.metadata_digest = digest;
  return FtsSealResult{std::move(path), desc, std::move(container),
                       std::move(owner), std::move(freaders)};
}

Result<FtsRun::Ptr> FtsWritingIndex::write_run(
    uint32_t parent_begin, uint32_t rows, uint64_t generation,
    const std::function<Result<format::FieldMetadata>(
        uint32_t, FtsContainerWriter *, const std::shared_ptr<FtsTempDir> &)>
        &write_field_fn) const {
  FTS_ASSIGN(tmp, FtsTempDir::Create(FileHelper::MakeFtsTmpDir(directory_)));
  const std::string staged = tmp->next_file(".zfts");
  FTS_ASSIGN(cw, FtsContainerWriter::Create(staged));
  format::Metadata meta;
  meta.required_features = format::kFeatureRunLocalDocids;
  meta.base_id = format::NewIdentity();
  meta.generation = generation;
  meta.block_id = block_id_;
  meta.segment_id = segment_id_;
  meta.row_count = rows;
  meta.parent_row_begin = parent_begin;
  for (uint32_t fi = 0; fi < schema_->fields.size(); ++fi) {
    FTS_ASSIGN(done, write_field_fn(fi, cw.get(), tmp));
    meta.fields.push_back(std::move(done));
  }
  format::Digest digest{};
  FTS_TRY_RES(cw->finish(meta, &digest));
  const uint64_t fsize = cw->file_size();
  cw.reset();
  return install_run(staged, meta, digest, fsize, parent_begin, rows);
}

Status FtsWritingIndex::publish_flush() {
  if (!flush_job_.valid()) {
    return Status::OK();
  }
  auto res = flush_job_.get();
  if (!res) {
    return res.error();
  }
  std::unique_lock lock(roots_mtx_);
  active_begin_ += (*res)->rows();
  runs_.push_back(std::move(*res));
  frozen_.reset();
  ++flush_count_;
  return Status::OK();
}

Status FtsWritingIndex::publish_merge() {
  if (!merge_job_.valid()) {
    return Status::OK();
  }
  auto res = merge_job_.get();
  if (!res) {
    merge_first_ = merge_size_ = 0;
    return res.error();
  }
  std::vector<FtsRun::Ptr> retired;
  {
    std::unique_lock lock(roots_mtx_);
    for (size_t i = merge_first_; i < merge_first_ + merge_size_; ++i) {
      retired.push_back(std::move(runs_[i]));
    }
    auto it = runs_.begin() + static_cast<ptrdiff_t>(merge_first_);
    runs_.erase(it, it + static_cast<ptrdiff_t>(merge_size_));
    runs_.insert(runs_.begin() + static_cast<ptrdiff_t>(merge_first_),
                 std::move(*res));
    merge_first_ = merge_size_ = 0;
    ++merge_count_;
  }
  for (const auto &r : retired) {
    if (!ContainsRun(committed_, r->path())) {
      r->owner()->retire();
    }
  }
  return Status::OK();
}

Status FtsWritingIndex::maybe_schedule_merge() {
  if (merge_job_.valid()) {
    if (merge_job_.wait_for(std::chrono::seconds(0)) !=
        std::future_status::ready) {
      return Status::OK();
    }
    FTS_TRY(publish_merge());
  }
  if (runs_.size() < options_.soft_runs) {
    return Status::OK();
  }
  const size_t w = std::min<size_t>(4, runs_.size());
  size_t best = 0;
  uint64_t best_b = UINT64_MAX;
  for (size_t i = 0; i + w <= runs_.size(); ++i) {
    uint64_t sum = 0;
    for (size_t k = 0; k < w; ++k) {
      sum += runs_[i + k]->descriptor().file_size;
    }
    if (sum < best_b) {
      best_b = sum;
      best = i;
    }
  }
  std::vector<FtsRun::Ptr> slice(
      runs_.begin() + static_cast<ptrdiff_t>(best),
      runs_.begin() + static_cast<ptrdiff_t>(best + w));
  merge_first_ = best;
  merge_size_ = w;
  const uint32_t begin_row = slice.front()->begin();
  const uint64_t gen = next_generation();
  uint32_t total_rows = 0;
  for (const auto &r : slice) {
    total_rows += r->rows();
  }
  merge_job_ = FtsEncoderPool::Instance().submit(
      [this, slice = std::move(slice), begin_row, total_rows, gen]() {
        roaring::Roaring empty_del;
        return write_run(begin_row, total_rows, gen,
                         [&](uint32_t fi, FtsContainerWriter *cw,
                             const std::shared_ptr<FtsTempDir> &tmp)
                             -> Result<format::FieldMetadata> {
                           std::vector<FtsFieldSource::Ptr> srcs;
                           srcs.reserve(slice.size());
                           for (const auto &r : slice) {
                             auto s = OpenCustomFtsFieldSource(r->field(fi));
                             if (!s) {
                               return tl::make_unexpected(s.error());
                             }
                             srcs.push_back(std::move(*s));
                           }
                           format::FieldMetadata fm;
                           fm.id = writer_id_;
                           fm.name = schema_->fields[fi].name;
                           fm.analysis_identity =
                               schema_->fields[fi].analysis_identity;
                           return MergeFtsField(srcs, empty_del,
                                                FtsMergePolicy::kCoalesceRuns,
                                                std::move(fm), cw, fi, tmp);
                         });
      });
  return Status::OK();
}

Status FtsWritingIndex::drain_for_new_run() {
  FTS_TRY(publish_flush());
  FTS_TRY(maybe_schedule_merge());
  if (runs_.size() >= options_.hard_runs) {
    FTS_TRY(publish_merge());
  }
  return Status::OK();
}

Status FtsWritingIndex::freeze_and_start_flush() {
  FTS_TRY(drain_for_new_run());
  if (active_->rows() == 0) {
    return Status::OK();
  }
  auto next = FtsActiveBuffer::Create(schema_, options_.active_bytes);
  if (!next) {
    return next.error();
  }
  FtsActiveBuffer::Ptr to_freeze;
  uint32_t begin_row = 0;
  {
    std::unique_lock lock(roots_mtx_);
    to_freeze = active_;
    to_freeze->freeze();
    frozen_ = to_freeze;
    active_ = std::move(*next);
    begin_row = active_begin_;
  }
  const uint64_t gen = next_generation();
  flush_job_ = FtsEncoderPool::Instance().submit(
      [this, to_freeze = std::move(to_freeze), begin_row, gen]() {
        return write_run(begin_row, to_freeze->rows(), gen,
                         [&](uint32_t fi, FtsContainerWriter *cw,
                             const std::shared_ptr<FtsTempDir> &tmp) {
                           format::FieldMetadata fm;
                           fm.id = writer_id_;
                           return to_freeze->write_field(fi, std::move(fm), cw,
                                                         fi, tmp);
                         });
      });
  return Status::OK();
}

Result<std::unique_ptr<PreparedFtsDocument>> FtsWritingIndex::prepare(
    const Fields &values) {
  if (retirement_->retired_bytes() >= options_.max_retired_bytes) {
    retirement_->retry();
    if (retirement_->retired_bytes() >= options_.max_retired_bytes) {
      return tl::make_unexpected(Status{StatusCode::RESOURCE_EXHAUSTED,
                                        "FTS retired files exceed budget"});
    }
  }
  if (rows() == UINT32_MAX) {
    return tl::make_unexpected(
        Status{StatusCode::RESOURCE_EXHAUSTED, "FTS parent row domain full"});
  }
  if (flush_job_.valid() && flush_job_.wait_for(std::chrono::seconds(0)) ==
                                std::future_status::ready) {
    FTS_TRY_RES(publish_flush());
    FTS_TRY_RES(maybe_schedule_merge());
  }
  auto doc = active_->prepare(values, std::move(reusable_doc_));
  if (doc || doc.error().code() != StatusCode::RESOURCE_EXHAUSTED) {
    return doc;
  }
  if (active_->rows() > 0) {
    FTS_TRY_RES(freeze_and_start_flush());
    doc = active_->prepare(values);
    if (doc || doc.error().code() != StatusCode::RESOURCE_EXHAUSTED) {
      return doc;
    }
  }
  // Oversized single document: drain flush & external-sort into a 1-row run.
  FTS_TRY_RES(drain_for_new_run());
  FTS_ASSIGN(tmp, FtsTempDir::Create(FileHelper::MakeFtsTmpDir(directory_)));
  const uint64_t gen = next_generation();
  const std::string staged = tmp->next_file(".zfts");
  format::Digest digest{};
  FTS_ASSIGN(meta, WriteSpilledSingleDocument(
                       *schema_, values, staged, tmp, segment_id_, block_id_,
                       active_begin_, gen, writer_id_,
                       options_.spill_chunk_bytes, &digest));
  size_t fsize = 0;
  ailego::FileHelper::GetFileSize(staged.c_str(), &fsize);
  FTS_ASSIGN(run, install_run(staged, meta, digest, fsize, active_begin_, 1));
  auto prepared = std::make_unique<PreparedFtsDocument>();
  prepared->spilled_run_ = std::move(run);
  return prepared;
}

void FtsWritingIndex::cancel(std::unique_ptr<PreparedFtsDocument> doc) {
  if (doc && !doc->spilled_run_) {
    reusable_doc_ = std::move(doc);
  }
}

Status FtsWritingIndex::apply(PreparedFtsDocument &doc) {
  std::unique_lock lock(roots_mtx_);
  if (doc.spilled_run_) {
    runs_.push_back(std::move(doc.spilled_run_));
    ++active_begin_;
    ++flush_count_;
    doc.applied_ = true;
    return Status::OK();
  }
  return active_->apply(doc) ? Status::OK()
                             : Status{StatusCode::RESOURCE_EXHAUSTED,
                                      "Failed to apply prepared FTS document"};
}

Result<FtsSegmentReader::Ptr> FtsWritingIndex::field_reader(
    const std::string &field) const {
  size_t fi = 0;
  while (fi < schema_->fields.size() && schema_->fields[fi].name != field) {
    ++fi;
  }
  if (fi == schema_->fields.size()) {
    return tl::make_unexpected(
        Status::NotFound("FTS field not found: ", field));
  }
  std::vector<FtsRun::Ptr> runs_snap;
  FtsActiveBuffer::Ptr frozen_snap, active_snap;
  {
    std::shared_lock lock(roots_mtx_);
    runs_snap = runs_;
    frozen_snap = frozen_;
    active_snap = active_;
  }
  const uint32_t ufi = static_cast<uint32_t>(fi);
  if (runs_snap.empty() && !frozen_snap) {
    return active_snap->reader(ufi);
  }
  if (runs_snap.size() == 1 && !frozen_snap && active_snap->rows() == 0) {
    return OpenCustomFtsReader(runs_snap[0]->field(fi));
  }
  std::vector<FtsSegmentReader::Ptr> sub;
  std::vector<uint32_t> counts;
  sub.reserve(runs_snap.size() + 2);
  counts.reserve(runs_snap.size() + 2);
  for (const auto &r : runs_snap) {
    sub.push_back(OpenCustomFtsReader(r->field(fi)));
    counts.push_back(r->rows());
  }
  for (const auto &buf : {frozen_snap, active_snap}) {
    if (buf && buf->rows() > 0) {
      auto br = buf->reader(ufi);
      if (!br) {
        return tl::make_unexpected(br.error());
      }
      sub.push_back(std::move(*br));
      counts.push_back(buf->rows());
    }
  }
  return OpenWritingFtsReader(std::move(sub), std::move(counts));
}

Status FtsWritingIndex::flush() {
  if (active_->rows() > 0) {
    FTS_TRY(freeze_and_start_flush());
  }
  FTS_TRY(publish_flush());
  FTS_TRY(publish_merge());
  retirement_->retry();
  return Status::OK();
}

Result<FtsWritingDescriptor> FtsWritingIndex::checkpoint(uint64_t wal_epoch) {
  if (wal_epoch == 0) {
    return tl::make_unexpected(
        Status::InvalidArgument("WAL epoch must be positive"));
  }
  FTS_TRY_RES(flush());
  bool synced_any = false;
  for (const auto &r : runs_) {
    if (!r->synced()) {
      FTS_TRY_RES(DurableFile::Sync(r->path()));
      r->mark_synced();
      synced_any = true;
    }
  }
  if (synced_any) {
    FTS_TRY_RES(DurableFile::SyncDirectory(directory_));
  }
  FtsWritingDescriptor desc;
  desc.wal_epoch = wal_epoch;
  desc.row_frontier = active_begin_;
  desc.schema_identity = schema_id_;
  desc.writer_id = writer_id_;
  for (const auto &r : runs_) {
    desc.runs.push_back(r->descriptor());
  }
  pending_ckpt_ = runs_;
  return desc;
}

void FtsWritingIndex::preserve_checkpoint() {
  for (const auto &r : pending_ckpt_) {
    r->owner()->preserve();
  }
}

void FtsWritingIndex::publish_checkpoint() {
  preserve_checkpoint();
  for (const auto &old : committed_) {
    if (!ContainsRun(pending_ckpt_, old->path())) {
      old->owner()->retire();
    }
  }
  committed_ = std::move(pending_ckpt_);
  pending_ckpt_.clear();
  retirement_->retry();
}

void FtsWritingIndex::retire_checkpoint() {
  for (const auto &r : committed_) {
    r->owner()->retire();
  }
  for (const auto &r : runs_) {
    r->owner()->retire();
  }
  committed_.clear();
  pending_ckpt_.clear();
  retirement_->retry();
}

Result<format::FieldMetadata> FtsWritingIndex::merge_live_field(
    uint32_t fi, bool has_active, format::FieldMetadata fm,
    FtsContainerWriter *cw, uint32_t ordinal,
    const std::shared_ptr<FtsTempDir> &tmp) const {
  std::vector<FtsFieldSource::Ptr> srcs;
  srcs.reserve(runs_.size() + (has_active ? 1 : 0));
  for (const auto &r : runs_) {
    FTS_ASSIGN(s, OpenCustomFtsFieldSource(r->field(fi)));
    srcs.push_back(std::move(s));
  }
  if (has_active) {
    FTS_ASSIGN(s, OpenActiveFtsFieldSource(active_, fi));
    srcs.push_back(std::move(s));
  }
  fm.name = schema_->fields[fi].name;
  fm.analysis_identity = schema_->fields[fi].analysis_identity;
  roaring::Roaring empty_del;
  return MergeFtsField(srcs, empty_del, FtsMergePolicy::kRewrite, std::move(fm),
                       cw, ordinal, tmp);
}

Result<FtsSealResult> FtsWritingIndex::seal(uint32_t target_block_id,
                                            uint64_t generation,
                                            bool verify_output,
                                            const DurableFile::Hook &hook) {
  FTS_TRY_RES(publish_flush());
  FTS_TRY_RES(publish_merge());
  FTS_ASSIGN(tmp, FtsTempDir::Create(FileHelper::MakeFtsTmpDir(directory_)));
  const std::string staged = tmp->next_file(".zfts");
  FTS_ASSIGN(cw, FtsContainerWriter::Create(staged));
  const uint32_t total_rows = active_begin_ + active_->rows();
  format::Metadata meta;
  meta.base_id = format::NewIdentity();
  meta.generation = generation;
  meta.block_id = target_block_id;
  meta.segment_id = segment_id_;
  meta.row_count = total_rows;

  if (runs_.empty()) {
    active_->freeze();
    for (uint32_t fi = 0; fi < schema_->fields.size(); ++fi) {
      format::FieldMetadata fm;
      fm.id = format::NewIdentity();
      FTS_ASSIGN(done,
                 active_->write_field(fi, std::move(fm), cw.get(), fi, tmp));
      meta.fields.push_back(std::move(done));
    }
  } else if (runs_.size() == 1 && active_->rows() == 0 &&
             runs_[0]->begin() == 0) {
    FTS_TRY_RES(CopyContainerSections(*runs_[0]->container(), cw.get()));
    meta.fields = runs_[0]->container()->metadata().fields;
    for (auto &fm : meta.fields) {
      fm.id = format::NewIdentity();
    }
  } else {
    const bool has_active = active_->rows() > 0;
    if (has_active) {
      active_->freeze();
    }
    for (uint32_t fi = 0; fi < schema_->fields.size(); ++fi) {
      format::FieldMetadata fm;
      fm.id = format::NewIdentity();
      FTS_ASSIGN(done, merge_live_field(fi, has_active, std::move(fm), cw.get(),
                                        fi, tmp));
      meta.fields.push_back(std::move(done));
    }
  }
  format::Digest digest{};
  FTS_TRY_RES(cw->finish(meta, &digest));
  cw.reset();
  return PublishSealedFtsContainer(staged, directory_, target_block_id,
                                   generation, mmap_, meta, digest, retirement_,
                                   verify_output, hook);
}

Result<format::FieldMetadata> FtsWritingIndex::finish_single_field(
    format::FieldMetadata identity, FtsContainerWriter *writer,
    uint32_t ordinal) {
  if (!writer || schema_->fields.size() != 1) {
    return tl::make_unexpected(
        Status::InvalidArgument("finish_single_field requires 1-field writer"));
  }
  FTS_TRY_RES(publish_flush());
  FTS_TRY_RES(publish_merge());
  FTS_ASSIGN(tmp, FtsTempDir::Create(FileHelper::MakeFtsTmpDir(directory_)));
  if (runs_.empty()) {
    active_->freeze();
    return active_->write_field(0, std::move(identity), writer, ordinal, tmp);
  }
  const bool has_active = active_->rows() > 0;
  if (has_active) {
    active_->freeze();
  }
  return merge_live_field(0, has_active, std::move(identity), writer, ordinal,
                          tmp);
}

}  // namespace zvec::fts
