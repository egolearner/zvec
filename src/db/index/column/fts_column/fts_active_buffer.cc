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

#include "fts_active_buffer.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <new>
#include <queue>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/db/index_params.h>
#include "iterator/fts_score_bound.h"
#include "fts_pipeline.h"

namespace zvec::fts {
namespace {

inline uint64_t HashTerm(std::string_view s) {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h = (h ^ c) * 1099511628211ULL;
  }
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return h == 0 ? 1 : h;
}

class SlabArena {
 public:
  void *alloc(size_t bytes, size_t align = 8) {
    const size_t pad = (0 - used_) & (align - 1);
    if (cur_ && pad <= cap_ - used_ && bytes <= cap_ - used_ - pad) {
      void *p = cur_ + used_ + pad;
      used_ += pad + bytes;
      return p;
    }
    const size_t ncap = std::max(bytes + align, next_slab_);
    std::unique_ptr<uint8_t[]> slab(new (std::nothrow) uint8_t[ncap]);
    if (!slab) {
      return nullptr;
    }
    cur_ = slab.get();
    cap_ = ncap;
    const size_t ap = (0 - reinterpret_cast<uintptr_t>(cur_)) & (align - 1);
    used_ = ap + bytes;
    total_ += ncap;
    if (next_slab_ < (1u << 20)) {
      next_slab_ <<= 1;
    }
    slabs_.push_back(std::move(slab));
    return cur_ + ap;
  }
  size_t used_bytes() const {
    return total_ - (cap_ - used_);
  }

 private:
  std::vector<std::unique_ptr<uint8_t[]>> slabs_;
  uint8_t *cur_{nullptr};
  size_t cap_{0}, used_{0}, total_{0}, next_slab_{64 * 1024};
};

struct Slice {
  Slice *next{nullptr};
  uint32_t cap{0}, used{0};
  uint8_t data[1];
};

inline bool AppendSliceBytes(SlabArena &arena, Slice *&head, Slice *&tail,
                             const uint8_t *src, size_t len) {
  while (len > 0) {
    if (!tail || tail->used == tail->cap) {
      const uint32_t prev = tail ? tail->cap : 0;
      const uint32_t next_cap =
          prev == 0 ? 16u : (prev >= 4096u ? 4096u : prev * 4u);
      const uint32_t cap = std::max<uint32_t>(
          next_cap, static_cast<uint32_t>(std::min<size_t>(len, 4096)));
      auto *ns = static_cast<Slice *>(
          arena.alloc(offsetof(Slice, data) + cap, alignof(Slice)));
      if (!ns) {
        return false;
      }
      ns->next = nullptr;
      ns->cap = cap;
      ns->used = 0;
      (head ? tail->next : head) = ns;
      tail = ns;
    }
    const size_t take = std::min<size_t>(tail->cap - tail->used, len);
    std::memcpy(tail->data + tail->used, src, take);
    tail->used += static_cast<uint32_t>(take);
    src += take;
    len -= take;
  }
  return true;
}

inline bool AppendSliceVarint(SlabArena &arena, Slice *&head, Slice *&tail,
                              uint64_t v) {
  if (tail && tail->used < tail->cap && v < 0x80) {
    tail->data[tail->used++] = static_cast<uint8_t>(v);
    return true;
  }
  uint8_t tmp[10];
  return AppendSliceBytes(arena, head, tail, tmp, format::EncodeVarint(v, tmp));
}

struct SliceReader {
  const Slice *cur{nullptr};
  uint32_t pos{0};

  bool read_varint(uint64_t *out) {
    if (cur && pos < cur->used && cur->data[pos] < 0x80) {
      *out = cur->data[pos++];
      return true;
    }
    uint64_t res = 0;
    for (int s = 0; s < 64; s += 7) {
      while (cur && pos >= cur->used) {
        cur = cur->next;
        pos = 0;
      }
      if (!cur) {
        return false;
      }
      const uint8_t b = cur->data[pos++];
      res |= uint64_t{b & 0x7Fu} << s;
      if ((b & 0x80u) == 0) {
        *out = res;
        return true;
      }
    }
    return false;
  }
  bool read_positions(uint32_t tf, std::vector<uint32_t> *out) {
    out->clear();
    out->reserve(tf);
    uint64_t p = 0;
    for (uint32_t i = 0; i < tf; ++i) {
      uint64_t d = 0;
      if (!read_varint(&d)) {
        return false;
      }
      p = (i == 0) ? d : (p + d);
      out->push_back(static_cast<uint32_t>(p));
    }
    return true;
  }
};

struct TermEntry {
  uint64_t hash{0}, total_tf{0};
  const char *key{nullptr};
  uint32_t key_len{0}, df{0}, max_tf{0}, min_doc_len{UINT32_MAX};
  uint32_t last_doc{0}, first_pos{0};
  Slice *doc_head{nullptr}, *doc_tail{nullptr};
  Slice *pos_head{nullptr}, *pos_tail{nullptr};
  std::string_view key_view() const {
    return {key, key_len};
  }
  bool is_inline() const {
    return doc_head == nullptr;
  }
};

template <typename Fn>
Status EmitEntryPostings(const TermEntry &e, std::vector<uint32_t> *pos_buf,
                         Fn &&fn) {
  if (e.is_inline()) {
    const uint32_t p0 = e.first_pos;
    return fn(e.last_doc, 1u, &p0);
  }
  SliceReader dr{e.doc_head, 0};
  SliceReader pr{e.pos_head, 0};
  uint32_t doc = 0;
  for (uint32_t i = 0; i < e.df; ++i) {
    uint64_t code = 0;
    if (!dr.read_varint(&code)) {
      return Status::InternalError("Corrupt active doc slice");
    }
    const uint32_t delta = static_cast<uint32_t>(code >> 1);
    doc = (i == 0) ? delta : (doc + delta + 1);
    uint32_t tf = 1;
    if ((code & 1ULL) == 0) {
      uint64_t fm1 = 0;
      if (!dr.read_varint(&fm1)) {
        return Status::InternalError("Corrupt active tf slice");
      }
      tf = static_cast<uint32_t>(fm1 + 1);
    }
    if (!pr.read_positions(tf, pos_buf)) {
      return Status::InternalError("Corrupt active pos slice");
    }
    FTS_TRY(fn(doc, tf, pos_buf->data()));
  }
  return Status::OK();
}

struct HashSlot {
  uint64_t hash{0};
  TermEntry *entry{nullptr};
};

struct ActiveField {
  std::string name, analysis_identity;
  std::vector<HashSlot> table;
  std::vector<TermEntry *> entries;
  std::vector<uint32_t> doc_lengths;
  std::vector<uint8_t> presence;
  bool all_present{true}, sorted{false};
  uint64_t present_count{0}, total_tokens{0};

  TermEntry *find(std::string_view key, uint64_t hash) const {
    if (table.empty()) {
      return nullptr;
    }
    const size_t mask = table.size() - 1;
    for (size_t s = static_cast<size_t>(hash) & mask; table[s].entry;
         s = (s + 1) & mask) {
      if (table[s].hash == hash && table[s].entry->key_len == key.size() &&
          (key.empty() ||
           std::memcmp(table[s].entry->key, key.data(), key.size()) == 0)) {
        return table[s].entry;
      }
    }
    return nullptr;
  }
  TermEntry *insert_new(SlabArena &arena, std::string_view key, uint64_t hash) {
    if (table.empty()) {
      table.resize(256);
    } else if ((entries.size() + 1) * 10 >= table.size() * 7) {
      std::vector<HashSlot> next(table.size() * 2);
      const size_t mask = next.size() - 1;
      for (TermEntry *e : entries) {
        size_t s = static_cast<size_t>(e->hash) & mask;
        while (next[s].entry) {
          s = (s + 1) & mask;
        }
        next[s] = {e->hash, e};
      }
      table.swap(next);
    }
    auto *e = static_cast<TermEntry *>(
        arena.alloc(sizeof(TermEntry), alignof(TermEntry)));
    char *kb = (!e || key.empty())
                   ? nullptr
                   : static_cast<char *>(arena.alloc(key.size(), 1));
    if (!e || (!key.empty() && !kb)) {
      return nullptr;
    }
    new (e) TermEntry{};
    if (!key.empty()) {
      std::memcpy(kb, key.data(), key.size());
    }
    e->hash = hash;
    e->key = kb;
    e->key_len = static_cast<uint32_t>(key.size());
    entries.push_back(e);
    const size_t mask = table.size() - 1;
    size_t s = static_cast<size_t>(hash) & mask;
    while (table[s].entry) {
      s = (s + 1) & mask;
    }
    table[s] = {hash, e};
    return e;
  }
  size_t overhead_bytes() const {
    return table.capacity() * sizeof(HashSlot) +
           entries.capacity() * sizeof(TermEntry *) +
           doc_lengths.capacity() * sizeof(uint32_t) + presence.capacity();
  }
};

void AppendLenStr(std::string_view s, std::string *out) {
  format::AppendVarint(s.size(), out);
  out->append(s.data(), s.size());
}

}  // namespace

struct FtsActiveBuffer::Impl {
  FtsWritingSchema::Ptr schema;
  SlabArena arena;
  std::vector<ActiveField> fields;
  size_t memory_used() const {
    size_t total = arena.used_bytes();
    for (const auto &f : fields) {
      total += f.overhead_bytes();
    }
    return total;
  }
};

std::string MakeFtsAnalysisIdentity(const FieldSchema &field) {
  std::string out;
  auto p =
      std::dynamic_pointer_cast<zvec::FtsIndexParams>(field.index_params());
  AppendLenStr(p ? p->tokenizer_name() : std::string_view{}, &out);
  const auto &filters = p ? p->filters() : std::vector<std::string>{};
  format::AppendVarint(filters.size(), &out);
  for (const auto &f : filters) {
    AppendLenStr(f, &out);
  }
  AppendLenStr(p ? p->extra_params() : std::string_view{}, &out);
  return out;
}

Result<FtsWritingSchema::Ptr> FtsWritingSchema::Open(
    const FieldSchemaPtrList &fields) {
  auto schema = std::make_shared<FtsWritingSchema>();
  schema->fields.reserve(fields.size());
  for (const auto &f : fields) {
    auto fp =
        f && f->index_type() == IndexType::FTS
            ? std::dynamic_pointer_cast<zvec::FtsIndexParams>(f->index_params())
            : nullptr;
    if (!fp) {
      return tl::make_unexpected(
          Status::InvalidArgument("Invalid FTS field in FtsWritingSchema"));
    }
    FTS_ASSIGN(prep, zvec::detail::PrepareFtsPipeline(*fp));
    schema->fields.push_back(
        {f->name(), MakeFtsAnalysisIdentity(*f), std::move(prep)});
  }
  return schema;
}

FtsActiveBuffer::FtsActiveBuffer(std::unique_ptr<Impl> impl,
                                 size_t active_bytes)
    : impl_(std::move(impl)), active_bytes_(active_bytes) {}
FtsActiveBuffer::~FtsActiveBuffer() = default;

Result<FtsActiveBuffer::Ptr> FtsActiveBuffer::Create(
    FtsWritingSchema::Ptr schema, size_t active_bytes) {
  if (!schema || schema->fields.empty() || active_bytes < 4096) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FtsActiveBuffer arguments"));
  }
  auto impl = std::make_unique<Impl>();
  impl->schema = std::move(schema);
  impl->fields.resize(impl->schema->fields.size());
  for (size_t i = 0; i < impl->fields.size(); ++i) {
    impl->fields[i].name = impl->schema->fields[i].name;
    impl->fields[i].analysis_identity =
        impl->schema->fields[i].analysis_identity;
  }
  return Ptr(new FtsActiveBuffer(std::move(impl), active_bytes));
}

Result<FtsActiveBuffer::Ptr> FtsActiveBuffer::Create(
    const FieldSchemaPtrList &fields, size_t active_bytes) {
  FTS_ASSIGN(s, FtsWritingSchema::Open(fields));
  return Create(std::move(s), active_bytes);
}

size_t FtsActiveBuffer::memory_used() const {
  return impl_->memory_used();
}
size_t FtsActiveBuffer::field_count() const {
  return impl_->fields.size();
}
FtsDocumentLength FtsActiveBuffer::document(uint32_t fi, uint32_t row) const {
  const auto &f = impl_->fields[fi];
  if (row >= f.doc_lengths.size()) {
    return {false, 0};
  }
  const bool p =
      f.all_present || ((f.presence[row >> 3] & (1u << (row & 7u))) != 0);
  return {p, p ? f.doc_lengths[row] : 0u};
}
uint64_t FtsActiveBuffer::present_count(uint32_t fi) const {
  return impl_->fields[fi].present_count;
}
uint64_t FtsActiveBuffer::total_tokens(uint32_t fi) const {
  return impl_->fields[fi].total_tokens;
}
const std::string &FtsActiveBuffer::field_name(uint32_t fi) const {
  return impl_->fields[fi].name;
}
const std::string &FtsActiveBuffer::field_analysis_identity(uint32_t fi) const {
  return impl_->fields[fi].analysis_identity;
}

Result<std::unique_ptr<PreparedFtsDocument>> FtsActiveBuffer::prepare(
    const FieldValues &values,
    std::unique_ptr<PreparedFtsDocument> reuse) const {
  const size_t nf = impl_->fields.size();
  if (frozen_ || values.size() != nf) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FtsActiveBuffer::prepare state"));
  }
  auto doc = reuse ? std::move(reuse) : std::make_unique<PreparedFtsDocument>();
  doc->applied_ = false;
  doc->spilled_run_.reset();
  doc->fields_.resize(nf);
  const size_t cur_mem = impl_->memory_used();
  size_t est_base = nf * 8;
  size_t est_new_max = 0;

  struct RawTok {
    uint32_t off, len, pos;
    uint64_t hash;
  };
  thread_local std::vector<RawTok> raw;

  for (size_t i = 0; i < nf; ++i) {
    auto &fd = doc->fields_[i];
    fd.text_arena.clear();
    fd.terms.clear();
    fd.positions.clear();
    fd.token_count = 0;
    fd.present = values[i].has_value();
    if (!fd.present || values[i]->empty()) {
      continue;
    }
    FTS_ASSIGN(pipe, impl_->schema->fields[i].pipeline.get());
    raw.clear();
    FTS_TRY_RES(pipe->analyze_to(
        *values[i],
        [&](std::string_view tok, uint32_t, uint32_t pos) -> Status {
          if (fd.token_count == UINT32_MAX ||
              fd.text_arena.size() + tok.size() > active_bytes_ ||
              raw.size() * 16 > active_bytes_) {
            return Status{StatusCode::RESOURCE_EXHAUSTED,
                          "FTS document exceeds active buffer budget"};
          }
          const uint32_t off = static_cast<uint32_t>(fd.text_arena.size());
          fd.text_arena.append(tok.data(), tok.size());
          raw.push_back(
              {off, static_cast<uint32_t>(tok.size()), pos, HashTerm(tok)});
          ++fd.token_count;
          return Status::OK();
        }));
    if (raw.empty()) {
      continue;
    }
    const char *base = fd.text_arena.data();
    auto cmp = [base](const RawTok &a, const RawTok &b) {
      if (a.hash != b.hash) {
        return a.hash < b.hash;
      }
      const int c =
          format::CompareTerms({base + a.off, a.len}, {base + b.off, b.len});
      return c != 0 ? (c < 0) : (a.pos < b.pos);
    };
    if (raw.size() <= 32) {
      for (size_t a = 1; a < raw.size(); ++a) {
        RawTok v = raw[a];
        size_t b = a;
        while (b > 0 && cmp(v, raw[b - 1])) {
          raw[b] = raw[b - 1];
          --b;
        }
        raw[b] = v;
      }
    } else {
      std::sort(raw.begin(), raw.end(), cmp);
    }
    fd.positions.reserve(raw.size());
    for (size_t k = 0; k < raw.size();) {
      const size_t s0 = k;
      const uint32_t poff = static_cast<uint32_t>(fd.positions.size());
      const char *kptr = base + raw[s0].off;
      const uint32_t klen = raw[s0].len;
      const uint64_t kh = raw[s0].hash;
      while (k < raw.size() && raw[k].hash == kh && raw[k].len == klen &&
             (klen == 0 || std::memcmp(base + raw[k].off, kptr, klen) == 0)) {
        fd.positions.push_back(raw[k++].pos);
      }
      const uint32_t tf = static_cast<uint32_t>(k - s0);
      fd.terms.push_back({raw[s0].off, klen, poff, tf, kh});
      est_base += (tf == 1 ? 6u : (10u + tf * 3u));
      est_new_max += sizeof(TermEntry) + klen + 32;
    }
  }
  // Skip expensive per-term hash probes whenever worst-case estimate fits!
  if (cur_mem + est_base + est_new_max > active_bytes_) {
    size_t exact = est_base;
    for (size_t i = 0; i < nf; ++i) {
      const auto &fd = doc->fields_[i];
      const char *base = fd.text_arena.data();
      for (const auto &tp : fd.terms) {
        if (!impl_->fields[i].find({base + tp.text_off, tp.text_len},
                                   tp.hash)) {
          exact += sizeof(TermEntry) + tp.text_len + 32;
        }
      }
    }
    if (cur_mem + exact > active_bytes_) {
      return tl::make_unexpected(Status{StatusCode::RESOURCE_EXHAUSTED,
                                        "FTS active buffer budget reached"});
    }
  }
  return doc;
}

bool FtsActiveBuffer::apply(PreparedFtsDocument &doc) {
  if (frozen_ || doc.applied_ || rows_ == UINT32_MAX) {
    return false;
  }
  const uint32_t row = rows_;
  for (size_t i = 0; i < impl_->fields.size(); ++i) {
    auto &af = impl_->fields[i];
    const auto &fd = doc.fields_[i];
    af.doc_lengths.push_back(fd.present ? fd.token_count : 0u);
    if (!fd.present) {
      if (af.all_present) {
        af.all_present = false;
        af.presence.assign((size_t{row} + 8) / 8, 0);
        for (uint32_t r = 0; r < row; ++r) {
          af.presence[r >> 3] |= static_cast<uint8_t>(1u << (r & 7u));
        }
      } else if ((row >> 3) >= af.presence.size()) {
        af.presence.push_back(0);
      }
      continue;
    }
    if (!af.all_present) {
      if ((row >> 3) >= af.presence.size()) {
        af.presence.push_back(0);
      }
      af.presence[row >> 3] |= static_cast<uint8_t>(1u << (row & 7u));
    }
    ++af.present_count;
    af.total_tokens += fd.token_count;
    const char *base = fd.text_arena.data();
    const uint32_t dl = fd.token_count;
    for (const auto &tp : fd.terms) {
      const std::string_view key(base + tp.text_off, tp.text_len);
      TermEntry *e = af.find(key, tp.hash);
      if (!e && !(e = af.insert_new(impl_->arena, key, tp.hash))) {
        return false;
      }
      const uint32_t *pp = fd.positions.data() + tp.pos_off;
      if (e->df == 0 && tp.tf == 1) {
        e->df = e->max_tf = 1;
        e->total_tf = 1;
        e->min_doc_len = dl;
        e->last_doc = row;
        e->first_pos = pp[0];
        continue;
      }
      if (e->df == 1 && e->is_inline()) {
        if (!AppendSliceVarint(impl_->arena, e->doc_head, e->doc_tail,
                               (uint64_t{e->last_doc} << 1) | 1ULL) ||
            !AppendSliceVarint(impl_->arena, e->pos_head, e->pos_tail,
                               e->first_pos)) {
          return false;
        }
      }
      const uint64_t delta = (e->df == 0) ? row : (row - e->last_doc - 1);
      if (!AppendSliceVarint(impl_->arena, e->doc_head, e->doc_tail,
                             (delta << 1) | (tp.tf == 1 ? 1ULL : 0ULL)) ||
          (tp.tf > 1 && !AppendSliceVarint(impl_->arena, e->doc_head,
                                           e->doc_tail, tp.tf - 1))) {
        return false;
      }
      for (uint32_t k = 0, prev = 0; k < tp.tf; prev = pp[k++]) {
        if (!AppendSliceVarint(impl_->arena, e->pos_head, e->pos_tail,
                               k == 0 ? pp[k] : (pp[k] - prev))) {
          return false;
        }
      }
      ++e->df;
      e->total_tf += tp.tf;
      e->max_tf = std::max(e->max_tf, tp.tf);
      e->min_doc_len = std::min(e->min_doc_len, dl);
      e->last_doc = row;
    }
  }
  ++rows_;
  doc.applied_ = true;
  return true;
}

void FtsActiveBuffer::freeze() {
  if (frozen_) {
    return;
  }
  frozen_ = true;
  for (auto &f : impl_->fields) {
    if (!f.sorted) {
      std::sort(f.entries.begin(), f.entries.end(),
                [](const TermEntry *a, const TermEntry *b) {
                  return format::CompareTerms(a->key_view(), b->key_view()) < 0;
                });
      f.sorted = true;
    }
  }
}

Result<format::FieldMetadata> FtsActiveBuffer::write_field(
    uint32_t fi, format::FieldMetadata meta, FtsContainerWriter *container,
    uint32_t ordinal, const std::shared_ptr<FtsTempDir> &tmp,
    BM25Params params) const {
  if (!frozen_ || fi >= impl_->fields.size()) {
    return tl::make_unexpected(
        Status::InvalidArgument("FtsActiveBuffer must be frozen before write"));
  }
  const auto &af = impl_->fields[fi];
  meta.name = af.name;
  meta.analysis_identity = af.analysis_identity;
  meta.present_count = meta.scoring_doc_count = af.present_count;
  meta.total_tokens = af.total_tokens;
  FTS_ASSIGN(fw, FtsFieldWriter::Create(rows_, std::move(meta), params, tmp));
  FTS_TRY_RES(fw->set_documents(af.doc_lengths, af.presence, af.present_count,
                                af.total_tokens));
  std::vector<uint32_t> pos;
  for (const TermEntry *e : af.entries) {
    FTS_TRY_RES(fw->begin_term(e->key_view()));
    FTS_TRY_RES(EmitEntryPostings(
        *e, &pos, [&](uint32_t d, uint32_t tf, const uint32_t *pp) {
          return fw->add_posting(d, tf, pp);
        }));
    FTS_TRY_RES(fw->end_term());
  }
  return fw->finish(container, ordinal);
}

namespace {

struct FrozenTermIterImpl final : public FtsActiveBuffer::FrozenTermIter {
  FtsActiveBuffer::Ptr owner;
  const ActiveField *field{nullptr};
  const TermEntry *cur{nullptr};
  size_t idx{0};
  std::vector<uint32_t> pos;
  bool next(std::string_view *out) override {
    if (idx >= field->entries.size()) {
      cur = nullptr;
      return false;
    }
    cur = field->entries[idx++];
    *out = cur->key_view();
    return true;
  }
  Status emit_postings(
      const std::function<Status(uint32_t, uint32_t, const uint32_t *)> &cb)
      override {
    return cur ? EmitEntryPostings(*cur, &pos, cb) : Status::OK();
  }
  Status emit_to_writer(FtsFieldWriter *w, uint32_t off) override {
    return cur ? EmitEntryPostings(
                     *cur, &pos,
                     [&](uint32_t d, uint32_t tf, const uint32_t *pp) {
                       return w->add_posting(off + d, tf, pp);
                     })
               : Status::OK();
  }
};

class ActivePosting final : public FtsReadPosting {
 public:
  ActivePosting(FtsActiveBuffer::Ptr owner, const ActiveField *f,
                const TermEntry *e, uint32_t lim, const BM25Scorer *sc,
                uint64_t df)
      : owner_(std::move(owner)),
        field_(f),
        entry_(e),
        limit_(lim),
        scorer_(sc),
        df_(df),
        dr_{e->doc_head, 0},
        pr_{e->pos_head, 0} {}
  Result<uint32_t> next() override {
    if (eof_) {
      return UINT32_MAX;
    }
    if (entry_->is_inline()) {
      if (started_ || entry_->last_doc >= limit_) {
        eof_ = true;
        return cur_doc_ = UINT32_MAX;
      }
      started_ = true;
      cur_tf_ = 1;
      return cur_doc_ = entry_->last_doc;
    }
    if (started_ && !pos_read_) {
      for (uint32_t i = 0; i < cur_tf_; ++i) {
        uint64_t dummy = 0;
        pr_.read_varint(&dummy);
      }
    }
    uint64_t code = 0;
    if (seen_ >= entry_->df || !dr_.read_varint(&code)) {
      eof_ = true;
      return cur_doc_ = UINT32_MAX;
    }
    const uint32_t delta = static_cast<uint32_t>(code >> 1);
    const uint32_t doc = started_ ? (cur_doc_ + delta + 1) : delta;
    uint32_t tf = 1;
    if ((code & 1ULL) == 0) {
      uint64_t fm1 = 0;
      if (!dr_.read_varint(&fm1)) {
        eof_ = true;
        return cur_doc_ = UINT32_MAX;
      }
      tf = static_cast<uint32_t>(fm1 + 1);
    }
    if (doc >= limit_) {
      eof_ = true;
      return cur_doc_ = UINT32_MAX;
    }
    started_ = true;
    ++seen_;
    cur_doc_ = doc;
    cur_tf_ = tf;
    pos_read_ = false;
    return cur_doc_;
  }
  Result<uint32_t> advance(uint32_t target) override {
    if (started_ && cur_doc_ >= target) {
      return cur_doc_;
    }
    while (!eof_) {
      auto d = next();
      if (!d || *d >= target) {
        return d;
      }
    }
    return UINT32_MAX;
  }
  Result<FtsReadPayload> payload() override {
    return FtsReadPayload{cur_tf_, field_->doc_lengths[cur_doc_]};
  }
  Result<FtsPostingBound> bound(uint32_t, float boost) override {
    return FtsPostingBound{BlockScoreUpperBound(*scorer_, df_, entry_->max_tf,
                                                entry_->min_doc_len, boost),
                           entry_->last_doc};
  }
  Status decode_current_positions(std::vector<uint32_t> *out) override {
    if (entry_->is_inline()) {
      out->assign(1, entry_->first_pos);
      return Status::OK();
    }
    if (!pos_read_) {
      if (!pr_.read_positions(cur_tf_, &cached_pos_)) {
        return Status::InternalError("Failed to decode active FTS positions");
      }
      pos_read_ = true;
    }
    *out = cached_pos_;
    return Status::OK();
  }

 private:
  FtsActiveBuffer::Ptr owner_;
  const ActiveField *field_;
  const TermEntry *entry_;
  uint32_t limit_{0}, seen_{0}, cur_doc_{UINT32_MAX}, cur_tf_{0};
  const BM25Scorer *scorer_;
  uint64_t df_{0};
  SliceReader dr_, pr_;
  bool started_{false}, eof_{false}, pos_read_{false};
  std::vector<uint32_t> cached_pos_;
};

class ActiveTerm final : public FtsReadTerm {
 public:
  ActiveTerm(FtsActiveBuffer::Ptr o, const ActiveField *f, const TermEntry *e,
             uint32_t lim, BM25ScorerPtr sc)
      : owner_(std::move(o)),
        field_(f),
        entry_(e),
        limit_(lim),
        scorer_(std::move(sc)) {}
  uint64_t df() const override {
    return entry_->df;
  }
  uint32_t max_tf() const override {
    return entry_->max_tf;
  }
  uint32_t min_doc_len() const override {
    return entry_->min_doc_len;
  }
  float max_score(float boost) const override {
    return BlockScoreUpperBound(*scorer_, entry_->df, entry_->max_tf,
                                entry_->min_doc_len, boost);
  }
  Result<FtsReadPosting::Ptr> postings(float) const override {
    return FtsReadPosting::Ptr(new ActivePosting(owner_, field_, entry_, limit_,
                                                 scorer_.get(), entry_->df));
  }
  Result<FtsReadPosting::Ptr> postings_with_scorer(const BM25Scorer *ov,
                                                   uint64_t ov_df,
                                                   float) const override {
    return FtsReadPosting::Ptr(
        new ActivePosting(owner_, field_, entry_, limit_, ov, ov_df));
  }
  Result<FtsReadPosition::Ptr> positions(uint32_t doc) const override {
    ActivePosting p(owner_, field_, entry_, limit_, scorer_.get(), entry_->df);
    FTS_ASSIGN(d, p.advance(doc));
    std::vector<uint32_t> vals;
    if (d == doc) {
      FTS_TRY_RES(p.decode_current_positions(&vals));
    }
    return FtsReadPosition::Ptr(new VectorPositionCursor(std::move(vals)));
  }
  Status collect_topk(const BM25Scorer &scorer, uint64_t df, float boost,
                      uint32_t base_doc, const IndexFilter *filter,
                      FtsTopK *topk) const override {
    if (topk->full &&
        BlockScoreUpperBound(scorer, df, entry_->max_tf, entry_->min_doc_len,
                             boost) <= topk->threshold) {
      return Status::OK();
    }
    const float idf = scorer.stats().total_docs > 0 ? scorer.idf(df) : 0.0f;
    const float w = idf > 0.0f ? boost * idf : 0.0f;
    if (w <= 0.0f) {
      return Status::OK();
    }
    const auto p = scorer.params();
    const float avg = scorer.stats().avg_doc_len();
    const uint32_t *dls = field_->doc_lengths.data();
    if (entry_->is_inline()) {
      if (entry_->last_doc < limit_ &&
          (!filter || !filter->is_filtered(base_doc + entry_->last_doc))) {
        topk->push(
            base_doc + entry_->last_doc,
            BM25Scorer::score_payload(w, 1u, dls[entry_->last_doc], p, avg));
      }
      return Status::OK();
    }
    SliceReader dr{entry_->doc_head, 0};
    uint32_t doc = 0;
    for (uint32_t i = 0; i < entry_->df; ++i) {
      uint64_t code = 0;
      if (!dr.read_varint(&code)) {
        break;
      }
      const uint32_t delta = static_cast<uint32_t>(code >> 1);
      doc = (i == 0) ? delta : (doc + delta + 1);
      uint32_t tf = 1;
      if ((code & 1ULL) == 0) {
        uint64_t fm1 = 0;
        if (!dr.read_varint(&fm1)) {
          break;
        }
        tf = static_cast<uint32_t>(fm1 + 1);
      }
      if (doc >= limit_) {
        break;
      }
      if (!filter || !filter->is_filtered(base_doc + doc)) {
        topk->push(base_doc + doc,
                   BM25Scorer::score_payload(w, tf, dls[doc], p, avg));
      }
    }
    return Status::OK();
  }

 private:
  FtsActiveBuffer::Ptr owner_;
  const ActiveField *field_;
  const TermEntry *entry_;
  uint32_t limit_{0};
  BM25ScorerPtr scorer_;
};

class ActiveSegmentReader final : public FtsSegmentReader {
 public:
  ActiveSegmentReader(FtsActiveBuffer::Ptr o, const ActiveField *f,
                      uint32_t rows, BM25ScorerPtr sc)
      : owner_(std::move(o)), field_(f), rows_(rows), scorer_(std::move(sc)) {}
  BM25ScorerPtr scorer() const override {
    return scorer_;
  }
  Result<FtsReadTerm::Ptr> lookup(std::string_view term) const override {
    TermEntry *e = rows_ > 0 ? field_->find(term, HashTerm(term)) : nullptr;
    return (e && e->df > 0) ? FtsReadTerm::Ptr(std::make_shared<ActiveTerm>(
                                  owner_, field_, e, rows_, scorer_))
                            : FtsReadTerm::Ptr{};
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
    FtsTopK topk(params.topk);
    if (params.topk > 0 && rows_ > 0) {
      if (TermEntry *e = field_->find(tn.term, HashTerm(tn.term));
          e && e->df > 0) {
        ActiveTerm at(owner_, field_, e, rows_, scorer_);
        FTS_TRY_RES(at.collect_topk(*scorer_, e->df, tn.boost, 0,
                                    params.filter.get(), &topk));
      }
    }
    return std::optional<std::vector<FtsResult>>{topk.drain()};
  }

 private:
  FtsActiveBuffer::Ptr owner_;
  const ActiveField *field_;
  uint32_t rows_{0};
  BM25ScorerPtr scorer_;
};

}  // namespace

std::unique_ptr<FtsActiveBuffer::FrozenTermIter>
FtsActiveBuffer::open_frozen_iter(uint32_t fi) const {
  auto it = std::make_unique<FrozenTermIterImpl>();
  it->owner = std::const_pointer_cast<FtsActiveBuffer>(shared_from_this());
  it->field = &impl_->fields[fi];
  return it;
}

Result<FtsSegmentReader::Ptr> FtsActiveBuffer::reader(uint32_t fi,
                                                      BM25Params params) const {
  if (fi >= impl_->fields.size()) {
    return tl::make_unexpected(
        Status::InvalidArgument("FTS active buffer field index out of range"));
  }
  const auto &af = impl_->fields[fi];
  auto sc = std::make_shared<BM25Scorer>(params);
  sc->update_stats(af.present_count, af.total_tokens);
  return FtsSegmentReader::Ptr(std::make_shared<ActiveSegmentReader>(
      std::const_pointer_cast<FtsActiveBuffer>(shared_from_this()), &af, rows_,
      std::move(sc)));
}

Result<format::Metadata> WriteSpilledSingleDocument(
    const FtsWritingSchema &schema, const FtsActiveBuffer::FieldValues &values,
    const std::string &dest_path, const std::shared_ptr<FtsTempDir> &tmp,
    uint64_t segment_id, uint32_t block_id, uint32_t parent_begin,
    uint64_t generation, const format::Identity &writer_id, size_t chunk_bytes,
    format::Digest *out_digest) {
  FTS_ASSIGN(cw, FtsContainerWriter::Create(dest_path));
  format::Metadata meta;
  meta.required_features = format::kFeatureRunLocalDocids;
  meta.base_id = format::NewIdentity();
  meta.generation = generation;
  meta.block_id = block_id;
  meta.segment_id = segment_id;
  meta.row_count = 1;
  meta.parent_row_begin = parent_begin;
  const size_t min_chunk = std::max<size_t>(chunk_bytes, 64 * 1024);

  for (size_t fi = 0; fi < schema.fields.size(); ++fi) {
    const auto &info = schema.fields[fi];
    const bool present = values[fi].has_value();
    uint64_t tok_cnt = 0;
    struct Rec {
      std::string term;
      uint32_t pos{0};
    };
    std::vector<std::string> files;
    std::vector<Rec> chunk;
    size_t cmem = 0;
    auto flush_chunk = [&]() -> Status {
      if (chunk.empty()) {
        return Status::OK();
      }
      std::sort(chunk.begin(), chunk.end(), [](const Rec &a, const Rec &b) {
        const int c = format::CompareTerms(a.term, b.term);
        return c != 0 ? (c < 0) : (a.pos < b.pos);
      });
      const std::string p = tmp->next_file(".chunk");
      std::FILE *fp = std::fopen(p.c_str(), "wb");
      if (!fp) {
        return Status::InternalError("Failed to create FTS spill chunk");
      }
      for (const auto &r : chunk) {
        const uint32_t len = static_cast<uint32_t>(r.term.size());
        if (std::fwrite(&len, 4, 1, fp) != 1 ||
            (len > 0 && std::fwrite(r.term.data(), 1, len, fp) != len) ||
            std::fwrite(&r.pos, 4, 1, fp) != 1) {
          std::fclose(fp);
          return Status::InternalError("Failed to write FTS spill chunk");
        }
      }
      std::fclose(fp);
      files.push_back(p);
      chunk.clear();
      cmem = 0;
      return Status::OK();
    };
    if (present && !values[fi]->empty()) {
      FTS_ASSIGN(pipe, info.pipeline.get());
      FTS_TRY_RES(pipe->analyze_to(
          *values[fi],
          [&](std::string_view tok, uint32_t, uint32_t pos) -> Status {
            if (tok_cnt == UINT32_MAX) {
              return Status{StatusCode::RESOURCE_EXHAUSTED,
                            "FTS spilled document exceeds token limit"};
            }
            chunk.push_back({std::string(tok), pos});
            cmem += sizeof(Rec) + tok.size();
            ++tok_cnt;
            return cmem >= min_chunk ? flush_chunk() : Status::OK();
          }));
      FTS_TRY_RES(flush_chunk());
    }
    format::FieldMetadata fm;
    fm.id = writer_id;
    fm.name = info.name;
    fm.analysis_identity = info.analysis_identity;
    fm.present_count = fm.scoring_doc_count = present ? 1 : 0;
    fm.total_tokens = tok_cnt;
    FTS_ASSIGN(fw, FtsFieldWriter::Create(1, std::move(fm), BM25Params{}, tmp));
    FTS_TRY_RES(fw->set_documents(
        {present ? static_cast<uint32_t>(tok_cnt) : 0u},
        present ? std::vector<uint8_t>{} : std::vector<uint8_t>{0u},
        present ? 1u : 0u, tok_cnt));

    struct Stream {
      std::FILE *fp{nullptr};
      std::string term;
      uint32_t pos{0};
      ~Stream() {
        if (fp) {
          std::fclose(fp);
        }
      }
      bool next() {
        uint32_t len = 0;
        if (std::fread(&len, 4, 1, fp) != 1) {
          return false;
        }
        term.resize(len);
        return (len == 0 || std::fread(term.data(), 1, len, fp) == len) &&
               std::fread(&pos, 4, 1, fp) == 1;
      }
    };
    std::vector<std::unique_ptr<Stream>> streams;
    auto cmp = [&](size_t a, size_t b) {
      const int c = format::CompareTerms(streams[a]->term, streams[b]->term);
      return c != 0 ? (c > 0) : (streams[a]->pos > streams[b]->pos);
    };
    std::priority_queue<size_t, std::vector<size_t>, decltype(cmp)> pq(cmp);
    for (const auto &cf : files) {
      auto st = std::make_unique<Stream>();
      st->fp = std::fopen(cf.c_str(), "rb");
      if (!st->fp) {
        return tl::make_unexpected(
            Status::InternalError("Failed to open FTS spill chunk"));
      }
      if (st->next()) {
        pq.push(streams.size());
      }
      streams.push_back(std::move(st));
    }
    std::string cur_t;
    std::vector<uint32_t> cur_p;
    auto emit = [&]() -> Status {
      if (cur_p.empty()) {
        return Status::OK();
      }
      FTS_TRY(fw->begin_term(cur_t));
      FTS_TRY(fw->add_posting(0, static_cast<uint32_t>(cur_p.size()),
                              cur_p.data()));
      cur_p.clear();
      return fw->end_term();
    };
    while (!pq.empty()) {
      const size_t si = pq.top();
      pq.pop();
      if (!cur_p.empty() && streams[si]->term != cur_t) {
        FTS_TRY_RES(emit());
      }
      if (cur_p.empty()) {
        cur_t = streams[si]->term;
      }
      cur_p.push_back(streams[si]->pos);
      if (streams[si]->next()) {
        pq.push(si);
      }
    }
    FTS_TRY_RES(emit());
    FTS_ASSIGN(done, fw->finish(cw.get(), static_cast<uint32_t>(fi)));
    meta.fields.push_back(std::move(done));
  }
  FTS_TRY_RES(cw->finish(meta, out_digest));
  return meta;
}

}  // namespace zvec::fts
