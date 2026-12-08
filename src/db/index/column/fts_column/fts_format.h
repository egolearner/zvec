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

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <zvec/db/status.h>
#include "db/common/constants.h"

#define FTS_CAT_I(a, b) a##b
#define FTS_CAT(a, b) FTS_CAT_I(a, b)

#define FTS_TRY(expr)                        \
  do {                                       \
    Status FTS_CAT(_fs_, __LINE__) = (expr); \
    if (!FTS_CAT(_fs_, __LINE__).ok()) {     \
      return FTS_CAT(_fs_, __LINE__);        \
    }                                        \
  } while (0)

#define FTS_TRY_RES(expr)                                  \
  do {                                                     \
    Status FTS_CAT(_fs_, __LINE__) = (expr);               \
    if (!FTS_CAT(_fs_, __LINE__).ok()) {                   \
      return tl::make_unexpected(FTS_CAT(_fs_, __LINE__)); \
    }                                                      \
  } while (0)

#define FTS_ASSIGN(lhs, expr)                                    \
  auto FTS_CAT(_fr_, __LINE__) = (expr);                         \
  if (!FTS_CAT(_fr_, __LINE__)) {                                \
    return tl::make_unexpected(FTS_CAT(_fr_, __LINE__).error()); \
  }                                                              \
  auto lhs = std::move(*FTS_CAT(_fr_, __LINE__))

#define FTS_ASSIGN_OR_STATUS(lhs, expr)     \
  auto FTS_CAT(_fr_, __LINE__) = (expr);    \
  if (!FTS_CAT(_fr_, __LINE__)) {           \
    return FTS_CAT(_fr_, __LINE__).error(); \
  }                                         \
  auto lhs = std::move(*FTS_CAT(_fr_, __LINE__))

namespace zvec::fts::format {

using Digest = std::array<uint8_t, 32>;
using Identity = std::array<uint8_t, 16>;

constexpr uint32_t kContainerVersion = 3;
constexpr uint64_t kFeatureRunLocalDocids = 1ULL << 0;
constexpr size_t kMetadataBudget = 4 * 1024 * 1024;
constexpr size_t kMaxFields = kMaxScalarFieldSize;
constexpr uint32_t kBlockDocs = 128;
constexpr uint32_t kDictBlockTerms = 64;
constexpr uint32_t kDictRestartInterval = 16;
constexpr size_t kDictBlockTargetBytes = 4096;
constexpr size_t kSkipEntryBytes = 40;
constexpr size_t kFenceEntryBytes = 20;
constexpr size_t kMaxInMemoryFences = 65536;
constexpr uint32_t kPosCheckpointInterval = 32;

inline bool ValidRange(uint64_t offset, uint64_t length, uint64_t size) {
  return offset <= size && length <= size - offset;
}

inline int CompareTerms(std::string_view a, std::string_view b) {
  const size_t n = a.size() < b.size() ? a.size() : b.size();
  if (n > 0) {
    const int c = std::memcmp(a.data(), b.data(), n);
    if (c != 0) {
      return c < 0 ? -1 : 1;
    }
  }
  return a.size() < b.size() ? -1 : (a.size() > b.size() ? 1 : 0);
}

inline uint64_t TermPrefixBE64(std::string_view term) {
  uint8_t b[8]{};
  if (!term.empty()) {
    std::memcpy(b, term.data(), term.size() < 8 ? term.size() : 8);
  }
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v = (v << 8) | b[i];
  }
  return v;
}

template <typename T>
inline void PutLE(uint8_t *dst, T v) {
  for (size_t i = 0; i < sizeof(T); ++i) {
    dst[i] = static_cast<uint8_t>(v >> (i * 8));
  }
}

template <typename T>
inline T GetLE(const uint8_t *p) {
  T v = 0;
  for (size_t i = 0; i < sizeof(T); ++i) {
    v |= static_cast<T>(p[i]) << (i * 8);
  }
  return v;
}

inline void PutU16(uint8_t *d, uint16_t v) {
  PutLE(d, v);
}
inline void PutU32(uint8_t *d, uint32_t v) {
  PutLE(d, v);
}
inline void PutU64(uint8_t *d, uint64_t v) {
  PutLE(d, v);
}
inline void PutF32(uint8_t *d, float v) {
  uint32_t b = 0;
  std::memcpy(&b, &v, 4);
  PutLE(d, b);
}
inline uint16_t GetU16(const uint8_t *p) {
  return GetLE<uint16_t>(p);
}
inline uint32_t GetU32(const uint8_t *p) {
  return GetLE<uint32_t>(p);
}
inline uint64_t GetU64(const uint8_t *p) {
  return GetLE<uint64_t>(p);
}
inline float GetF32(const uint8_t *p) {
  const uint32_t b = GetLE<uint32_t>(p);
  float v = 0.0f;
  std::memcpy(&v, &b, 4);
  return v;
}

inline size_t EncodeVarint(uint64_t v, uint8_t *dst) {
  size_t n = 0;
  while (v >= 0x80) {
    dst[n++] = static_cast<uint8_t>(v | 0x80);
    v >>= 7;
  }
  dst[n++] = static_cast<uint8_t>(v);
  return n;
}

inline const uint8_t *DecodeVarint(const uint8_t *p, const uint8_t *end,
                                   uint64_t *out) {
  if (p < end && *p < 0x80) {
    *out = *p;
    return p + 1;
  }
  uint64_t r = 0;
  for (int s = 0; s < 64 && p < end; s += 7) {
    const uint8_t b = *p++;
    if (s == 63 && b > 1) {
      return nullptr;
    }
    r |= uint64_t{b & 0x7Fu} << s;
    if ((b & 0x80u) == 0) {
      *out = r;
      return p;
    }
  }
  return nullptr;
}

inline const uint8_t *DecodeVarint32(const uint8_t *p, const uint8_t *end,
                                     uint32_t *out) {
  uint64_t v = 0;
  p = DecodeVarint(p, end, &v);
  if (!p || v > UINT32_MAX) {
    return nullptr;
  }
  *out = static_cast<uint32_t>(v);
  return p;
}

template <typename T, typename Buf>
inline void AppendLE(T v, Buf *out) {
  uint8_t b[sizeof(T)];
  PutLE(b, v);
  out->insert(out->end(), b, b + sizeof(T));
}
template <typename Buf>
inline void AppendU16(uint16_t v, Buf *out) {
  AppendLE(v, out);
}
template <typename Buf>
inline void AppendU32(uint32_t v, Buf *out) {
  AppendLE(v, out);
}
template <typename Buf>
inline void AppendU64(uint64_t v, Buf *out) {
  AppendLE(v, out);
}
template <typename Buf>
inline void AppendF32(float v, Buf *out) {
  uint32_t b = 0;
  std::memcpy(&b, &v, 4);
  AppendLE(b, out);
}
template <typename Buf>
inline void AppendVarint(uint64_t v, Buf *out) {
  uint8_t b[10];
  out->insert(out->end(), b, b + EncodeVarint(v, b));
}

Digest ComputeSha256(std::string_view data);
Identity NewIdentity();

struct FieldMetadata {
  Identity id{};
  std::string name, analysis_identity, first_term, last_term;
  uint64_t present_count{0}, scoring_doc_count{0}, total_tokens{0};
  uint64_t term_count{0}, dict_block_count{0};
  float bm25_k1{1.2f}, bm25_b{0.75f};
  bool has_presence_bitmap{false}, last_term_truncated{false};
};

struct SectionMetadata {
  std::string name;
  uint64_t length{0};
  uint32_t crc32c{0};
};

struct Metadata {
  uint32_t version{kContainerVersion}, minor_version{0}, block_id{0};
  uint64_t required_features{0}, optional_features{0};
  Identity base_id{};
  uint64_t generation{0}, segment_id{0}, row_count{0};
  std::optional<uint64_t> parent_row_begin;
  std::vector<FieldMetadata> fields;
  std::vector<SectionMetadata> sections;
};

Result<std::string> EncodeMetadata(const Metadata &meta,
                                   size_t budget = kMetadataBudget);
Result<Metadata> DecodeMetadata(std::string_view bytes,
                                size_t budget = kMetadataBudget);

enum class TermMode : uint8_t {
  kSingletonUnit = 0,
  kShortVarint = 1,
  kPackedBlocks = 2,
};

struct TermMeta {
  TermMode mode{TermMode::kSingletonUnit};
  uint32_t df{0}, max_tf{1}, min_doc_len{1}, inline_doc{0}, inline_pos{0};
  uint32_t post_len{0}, num_blocks{0};
  uint64_t total_tf{0}, post_off{0}, pos_off{0}, pos_len{0}, skip_off{0};
  float max_score{0.0f};
};

void EncodeTermMeta(const TermMeta &meta, std::vector<uint8_t> *out);
const uint8_t *DecodeTermMeta(const uint8_t *p, const uint8_t *end,
                              TermMeta *out);

struct SkipEntry {
  uint32_t first_doc{0}, last_doc{0};
  float max_score{0.0f};
  uint32_t max_tf{1}, min_doc_len{1}, post_len{0};
  uint64_t post_off{0}, pos_off{0};
};

inline void EncodeSkipEntry(const SkipEntry &s, uint8_t *d) {
  PutU32(d, s.first_doc);
  PutU32(d + 4, s.last_doc);
  PutF32(d + 8, s.max_score);
  PutU32(d + 12, s.max_tf);
  PutU32(d + 16, s.min_doc_len);
  PutU32(d + 20, s.post_len);
  PutU64(d + 24, s.post_off);
  PutU64(d + 32, s.pos_off);
}

inline SkipEntry DecodeSkipEntry(const uint8_t *p) {
  return {GetU32(p),      GetU32(p + 4),  GetF32(p + 8),  GetU32(p + 12),
          GetU32(p + 16), GetU32(p + 20), GetU64(p + 24), GetU64(p + 32)};
}

struct FenceEntry {
  uint64_t prefix_be64{0}, block_off{0};
  uint32_t block_len{0};
};

inline void EncodeFenceEntry(const FenceEntry &f, uint8_t *d) {
  PutU64(d, f.prefix_be64);
  PutU64(d + 8, f.block_off);
  PutU32(d + 16, f.block_len);
}

inline FenceEntry DecodeFenceEntry(const uint8_t *p) {
  return {GetU64(p), GetU64(p + 8), GetU32(p + 16)};
}

void EncodePackedBlock128(const uint32_t *docs, const uint32_t *tfs,
                          std::vector<uint8_t> *out);
bool DecodePackedDocs128(const uint8_t *data, size_t len, uint32_t *docs_out,
                         const uint8_t **tf_data_out, uint8_t *tf_bits_out);
void DecodePackedTfs128(const uint8_t *tf_data, uint8_t tf_bits,
                        uint32_t *tfs_out);
bool DecodePackedBlock128(const uint8_t *data, size_t len, uint32_t *docs_out,
                          uint32_t *tfs_out);
void EncodeVarintBlock(const uint32_t *docs, const uint32_t *tfs,
                       uint32_t count, std::vector<uint8_t> *out);
bool DecodeVarintBlock(const uint8_t *data, size_t len, uint32_t *docs_out,
                       uint32_t *tfs_out, uint32_t *count_out);

}  // namespace zvec::fts::format
