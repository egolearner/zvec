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

#include "fts_format.h"
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <random>
#include "posting/bitpacked_simd_dispatch.h"

namespace zvec::fts::format {
namespace {

constexpr uint8_t kMetaMagic[8] = {'Z', 'F', 'T', 'S', 'M', 'E', 'T', 'A'};
constexpr uint16_t kTagHeader = 1;
constexpr uint16_t kTagField = 2;
constexpr uint16_t kTagSection = 3;
constexpr uint16_t kTagParentRowBegin = 4;
constexpr uint16_t kTagOptionalBit = 0x8000u;

inline uint32_t RotR(uint32_t x, uint32_t n) {
  return (x >> n) | (x << (32 - n));
}

inline uint8_t BitWidth(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
  return v == 0 ? 0 : static_cast<uint8_t>(32 - __builtin_clz(v));
#else
  uint8_t b = 0;
  for (; v != 0; v >>= 1) {
    ++b;
  }
  return b;
#endif
}

struct Reader {
  const uint8_t *p, *end;
  bool ok{true};

  template <typename T>
  T le() {
    if (!ok || static_cast<size_t>(end - p) < sizeof(T)) {
      ok = false;
      return 0;
    }
    T v = GetLE<T>(p);
    p += sizeof(T);
    return v;
  }
  float f32() {
    const uint32_t b = le<uint32_t>();
    float v = 0.0f;
    std::memcpy(&v, &b, 4);
    return v;
  }
  uint64_t var() {
    uint64_t v = 0;
    const uint8_t *n = ok ? DecodeVarint(p, end, &v) : nullptr;
    if (!n) {
      ok = false;
      return 0;
    }
    p = n;
    return v;
  }
  uint32_t var32() {
    const uint64_t v = var();
    if (v > UINT32_MAX) {
      ok = false;
      return 0;
    }
    return static_cast<uint32_t>(v);
  }
  std::string_view bytes(size_t n) {
    if (!ok || static_cast<size_t>(end - p) < n) {
      ok = false;
      return {};
    }
    std::string_view sv(reinterpret_cast<const char *>(p), n);
    p += n;
    return sv;
  }
  void copy_id(Identity *id) {
    auto sv = bytes(id->size());
    if (ok) {
      std::memcpy(id->data(), sv.data(), id->size());
    }
  }
  std::string str() {
    const uint64_t n = var();
    return std::string(n <= static_cast<size_t>(end - p)
                           ? bytes(static_cast<size_t>(n))
                           : (ok = false, std::string_view{}));
  }
  bool done() const {
    return ok && p == end;
  }
};

void AppendStr(std::string_view s, std::vector<uint8_t> *out) {
  AppendVarint(s.size(), out);
  const auto *ptr = reinterpret_cast<const uint8_t *>(s.data());
  out->insert(out->end(), ptr, ptr + s.size());
}

void AppendTlv(uint16_t tag, const std::vector<uint8_t> &payload,
               std::vector<uint8_t> *out) {
  AppendU16(tag, out);
  AppendU32(static_cast<uint32_t>(payload.size()), out);
  out->insert(out->end(), payload.begin(), payload.end());
}

tl::unexpected<Status> Err(const char *msg) {
  return tl::make_unexpected(Status::InternalError(msg));
}

}  // namespace

Digest ComputeSha256(std::string_view data) {
  static constexpr uint32_t kK[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
      0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
      0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
      0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
      0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
      0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
      0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
      0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
      0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  auto step = [&](const uint8_t *blk) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t{blk[i * 4]} << 24) | (uint32_t{blk[i * 4 + 1]} << 16) |
             (uint32_t{blk[i * 4 + 2]} << 8) | blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 =
          RotR(w[i - 15], 7) ^ RotR(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 =
          RotR(w[i - 2], 17) ^ RotR(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5],
             g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = hh + (RotR(e, 6) ^ RotR(e, 11) ^ RotR(e, 25)) +
                          ((e & f) ^ ((~e) & g)) + kK[i] + w[i];
      const uint32_t t2 = (RotR(a, 2) ^ RotR(a, 13) ^ RotR(a, 22)) +
                          ((a & b) ^ (a & c) ^ (b & c));
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    const uint32_t add[8] = {a, b, c, d, e, f, g, hh};
    for (int i = 0; i < 8; ++i) {
      h[i] += add[i];
    }
  };
  const auto *p = reinterpret_cast<const uint8_t *>(data.data());
  size_t rem = data.size();
  for (; rem >= 64; p += 64, rem -= 64) {
    step(p);
  }
  uint8_t tail[128]{};
  if (rem > 0) {
    std::memcpy(tail, p, rem);
  }
  tail[rem] = 0x80;
  const size_t tlen = rem < 56 ? 64 : 128;
  const uint64_t bits = static_cast<uint64_t>(data.size()) * 8;
  for (int i = 0; i < 8; ++i) {
    tail[tlen - 1 - i] = static_cast<uint8_t>(bits >> (i * 8));
  }
  for (size_t off = 0; off < tlen; off += 64) {
    step(tail + off);
  }
  Digest out{};
  for (int i = 0; i < 8; ++i) {
    for (int k = 0; k < 4; ++k) {
      out[i * 4 + k] = static_cast<uint8_t>(h[i] >> ((3 - k) * 8));
    }
  }
  return out;
}

Identity NewIdentity() {
  static std::atomic<uint64_t> seq{1};
  const uint64_t now = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  thread_local std::mt19937_64 rng([] {
    std::random_device rd;
    return (uint64_t{rd()} << 32) ^ rd();
  }());
  Identity id{};
  PutU64(id.data(), rng() ^ now);
  PutU64(id.data() + 8, rng() ^ seq.fetch_add(1, std::memory_order_relaxed));
  if (id == Identity{}) {
    id[0] = 1;
  }
  return id;
}

Result<std::string> EncodeMetadata(const Metadata &meta, size_t budget) {
  if (meta.fields.size() > kMaxFields) {
    return tl::make_unexpected(Status::InvalidArgument("Too many FTS fields"));
  }
  std::vector<uint8_t> out(kMetaMagic, kMetaMagic + sizeof(kMetaMagic));
  std::vector<uint8_t> buf;
  AppendU32(meta.version, &buf);
  AppendU32(meta.minor_version, &buf);
  AppendU64(meta.required_features, &buf);
  AppendU64(meta.optional_features, &buf);
  buf.insert(buf.end(), meta.base_id.begin(), meta.base_id.end());
  AppendU64(meta.generation, &buf);
  AppendU32(meta.block_id, &buf);
  AppendU64(meta.segment_id, &buf);
  AppendU64(meta.row_count, &buf);
  AppendTlv(kTagHeader, buf, &out);
  if (meta.parent_row_begin.has_value()) {
    buf.clear();
    AppendU64(*meta.parent_row_begin, &buf);
    AppendTlv(kTagParentRowBegin, buf, &out);
  }
  for (const auto &f : meta.fields) {
    buf.clear();
    buf.insert(buf.end(), f.id.begin(), f.id.end());
    AppendStr(f.name, &buf);
    AppendStr(f.analysis_identity, &buf);
    AppendU64(f.present_count, &buf);
    AppendU64(f.scoring_doc_count, &buf);
    AppendU64(f.total_tokens, &buf);
    AppendU64(f.term_count, &buf);
    AppendU64(f.dict_block_count, &buf);
    AppendF32(f.bm25_k1, &buf);
    AppendF32(f.bm25_b, &buf);
    buf.push_back(static_cast<uint8_t>((f.has_presence_bitmap ? 1u : 0u) |
                                       (f.last_term_truncated ? 2u : 0u)));
    AppendStr(f.first_term, &buf);
    AppendStr(f.last_term, &buf);
    AppendTlv(kTagField, buf, &out);
  }
  for (const auto &s : meta.sections) {
    buf.clear();
    AppendStr(s.name, &buf);
    AppendU64(s.length, &buf);
    AppendU32(s.crc32c, &buf);
    AppendTlv(kTagSection, buf, &out);
  }
  const auto dig =
      ComputeSha256({reinterpret_cast<const char *>(out.data()), out.size()});
  out.insert(out.end(), dig.begin(), dig.end());
  if (out.size() > budget) {
    return tl::make_unexpected(
        Status{StatusCode::RESOURCE_EXHAUSTED, "FTS metadata exceeds budget"});
  }
  return std::string(reinterpret_cast<const char *>(out.data()), out.size());
}

Result<Metadata> DecodeMetadata(std::string_view bytes, size_t budget) {
  if (bytes.size() > budget) {
    return tl::make_unexpected(
        Status{StatusCode::RESOURCE_EXHAUSTED, "FTS metadata exceeds budget"});
  }
  if (bytes.size() < sizeof(kMetaMagic) + 32 ||
      std::memcmp(bytes.data(), kMetaMagic, sizeof(kMetaMagic)) != 0) {
    return Err("Invalid FTS metadata magic or length");
  }
  const size_t body = bytes.size() - 32;
  const Digest actual = ComputeSha256(bytes.substr(0, body));
  if (std::memcmp(actual.data(), bytes.data() + body, 32) != 0) {
    return Err("FTS metadata SHA-256 checksum mismatch");
  }
  const auto *base = reinterpret_cast<const uint8_t *>(bytes.data());
  Reader r{base + sizeof(kMetaMagic), base + body};
  Metadata meta;
  bool seen_hdr = false;
  while (r.p < r.end) {
    const uint16_t tag = r.le<uint16_t>();
    const auto sv = r.bytes(r.le<uint32_t>());
    if (!r.ok) {
      return Err("Truncated FTS metadata record");
    }
    const auto *sp = reinterpret_cast<const uint8_t *>(sv.data());
    Reader sr{sp, sp + sv.size()};
    if (tag == kTagHeader) {
      if (seen_hdr) {
        return Err("Duplicate FTS metadata header");
      }
      seen_hdr = true;
      meta.version = sr.le<uint32_t>();
      meta.minor_version = sr.le<uint32_t>();
      meta.required_features = sr.le<uint64_t>();
      meta.optional_features = sr.le<uint64_t>();
      sr.copy_id(&meta.base_id);
      meta.generation = sr.le<uint64_t>();
      meta.block_id = sr.le<uint32_t>();
      meta.segment_id = sr.le<uint64_t>();
      meta.row_count = sr.le<uint64_t>();
      if (!sr.done()) {
        return Err("Malformed FTS metadata header");
      }
      if (meta.version != kContainerVersion ||
          (meta.required_features & ~kFeatureRunLocalDocids) != 0) {
        return tl::make_unexpected(
            Status::NotSupported("Unsupported FTS container version/features"));
      }
    } else if (tag == kTagParentRowBegin) {
      meta.parent_row_begin = sr.le<uint64_t>();
      if (!sr.done()) {
        return Err("Malformed FTS parent_row_begin");
      }
    } else if (tag == kTagField) {
      if (meta.fields.size() >= kMaxFields) {
        return Err("Too many FTS fields in metadata");
      }
      FieldMetadata f;
      sr.copy_id(&f.id);
      f.name = sr.str();
      f.analysis_identity = sr.str();
      f.present_count = sr.le<uint64_t>();
      f.scoring_doc_count = sr.le<uint64_t>();
      f.total_tokens = sr.le<uint64_t>();
      f.term_count = sr.le<uint64_t>();
      f.dict_block_count = sr.le<uint64_t>();
      f.bm25_k1 = sr.f32();
      f.bm25_b = sr.f32();
      const uint8_t flags = sr.le<uint8_t>();
      f.has_presence_bitmap = (flags & 1u) != 0;
      f.last_term_truncated = (flags & 2u) != 0;
      f.first_term = sr.str();
      f.last_term = sr.str();
      if (!sr.done()) {
        return Err("Malformed FTS field metadata");
      }
      meta.fields.push_back(std::move(f));
    } else if (tag == kTagSection) {
      SectionMetadata s{sr.str(), sr.le<uint64_t>(), sr.le<uint32_t>()};
      if (!sr.done()) {
        return Err("Malformed FTS section metadata");
      }
      meta.sections.push_back(std::move(s));
    } else if ((tag & kTagOptionalBit) == 0) {
      return tl::make_unexpected(
          Status::NotSupported("Unknown required FTS metadata tag"));
    }
  }
  const bool run_flag = (meta.required_features & kFeatureRunLocalDocids) != 0;
  if (!seen_hdr || run_flag != meta.parent_row_begin.has_value()) {
    return Err("Invalid FTS metadata header or run feature flag");
  }
  return meta;
}

void EncodeTermMeta(const TermMeta &m, std::vector<uint8_t> *out) {
  out->push_back(static_cast<uint8_t>(m.mode));
  if (m.mode == TermMode::kSingletonUnit) {
    AppendVarint(m.inline_doc, out);
    AppendVarint(m.inline_pos, out);
    return;
  }
  AppendVarint(m.df, out);
  AppendVarint(m.total_tf, out);
  AppendF32(m.max_score, out);
  AppendVarint(m.max_tf, out);
  AppendVarint(m.min_doc_len, out);
  if (m.mode == TermMode::kShortVarint) {
    AppendVarint(m.post_off, out);
    AppendVarint(m.post_len, out);
    AppendVarint(m.pos_off, out);
    AppendVarint(m.pos_len, out);
  } else {
    AppendVarint(m.skip_off, out);
    AppendVarint(m.num_blocks, out);
  }
}

const uint8_t *DecodeTermMeta(const uint8_t *p, const uint8_t *end,
                              TermMeta *out) {
  Reader r{p, end};
  const uint8_t tag = r.le<uint8_t>();
  if (!r.ok || tag > static_cast<uint8_t>(TermMode::kPackedBlocks)) {
    return nullptr;
  }
  *out = TermMeta{};
  out->mode = static_cast<TermMode>(tag);
  if (out->mode == TermMode::kSingletonUnit) {
    out->inline_doc = r.var32();
    out->inline_pos = r.var32();
    out->df = out->max_tf = 1;
    out->total_tf = 1;
    return r.ok ? r.p : nullptr;
  }
  out->df = r.var32();
  out->total_tf = r.var();
  out->max_score = r.f32();
  out->max_tf = r.var32();
  out->min_doc_len = r.var32();
  if (out->mode == TermMode::kShortVarint) {
    out->post_off = r.var();
    out->post_len = r.var32();
    out->pos_off = r.var();
    out->pos_len = r.var();
    r.ok = r.ok && out->df >= 1 && out->df < kBlockDocs;
  } else {
    out->skip_off = r.var();
    out->num_blocks = r.var32();
    r.ok = r.ok && out->df >= kBlockDocs;
  }
  return r.ok ? r.p : nullptr;
}

void EncodePackedBlock128(const uint32_t *docs, const uint32_t *tfs,
                          std::vector<uint8_t> *out) {
  alignas(64) uint32_t gaps[kBlockDocs];
  alignas(64) uint32_t freqs[kBlockDocs];
  gaps[0] = 0;
  freqs[0] = tfs[0] - 1;
  uint32_t mg = 0;
  uint32_t mf = freqs[0];
  for (uint32_t i = 1; i < kBlockDocs; ++i) {
    gaps[i] = docs[i] - docs[i - 1] - 1;
    freqs[i] = tfs[i] - 1;
    mg |= gaps[i];
    mf |= freqs[i];
  }
  const uint8_t dw = BitWidth(mg);
  const uint8_t fw = BitWidth(mf);
  const size_t db = size_t{dw} * 16;
  const size_t start = out->size();
  out->resize(start + 6 + db + size_t{fw} * 16);
  uint8_t *dst = out->data() + start;
  PutU32(dst, docs[0]);
  dst[4] = dw;
  dst[5] = fw;
  const auto &disp = simd::get_dispatch();
  if (dw > 0) {
    disp.pack_uint32_128(gaps, dw, dst + 6);
  }
  if (fw > 0) {
    disp.pack_uint32_128(freqs, fw, dst + 6 + db);
  }
}

bool DecodePackedDocs128(const uint8_t *data, size_t len, uint32_t *docs_out,
                         const uint8_t **tf_data_out, uint8_t *tf_bits_out) {
  if (len < 6 || data[4] > 32 || data[5] > 32) {
    return false;
  }
  const uint32_t first = GetU32(data);
  const uint8_t dw = data[4];
  const uint8_t fw = data[5];
  const size_t db = size_t{dw} * 16;
  if (len != 6 + db + size_t{fw} * 16) {
    return false;
  }
  if (dw == 0) {
    for (uint32_t i = 0; i < kBlockDocs; ++i) {
      docs_out[i] = first + i;
    }
  } else {
    simd::get_dispatch().unpack_uint32_128(data + 6, dw, docs_out);
    if (dw < 25) {
      docs_out[0] = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
      const uint32x4_t zero = vdupq_n_u32(0);
      const uint32x4_t ones = vdupq_n_u32(1);
      uint32x4_t carry = vdupq_n_u32(first - 1);
      for (uint32_t i = 0; i < kBlockDocs; i += 4) {
        uint32x4_t v = vaddq_u32(vld1q_u32(docs_out + i), ones);
        v = vaddq_u32(v, vextq_u32(zero, v, 3));
        v = vaddq_u32(v, vextq_u32(zero, v, 2));
        v = vaddq_u32(v, carry);
        vst1q_u32(docs_out + i, v);
        carry = vdupq_laneq_u32(v, 3);
      }
#else
      uint32_t cur = first;
      docs_out[0] = cur;
      for (uint32_t i = 1; i < kBlockDocs; ++i) {
        docs_out[i] = (cur += docs_out[i] + 1);
      }
#endif
    } else {
      uint64_t cur = first;
      docs_out[0] = first;
      for (uint32_t i = 1; i < kBlockDocs; ++i) {
        cur += uint64_t{docs_out[i]} + 1;
        if (cur >= UINT32_MAX) {
          return false;
        }
        docs_out[i] = static_cast<uint32_t>(cur);
      }
    }
  }
  *tf_data_out = data + 6 + db;
  *tf_bits_out = fw;
  return true;
}

void DecodePackedTfs128(const uint8_t *tf_data, uint8_t tf_bits,
                        uint32_t *tfs_out) {
  if (tf_bits == 0) {
    std::fill_n(tfs_out, kBlockDocs, 1u);
    return;
  }
  simd::get_dispatch().unpack_uint32_128(tf_data, tf_bits, tfs_out);
#if defined(__aarch64__) || defined(_M_ARM64)
  const uint32x4_t ones = vdupq_n_u32(1);
  for (uint32_t i = 0; i < kBlockDocs; i += 4) {
    vst1q_u32(tfs_out + i, vaddq_u32(vld1q_u32(tfs_out + i), ones));
  }
#else
  for (uint32_t i = 0; i < kBlockDocs; ++i) {
    tfs_out[i] += 1;
  }
#endif
}

bool DecodePackedBlock128(const uint8_t *data, size_t len, uint32_t *docs_out,
                          uint32_t *tfs_out) {
  const uint8_t *td = nullptr;
  uint8_t tb = 0;
  if (!DecodePackedDocs128(data, len, docs_out, &td, &tb)) {
    return false;
  }
  DecodePackedTfs128(td, tb, tfs_out);
  return true;
}

void EncodeVarintBlock(const uint32_t *docs, const uint32_t *tfs,
                       uint32_t count, std::vector<uint8_t> *out) {
  const bool all1 =
      std::all_of(tfs, tfs + count, [](uint32_t t) { return t == 1; });
  out->push_back(static_cast<uint8_t>(count));
  out->push_back(all1 ? 1u : 0u);
  AppendU32(docs[0], out);
  for (uint32_t i = 1; i < count; ++i) {
    AppendVarint(docs[i] - docs[i - 1] - 1, out);
  }
  if (!all1) {
    for (uint32_t i = 0; i < count; ++i) {
      AppendVarint(tfs[i] - 1, out);
    }
  }
}

bool DecodeVarintBlock(const uint8_t *data, size_t len, uint32_t *docs_out,
                       uint32_t *tfs_out, uint32_t *count_out) {
  if (len < 6 || data[0] == 0 || data[0] > kBlockDocs || data[1] > 1) {
    return false;
  }
  const uint32_t cnt = data[0];
  Reader r{data + 6, data + len};
  uint64_t cur = GetU32(data + 2);
  if (cur >= UINT32_MAX) {
    return false;
  }
  docs_out[0] = static_cast<uint32_t>(cur);
  for (uint32_t i = 1; i < cnt; ++i) {
    cur += uint64_t{r.var32()} + 1;
    if (!r.ok || cur >= UINT32_MAX) {
      return false;
    }
    docs_out[i] = static_cast<uint32_t>(cur);
  }
  if (data[1] == 1) {
    std::fill_n(tfs_out, cnt, 1u);
  } else {
    for (uint32_t i = 0; i < cnt; ++i) {
      const uint32_t fm1 = r.var32();
      if (!r.ok || fm1 == UINT32_MAX) {
        return false;
      }
      tfs_out[i] = fm1 + 1;
    }
  }
  if (!r.done()) {
    return false;
  }
  *count_out = cnt;
  return true;
}

}  // namespace zvec::fts::format
