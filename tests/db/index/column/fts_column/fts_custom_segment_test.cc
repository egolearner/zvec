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

#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/db/index_params.h>
#include <zvec/db/schema.h>
#include "db/index/column/fts_column/fts_active_buffer.h"
#include "db/index/column/fts_column/fts_column_indexer.h"
#include "db/index/column/fts_column/fts_container.h"
#include "db/index/column/fts_column/fts_file_lifetime.h"
#include "db/index/column/fts_column/fts_format.h"
#include "db/index/column/fts_column/fts_merge.h"
#include "db/index/column/fts_column/fts_reader.h"
#include "db/index/column/fts_column/fts_segment_file.h"
#include "db/index/column/fts_column/fts_writing_index.h"
#include "db/index/column/fts_column/iterator/fts_conjunction_iterator.h"
#include "db/index/column/fts_column/iterator/fts_disjunction_iterator.h"
#include "db/index/column/fts_column/iterator/fts_phrase_iterator.h"
#include "db/index/column/fts_column/iterator/fts_term_iterator.h"
#include "db/index/storage/wal/wal_file.h"

namespace zvec::fts {
namespace {

namespace fs = std::filesystem;

uint32_t FloatBits(float f) {
  uint32_t b = 0;
  std::memcpy(&b, &f, 4);
  return b;
}

class FtsCustomSegmentTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static std::atomic<uint64_t> seq{1};
    dir_ = (fs::temp_directory_path() /
            ("zvec_fts_custom_ut_" + std::to_string(seq++)))
               .u8string();
    fs::remove_all(dir_);
    fs::create_directories(dir_);
  }
  void TearDown() override {
    std::error_code ec;
    fs::remove_all(dir_, ec);
  }
  static CollectionSchema MakeSchema() {
    CollectionSchema s("c");
    s.add_field(std::make_shared<FieldSchema>(
        "text", DataType::STRING, true,
        std::make_shared<::zvec::FtsIndexParams>()));
    return s;
  }
  std::string dir_;
};

class EvenDocFilter final : public IndexFilter {
 public:
  bool is_filtered(uint64_t id) const override {
    return (id & 1u) == 0;
  }
};

TEST_F(FtsCustomSegmentTest, MetadataTlvRoundTripAndForwardCompat) {
  format::Metadata m;
  m.base_id = format::NewIdentity();
  m.generation = 7;
  m.block_id = 2;
  m.segment_id = 42;
  m.row_count = 100;
  format::FieldMetadata fm;
  fm.id = format::NewIdentity();
  fm.name = "text";
  fm.analysis_identity = "std";
  fm.present_count = 90;
  fm.scoring_doc_count = 90;
  fm.total_tokens = 1234;
  fm.first_term = "a";
  fm.last_term = "z";
  m.fields.push_back(fm);

  auto enc = format::EncodeMetadata(m);
  ASSERT_TRUE(enc.has_value());
  auto dec = format::DecodeMetadata(*enc);
  ASSERT_TRUE(dec.has_value());
  EXPECT_EQ(dec->base_id, m.base_id);
  EXPECT_EQ(dec->generation, 7u);
  EXPECT_EQ(dec->fields.size(), 1u);
  EXPECT_EQ(dec->fields[0].name, "text");

  // Re-sign helper for injecting an extra TLV record before trailing SHA-256.
  auto inject_tlv = [](const std::string &raw, uint16_t tag,
                       std::string_view payload) {
    std::string body = raw.substr(0, raw.size() - 32);
    uint8_t hdr[6];
    format::PutU16(hdr, tag);
    format::PutU32(hdr + 2, static_cast<uint32_t>(payload.size()));
    body.append(reinterpret_cast<const char *>(hdr), 6);
    body.append(payload.data(), payload.size());
    auto dig = format::ComputeSha256(body);
    body.append(reinterpret_cast<const char *>(dig.data()), dig.size());
    return body;
  };

  // Unknown optional tag (bit 15 set) is skipped cleanly.
  auto opt_dec = format::DecodeMetadata(inject_tlv(*enc, 0x8001u, "future"));
  ASSERT_TRUE(opt_dec.has_value());
  EXPECT_EQ(opt_dec->segment_id, 42u);

  // Unknown required tag fails closed with NOT_SUPPORTED.
  auto req_dec = format::DecodeMetadata(inject_tlv(*enc, 0x0042u, "must"));
  ASSERT_FALSE(req_dec.has_value());
  EXPECT_EQ(req_dec.error().code(), StatusCode::NOT_SUPPORTED);

  // Corrupted byte fails SHA-256 verification.
  std::string bad = *enc;
  bad[12] ^= 0x55;
  EXPECT_FALSE(format::DecodeMetadata(bad).has_value());

  // Unsupported version & inconsistent run feature flag fail closed.
  format::Metadata bad_ver = m;
  bad_ver.version = format::kContainerVersion + 1;
  auto bv = format::EncodeMetadata(bad_ver);
  ASSERT_TRUE(bv.has_value());
  EXPECT_EQ(format::DecodeMetadata(*bv).error().code(),
            StatusCode::NOT_SUPPORTED);

  format::Metadata bad_run = m;
  bad_run.required_features = format::kFeatureRunLocalDocids;
  auto br = format::EncodeMetadata(bad_run);
  ASSERT_TRUE(br.has_value());
  EXPECT_FALSE(format::DecodeMetadata(*br).has_value());
}

TEST_F(FtsCustomSegmentTest, EdgeCasesMmapBufferPoolAndCrcCorruption) {
  const std::string path = dir_ + "/edge.zfts";
  const uint32_t rows = 300;
  std::vector<uint32_t> lens(rows, 1);  // Every row has "packed" at pos 0.
  const std::string nul_term("a\0b", 3);
  const std::string a_nul("a\0", 2);
  const std::string big_term(5000, 'x');
  // Doc 0 gets "", "a", "a\0", "a\0b", "big" (tf=200), "maxpos" (dup + max).
  lens[0] += 1 + 1 + 1 + 1 + 200 + 3;
  // Doc 5 is NULL (absent).
  lens[5] = 0;
  std::vector<uint8_t> pres((rows + 7) / 8, 0xFFu);
  pres[5 >> 3] &= static_cast<uint8_t>(~(1u << (5 & 7u)));
  uint64_t total_toks = 0;
  for (uint32_t l : lens) {
    total_toks += l;
  }

  auto cw = FtsContainerWriter::Create(path);
  ASSERT_TRUE(cw.has_value());
  format::FieldMetadata fm;
  fm.id = format::NewIdentity();
  fm.name = "text";
  fm.analysis_identity = "raw";
  fm.present_count = rows - 1;
  fm.scoring_doc_count = rows - 1;
  fm.total_tokens = total_toks;
  auto fw = FtsFieldWriter::Create(rows, fm, BM25Params{});
  ASSERT_TRUE(fw.has_value());
  ASSERT_TRUE((*fw)->set_documents(lens, pres, rows - 1, total_toks).ok());

  auto add_one = [&](std::string_view term, uint32_t doc,
                     const std::vector<uint32_t> &pos) {
    ASSERT_TRUE((*fw)->begin_term(term).ok());
    ASSERT_TRUE(
        (*fw)
            ->add_posting(doc, static_cast<uint32_t>(pos.size()), pos.data())
            .ok());
    ASSERT_TRUE((*fw)->end_term().ok());
  };
  add_one("", 0, {1});
  add_one("a", 0, {2});
  add_one(a_nul, 0, {3});
  add_one(nul_term, 0, {4});
  add_one("maxpos", 0, {10, 10, UINT32_MAX});

  // Packed 128-doc blocks starting at doc_id = 0 (exercises NEON prefix sum).
  ASSERT_TRUE((*fw)->begin_term("packed").ok());
  for (uint32_t d = 0; d < rows; ++d) {
    if (d == 5) {
      continue;
    }
    const uint32_t p0 = 0;
    ASSERT_TRUE((*fw)->add_posting(d, 1, &p0).ok());
  }
  ASSERT_TRUE((*fw)->end_term().ok());

  std::vector<uint32_t> pos200(200);
  for (uint32_t i = 0; i < 200; ++i) {
    pos200[i] = 100 + i * 2;
  }
  add_one(big_term, 0, pos200);

  auto done_fm = (*fw)->finish(cw->get(), 0);
  ASSERT_TRUE(done_fm.has_value());
  format::Metadata meta;
  meta.base_id = format::NewIdentity();
  meta.row_count = rows;
  meta.fields.push_back(*done_fm);
  ASSERT_TRUE((*cw)->finish(meta).ok());
  cw->reset();

  for (bool use_mmap : {true, false}) {
    auto cr = FtsContainerReader::Open(path, use_mmap);
    ASSERT_TRUE(cr.has_value()) << cr.error().message();
    ASSERT_TRUE((*cr)->verify_all().ok());
    auto fr = FtsFieldReader::Open(*cr, 0);
    ASSERT_TRUE(fr.has_value()) << fr.error().message();
    ASSERT_TRUE((*fr)->verify().ok());

    auto d5 = (*fr)->document(5);
    ASSERT_TRUE(d5.has_value());
    EXPECT_FALSE(d5->present);
    EXPECT_EQ(d5->length, 0u);

    for (std::string_view t :
         {std::string_view(""), std::string_view("a"), std::string_view(a_nul),
          std::string_view(nul_term), std::string_view(big_term)}) {
      format::TermMeta tm;
      auto found = (*fr)->lookup(t, &tm);
      ASSERT_TRUE(found.has_value() && *found);
    }
    format::TermMeta mptm;
    ASSERT_TRUE((*fr)->lookup("maxpos", &mptm).value());
    FtsSealedPostingCursor cur;
    cur.init(fr->get(), mptm, 1.0f);
    ASSERT_EQ(cur.next(), 0u);
    std::vector<uint32_t> got;
    ASSERT_TRUE(cur.decode_positions(&got));
    EXPECT_EQ(got, (std::vector<uint32_t>{10u, 10u, UINT32_MAX}));

    format::TermMeta ptm;
    ASSERT_TRUE((*fr)->lookup("packed", &ptm).value());
    cur.init(fr->get(), ptm, 1.0f);
    ASSERT_EQ(cur.next(), 0u);
    ASSERT_EQ(cur.advance(256), 256u);
  }

  // Flip 1 byte in payload data -> CRC32C verify_all() detects corruption.
  {
    std::fstream fs_io(path, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(fs_io.good());
    fs_io.seekg(64);
    char ch = 0;
    fs_io.get(ch);
    fs_io.seekp(64);
    fs_io.put(static_cast<char>(ch ^ 0xFF));
  }
  auto cr_bad = FtsContainerReader::Open(path, false);
  if (cr_bad.has_value()) {
    EXPECT_FALSE((*cr_bad)->verify_all().ok());
  }
}

TEST_F(FtsCustomSegmentTest, FastSearchBitExactParityAndMultiRunSeal) {
  auto schema = MakeSchema();
  auto ret = FtsRetirementQueue::Create();
  FtsWritingOptions opts;
  opts.active_bytes = 8192;  // Force multiple flushes & adjacent merges!
  opts.soft_runs = 4;
  opts.hard_runs = 8;
  auto wi = FtsWritingIndex::Open(dir_, 1, 0, true, schema, ret, opts);
  ASSERT_TRUE(wi.has_value()) << wi.error().message();

  // Rollback via cancel() must leave row count unchanged.
  auto cancelled = (*wi)->prepare({"alpha beta gamma"});
  ASSERT_TRUE(cancelled.has_value());
  (*wi)->cancel(std::move(*cancelled));
  EXPECT_EQ((*wi)->rows(), 0u);

  const uint32_t n_docs = 360;
  for (uint32_t i = 0; i < n_docs; ++i) {
    std::string text = "common";
    if (i % 2 == 0) {
      text += " foo bar";
    }
    if (i % 3 == 0) {
      text += " foo bar foo";
    }
    if (i % 5 == 0) {
      text += " baz";
    }
    if (i % 7 == 0) {
      text += " rare" + std::to_string(i % 14);
    }
    if (i % 11 == 0) {
      text += " common common";
    }
    auto p = (*wi)->prepare({text});
    ASSERT_TRUE(p.has_value()) << p.error().message();
    ASSERT_TRUE((*wi)->apply(**p).ok());
  }
  EXPECT_GT((*wi)->flush_count(), 0u);

  // Oversized single doc triggering WriteSpilledSingleDocument external sort.
  std::string huge;
  huge.reserve(40000);
  for (int i = 0; i < 1500; ++i) {
    huge += " tok" + std::to_string(i % 400);
  }
  auto p_huge = (*wi)->prepare({huge});
  ASSERT_TRUE(p_huge.has_value()) << p_huge.error().message();
  ASSERT_TRUE((*wi)->apply(**p_huge).ok());

  auto writing_reader = (*wi)->field_reader("text");
  ASSERT_TRUE(writing_reader.has_value());

  auto ckpt = (*wi)->checkpoint(1);
  ASSERT_TRUE(ckpt.has_value()) << ckpt.error().message();
  (*wi)->publish_checkpoint();

  auto sealed = (*wi)->seal(1, 10, /*verify_output=*/true);
  ASSERT_TRUE(sealed.has_value()) << sealed.error().message();
  auto fr = sealed->fields[0];
  auto custom_reader = OpenCustomFtsReader(fr);

  auto make_term_iter = [](const FtsSegmentReader::Ptr &rd,
                           const std::string &term,
                           float boost) -> std::unique_ptr<TermDocIterator> {
    auto t = rd->lookup(term).value();
    auto p = t->postings(boost).value();
    return std::make_unique<TermDocIterator>(std::move(t), std::move(p),
                                             rd->scorer(), boost);
  };
  auto make_term = [](std::string term, float boost) {
    auto n = std::make_unique<TermNode>(std::move(term));
    n->boost = boost;
    return n;
  };
  auto eval_iter = [&](const FtsAstNode &ast, const FtsSegmentReader::Ptr &rd,
                       uint32_t k, const IndexFilter::Ptr &flt) {
    DocIteratorPtr it;
    if (ast.type() == FtsNodeType::TERM) {
      const auto &tn = static_cast<const TermNode &>(ast);
      it = make_term_iter(rd, tn.term, tn.boost);
    } else if (ast.type() == FtsNodeType::PHRASE) {
      const auto &pn = static_cast<const PhraseNode &>(ast);
      std::vector<DocIteratorPtr> cs;
      std::vector<FtsReadPosting *> ps;
      for (const auto &s : pn.terms) {
        auto ti = make_term_iter(rd, s, pn.boost);
        ps.push_back(ti->posting());
        cs.push_back(std::move(ti));
      }
      auto conj = std::make_unique<ConjunctionIterator>(
          std::move(cs), std::vector<DocIteratorPtr>{});
      it = std::make_unique<PhraseDocIterator>(std::move(conj), std::move(ps));
    } else if (ast.type() == FtsNodeType::AND) {
      const auto &an = static_cast<const AndNode &>(ast);
      std::vector<DocIteratorPtr> cs;
      for (const auto &c : an.children) {
        const auto &tn = static_cast<const TermNode &>(*c);
        cs.push_back(make_term_iter(rd, tn.term, tn.boost));
      }
      it = std::make_unique<ConjunctionIterator>(std::move(cs),
                                                 std::vector<DocIteratorPtr>{});
    } else {
      const auto &on = static_cast<const OrNode &>(ast);
      std::vector<DocIteratorPtr> cs;
      for (const auto &c : on.children) {
        const auto &tn = static_cast<const TermNode &>(*c);
        cs.push_back(make_term_iter(rd, tn.term, tn.boost));
      }
      it = std::make_unique<DisjunctionIterator>(std::move(cs));
    }
    FtsTopK topk(k);
    for (uint32_t d = it->next_doc(); d != UINT32_MAX; d = it->next_doc()) {
      if ((!flt || !flt->is_filtered(d)) && it->matches()) {
        if (topk.push(d, it->score())) {
          it->set_min_competitive_score(topk.threshold);
        }
      }
    }
    EXPECT_TRUE(it->status().ok());
    return topk.drain();
  };

  auto check_parity = [&](const FtsAstNode &ast, uint32_t k,
                          const IndexFilter::Ptr &flt = nullptr) {
    FtsQueryParams qp;
    qp.topk = k;
    qp.filter = flt;
    auto fast = fr->search_fast(ast, qp);
    ASSERT_TRUE(fast.has_value() && fast->has_value());
    auto ref = eval_iter(ast, custom_reader, k, flt);
    auto wr = eval_iter(ast, *writing_reader, k, flt);
    ASSERT_EQ((*fast)->size(), ref.size());
    ASSERT_EQ((*fast)->size(), wr.size());
    for (size_t i = 0; i < ref.size(); ++i) {
      EXPECT_EQ((*fast)->at(i).doc_id, ref[i].doc_id);
      EXPECT_EQ(FloatBits((*fast)->at(i).score), FloatBits(ref[i].score));
      EXPECT_EQ(FloatBits(wr[i].score), FloatBits(ref[i].score));
    }
    auto wr_fast = (*writing_reader)->try_fast_search(ast, qp);
    ASSERT_TRUE(wr_fast.has_value());
    if (wr_fast->has_value()) {
      ASSERT_EQ((*wr_fast)->size(), ref.size());
      for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_EQ((*wr_fast)->at(i).doc_id, ref[i].doc_id);
        EXPECT_EQ(FloatBits((*wr_fast)->at(i).score), FloatBits(ref[i].score));
      }
    }
  };

  check_parity(*make_term("common", 1.5f), 20);
  check_parity(*make_term("tok399", 1.0f), 5);
  {
    OrNode q;
    q.children.push_back(make_term("common", 1.0f));
    q.children.push_back(make_term("foo", 2.0f));
    q.children.push_back(make_term("baz", 1.5f));
    q.children.push_back(make_term("rare0", 3.0f));
    check_parity(q, 15);
    check_parity(q, 15, std::make_shared<EvenDocFilter>());
  }
  {
    AndNode q;
    q.children.push_back(make_term("foo", 1.0f));
    q.children.push_back(make_term("baz", 2.0f));
    check_parity(q, 15);
  }
  {
    PhraseNode pq;
    pq.terms = {"foo", "bar", "foo"};
    pq.boost = 1.25f;
    check_parity(pq, 15);
  }
}

TEST_F(FtsCustomSegmentTest, WalV1TornTailAndInteriorCorruption) {
  const std::string wp = dir_ + "/v1.wal";
  WalOptions wo;
  wo.create_new = true;
  wo.use_completion_marker = true;
  WalFilePtr w;
  ASSERT_EQ(WalFile::CreateAndOpen(wp, wo, &w), 0);
  ASSERT_EQ(w->append(std::string("rec_one")), 0);
  ASSERT_EQ(w->append(std::string("rec_two")), 0);
  ASSERT_EQ(w->flush(), 0);
  const uint64_t good_size = w->file_size();
  ASSERT_GT(good_size, 0u);
  ASSERT_EQ(w->close(), 0);

  // Append a zero-filled torn tail -> must recover both records cleanly.
  {
    std::ofstream os(wp, std::ios::binary | std::ios::app);
    std::string zeros(24, '\0');
    os.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  }
  wo.create_new = false;
  ASSERT_EQ(WalFile::CreateAndOpen(wp, wo, &w), 0);
  ASSERT_EQ(w->prepare_for_read(), 0);
  EXPECT_EQ(w->next(), "rec_one");
  EXPECT_EQ(w->next(), "rec_two");
  EXPECT_EQ(w->next(), "");
  EXPECT_FALSE(w->has_read_error());
  ASSERT_EQ(w->close(), 0);

  // Flip an interior payload byte in rec_one (past 64B header + 12B frame hdr).
  {
    const std::streamoff payload_off = 64 + 12;
    ASSERT_LT(static_cast<uint64_t>(payload_off), good_size);
    std::fstream io(wp, std::ios::in | std::ios::out | std::ios::binary);
    io.seekg(payload_off);
    char c = 0;
    io.get(c);
    io.seekp(payload_off);
    io.put(static_cast<char>(c ^ 0x7F));
  }
  ASSERT_EQ(WalFile::CreateAndOpen(wp, wo, &w), 0);
  ASSERT_EQ(w->prepare_for_read(), 0);
  while (!w->next().empty()) {
  }
  EXPECT_TRUE(w->has_read_error());
  ASSERT_EQ(w->close(), 0);
}

TEST_F(FtsCustomSegmentTest, RetirementQueuePinningAndReadoption) {
  const std::string fp = dir_ + "/run.zfts";
  {
    std::ofstream(fp) << "payload";
  }
  auto q = FtsRetirementQueue::Create();
  auto owner = q->track(fp, false, false);
  owner->register_bytes(7);
  owner->retire();
  EXPECT_EQ(q->retry(), 0u);
  EXPECT_TRUE(fs::exists(fp));

  // Re-adoption cancels deferred unlink after the old pin drops.
  owner.reset();
  EXPECT_EQ(q->pending(), 1u);
  auto adopted = q->track(fp, false, false);
  EXPECT_EQ(q->pending(), 0u);
  EXPECT_EQ(q->retry(), 0u);
  EXPECT_TRUE(fs::exists(fp));

  adopted->retire();
  adopted.reset();
  EXPECT_EQ(q->retry(), 1u);
  EXPECT_FALSE(fs::exists(fp));
}

}  // namespace
}  // namespace zvec::fts
