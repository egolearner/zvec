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
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/db/collection.h>
#include <zvec/db/doc.h>
#include <zvec/db/index_params.h>
#include <zvec/db/options.h>
#include <zvec/db/query_params.h>
#include <zvec/db/schema.h>
#include "db/common/durable_file.h"
#include "db/fts_writing_collection.h"
#include "db/index/common/scalar_index_directory.h"
#include "db/index/common/version_manager.h"

namespace zvec {
namespace {

namespace fs = std::filesystem;

bool HasZftsFile(const std::string &root) {
  for (const auto &e : fs::recursive_directory_iterator(root)) {
    if (e.is_regular_file() && e.path().extension() == ".zfts") {
      return true;
    }
  }
  return false;
}

uint32_t ScoreBits(float s) {
  uint32_t b = 0;
  std::memcpy(&b, &s, 4);
  return b;
}

class FtsWritingIntegrationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static std::atomic<uint64_t> seq{1};
    dir_ = (fs::temp_directory_path() /
            ("zvec_fts_int_ut_" + std::to_string(seq++)))
               .u8string();
    fs::remove_all(dir_);
  }
  void TearDown() override {
    std::error_code ec;
    fs::remove_all(dir_, ec);
    fs::remove_all(dir_ + "_snap", ec);
    fs::remove_all(dir_ + "_crash", ec);
  }
  static CollectionSchema MakeSchema(bool with_fts = true,
                                     bool nullable_fts = false) {
    CollectionSchema s("fts_int");
    s.add_field(std::make_shared<FieldSchema>("tag", DataType::STRING, true));
    if (with_fts) {
      s.add_field(
          std::make_shared<FieldSchema>("body", DataType::STRING, nullable_fts,
                                        std::make_shared<FtsIndexParams>()));
    } else {
      s.add_field(std::make_shared<FieldSchema>("body", DataType::STRING,
                                                nullable_fts));
    }
    s.add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<FlatIndexParams>(MetricType::IP)));
    return s;
  }
  static Doc MakeDoc(int id, const std::string &tag,
                     const std::optional<std::string> &body) {
    Doc d;
    d.set_pk("k" + std::to_string(id));
    d.set<std::string>("tag", tag);
    if (body.has_value()) {
      d.set<std::string>("body", *body);
    }
    d.set<std::vector<float>>("vec", std::vector<float>(4, 0.1f * (id + 1)));
    return d;
  }
  static Result<WriteResults> Insert(Collection &col, std::vector<Doc> docs) {
    return col.insert(docs);
  }
  static Result<WriteResults> Update(Collection &col, std::vector<Doc> docs) {
    return col.update(docs);
  }
  static Result<WriteResults> Upsert(Collection &col, std::vector<Doc> docs) {
    return col.upsert(docs);
  }
  static Result<DocPtrList> RunFts(const Collection &col,
                                   const std::string &query_str,
                                   uint32_t topk = 10,
                                   const std::string &field = "body") {
    SearchQuery q;
    q.target_.field_name_ = field;
    q.topk_ = topk;
    FtsClause fc;
    fc.query_string_ = query_str;
    q.target_.clause_ = fc;
    return col.query(q);
  }
  std::string dir_;
};

TEST_F(FtsWritingIntegrationTest, LifecycleWalReplaySnapshotAndReclaim) {
  CollectionOptions opts;
  opts.read_only_ = false;
  auto col_r = Collection::CreateAndOpen(dir_, MakeSchema(), opts);
  ASSERT_TRUE(col_r.has_value()) << col_r.error().message();
  auto col = std::move(*col_r);

  ASSERT_TRUE(Insert(*col, {MakeDoc(0, "a", "quick brown fox"),
                            MakeDoc(1, "b", "lazy brown dog"),
                            MakeDoc(2, "a", "quick quick silver")})
                  .has_value());
  ASSERT_TRUE(Update(*col, {MakeDoc(1, "b", "swift silver wolf")}).has_value());
  ASSERT_TRUE(
      Upsert(*col, {MakeDoc(3, "c", "quick brown fox jumps")}).has_value());
  ASSERT_TRUE(col->delete_({"k0"}).has_value());

  auto h1 = RunFts(*col, "quick");
  ASSERT_TRUE(h1.has_value());
  ASSERT_EQ(h1->size(), 2u);
  ASSERT_TRUE(col->flush().ok());
  EXPECT_TRUE(HasZftsFile(dir_));

  // Uncheckpointed insert captured into a crash-copy before close flushes it.
  ASSERT_TRUE(Insert(*col, {MakeDoc(4, "d", "zephyr quantum")}).has_value());
  const std::string crash_dir = dir_ + "_crash";
  fs::copy(dir_, crash_dir, fs::copy_options::recursive);
  {
    std::ofstream(crash_dir + "/LOCK", std::ios::trunc);
  }

  const std::string snap_dir = dir_ + "_snap";
  ASSERT_TRUE(internal::SnapshotFtsWritingCollection(*col, snap_dir).ok());
  col.reset();

  // Plant managed orphans + unrelated files/dirs/symlink to verify safe
  // reclaim.
  const std::string seg_dir = crash_dir + "/0";
  {
    std::ofstream(crash_dir + "/manifest.99999") << "stale";
  }
  {
    std::ofstream(crash_dir + "/manifest.99998.tmp") << "tmp";
  }
  fs::create_directories(seg_dir + "/.fts-tmp");
  {
    std::ofstream(seg_dir + "/.fts-tmp/junk") << "x";
  }
  {
    std::ofstream(seg_dir + "/fts.0.99999.zfts") << "orphan";
  }
  {
    std::ofstream(seg_dir + "/fts.wal.0.wal") << "oldwal";
  }
  const std::string marked = seg_dir + "/fts.scalar.77";
  fs::create_directories(marked + "/db");
  {
    std::ofstream(marked + "/" + ScalarIndexDirectory::kOwner) << "1";
  }
  {
    std::ofstream(seg_dir + "/keep.txt") << "keep";
  }
  fs::create_directories(seg_dir + "/unmarked_dir");
  {
    std::ofstream(seg_dir + "/unmarked_dir/file") << "keep";
  }
  std::error_code ec;
  fs::create_symlink(seg_dir + "/keep.txt", seg_dir + "/keep.link", ec);

  uint64_t replayed = 0;
  auto re_r = internal::OpenWithWalReplayObserver(
      crash_dir, opts, [&](uint64_t n) { replayed = n; });
  ASSERT_TRUE(re_r.has_value()) << re_r.error().message();
  EXPECT_GE(replayed, 1u);
  EXPECT_FALSE(fs::exists(crash_dir + "/manifest.99999"));
  EXPECT_FALSE(fs::exists(crash_dir + "/manifest.99998.tmp"));
  EXPECT_FALSE(fs::exists(seg_dir + "/.fts-tmp"));
  EXPECT_FALSE(fs::exists(seg_dir + "/fts.0.99999.zfts"));
  EXPECT_FALSE(fs::exists(seg_dir + "/fts.wal.0.wal"));
  EXPECT_FALSE(fs::exists(marked));
  EXPECT_TRUE(fs::exists(seg_dir + "/keep.txt"));
  EXPECT_TRUE(fs::exists(seg_dir + "/unmarked_dir/file"));
  if (!ec) {
    EXPECT_TRUE(fs::exists(seg_dir + "/keep.link"));
  }
  auto hz = RunFts(**re_r, "zephyr");
  ASSERT_TRUE(hz.has_value());
  ASSERT_EQ(hz->size(), 1u);
  EXPECT_EQ((*hz)[0]->pk(), "k4");

  // Also verify live source dir stayed intact after snapshot_to()!
  auto live_reopen = Collection::Open(dir_, opts);
  ASSERT_TRUE(live_reopen.has_value()) << live_reopen.error().message();
  auto hl = RunFts(**live_reopen, "zephyr");
  ASSERT_TRUE(hl.has_value());
  ASSERT_EQ(hl->size(), 1u);

  auto snap_col = Collection::Open(snap_dir, opts);
  ASSERT_TRUE(snap_col.has_value()) << snap_col.error().message();
  auto hs = RunFts(**snap_col, "zephyr");
  ASSERT_TRUE(hs.has_value());
  ASSERT_EQ(hs->size(), 1u);
}

TEST_F(FtsWritingIntegrationTest, DurableCommitUncertainFaultSetsRecovery) {
  fs::create_directories(dir_);
  Version init;
  init.set_schema(MakeSchema());
  auto vm_r = VersionManager::Create(dir_, init);
  ASSERT_TRUE(vm_r.has_value()) << vm_r.error().message();
  auto vm = *vm_r;

  Version v = vm->get_current_version().clone();
  v.set_use_fts_runs(true);
  v.set_prefer_sealed_fts(true);
  // 1st kDirectorySync is manifest.<id> publish (safe rollback, no recovery).
  // 2nd kDirectorySync is manifest.current swap (post-rename -> recovery).
  int dir_syncs = 0;
  auto hook = [&](DurableFile::Stage stage, const std::string &) -> Status {
    if (stage == DurableFile::Stage::kDirectorySync && ++dir_syncs == 2) {
      return Status::InternalError("injected post-rename dir sync failure");
    }
    return Status::OK();
  };
  auto out = vm->commit(v, hook);
  EXPECT_FALSE(out.ok());
  EXPECT_EQ(dir_syncs, 2);
  EXPECT_TRUE(vm->requires_recovery());

  auto again = vm->commit(v);
  EXPECT_FALSE(again.ok());

  auto reopened = VersionManager::Recovery(dir_);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  EXPECT_TRUE((*reopened)->get_current_version().use_fts_runs());
}

TEST_F(FtsWritingIntegrationTest, DdlCreateDropAndGroupByGuard) {
  CollectionOptions opts;
  opts.read_only_ = false;
  auto col_r = Collection::CreateAndOpen(dir_, MakeSchema(false, true), opts);
  ASSERT_TRUE(col_r.has_value()) << col_r.error().message();
  auto col = *col_r;

  ASSERT_TRUE(
      col->create_index("body", std::make_shared<FtsIndexParams>()).ok());

  // Group-by must reject FTS on empty AND non-empty collections.
  GroupByVectorQuery gq;
  gq.target_.field_name_ = "body";
  FtsClause gfc;
  gfc.query_string_ = "alpha";
  gq.target_.clause_ = gfc;
  gq.group_by_field_name_ = "tag";
  gq.group_count_ = 2;
  gq.topk_per_group_ = 2;
  EXPECT_FALSE(col->group_by_query(gq).has_value());

  ASSERT_TRUE(Insert(*col, {MakeDoc(0, "a", "alpha beta"),
                            MakeDoc(1, "a", std::nullopt), MakeDoc(2, "b", ""),
                            MakeDoc(3, "b", "alpha gamma")})
                  .has_value());
  EXPECT_FALSE(col->group_by_query(gq).has_value());

  ASSERT_TRUE(col->flush().ok());
  EXPECT_TRUE(HasZftsFile(dir_));
  auto hits = RunFts(*col, "alpha");
  ASSERT_TRUE(hits.has_value());
  ASSERT_EQ(hits->size(), 2u);

  // Optimize compacts & remains queryable; drop_index removes FTS cleanly.
  ASSERT_TRUE(col->optimize().ok());
  hits = RunFts(*col, "alpha");
  ASSERT_TRUE(hits.has_value());
  ASSERT_EQ(hits->size(), 2u);
  ASSERT_TRUE(col->drop_index("body").ok());
}

TEST_F(FtsWritingIntegrationTest, LegacyRocksDbStaysLegacyAndMigratesExactly) {
  CollectionOptions opts;
  opts.read_only_ = false;
  auto leg_r =
      internal::CreateLegacyFtsCollection(dir_, MakeSchema(true, true), opts);
  ASSERT_TRUE(leg_r.has_value()) << leg_r.error().message();
  auto leg = std::move(*leg_r);

  ASSERT_TRUE(Insert(*leg, {MakeDoc(0, "a", "neural search engine"),
                            MakeDoc(1, "a", std::nullopt),
                            MakeDoc(2, "b", "vector search fast"),
                            MakeDoc(3, "b", "neural neural vector")})
                  .has_value());
  ASSERT_TRUE(leg->flush().ok());
  auto before = RunFts(*leg, "neural search");
  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(before->size(), 3u);
  EXPECT_FALSE(HasZftsFile(dir_));
  leg.reset();

  // Plain reopen keeps legacy collection on RocksDB until optimize/migrate.
  auto reopen = Collection::Open(dir_, opts);
  ASSERT_TRUE(reopen.has_value()) << reopen.error().message();
  EXPECT_FALSE(HasZftsFile(dir_));

  ASSERT_TRUE(internal::MigrateFtsWritingCollection(**reopen).ok());
  EXPECT_TRUE(HasZftsFile(dir_));

  auto after = RunFts(**reopen, "neural search");
  ASSERT_TRUE(after.has_value());
  ASSERT_EQ(after->size(), before->size());
  for (size_t i = 0; i < before->size(); ++i) {
    EXPECT_EQ((*after)[i]->pk(), (*before)[i]->pk());
    EXPECT_EQ(ScoreBits((*after)[i]->score()),
              ScoreBits((*before)[i]->score()));
  }
  (*reopen).reset();

  auto final_col = Collection::Open(dir_, opts);
  ASSERT_TRUE(final_col.has_value()) << final_col.error().message();
  auto after_reopen = RunFts(**final_col, "neural search");
  ASSERT_TRUE(after_reopen.has_value());
  ASSERT_EQ(after_reopen->size(), before->size());
}

}  // namespace
}  // namespace zvec
