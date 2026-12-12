include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

# TODO(windows): this is for test_util.h, should be removed
include_directories(${PROJECT_ROOT_DIR})

# Opt-in CTest sharding for the slowest GTest binaries (used in desktop CI to
# eliminate single-core tail stalls without changing test coverage).
option(ZVEC_SHARD_SLOW_TESTS "Shard slowest GTest targets across CTest entries" OFF)
if(ZVEC_SHARD_SLOW_TESTS AND NOT ANDROID AND NOT IOS)
    set(ZVEC_TEST_SHARDS_collection_test 4)
    set(ZVEC_TEST_SHARDS_diskann_searcher_test 2)
    set(ZVEC_TEST_SHARDS_hnsw_sparse_streamer_test 2)
    set(ZVEC_TEST_SHARDS_segment_test 2)
endif()

# Schedule slowest CTest targets first so parallel runs avoid tail stalls.
set(ZVEC_TEST_COST_collection_test 500)
set(ZVEC_TEST_COST_diskann_searcher_test 300)
set(ZVEC_TEST_COST_hnsw_sparse_streamer_test 250)
set(ZVEC_TEST_COST_optimize_recovery_test 200)
set(ZVEC_TEST_COST_segment_test 200)
set(ZVEC_TEST_COST_fts_segment_publication_test 180)
set(ZVEC_TEST_COST_inverted_column_indexer_sequential_numbers_test 160)
set(ZVEC_TEST_COST_write_recovery_test 160)
set(ZVEC_TEST_COST_hnsw_turbo_index_test 140)
set(ZVEC_TEST_COST_flat_sparse_streamer_test 120)
set(ZVEC_TEST_COST_multi_chunk_cluster_test 120)
set(ZVEC_TEST_COST_readonly_close_test 100)
set(ZVEC_TEST_COST_concurrent_read_test 100)
set(ZVEC_TEST_COST_hnsw_streamer_test 100)
set(ZVEC_TEST_COST_flat_streamer_buffer_time_test 90)
set(ZVEC_TEST_COST_buffer_storage_write_test 90)
set(ZVEC_TEST_COST_forward_filter_collection_test 80)
set(ZVEC_TEST_COST_flat_sparse_searcher_test 80)

# Reserve 2 CTest slots for heavy internally multi-threaded suites so parallel
# CTest avoids 16-thread oversubscription and L3/disk thrashing on 4-core CI VMs.
set(ZVEC_TEST_PROCESSORS_collection_test 2)
set(ZVEC_TEST_PROCESSORS_diskann_searcher_test 2)
set(ZVEC_TEST_PROCESSORS_hnsw_sparse_streamer_test 2)
set(ZVEC_TEST_PROCESSORS_hnsw_turbo_index_test 2)
set(ZVEC_TEST_PROCESSORS_optimize_recovery_test 2)
set(ZVEC_TEST_PROCESSORS_segment_test 2)

cc_directories(ailego)
cc_directories(db)
cc_directories(core)
cc_directories(turbo)
if(BUILD_ZVEC_SHARED AND NOT IOS AND NOT ANDROID)
    cc_directories(shared)
endif()
if(BUILD_C_BINDINGS)
    cc_directories(c)
endif()
