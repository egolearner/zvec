include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

cc_directory(common)
cc_directory(index)
cc_directory(sqlengine)

file(GLOB_RECURSE ALL_DB_SRCS CONFIGURE_DEPENDS *.cc *.c *.h)
list(FILTER ALL_DB_SRCS EXCLUDE REGEX "/src/db/common/")
get_target_property(ZVEC_COMMON_STATIC_OBJECTS zvec_common ZVEC_STATIC_OBJECT_TARGETS)

# Ensure bitpacked_simd_sse41.cc is compiled with SSE4.1 flag and
# bitpacked_simd_avx2.cc with AVX2 flag in the packed zvec target as well
# (they are also compiled separately in zvec_index).
if(NOT ANDROID AND AUTO_DETECT_ARCH)
    if(HOST_ARCH MATCHES "^(x86|x64)$")
        setup_compiler_march_for_x86(_DB_MARCH_SSE _DB_MARCH_AVX2 _DB_MARCH_AVX512 _DB_MARCH_AVX512FP16)
        set_source_files_properties(
            ${CMAKE_CURRENT_SOURCE_DIR}/index/column/fts_column/posting/bitpacked_simd_sse41.cc
            PROPERTIES COMPILE_FLAGS "${_DB_MARCH_SSE}"
        )
        set_source_files_properties(
            ${CMAKE_CURRENT_SOURCE_DIR}/index/column/fts_column/posting/bitpacked_simd_avx2.cc
            PROPERTIES COMPILE_FLAGS "${_DB_MARCH_AVX2}"
        )
    endif()
endif()

set(ZVEC_DB_LIBRARY_OPTIONS)
if(WIN32 AND BUILD_ZVEC_SHARED)
  list(APPEND ZVEC_DB_LIBRARY_OPTIONS
    EXPORT_DEF ZVEC_DB_BUILD_SHARED
    EXPORT_SRCS
      collection.cc doc_iterator.cc index/common/doc.cc index/common/index_params.cc
      index/common/query.cc index/common/schema.cc index/common/stats.cc reranker/reranker.cc
  )
endif()

cc_library(
  NAME zvec STATIC OBJECTS STRICT SRCS_NO_GLOB PACKED ${ZVEC_DB_LIBRARY_OPTIONS}
  SRCS ${ALL_DB_SRCS}
  EXTRA_OBJECTS ${ZVEC_COMMON_STATIC_OBJECTS}
  INCS . ${CMAKE_CURRENT_BINARY_DIR}
  PUBINCS ${PROJECT_ROOT_DIR}/src/include/
  LIBS
    zvec_ailego
    zvec_core
    glog
    roaring
    rocksdb
    antlr4
    FastPFOR
    cppjieba
    lz4::lz4
    snowball
    Arrow::arrow_static
    Arrow::parquet_static
    Arrow::arrow_compute
    utf8proc
  VERSION "${PROXIMA_ZVEC_VERSION}"
)

if(WIN32 AND BUILD_ZVEC_SHARED)
  # Replace only the embedded common objects with their DLL variants.
  get_target_property(db_objects zvec ZVEC_EXPORT_OBJECT_TARGETS)
  get_target_property(common_objects zvec_common ZVEC_EXPORT_OBJECT_TARGETS)
  list(REMOVE_ITEM db_objects ${ZVEC_COMMON_STATIC_OBJECTS})
  set_property(TARGET zvec PROPERTY ZVEC_EXPORT_OBJECT_TARGETS ${db_objects} ${common_objects})
endif()

# Keep predicate comparisons precise in both the packed and standalone builds.
set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/sqlengine/row_interpreter/predicate.cc"
  TARGET_DIRECTORY zvec zvec_sqlengine APPEND PROPERTY COMPILE_OPTIONS
  "$<$<CXX_COMPILER_ID:Clang,AppleClang>:-ffp-model=precise>"
)
