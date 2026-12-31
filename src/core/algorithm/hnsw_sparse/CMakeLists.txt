include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

cc_library(
    NAME core_knn_hnsw_sparse
    STATIC OBJECTS STRICT ALWAYS_LINK EXCLUDE
    SRCS *.cc
    LIBS core_framework sparsehash
    INCS . ${PROJECT_ROOT_DIR}/src/core ${PROJECT_ROOT_DIR}/src/core/algorithm
    VERSION "${PROXIMA_ZVEC_VERSION}"
  )
add_library(core_knn_hnsw_sparse_static ALIAS core_knn_hnsw_sparse)
