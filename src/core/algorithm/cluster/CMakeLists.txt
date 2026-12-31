include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

cc_library(
    NAME core_knn_cluster STATIC OBJECTS STRICT ALWAYS_LINK EXCLUDE
    SRCS *.cc
    LIBS zvec_ailego zvec_turbo core_framework core_utility
    INCS . ${PROJECT_ROOT_DIR}/src/core ${PROJECT_ROOT_DIR}/src/core/cluster
    VERSION "${PROXIMA_ZVEC_VERSION}"
  )
add_library(core_knn_cluster_static ALIAS core_knn_cluster)
