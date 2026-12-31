include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)
#message(STATUS "PROJECT_ROOT_DIR = ${PROJECT_ROOT_DIR}")

cc_library(
    NAME core_knn_flat
    STATIC OBJECTS STRICT ALWAYS_LINK EXCLUDE
    SRCS *.cc
    LIBS core_framework core_utility zvec_turbo
    INCS . ${PROJECT_ROOT_DIR}/src/core ${PROJECT_ROOT_DIR}/src/core/algorithm ${PROJECT_ROOT_DIR}/src/core/framework ${PROJECT_ROOT_DIR}/src/turbo
    VERSION "${PROXIMA_ZVEC_VERSION}"
  )
add_library(core_knn_flat_static ALIAS core_knn_flat)
