include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

cc_library(
    NAME core_framework
    STATIC OBJECTS STRICT ALWAYS_LINK EXCLUDE
    SRCS *.cc
    LIBS zvec_ailego
    INCS . ${PROJECT_ROOT_DIR}/src/core ${PROJECT_ROOT_DIR}/src/turbo
    VERSION "${PROXIMA_ZVEC_VERSION}"
  )
