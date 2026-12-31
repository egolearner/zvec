include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

set(ZVEC_COMMON_LIBRARY_OPTIONS)
if(WIN32 AND BUILD_ZVEC_SHARED)
  list(APPEND ZVEC_COMMON_LIBRARY_OPTIONS
    EXPORT_DEF ZVEC_DB_BUILD_SHARED
    EXPORT_SRCS config.cc status.cc
  )
endif()

# Shared by the packed database and standalone common tests.
cc_library(
    NAME zvec_common STATIC OBJECTS STRICT ALWAYS_LINK EXCLUDE
    ${ZVEC_COMMON_LIBRARY_OPTIONS}
    SRCS *.cc
    LIBS    glog
            zvec_ailego
            roaring
            rocksdb
            utf8proc
    INCS .
    VERSION "${PROXIMA_ZVEC_VERSION}"
)
