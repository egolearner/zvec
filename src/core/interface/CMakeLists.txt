include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

set(CORE_INTERFACE_LIBS zvec_ailego core_framework sparsehash magic_enum rabitqlib zvec_turbo)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND CORE_INTERFACE_LIBS ${CMAKE_DL_LIBS})
endif()

set(CORE_INTERFACE_OPTIONS)
if(WIN32 AND BUILD_ZVEC_CORE_SHARED)
  list(APPEND CORE_INTERFACE_OPTIONS EXPORT_DEF ZVEC_CORE_BUILD_SHARED)
endif()

cc_library(
        NAME core_interface STATIC OBJECTS STRICT ALWAYS_LINK EXCLUDE
        ${CORE_INTERFACE_OPTIONS}
        SRCS *.cc indexes/*.cc
        INCS . ${PROJECT_ROOT_DIR}/src/ ${PROJECT_ROOT_DIR}/src/core
        LIBS ${CORE_INTERFACE_LIBS}
        VERSION "${PROXIMA_ZVEC_VERSION}"
)
