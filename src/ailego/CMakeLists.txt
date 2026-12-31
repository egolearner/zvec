include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

find_package(Threads REQUIRED)

if(UNIX AND NOT APPLE AND NOT ANDROID)
    find_library(LIB_RT NAMES rt)
else()
    set(LIB_RT "")
endif()

file(GLOB_RECURSE ALL_SRCS CONFIGURE_DEPENDS *.cc *.c *.h)

set(EXTRA_LIBS ${CMAKE_THREAD_LIBS_INIT} ${CMAKE_DL_LIBS})

if(UNIX AND NOT APPLE)
    list(APPEND EXTRA_LIBS ${LIB_RT})
endif()

set(ZVEC_AILEGO_LIBRARY_OPTIONS)
if(WIN32 AND
   (BUILD_ZVEC_AILEGO_SHARED OR BUILD_ZVEC_CORE_SHARED OR BUILD_ZVEC_SHARED))
    list(APPEND ZVEC_AILEGO_LIBRARY_OPTIONS
        OBJECTS
        EXPORT_DEF ZVEC_AILEGO_BUILD_SHARED
        EXPORT_SRCS
            buffer/block_eviction_queue.cc buffer/vector_page_table.cc
            container/params.cc io/file.cc logger/logger.cc
            parallel/thread_pool.cc parallel/worker_memory.cc
            utility/file_helper.cc utility/float_helper.cc
            utility/string_helper.cc utility/time_helper.cc
    )
endif()

set(ZVEC_AILEGO_DEFS)
if(ZVEC_ON_MUSL)
    list(APPEND ZVEC_AILEGO_DEFS ZVEC_ON_MUSL)
endif()

cc_library(
    NAME zvec_ailego STATIC STRICT PACKED ${ZVEC_AILEGO_LIBRARY_OPTIONS}
    SRCS    ${ALL_SRCS}
    DEFS    ${ZVEC_AILEGO_DEFS}
    LIBS    ${EXTRA_LIBS}
    VERSION "${ZVEC_VERSION_STRING}"
)
