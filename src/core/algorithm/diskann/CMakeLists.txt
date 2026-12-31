include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

# DiskAnn objects are packed into zvec_core for the Python wheel and
# are also available as a standalone static archive for C++ tools and tests.
#
# io_uring uses raw Linux syscalls and has no liburing dependency. libaio is
# loaded at runtime via dlopen()/dlsym() (see libaio_loader.h), so we do NOT
# link against -laio. On Linux, ${CMAKE_DL_LIBS} provides the system-level
# dependency for dlopen/dlsym/dlclose. macOS uses pread and needs no
# extra I/O backend library. Windows overlapped I/O is built in and likewise
# needs no extra backend library.
set(CORE_KNN_DISKANN_LIBS zvec_ailego core_framework core_knn_cluster)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64|arm64)$")
    list(APPEND CORE_KNN_DISKANN_LIBS ${CMAKE_DL_LIBS})
endif()

cc_library(
    NAME core_knn_diskann
    STATIC OBJECTS STRICT ALWAYS_LINK EXCLUDE
    SRCS *.cc
    LIBS ${CORE_KNN_DISKANN_LIBS}
    INCS . ${PROJECT_ROOT_DIR}/src/core ${PROJECT_ROOT_DIR}/src/core/algorithm
    VERSION "${PROXIMA_ZVEC_VERSION}"
)
add_library(core_knn_diskann_static ALIAS core_knn_diskann)
if(MSVC)
    # NOMINMAX must reach the _objects target, since the static archive
    # only bundles object files and a PRIVATE define on them never reaches the compiler.
    # Without this, the windows.h min/max macros collide with std::min/std::max and
    # numeric_limits<T>::max()/min() (error C4003).
    target_compile_definitions(core_knn_diskann_objects PRIVATE NOMINMAX)
endif()
