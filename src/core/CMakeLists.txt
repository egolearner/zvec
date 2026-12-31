include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

cc_directory(framework)
cc_directory(algorithm)
cc_directory(metric)
cc_directory(quantizer)
cc_directory(utility)
cc_directory(interface)
cc_directory(mixed_reducer)

set(ZVEC_CORE_COMPONENTS
    core_framework core_metric core_quantizer core_utility core_mix_reducer
    core_interface core_knn_cluster core_knn_flat core_knn_flat_sparse
    core_knn_ivf core_knn_hnsw core_knn_hnsw_sparse core_knn_vamana)

# Check coverage independently of the component globs so new sources cannot
# silently disappear from the packed library or be compiled by two components.
file(GLOB_RECURSE expected_sources CONFIGURE_DEPENDS *.cc *.c)
# Keep interface/indexes/hnsw_rabitq_index.cc for the HNSWRabitqIndex vtable.
# It guards rabitqlib usage with #if RABITQ_SUPPORTED.
if(RABITQ_SUPPORTED)
  list(APPEND ZVEC_CORE_COMPONENTS core_knn_hnsw_rabitq core_knn_ivf_rabitq)
else()
  list(FILTER expected_sources EXCLUDE REGEX "/algorithm/(hnsw|ivf)_rabitq/")
endif()

# Keep the guarded DiskAnn interface available everywhere, but pack its
# implementation into zvec_core only on supported platforms.
if(DISKANN_SUPPORTED)
  list(APPEND ZVEC_CORE_COMPONENTS core_knn_diskann)
else()
  list(FILTER expected_sources EXCLUDE REGEX "/algorithm/diskann/")
endif()

set(ZVEC_CORE_STATIC_OBJ_TARGETS)
set(ZVEC_CORE_EXPORT_OBJ_TARGETS)
foreach(component IN LISTS ZVEC_CORE_COMPONENTS)
  get_target_property(static_objects ${component} ZVEC_STATIC_OBJECT_TARGETS)
  get_target_property(export_objects ${component} ZVEC_EXPORT_OBJECT_TARGETS)
  list(APPEND ZVEC_CORE_STATIC_OBJ_TARGETS ${static_objects})
  list(APPEND ZVEC_CORE_EXPORT_OBJ_TARGETS ${export_objects})
endforeach()

foreach(obj IN LISTS ZVEC_CORE_STATIC_OBJ_TARGETS)
  get_target_property(sources ${obj} SOURCES)
  get_target_property(source_dir ${obj} SOURCE_DIR)
  list(FILTER sources INCLUDE REGEX "[.]cc?$")
  foreach(source IN LISTS sources)
    get_filename_component(source "${source}" ABSOLUTE BASE_DIR "${source_dir}")
    if(NOT source IN_LIST expected_sources)
      message(FATAL_ERROR "Duplicate or unexpected zvec_core source in ${obj}: ${source}")
    endif()
    list(REMOVE_ITEM expected_sources "${source}")
  endforeach()
endforeach()
if(expected_sources)
  message(FATAL_ERROR "Missing zvec_core sources: ${expected_sources}")
endif()

set(ZVEC_CORE_LIBS zvec_ailego zvec_turbo sparsehash magic_enum rabitqlib)
# The DiskAnn runtime loader uses dlopen/dlsym, so link libdl on Linux.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND ZVEC_CORE_LIBS ${CMAKE_DL_LIBS})
endif()

cc_library(
    NAME zvec_core STATIC STRICT PACKED
    EXTRA_OBJECTS ${ZVEC_CORE_STATIC_OBJ_TARGETS}
    LIBS ${ZVEC_CORE_LIBS}
    INCS . ${PROJECT_ROOT_DIR}/src/core
    VERSION "${ZVEC_VERSION_STRING}"
)
set_property(TARGET zvec_core PROPERTY ZVEC_EXPORT_OBJECT_TARGETS "${ZVEC_CORE_EXPORT_OBJ_TARGETS}")
