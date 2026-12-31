include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

cc_directory(cluster)
cc_directory(flat)
cc_directory(flat_sparse)
cc_directory(ivf)
cc_directory(hnsw)
cc_directory(hnsw_sparse)
cc_directory(vamana)

if(DISKANN_SUPPORTED)
  message(STATUS "build diskann")
  cc_directory(diskann)
else()
  message(STATUS "not build diskann")
  # Empty stub library for unsupported platforms
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/diskann_stub.cc
    "// Stub implementation for unsupported platforms\n"
    "// DiskAnn supports Linux/macOS/Windows x86_64 and ARM64, and 64-bit Android/iOS\n"
    "namespace zvec { namespace core { /* empty namespace for compatibility */ } }\n"
  )

  # Static stubs keep both target names without requiring an empty MSVC DLL.
  cc_library(
      NAME core_knn_diskann
      STATIC OBJECTS STRICT ALWAYS_LINK EXCLUDE
      SRCS ${CMAKE_CURRENT_BINARY_DIR}/diskann_stub.cc
      LIBS core_framework
      INCS . ${PROJECT_ROOT_DIR}/src ${PROJECT_ROOT_DIR}/src/core ${PROJECT_ROOT_DIR}/src/core/algorithm
      VERSION "${PROXIMA_ZVEC_VERSION}"
    )
  add_library(core_knn_diskann_static ALIAS core_knn_diskann)
endif()

if(RABITQ_SUPPORTED)
  message(STATUS "BUILD RABITQ")
  cc_directory(hnsw_rabitq)
  cc_directory(ivf_rabitq)
else()
  message(STATUS "NOT BUILD RABITQ")
  # Empty stub library when RaBitQ is disabled for this build
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/rabitq_stub.cc
    "// Stub implementation for build compatibility\n"
    "// RaBitQ is disabled for this build\n"
    "namespace zvec { namespace core { /* empty namespace for compatibility */ } }\n"
  )

  cc_library(
      NAME core_knn_hnsw_rabitq
      STATIC OBJECTS STRICT ALWAYS_LINK EXCLUDE
      SRCS ${CMAKE_CURRENT_BINARY_DIR}/rabitq_stub.cc
      LIBS core_framework
      INCS . ${PROJECT_ROOT_DIR}/src ${PROJECT_ROOT_DIR}/src/core ${PROJECT_ROOT_DIR}/src/core/algorithm
      VERSION "${PROXIMA_ZVEC_VERSION}"
    )
  add_library(core_knn_hnsw_rabitq_static ALIAS core_knn_hnsw_rabitq)

  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/ivf_rabitq_stub.cc
    "// Stub implementation for build compatibility\n"
    "// IVF RaBitQ is disabled for this build\n"
    "namespace zvec { namespace core { /* empty namespace for compatibility */ } }\n"
  )

  # Static stubs keep both target names without requiring an empty MSVC DLL.
  cc_library(
      NAME core_knn_ivf_rabitq
      STATIC OBJECTS STRICT ALWAYS_LINK EXCLUDE
      SRCS ${CMAKE_CURRENT_BINARY_DIR}/ivf_rabitq_stub.cc
      LIBS core_framework
      INCS . ${PROJECT_ROOT_DIR}/src ${PROJECT_ROOT_DIR}/src/core ${PROJECT_ROOT_DIR}/src/core/algorithm
      VERSION "${PROXIMA_ZVEC_VERSION}"
    )
  add_library(core_knn_ivf_rabitq_static ALIAS core_knn_ivf_rabitq)
endif()
