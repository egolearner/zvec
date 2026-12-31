include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

# Add repository
cc_directory(ailego)
cc_directory(turbo)
cc_directory(core)
cc_directory(db)
cc_directory(binding)

# =============================================================================
# Build ALL-IN-ONE C++ Shared Libraries
# =============================================================================
# Merges zvec internal static libraries into shared libraries while preserving
# C++ symbols for direct C++ linking. Windows uses component-owned object
# variants so DLL export definitions never leak into static or plugin targets.

include(GNUInstallDirs)
find_package(Threads REQUIRED)

# Include inline API definitions in each component's Windows export stub.
set(ZVEC_EXPORT_HEADERS_zvec
    zvec/db/collection.h
    zvec/db/config.h
    zvec/db/doc.h
    zvec/db/doc_iterator.h
    zvec/db/index_params.h
    zvec/db/query.h
    zvec/db/query_params.h
    zvec/db/reranker.h
    zvec/db/schema.h
    zvec/db/stats.h
    zvec/db/status.h
)
set(ZVEC_EXPORT_HEADERS_zvec_ailego
    zvec/ailego/buffer/block_eviction_queue.h
    zvec/ailego/buffer/vector_page_table.h
    zvec/ailego/container/params.h
    zvec/ailego/io/file.h
    zvec/ailego/io/mmap_file.h
    zvec/ailego/logger/logger.h
    zvec/ailego/parallel/thread_pool.h
    zvec/ailego/parallel/worker_memory.h
    zvec/ailego/utility/file_helper.h
    zvec/ailego/utility/float_helper.h
    zvec/ailego/utility/string_helper.h
    zvec/ailego/utility/time_helper.h
)
set(ZVEC_EXPORT_HEADERS_zvec_core
    zvec/core/interface/index.h
    zvec/core/interface/index_factory.h
    zvec/core/interface/index_param.h
    zvec/core/interface/vector_source.h
    core/utility/temporary_buffer_storage.h
)
set(ZVEC_EXPORT_HEADERS_zvec_turbo
    zvec/turbo/batch_topk.h
    zvec/turbo/turbo.h
)

function(zvec_add_all_in_one_shared TARGET_NAME OUTPUT_NAME)
    cmake_parse_arguments(ZVEC_ALLIN "" "" "LIBS;EXPORT_COMPONENTS" ${ARGN})
    if(NOT ZVEC_ALLIN_LIBS)
        message(FATAL_ERROR "zvec_add_all_in_one_shared requires LIBS")
    endif()

    foreach(ZVEC_ALLIN_LIB ${ZVEC_ALLIN_LIBS})
        if(NOT TARGET ${ZVEC_ALLIN_LIB})
            message(FATAL_ERROR "Target ${ZVEC_ALLIN_LIB} is required by ${TARGET_NAME}")
        endif()
    endforeach()
    foreach(ZVEC_ALLIN_EXPORT_COMPONENT ${ZVEC_ALLIN_EXPORT_COMPONENTS})
        if(NOT ZVEC_ALLIN_EXPORT_COMPONENT IN_LIST ZVEC_ALLIN_LIBS)
            message(FATAL_ERROR
                "Export component ${ZVEC_ALLIN_EXPORT_COMPONENT} is not part of ${TARGET_NAME}")
        endif()
    endforeach()

    set(stub "// Auto-generated stub for ${TARGET_NAME}\n")
    if(WIN32)
        string(APPEND stub
            "#ifndef WIN32_LEAN_AND_MEAN\n"
            "#define WIN32_LEAN_AND_MEAN\n"
            "#endif\n"
            "#ifndef NOMINMAX\n"
            "#define NOMINMAX\n"
            "#endif\n"
        )
        foreach(component IN LISTS ZVEC_ALLIN_EXPORT_COMPONENTS)
            foreach(header IN LISTS ZVEC_EXPORT_HEADERS_${component})
                string(APPEND stub "#include <${header}>\n")
            endforeach()
        endforeach()
    endif()
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}_stub.cc"
        CONTENT "@stub@" @ONLY)

    add_library(${TARGET_NAME} SHARED
        ${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}_stub.cc
    )

    set_target_properties(${TARGET_NAME} PROPERTIES
        OUTPUT_NAME "${OUTPUT_NAME}"
        POSITION_INDEPENDENT_CODE ON
    )
    if(WIN32)
        set_target_properties(${TARGET_NAME} PROPERTIES
            WINDOWS_EXPORT_ALL_SYMBOLS OFF
        )
    endif()
    if(WIN32)
        set_target_properties(${TARGET_NAME} PROPERTIES
            ARCHIVE_OUTPUT_NAME "${TARGET_NAME}"
        )
    endif()
    target_compile_features(${TARGET_NAME} PUBLIC cxx_std_17)

    if(WIN32)
        set(ZVEC_ALLIN_OBJECT_TARGETS)
        foreach(ZVEC_ALLIN_LIB ${ZVEC_ALLIN_LIBS})
            if(ZVEC_ALLIN_LIB IN_LIST ZVEC_ALLIN_EXPORT_COMPONENTS)
                get_target_property(objects ${ZVEC_ALLIN_LIB} ZVEC_EXPORT_OBJECT_TARGETS)
            else()
                get_target_property(objects ${ZVEC_ALLIN_LIB} ZVEC_STATIC_OBJECT_TARGETS)
            endif()
            if(NOT objects)
                message(FATAL_ERROR
                    "Object targets for ${ZVEC_ALLIN_LIB} are required by ${TARGET_NAME}")
            endif()
            list(APPEND ZVEC_ALLIN_OBJECT_TARGETS ${objects})
        endforeach()
        list(REMOVE_DUPLICATES ZVEC_ALLIN_OBJECT_TARGETS)
        foreach(ZVEC_ALLIN_OBJECT_TARGET IN LISTS ZVEC_ALLIN_OBJECT_TARGETS)
            target_sources(${TARGET_NAME} PRIVATE
                $<TARGET_OBJECTS:${ZVEC_ALLIN_OBJECT_TARGET}>
            )
        endforeach()

        set(ZVEC_ALLIN_LINK_LIBS)
        foreach(ZVEC_ALLIN_LIB ${ZVEC_ALLIN_LIBS})
            get_target_property(ZVEC_ALLIN_LIB_DEPS ${ZVEC_ALLIN_LIB} LINK_LIBRARIES)
            if(NOT ZVEC_ALLIN_LIB_DEPS)
                continue()
            endif()
            foreach(ZVEC_ALLIN_LIB_DEP ${ZVEC_ALLIN_LIB_DEPS})
                if(NOT ZVEC_ALLIN_LIB_DEP IN_LIST ZVEC_ALLIN_LIBS)
                    list(APPEND ZVEC_ALLIN_LINK_LIBS ${ZVEC_ALLIN_LIB_DEP})
                endif()
            endforeach()
        endforeach()
        list(APPEND ZVEC_ALLIN_LINK_LIBS Threads::Threads)
        list(REMOVE_DUPLICATES ZVEC_ALLIN_LINK_LIBS)
        target_link_libraries(${TARGET_NAME}
            PRIVATE
                ${ZVEC_ALLIN_LINK_LIBS}
        )
    elseif(APPLE)
        foreach(ZVEC_ALLIN_LIB ${ZVEC_ALLIN_LIBS})
            list(APPEND ZVEC_ALLIN_WA_OPTIONS
                -Wl,-force_load,$<TARGET_FILE:${ZVEC_ALLIN_LIB}>
            )
        endforeach()

        target_link_options(${TARGET_NAME} PRIVATE ${ZVEC_ALLIN_WA_OPTIONS})
        target_link_libraries(${TARGET_NAME}
            PRIVATE
                ${ZVEC_ALLIN_LIBS}
                Threads::Threads
                ${CMAKE_DL_LIBS}
        )
    else()
        target_link_libraries(${TARGET_NAME}
            PRIVATE
                -Wl,--whole-archive
                    ${ZVEC_ALLIN_LIBS}
                -Wl,--no-whole-archive
                Threads::Threads
                ${CMAKE_DL_LIBS}
        )

        # Try static linking of libstdc++ and libgcc for better portability.
        set(ALLIN_STATIC_LIBS_FOUND FALSE)
        execute_process(
            COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libstdc++.a
            OUTPUT_VARIABLE ALLIN_LIBSTDCPP_PATH
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        execute_process(
            COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libgcc.a
            OUTPUT_VARIABLE ALLIN_LIBGCC_PATH
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        if(EXISTS "${ALLIN_LIBSTDCPP_PATH}" AND EXISTS "${ALLIN_LIBGCC_PATH}")
            if(IS_ABSOLUTE "${ALLIN_LIBSTDCPP_PATH}" AND IS_ABSOLUTE "${ALLIN_LIBGCC_PATH}")
                set(ALLIN_STATIC_LIBS_FOUND TRUE)
            endif()
        endif()
        if(ALLIN_STATIC_LIBS_FOUND)
            target_link_options(${TARGET_NAME} PRIVATE -static-libstdc++ -static-libgcc)
            message(STATUS "${TARGET_NAME}: Using static libstdc++ and libgcc")
        else()
            message(STATUS "${TARGET_NAME}: Using dynamic linking for libstdc++ and libgcc")
        endif()
    endif()

    # Restrict exported symbols to zvec's own public C++ API (namespace zvec,
    # which includes nested zvec::ailego / zvec::core / zvec::turbo /
    # zvec::reranker). All third-party symbols (arrow, rocksdb, parquet,
    # antlr4) are hidden, and unreferenced code is dead-stripped to
    # reduce the shared library size. The public C++ headers never expose
    # third-party types, so hiding them is safe for external C++ consumers.
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        if(APPLE)
            set(_ZVEC_ALLIN_EXPORTS ${CMAKE_CURRENT_SOURCE_DIR}/exported_symbols_cpp.txt)
            target_link_options(${TARGET_NAME} PRIVATE
                "-Wl,-exported_symbols_list,${_ZVEC_ALLIN_EXPORTS}"
                "-Wl,-dead_strip")
            set_property(TARGET ${TARGET_NAME} APPEND PROPERTY
                LINK_DEPENDS ${_ZVEC_ALLIN_EXPORTS})
        elseif(UNIX)
            set(_ZVEC_ALLIN_EXPORTS ${CMAKE_CURRENT_SOURCE_DIR}/exported_symbols_cpp.lds)
            target_link_options(${TARGET_NAME} PRIVATE
                "-Wl,--version-script,${_ZVEC_ALLIN_EXPORTS}"
                "-Wl,--gc-sections")
            set_property(TARGET ${TARGET_NAME} APPEND PROPERTY
                LINK_DEPENDS ${_ZVEC_ALLIN_EXPORTS})
        endif()
    endif()

    target_include_directories(${TARGET_NAME}
        PUBLIC
            $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/src/generated>
            $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/include>
            $<INSTALL_INTERFACE:include>
        PRIVATE
            ${PROJECT_SOURCE_DIR}/src
    )

    set(ZVEC_ALLIN_USE_DEFS)
    foreach(ZVEC_ALLIN_LIB ${ZVEC_ALLIN_EXPORT_COMPONENTS})
        if(ZVEC_ALLIN_LIB STREQUAL zvec)
            list(APPEND ZVEC_ALLIN_USE_DEFS ZVEC_DB_USE_SHARED)
        elseif(ZVEC_ALLIN_LIB STREQUAL zvec_core)
            list(APPEND ZVEC_ALLIN_USE_DEFS ZVEC_CORE_USE_SHARED)
        elseif(ZVEC_ALLIN_LIB STREQUAL zvec_ailego)
            list(APPEND ZVEC_ALLIN_USE_DEFS ZVEC_AILEGO_USE_SHARED)
        elseif(ZVEC_ALLIN_LIB STREQUAL zvec_turbo)
            list(APPEND ZVEC_ALLIN_USE_DEFS ZVEC_TURBO_USE_SHARED)
        endif()
    endforeach()
    if(ZVEC_ALLIN_USE_DEFS)
        list(REMOVE_DUPLICATES ZVEC_ALLIN_USE_DEFS)
        target_compile_definitions(${TARGET_NAME} INTERFACE ${ZVEC_ALLIN_USE_DEFS})
        if(WIN32)
            string(REPLACE "_USE_SHARED" "_BUILD_SHARED" build_defs "${ZVEC_ALLIN_USE_DEFS}")
            target_compile_definitions(${TARGET_NAME} PRIVATE ${build_defs})
        endif()
    endif()

    # Strip symbols in release builds to reduce library size.
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
        if(UNIX AND NOT APPLE)
            # add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
            #     COMMAND ${CMAKE_STRIP} $<TARGET_FILE:${TARGET_NAME}>
            #     COMMENT "Stripping symbols from $<TARGET_FILE_NAME:${TARGET_NAME}>"
            # )
        elseif(APPLE)
            add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
                COMMAND /usr/bin/strip -x $<TARGET_FILE:${TARGET_NAME}>
                COMMENT "Stripping symbols from $<TARGET_FILE_NAME:${TARGET_NAME}>"
            )
        endif()
    endif()

    install(TARGETS ${TARGET_NAME}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
endfunction()

# Mobile public C++ API.  These build-tree targets keep the application and
# zvec in one C++ runtime when the NDK/iOS toolchain uses a static libc++.
# Whole-archive is required because module registration is performed by static
# initializers that otherwise have no referenced symbol at link time.
function(zvec_add_mobile_static_sdk TARGET_NAME)
    cmake_parse_arguments(ZVEC_STATIC_SDK "" "" "LIBS" ${ARGN})
    if(NOT ZVEC_STATIC_SDK_LIBS)
        message(FATAL_ERROR "zvec_add_mobile_static_sdk requires LIBS")
    endif()

    foreach(ZVEC_STATIC_SDK_LIB ${ZVEC_STATIC_SDK_LIBS})
        if(NOT TARGET ${ZVEC_STATIC_SDK_LIB})
            message(FATAL_ERROR
                "Target ${ZVEC_STATIC_SDK_LIB} is required by ${TARGET_NAME}")
        endif()
    endforeach()

    add_library(${TARGET_NAME} INTERFACE)
    target_compile_features(${TARGET_NAME} INTERFACE cxx_std_17)
    target_include_directories(${TARGET_NAME}
        INTERFACE
            $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/src/generated>
            $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/include>
    )

    if(IOS)
        set(ZVEC_STATIC_SDK_LINK_OPTIONS)
        foreach(ZVEC_STATIC_SDK_LIB ${ZVEC_STATIC_SDK_LIBS})
            list(APPEND ZVEC_STATIC_SDK_LINK_OPTIONS
                -Wl,-force_load,$<TARGET_FILE:${ZVEC_STATIC_SDK_LIB}>
            )
        endforeach()
        target_link_options(${TARGET_NAME}
            INTERFACE ${ZVEC_STATIC_SDK_LINK_OPTIONS}
        )
        target_link_libraries(${TARGET_NAME}
            INTERFACE
                ${ZVEC_STATIC_SDK_LIBS}
                Threads::Threads
                ${CMAKE_DL_LIBS}
                # Arrow's iOS timezone implementation uses CoreFoundation.
                "-framework CoreFoundation"
        )
    else()
        # Keep whole-archive scoped to the SDK archives themselves.  Putting
        # these flags in target_link_libraries() also encloses transitive
        # dependencies inserted by CMake, which forces both Arrow's bundled
        # utf8proc and zvec's standalone utf8proc into the executable.
        set(ZVEC_STATIC_SDK_LINK_OPTIONS)
        foreach(ZVEC_STATIC_SDK_LIB ${ZVEC_STATIC_SDK_LIBS})
            list(APPEND ZVEC_STATIC_SDK_LINK_OPTIONS
                -Wl,--whole-archive,$<TARGET_FILE:${ZVEC_STATIC_SDK_LIB}>,--no-whole-archive
            )
        endforeach()
        target_link_options(${TARGET_NAME}
            INTERFACE ${ZVEC_STATIC_SDK_LINK_OPTIONS}
        )
        target_link_libraries(${TARGET_NAME}
            INTERFACE
                ${ZVEC_STATIC_SDK_LIBS}
                Threads::Threads
                ${CMAKE_DL_LIBS}
        )
        if(ANDROID)
            target_link_libraries(${TARGET_NAME} INTERFACE log)
        endif()
    endif()
endfunction()

if(ANDROID OR IOS)
    zvec_add_mobile_static_sdk(zvec_static_sdk
        LIBS zvec zvec_core zvec_ailego zvec_turbo
    )
    zvec_add_mobile_static_sdk(zvec_core_static_sdk
        LIBS zvec_core zvec_ailego zvec_turbo
    )
    zvec_add_mobile_static_sdk(zvec_ailego_static_sdk
        LIBS zvec_ailego
    )

    add_library(zvec::static ALIAS zvec_static_sdk)
    add_library(zvec::core_static ALIAS zvec_core_static_sdk)
    add_library(zvec::ailego_static ALIAS zvec_ailego_static_sdk)
endif()

if(BUILD_ZVEC_AILEGO_SHARED)
    zvec_add_all_in_one_shared(zvec_ailego_shared zvec_ailego
        LIBS
            zvec_ailego
        EXPORT_COMPONENTS
            zvec_ailego
    )
endif()

if(BUILD_ZVEC_CORE_SHARED)
    zvec_add_all_in_one_shared(zvec_core_shared zvec_core
        LIBS
            zvec_core
            zvec_ailego
            zvec_turbo
        EXPORT_COMPONENTS
            zvec_core
            zvec_ailego
            zvec_turbo
    )
endif()

if(BUILD_ZVEC_SHARED)
    zvec_add_all_in_one_shared(zvec_shared zvec
        LIBS
            zvec
            zvec_core
            zvec_ailego
            zvec_turbo
        EXPORT_COMPONENTS
            zvec
            zvec_ailego
    )
endif()
