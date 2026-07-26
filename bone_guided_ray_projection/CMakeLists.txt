cmake_minimum_required(VERSION 3.28)

project(bone_guided_ray_projection VERSION 0.1.1 LANGUAGES CXX CUDA)

include(CTest)
include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(CUDAToolkit 12 REQUIRED)

set(BGRP_CUDA_RUNTIME "Shared" CACHE STRING "CUDA runtime linked by BGRP: Shared or Static")
set_property(CACHE BGRP_CUDA_RUNTIME PROPERTY STRINGS Shared Static)
if(BGRP_CUDA_RUNTIME STREQUAL "Shared")
    set(BGRP_CUDA_RUNTIME_TARGET CUDA::cudart)
elseif(BGRP_CUDA_RUNTIME STREQUAL "Static")
    set(BGRP_CUDA_RUNTIME_TARGET CUDA::cudart_static)
else()
    message(FATAL_ERROR "BGRP_CUDA_RUNTIME must be Shared or Static")
endif()

set(BGRP_OPTIX_ROOT "" CACHE PATH "Root of an NVIDIA OptiX SDK 9.1 checkout or installation")
find_path(BGRP_OPTIX_INCLUDE_DIR
    NAMES optix.h optix_device.h optix_stubs.h
    HINTS
        "${BGRP_OPTIX_ROOT}/include"
        "$ENV{OPTIX_ROOT}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../optix-sdk-9.1.0/include"
    DOC "NVIDIA OptiX SDK include directory"
)
if(NOT BGRP_OPTIX_INCLUDE_DIR)
    message(FATAL_ERROR
        "OptiX SDK headers were not found. Configure with "
        "-DBGRP_OPTIX_ROOT=C:/path/to/optix-sdk-9.1.0")
endif()

file(READ "${BGRP_OPTIX_INCLUDE_DIR}/optix_function_table.h" _bgrp_optix_function_table LIMIT 2048)
if(NOT _bgrp_optix_function_table MATCHES "OPTIX_ABI_VERSION")
    message(FATAL_ERROR "The selected OptiX include directory is not a complete SDK")
endif()

set(BGRP_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(BGRP_OPTIX_IR "${BGRP_GENERATED_DIR}/bgrp_device.optixir")
set(BGRP_EMBEDDED_CPP "${BGRP_GENERATED_DIR}/bgrp_device_optixir.cpp")

add_custom_command(
    OUTPUT "${BGRP_OPTIX_IR}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${BGRP_GENERATED_DIR}"
    COMMAND "${CMAKE_CUDA_COMPILER}"
        --optix-ir
        --std=c++20
        --generate-line-info
        -Wno-deprecated-gpu-targets
        "-I${BGRP_OPTIX_INCLUDE_DIR}"
        "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
        "-I${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/bgrp_device.cu"
        -o "${BGRP_OPTIX_IR}"
    DEPENDS
        src/bgrp_device.cu
        src/device_shared.hpp
        include/bgrp/types.hpp
    COMMENT "Compiling Bone-Guided Ray Projection OptiX IR"
    VERBATIM
)

add_custom_command(
    OUTPUT "${BGRP_EMBEDDED_CPP}"
    COMMAND "${CMAKE_COMMAND}"
        "-DINPUT_FILE=${BGRP_OPTIX_IR}"
        "-DOUTPUT_FILE=${BGRP_EMBEDDED_CPP}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.cmake"
    DEPENDS "${BGRP_OPTIX_IR}" cmake/embed_binary.cmake
    COMMENT "Embedding Bone-Guided Ray Projection OptiX IR"
    VERBATIM
)
set_source_files_properties("${BGRP_EMBEDDED_CPP}" PROPERTIES GENERATED TRUE)

add_library(bone_guided_ray_projection STATIC
    src/bone_guided_ray_projection.cpp
    src/optix_function_table.cpp
    src/device_shared.hpp
    src/embedded_optixir.hpp
    "${BGRP_EMBEDDED_CPP}"
)
add_library(bgrp::bone_guided_ray_projection ALIAS bone_guided_ray_projection)

target_include_directories(bone_guided_ray_projection
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${BGRP_OPTIX_INCLUDE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(bone_guided_ray_projection PUBLIC ${BGRP_CUDA_RUNTIME_TARGET} ${CMAKE_DL_LIBS})
target_compile_features(bone_guided_ray_projection PUBLIC cxx_std_20)
target_compile_definitions(bone_guided_ray_projection PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
set_target_properties(bone_guided_ray_projection PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    DEBUG_POSTFIX d
)

option(BGRP_MSVC_DYNAMIC_CRT
    "Use the dynamic MSVC CRT and suppress cudart_static's LIBCMT directive"
    ON)
if(MSVC AND BGRP_CUDA_RUNTIME STREQUAL "Static" AND BGRP_MSVC_DYNAMIC_CRT)
    target_link_options(bone_guided_ray_projection INTERFACE /NODEFAULTLIB:LIBCMT)
endif()

if(MSVC)
    target_compile_options(bone_guided_ray_projection PRIVATE /W4 /permissive- /EHsc)
else()
    target_compile_options(bone_guided_ray_projection PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(BUILD_TESTING)
    add_executable(bgrp_smoke tests/bgrp_smoke.cpp)
    target_link_libraries(bgrp_smoke PRIVATE bgrp::bone_guided_ray_projection)
    add_test(NAME bgrp_smoke COMMAND bgrp_smoke)
endif()

install(TARGETS bone_guided_ray_projection
    EXPORT bgrpTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT bgrpTargets
    FILE bgrpTargets.cmake
    NAMESPACE bgrp::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/bgrp"
)

configure_package_config_file(
    cmake/bgrpConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/bgrpConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/bgrp"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/bgrpConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/bgrpConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/bgrpConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/bgrp"
)
install(FILES README.md LICENSE
    DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/bgrp"
)
