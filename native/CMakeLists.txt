cmake_minimum_required(VERSION 3.28)

project(admm_native VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)
list(PREPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
find_package(pybind11 CONFIG REQUIRED)
find_package(CUDAToolkit 12.9 REQUIRED)

set(BGRP_CUDA_RUNTIME "Static" CACHE STRING "CUDA runtime linked by BGRP" FORCE)
set(BGRP_MSVC_DYNAMIC_CRT ON CACHE BOOL "Use CPython-compatible dynamic MSVC CRT" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "Do not build standalone BGRP tests in the ADMM native build" FORCE)
add_subdirectory(
    "${CMAKE_CURRENT_SOURCE_DIR}/../bone_guided_ray_projection"
    "${CMAKE_CURRENT_BINARY_DIR}/bone_guided_ray_projection"
)

pybind11_add_module(_admm_native_0_1_0 MODULE
    src/bindings.cpp
    src/admm_simulator.cu
)

target_include_directories(_admm_native_0_1_0 PRIVATE include)
target_link_libraries(_admm_native_0_1_0 PRIVATE bgrp::bone_guided_ray_projection)
target_compile_definitions(_admm_native_0_1_0 PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
set_target_properties(_admm_native_0_1_0 PROPERTIES
    CUDA_ARCHITECTURES "75-real;86-real;89-real;120-real;75-virtual"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

if(MSVC)
    target_compile_options(_admm_native_0_1_0 PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/O2;/fp:precise;/W4;/EHsc>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false;-Xcompiler=/fp:precise>
    )
    # cudart_static advertises the static MSVC CRT even when the extension is
    # built with /MD for CPython. Keep the CPython-compatible dynamic CRT.
    target_link_options(_admm_native_0_1_0 PRIVATE /NODEFAULTLIB:LIBCMT)
else()
    target_compile_options(_admm_native_0_1_0 PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-Wpedantic>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false>
    )
endif()

set(ADMM_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH
    "Directory for the versioned Blender Python native module")
set_target_properties(_admm_native_0_1_0 PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${ADMM_OUTPUT_DIRECTORY}"
    RUNTIME_OUTPUT_DIRECTORY "${ADMM_OUTPUT_DIRECTORY}"
)
foreach(config Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER "${config}" config_upper)
    set_target_properties(_admm_native_0_1_0 PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY_${config_upper} "${ADMM_OUTPUT_DIRECTORY}"
        RUNTIME_OUTPUT_DIRECTORY_${config_upper} "${ADMM_OUTPUT_DIRECTORY}"
    )
endforeach()
