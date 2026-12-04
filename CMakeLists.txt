cmake_minimum_required(VERSION 3.16)

project(DRG
    LANGUAGES C CXX
)

option(DRG_BUILD_SHARED "Build DRG as a shared library (default: static)" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
        Debug Release RelWithDebInfo MinSizeRel)
endif()

set(CMAKE_CXX_STANDARD          17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS        OFF)
set(CMAKE_C_STANDARD            11)
set(CMAKE_C_STANDARD_REQUIRED   ON)

# src
set(DRG_SOURCES
    src/basic/bitset.cpp
    src/basic/metric.cpp
	src/basic/trie.cpp

	src/model/model.cpp

    src/train/layer/lbfgs.cpp
    src/train/layer/mine.cpp
    src/train/layer/postprocess.cpp

    src/train/binset.cpp
    src/train/common.cpp
    src/train/initialize.cpp
    src/train/train.cpp

    src/utils/logs.cpp

    lib/libLBFGS/src/lbfgs.c
)

# target
if(DRG_BUILD_SHARED)
    set(_drg_lib_type SHARED)
else()
    set(_drg_lib_type STATIC)
endif()

add_library(drg ${_drg_lib_type} ${DRG_SOURCES})
add_library(drg::drg ALIAS drg)

# OpenMP
find_package(OpenMP REQUIRED)
target_link_libraries(drg PUBLIC OpenMP::OpenMP_CXX)

# include
target_include_directories(drg
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/xxHash
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/libLBFGS/include
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/libLBFGS/src
)

# target properties
set_target_properties(drg PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME               drg
)

target_compile_options(drg PRIVATE -Wall -Wextra)

target_compile_options(drg PRIVATE
    $<$<CONFIG:Debug>:-O1>
    $<$<CONFIG:Debug>:-g3>
    $<$<CONFIG:Debug>:-fno-omit-frame-pointer>
    $<$<CONFIG:Debug>:-fsanitize=address,undefined>

    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Release>:-flto=auto>
)

target_compile_options(drg INTERFACE
    $<$<CONFIG:Debug>:-fsanitize=address,undefined>
)

target_link_options(drg PRIVATE
    $<$<CONFIG:Debug>:-fsanitize=address,undefined>
    $<$<CONFIG:Release>:-flto=auto>
)

if(NOT DRG_BUILD_SHARED)
    target_link_options(drg INTERFACE
        $<$<CONFIG:Debug>:-fsanitize=address,undefined>
        $<$<CONFIG:Release>:-flto=auto>
    )
endif()

include(GNUInstallDirs)

install(TARGETS drg
    EXPORT  drgTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT drgTargets
    FILE      drgTargets.cmake
    NAMESPACE drg::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/drg
)
