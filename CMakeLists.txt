cmake_minimum_required(VERSION 3.16)

project(LRMT
    LANGUAGES C CXX
)

option(LRMT_BUILD_SHARED "Build LRMT as a shared library (default: static)" OFF)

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
set(LRMT_SOURCES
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
if(LRMT_BUILD_SHARED)
    set(_lrmt_lib_type SHARED)
else()
    set(_lrmt_lib_type STATIC)
endif()

add_library(lrmt ${_lrmt_lib_type} ${LRMT_SOURCES})
add_library(lrmt::lrmt ALIAS lrmt)

# include
target_include_directories(lrmt
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/libLBFGS/include
        ${CMAKE_CURRENT_SOURCE_DIR}/lib/libLBFGS/src
)

# target properties
set_target_properties(lrmt PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME               lrmt
)

target_compile_options(lrmt PRIVATE -Wall -Wextra)

target_compile_options(lrmt PRIVATE
    $<$<CONFIG:Debug>:-O1>
    $<$<CONFIG:Debug>:-g3>
    $<$<CONFIG:Debug>:-fno-omit-frame-pointer>
    $<$<CONFIG:Debug>:-fsanitize=address,undefined>

    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Release>:-flto=auto>
)

target_compile_options(lrmt INTERFACE
    $<$<CONFIG:Debug>:-fsanitize=address,undefined>
)

target_link_options(lrmt PRIVATE
    $<$<CONFIG:Debug>:-fsanitize=address,undefined>
    $<$<CONFIG:Release>:-flto=auto>
)

if(NOT LRMT_BUILD_SHARED)
    target_link_options(lrmt INTERFACE
        $<$<CONFIG:Debug>:-fsanitize=address,undefined>
        $<$<CONFIG:Release>:-flto=auto>
    )
endif()

include(GNUInstallDirs)

install(TARGETS lrmt
    EXPORT  lrmtTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT lrmtTargets
    FILE      lrmtTargets.cmake
    NAMESPACE lrmt::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/lrmt
)
