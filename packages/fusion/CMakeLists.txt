cmake_minimum_required(VERSION 3.23)
project(pcms_fusion VERSION 0.5.0 LANGUAGES CXX)

# pcms::fusion is built on PCMS and uses only its public headers. It builds
# standalone against an installed PCMS or in a PCMS build (PCMS_ENABLE_FUSION).
if(PROJECT_IS_TOP_LEVEL)
  find_package(pcms CONFIG REQUIRED)
endif()
# Components, as in PCMS: each is an option; one whose prerequisite is missing
# is an error naming it, and every dependency is found once, here.
#
#   WRAPPED  Fusion-IO 1.x reads the files and evaluates the fields until PCMS
#            evaluates them natively. It is the CMake package fusionio; this
#            package installs as pcms_fusion so that both can live in one prefix.
#            Needs Fusion-IO 1.x.
#   NATIVE   the M3D-C1 evaluator on PCMS's Omega_h geometry. Needs WRAPPED
#            (1.x's M3D-C1 file loader reads the mesh and coefficients) and a
#            PCMS with PCMS_ENABLE_OMEGA_H.
#   NIMROD   NIMROD dumps through nimeval. Needs NIMROD's nimeval library.
option(PCMS_FUSION_ENABLE_WRAPPED "Read and evaluate files with Fusion-IO 1.x" ON)
if(PCMS_FUSION_ENABLE_WRAPPED)
  find_package(fusionio CONFIG)
  if(NOT fusionio_FOUND)
    message(FATAL_ERROR "PCMS_FUSION_ENABLE_WRAPPED needs Fusion-IO 1.x (the "
                        "CMake package fusionio): set fusionio_ROOT to its "
                        "install prefix or fusionio_DIR to the directory "
                        "holding fusionio-config.cmake")
  endif()
  message(STATUS "Found Fusion-IO 1.x: ${fusionio_DIR}")
endif()

option(PCMS_FUSION_ENABLE_NIMROD "Evaluate NIMROD dumps with NIMROD's nimeval" OFF)
if(PCMS_FUSION_ENABLE_NIMROD)
  # NIMROD's C-callable evaluator (nimcore/eval_field.F90), the library nimpy
  # wraps. It carries its own RPATH to its dependencies.
  find_library(NIMROD_NIMEVAL_LIBRARY nimeval HINTS ${NIMROD_DIR}
                                                     ENV NIMROD_DIR
               PATH_SUFFIXES lib)
  if(NOT NIMROD_NIMEVAL_LIBRARY)
    message(FATAL_ERROR "PCMS_FUSION_ENABLE_NIMROD needs NIMROD's nimeval "
                        "library (set NIMROD_DIR)")
  endif()
  message(STATUS "Found NIMROD nimeval: ${NIMROD_NIMEVAL_LIBRARY}")
endif()

# The PCMS package finds Omega_h if and only if PCMS has its Omega_h backend.
# Without NATIVE, Open(..., Evaluation::Native) and fio_trace -native throw.
if(PCMS_FUSION_ENABLE_WRAPPED AND TARGET Omega_h::omega_h)
  set(PCMS_FUSION_NATIVE_DEFAULT ON)
else()
  set(PCMS_FUSION_NATIVE_DEFAULT OFF)
endif()
option(PCMS_FUSION_ENABLE_NATIVE "Build the native M3D-C1 evaluator"
       ${PCMS_FUSION_NATIVE_DEFAULT})
if(PCMS_FUSION_ENABLE_NATIVE)
  if(NOT PCMS_FUSION_ENABLE_WRAPPED)
    message(FATAL_ERROR "PCMS_FUSION_ENABLE_NATIVE needs PCMS_FUSION_ENABLE_WRAPPED "
                        "(Fusion-IO 1.x reads the M3D-C1 files)")
  endif()
  if(NOT TARGET Omega_h::omega_h)
    message(FATAL_ERROR "PCMS_FUSION_ENABLE_NATIVE needs a PCMS built with "
                        "PCMS_ENABLE_OMEGA_H")
  endif()
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

add_library(pcms_fusion src/quantity.cpp src/utilities.cpp)
add_library(pcms::fusion ALIAS pcms_fusion)
set_target_properties(pcms_fusion PROPERTIES EXPORT_NAME fusion)
target_compile_features(pcms_fusion PUBLIC cxx_std_20)
target_include_directories(
  pcms_fusion
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(pcms_fusion PUBLIC pcms::pcms)
set(PCMS_FUSION_HEADERS include/pcms/fusion/fusion.hpp
                        include/pcms/fusion/utilities.hpp)
if(PCMS_FUSION_ENABLE_WRAPPED)
  target_sources(pcms_fusion PRIVATE src/fusion_io_space.cpp)
  target_link_libraries(pcms_fusion PRIVATE fusionio::fusionio_fusionio)
else()
  target_sources(pcms_fusion PRIVATE src/wrapped_unavailable.cpp)
endif()
if(PCMS_FUSION_ENABLE_NATIVE)
  target_sources(pcms_fusion PRIVATE src/m3dc1_native.cpp)
  target_compile_definitions(pcms_fusion PRIVATE PCMS_FUSION_ENABLE_NATIVE)
  target_link_libraries(pcms_fusion PRIVATE Omega_h::omega_h)
endif()
if(PCMS_FUSION_ENABLE_NIMROD)
  target_sources(pcms_fusion PRIVATE src/nimrod_space.cpp)
  target_link_libraries(pcms_fusion PRIVATE ${NIMROD_NIMEVAL_LIBRARY})
else()
  target_sources(pcms_fusion PRIVATE src/nimrod_unavailable.cpp)
endif()

install(TARGETS pcms_fusion EXPORT pcms_fusion-targets)
install(FILES ${PCMS_FUSION_HEADERS}
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/pcms/fusion)
# the package config next to PCMS's, in <prefix>/lib/cmake on every platform
install(EXPORT pcms_fusion-targets NAMESPACE pcms::
        DESTINATION lib/cmake/pcms_fusion)
# the components built, for find_package(pcms_fusion COMPONENTS ...)
configure_package_config_file(
  cmake/pcms_fusion-config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/pcms_fusion-config.cmake
  INSTALL_DESTINATION lib/cmake/pcms_fusion)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/pcms_fusion-config-version.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/pcms_fusion-config.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/pcms_fusion-config-version.cmake
        DESTINATION lib/cmake/pcms_fusion)

option(PCMS_FUSION_BUILD_TOOLS "Build the Fusion-IO tools (fio_trace)" ON)
if(PCMS_FUSION_BUILD_TOOLS AND PCMS_FUSION_ENABLE_WRAPPED)
  find_package(MPI REQUIRED COMPONENTS CXX)
  find_package(adios2 REQUIRED COMPONENTS CXX MPI)
  add_executable(fio_trace tools/trace/main.cpp)
  target_link_libraries(fio_trace PRIVATE pcms_fusion MPI::MPI_CXX
                                          adios2::cxx11_mpi)
  install(TARGETS fio_trace)
  install(PROGRAMS tools/trace/plot_trace.py TYPE BIN)
endif()

if(PROJECT_IS_TOP_LEVEL)
  include(CTest)
endif()
if(BUILD_TESTING)
  add_subdirectory(test)
endif()
