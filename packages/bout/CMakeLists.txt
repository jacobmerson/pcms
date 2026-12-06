# BOUT++ grids as PCMS spaces, built standalone against an installed PCMS or
# in a PCMS build (PCMS_ENABLE_BOUT)
cmake_minimum_required(VERSION 3.23)
project(pcms_bout LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
  find_package(pcms REQUIRED)
endif()

add_library(pcms_bout src/grid.cpp)
add_library(pcms::bout ALIAS pcms_bout)
set_target_properties(pcms_bout PROPERTIES EXPORT_NAME bout)
target_compile_features(pcms_bout PUBLIC cxx_std_20)
target_sources(
  pcms_bout
  PUBLIC FILE_SET
         HEADERS
         BASE_DIRS
         include
         FILES
         include/pcms/bout/grid.hpp
         include/pcms/bout/detail/refine.hpp)
target_link_libraries(pcms_bout PUBLIC pcms::pcms)

include(GNUInstallDirs)
# next to PCMS's package config, in <prefix>/lib/cmake on every platform
set(config_dir lib/cmake/pcms_bout)
install(
  TARGETS pcms_bout
  EXPORT pcms_bout-targets
  FILE_SET HEADERS)
install(
  EXPORT pcms_bout-targets
  NAMESPACE pcms::
  DESTINATION ${config_dir})
file(
  WRITE ${CMAKE_CURRENT_BINARY_DIR}/pcms_bout-config.cmake
  "include(CMakeFindDependencyMacro)\n"
  "find_dependency(pcms)\n"
  "include(\${CMAKE_CURRENT_LIST_DIR}/pcms_bout-targets.cmake)\n")
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/pcms_bout-config.cmake
        DESTINATION ${config_dir})

# the examples: a stand-in for BOUT_Connect and a server
if(TARGET pcms::coupler)
  find_package(MPI REQUIRED)
  foreach(example server proxy_client)
    add_executable(bout_${example} examples/${example}.cpp)
    target_link_libraries(bout_${example} PRIVATE pcms::bout MPI::MPI_CXX)
  endforeach()
endif()
