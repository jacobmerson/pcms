find_package(Catch2 3 REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)

# Fusion-IO's example data (fusion-io/examples/data: m3dc1/, geqdsk/).
set(PCMS_FUSION_TEST_DATA_DIR "" CACHE PATH "Fusion-IO example data directory")
# The NIMROD case is not distributed with any test data; point this at a local
# copy of the cylrwtm case (nimrod.in and dump_gs.00000.h5).
set(PCMS_FUSION_TEST_NIMROD_DIR "" CACHE PATH "NIMROD case for the NIMROD tests")

set(PCMS_FUSION_TEST_SOURCES)
# The tests of the wrapped sources need Fusion-IO 1.x.
if(PCMS_FUSION_TEST_DATA_DIR AND PCMS_FUSION_ENABLE_WRAPPED)
  list(APPEND PCMS_FUSION_TEST_SOURCES test_fusion_io.cpp test_source.cpp
       test_utilities.cpp bench_transfer.cpp)
  if(PCMS_FUSION_ENABLE_NATIVE)
    list(APPEND PCMS_FUSION_TEST_SOURCES test_m3dc1_native.cpp)
  endif()
  set_source_files_properties(
    test_fusion_io.cpp test_source.cpp test_m3dc1_native.cpp
    test_utilities.cpp bench_transfer.cpp
    PROPERTIES COMPILE_DEFINITIONS
               "PCMS_FUSION_TEST_DATA_DIR=\"${PCMS_FUSION_TEST_DATA_DIR}\"")
elseif(PCMS_FUSION_ENABLE_WRAPPED)
  message(STATUS "PCMS_FUSION_TEST_DATA_DIR not set; Fusion-IO tests disabled")
endif()
if(PCMS_FUSION_ENABLE_NIMROD AND PCMS_FUSION_TEST_NIMROD_DIR)
  list(APPEND PCMS_FUSION_TEST_SOURCES test_nimrod.cpp)
  set_source_files_properties(
    test_nimrod.cpp
    PROPERTIES COMPILE_DEFINITIONS
               "PCMS_FUSION_TEST_NIMROD_DIR=\"${PCMS_FUSION_TEST_NIMROD_DIR}\"")
endif()

if(PCMS_FUSION_TEST_SOURCES)
  add_executable(pcms_fusion_tests test_main.cpp ${PCMS_FUSION_TEST_SOURCES})
  target_include_directories(pcms_fusion_tests
                             PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
  target_link_libraries(pcms_fusion_tests PRIVATE pcms_fusion pcms::transfer
                                               Catch2::Catch2 MPI::MPI_CXX)
  if(PCMS_FUSION_ENABLE_WRAPPED)
    target_link_libraries(pcms_fusion_tests PRIVATE fusionio::fusionio_fusionio)
  endif()
  if(PCMS_FUSION_ENABLE_NIMROD)
    # the NIMROD tests compare with nimeval directly
    target_link_libraries(pcms_fusion_tests PRIVATE ${NIMROD_NIMEVAL_LIBRARY})
  endif()
  if(PCMS_FUSION_ENABLE_NATIVE)
    target_compile_definitions(pcms_fusion_tests PRIVATE PCMS_FUSION_ENABLE_NATIVE)
    target_link_libraries(pcms_fusion_tests PRIVATE Omega_h::omega_h)
  endif()
  add_test(NAME pcms_fusion_tests COMMAND pcms_fusion_tests)
  if(PCMS_FUSION_ENABLE_NATIVE AND PCMS_FUSION_TEST_DATA_DIR)
    # the M3D-C1 tests again with the native binds on the Omega_h geometry
    add_test(NAME pcms_fusion_tests_omega_h_search
             COMMAND pcms_fusion_tests "Native M3D-C1*,M3D-C1*")
    set_tests_properties(pcms_fusion_tests_omega_h_search
                         PROPERTIES ENVIRONMENT PCMS_FUSION_NATIVE_SEARCH=omega_h)
  endif()
endif()

if(TARGET fio_trace AND PCMS_FUSION_TEST_DATA_DIR)
  # A few transits of two field lines in the M3D-C1 equilibrium.
  add_test(
    NAME fio_trace_smoke
    COMMAND fio_trace -m3dc1 ${PCMS_FUSION_TEST_DATA_DIR}/m3dc1/C1.h5 -dR 0.05
            -p 2 -t 2 -s 20 -pout 0 -qout 0
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
endif()
