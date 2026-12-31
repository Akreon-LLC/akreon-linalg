function(akreon_test_options target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(${target} PRIVATE -fconstexpr-depth=65536 -fconstexpr-steps=2000000000)
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${target} PRIVATE -fconstexpr-depth=65536 -fconstexpr-ops-limit=2000000000)
  endif()
  target_compile_definitions(${target} PRIVATE AKREON_REPORT_OUTPUT)
  if(AKREON_LINALG_ENABLE_SANITIZERS)
    target_link_libraries(${target} PRIVATE Akreon::LinalgSanitizers)
  endif()
endfunction()

if(BUILD_UNIT_TESTS)
  include(FetchContent)
  find_package(Catch2 3 CONFIG QUIET)
  if(NOT TARGET Catch2::Catch2WithMain)
    FetchContent_Declare(Catch2 GIT_REPOSITORY https://github.com/catchorg/Catch2.git GIT_TAG v3.8.1)
    FetchContent_MakeAvailable(Catch2)
  endif()

  add_executable(affine_test unit/affine_test.cpp)
  target_link_libraries(affine_test PRIVATE Akreon::Linalg Akreon::LinalgTestSupport Catch2::Catch2WithMain)
  akreon_test_options(affine_test)
  add_test(NAME affine_test COMMAND affine_test)

  add_executable(linalg_contract_test unit/linalg_contract_test.cpp)
  target_link_libraries(linalg_contract_test PRIVATE Akreon::Linalg Akreon::LinalgTestSupport Catch2::Catch2WithMain)
  akreon_test_options(linalg_contract_test)
  add_test(NAME linalg_contract_test COMMAND linalg_contract_test)

  add_executable(linalg_test
    unit/inverse_test.cpp
    unit/matrix_arithmetic_test.cpp
    unit/matrix_functions_test.cpp
    unit/matrix_pencil_test.cpp
    unit/reflector_test.cpp
    unit/scalar_math_test.cpp
    unit/symmetric_test.cpp
    unit/vector_test.cpp
  )
  target_link_libraries(linalg_test PRIVATE Akreon::Linalg Akreon::LinalgTestSupport Catch2::Catch2WithMain)
  akreon_test_options(linalg_test)
  add_test(NAME linalg_test COMMAND linalg_test)

  add_executable(linear_systems_test
    unit/arrowhead_test.cpp
    unit/cholesky_test.cpp
    unit/eigen_test.cpp
    unit/ldl_test.cpp
    unit/ldl_solve_test.cpp
    unit/least_squares_test.cpp
    unit/qr_test.cpp
    unit/structured_matrix_test.cpp
    unit/svd_test.cpp
    unit/symmetric_woodbury_test.cpp
  )
  target_link_libraries(linear_systems_test PRIVATE Akreon::Linalg Akreon::LinalgTestSupport Catch2::Catch2WithMain)
  akreon_test_options(linear_systems_test)
  add_test(NAME linear_systems_test COMMAND linear_systems_test)
endif()
if(BUILD_FUNCTIONAL_TESTS OR BUILD_UNIT_TESTS)
  add_executable(linalg_fuzz_test functional/linalg_fuzz_test.cpp)
  target_link_libraries(linalg_fuzz_test PRIVATE Akreon::Linalg Akreon::LinalgTestSupport)
  akreon_test_options(linalg_fuzz_test)
  add_test(NAME linalg_fuzz_test COMMAND linalg_fuzz_test)

  add_executable(structured_test functional/structured_test.cpp)
  target_link_libraries(structured_test PRIVATE Akreon::Linalg)
  akreon_test_options(structured_test)
  add_test(NAME structured_test COMMAND structured_test)

  add_custom_target(structured_report
    COMMAND ${CMAKE_COMMAND}
      "-DTEST_EXE=$<TARGET_FILE:structured_test>"
      "-DREPORT_DIR=${CMAKE_BINARY_DIR}/reports"
      "-DCOMPILER=${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
      "-DCONFIG=$<CONFIG>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/structured_report.cmake"
    DEPENDS structured_test
    VERBATIM)
endif()
