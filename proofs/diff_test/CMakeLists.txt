add_executable(run_diff_tests
    ir_json.cc
    run_diff_tests.cc
)

target_compile_features(run_diff_tests PRIVATE cxx_std_17)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(run_diff_tests PRIVATE -Wall -Wextra -Werror -Wno-missing-field-initializers)
endif ()

target_include_directories(run_diff_tests PRIVATE "${PROJECT_SOURCE_DIR}")

target_link_libraries(run_diff_tests PRIVATE
    slinky::builder
    slinky::runtime
    slinky::thread_pool_impl
)
