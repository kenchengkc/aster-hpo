cmake_minimum_required(VERSION 3.20)
project(aster_native VERSION 0.11.0 LANGUAGES CXX)

option(ASTER_BUILD_PYTHON "Build the optional Python companion" OFF)
option(ASTER_BUILD_TESTS "Build native correctness tests" ON)
option(ASTER_BUILD_BENCHMARKS "Build standalone native benchmarks" ON)
option(ASTER_ENABLE_SANITIZERS "Enable address and undefined behavior checks" OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)
add_library(aster_accounting STATIC src/accounting.cpp src/affinity.cpp src/cpu_counters.cpp
            src/instruments.cpp src/itch.cpp src/itch_loopback.cpp src/market_feed.cpp
            src/moldudp.cpp src/multicast.cpp src/order_book.cpp src/recovery.cpp src/replay.cpp
            src/scheduler_trace.cpp src/training.cpp)
target_link_libraries(aster_accounting PUBLIC Threads::Threads)
target_include_directories(aster_accounting PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(aster_accounting PUBLIC cxx_std_20)
set_target_properties(aster_accounting PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(APPLE)
  find_library(ASTER_ACCELERATE Accelerate REQUIRED)
  target_link_libraries(aster_accounting PUBLIC ${ASTER_ACCELERATE})
  target_compile_definitions(aster_accounting PUBLIC ASTER_USE_ACCELERATE)
endif()
if(MSVC)
  target_compile_options(aster_accounting PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:/fp:strict>")
  set(ASTER_FP_FLAGS "/fp:strict")
else()
  target_compile_options(aster_accounting PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>" "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>")
  set(ASTER_FP_FLAGS "-fno-fast-math -ffp-contract=off")
endif()
if(ASTER_ENABLE_SANITIZERS)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    message(FATAL_ERROR "Sanitizer configuration requires Clang or GCC")
  endif()
  target_compile_options(aster_accounting PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>"
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>")
  target_link_options(aster_accounting PUBLIC -fsanitize=address,undefined)
endif()
string(TOUPPER "${CMAKE_BUILD_TYPE}" ASTER_BUILD_UPPER)
set(ASTER_RECORDED_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${ASTER_BUILD_UPPER}} ${ASTER_FP_FLAGS}")

if(ASTER_BUILD_TESTS)
  enable_testing()
  foreach(test_name IN ITEMS affinity spsc_queue instruments scheduler_trace
                             itch moldudp multicast recovery itch_loopback market_feed)
    add_executable(${test_name}_tests tests/test_${test_name}.cpp)
    target_link_libraries(${test_name}_tests PRIVATE aster_accounting)
    add_test(NAME ${test_name} COMMAND ${test_name}_tests)
    set_tests_properties(${test_name} PROPERTIES TIMEOUT 30)
  endforeach()
  set_tests_properties(multicast recovery itch_loopback market_feed PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(accounting_tests tests/test_accounting.cpp)
  target_link_libraries(accounting_tests PRIVATE aster_accounting)
  add_test(NAME accounting COMMAND accounting_tests)
  add_executable(cpu_counters_tests tests/test_cpu_counters.cpp)
  target_link_libraries(cpu_counters_tests PRIVATE aster_accounting)
  add_test(NAME cpu_counters COMMAND cpu_counters_tests)
  add_executable(order_book_tests tests/test_order_book.cpp)
  target_link_libraries(order_book_tests PRIVATE aster_accounting)
  add_test(NAME order_book COMMAND order_book_tests)
  add_executable(training_tests tests/test_training.cpp)
  target_link_libraries(training_tests PRIVATE aster_accounting)
  add_test(NAME training COMMAND training_tests)
endif()

if(ASTER_BUILD_BENCHMARKS)
  add_executable(replay_bench benchmarks/replay_bench.cpp)
  target_link_libraries(replay_bench PRIVATE aster_accounting)
  target_compile_definitions(replay_bench PRIVATE
    ASTER_BUILD_TYPE="${CMAKE_BUILD_TYPE}" ASTER_BUILD_FLAGS="${ASTER_RECORDED_FLAGS}")
  add_executable(accounting_bench benchmarks/accounting_bench.cpp)
  target_link_libraries(accounting_bench PRIVATE aster_accounting)
  target_compile_definitions(accounting_bench PRIVATE
    ASTER_BUILD_TYPE="${CMAKE_BUILD_TYPE}" ASTER_BUILD_FLAGS="${ASTER_RECORDED_FLAGS}")
endif()

if(ASTER_BUILD_PYTHON)
  find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_core NB_STATIC src/bindings.cpp src/order_bindings.cpp src/itch_bindings.cpp)
  target_link_libraries(_core PRIVATE aster_accounting)
  # Embed the exact native source revision even when a wheel is built from an sdist.
  set(ASTER_SOURCE_FILES CMakeLists.txt include/aster/accounting.hpp include/aster/affinity.hpp
                         include/aster/cpu_counters.hpp include/aster/instruments.hpp
                         include/aster/itch.hpp include/aster/itch_loopback.hpp
                         include/aster/market_feed.hpp include/aster/moldudp.hpp
                         include/aster/multicast.hpp include/aster/order_book.hpp
                         include/aster/recovery.hpp include/aster/replay.hpp
                         include/aster/scheduler_trace.hpp include/aster/spsc_queue.hpp include/aster/training.hpp
                         src/accounting.cpp src/affinity.cpp src/bindings.cpp src/cpu_counters.cpp
                         src/instruments.cpp src/itch.cpp src/itch_bindings.cpp src/itch_loopback.cpp
                         src/market_feed.cpp src/moldudp.cpp src/multicast.cpp
                         src/order_bindings.cpp src/replay_output.hpp
                         src/order_book.cpp src/recovery.cpp src/replay.cpp src/scheduler_trace.cpp src/training.cpp)
  set(ASTER_SOURCE_HASHES "")
  foreach(source IN LISTS ASTER_SOURCE_FILES)
    set(source_path "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_path}")
    file(SHA256 "${source_path}" file_hash)
    string(APPEND ASTER_SOURCE_HASHES "${file_hash}")
  endforeach()
  string(SHA256 ASTER_SOURCE_SHA256 "${ASTER_SOURCE_HASHES}")
  list(JOIN ASTER_SOURCE_FILES "," ASTER_SOURCE_CSV)
  target_compile_definitions(_core PRIVATE ASTER_NATIVE_VERSION="${PROJECT_VERSION}"
    ASTER_SOURCE_FILES="${ASTER_SOURCE_CSV}"
    ASTER_SOURCE_SHA256="${ASTER_SOURCE_SHA256}"
    ASTER_BUILD_TYPE="${CMAKE_BUILD_TYPE}" ASTER_BUILD_FLAGS="${ASTER_RECORDED_FLAGS}")
  install(TARGETS _core LIBRARY DESTINATION aster_hpo_native)
endif()
