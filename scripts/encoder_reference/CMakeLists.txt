cmake_minimum_required(VERSION 3.19)
project(asr_encoder_reference LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(THESIS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(ENGINE_ROOT "${THESIS_ROOT}/engines/llama.cpp")
set(ENGINE_BIN "${ENGINE_ROOT}/build/bin")
find_library(MTMD_LIBRARY mtmd PATHS "${ENGINE_BIN}" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_LIBRARY ggml PATHS "${ENGINE_BIN}" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_BASE_LIBRARY ggml-base PATHS "${ENGINE_BIN}" NO_DEFAULT_PATH REQUIRED)
add_executable(asr-encoder-reference encoder_reference.cpp)
target_include_directories(asr-encoder-reference PRIVATE
    "${ENGINE_ROOT}/tools/mtmd" "${ENGINE_ROOT}/include"
    "${ENGINE_ROOT}/ggml/include" "${ENGINE_ROOT}/vendor/nlohmann")
target_link_libraries(asr-encoder-reference PRIVATE
    "${MTMD_LIBRARY}" "${GGML_LIBRARY}" "${GGML_BASE_LIBRARY}")
target_compile_options(asr-encoder-reference PRIVATE -O2 -Wall -Wextra -Wpedantic)
set_target_properties(asr-encoder-reference PROPERTIES BUILD_RPATH "${ENGINE_BIN}")
