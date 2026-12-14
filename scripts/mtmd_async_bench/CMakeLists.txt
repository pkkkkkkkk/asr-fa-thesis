cmake_minimum_required(VERSION 3.19)
project(mtmd_async_bench LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

get_filename_component(THESIS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(ENGINE_ROOT "${THESIS_ROOT}/engines/llama.cpp")
set(NPU_ENGINE_BIN "${THESIS_ROOT}/results/build-mtmd-npu/bin" CACHE PATH "Out-of-tree libmtmd/libllama bin directory")

find_library(MTMD_LIBRARY mtmd PATHS "${NPU_ENGINE_BIN}" NO_DEFAULT_PATH REQUIRED)
find_library(LLAMA_LIBRARY llama PATHS "${NPU_ENGINE_BIN}" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_LIBRARY ggml PATHS "${NPU_ENGINE_BIN}" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_BASE_LIBRARY ggml-base PATHS "${NPU_ENGINE_BIN}" NO_DEFAULT_PATH REQUIRED)

add_executable(mtmd-async-bench bench.cpp)
target_include_directories(mtmd-async-bench PRIVATE
    "${ENGINE_ROOT}/tools/mtmd"
    "${ENGINE_ROOT}/include"
    "${ENGINE_ROOT}/ggml/include"
    "${ENGINE_ROOT}/vendor")
target_link_libraries(mtmd-async-bench PRIVATE
    "${MTMD_LIBRARY}"
    "${LLAMA_LIBRARY}"
    "${GGML_LIBRARY}"
    "${GGML_BASE_LIBRARY}")
target_compile_options(mtmd-async-bench PRIVATE -O2 -Wall -Wextra)
set_target_properties(mtmd-async-bench PROPERTIES BUILD_RPATH "${NPU_ENGINE_BIN}")
