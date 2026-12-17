cmake_minimum_required(VERSION 3.16)
project(Module04Group5FoldCV LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(-O2 -Wall -Wextra)

# Output the compiled binary directly into this module's own bin/ directory
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")

set(COMMON_DIR "${CMAKE_SOURCE_DIR}/../../common")

add_executable(04_group_5fold_cv
    src/main.cpp
    src/adaptive_tree.cpp
    "${COMMON_DIR}/src/dataset.cpp"
    "${COMMON_DIR}/src/metrics.cpp"
)

target_include_directories(04_group_5fold_cv PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${COMMON_DIR}/include"
)
