cmake_minimum_required(VERSION 3.16)
project(VideoForgeryDetection LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Derlenen calistirilabilir dosyayi dogrudan bin/ klasorune cikar
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)

# Apple Silicon Homebrew arama yollari
list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew")
set(ENV{PKG_CONFIG_PATH} "/opt/homebrew/lib/pkgconfig:$ENV{PKG_CONFIG_PATH}")

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
    libavformat
    libavcodec
    libavutil
    libswscale
)

# OpenCV'nin yalnizca hafif matematik/goruntu/optik-akis bilesenlerini bagla
find_package(OpenCV REQUIRED COMPONENTS core imgproc video)
find_package(Threads REQUIRED)

set(CORE_SOURCES
    src/core/video_loader.cpp
    src/core/stats_utils.cpp
    src/core/dataset_scanner.cpp
    src/core/pipeline.cpp
    src/core/csv_writer.cpp
)

set(FEATURE_SOURCES
    src/features/frame_similarity.cpp
    src/features/temporal_analysis.cpp
    src/features/motion_analysis.cpp
    src/features/static_interval.cpp
    src/features/variogram_analysis.cpp
    src/features/residual_analysis.cpp
    src/features/camera_noise.cpp
)

add_executable(forgery_detector
    src/main.cpp
    ${CORE_SOURCES}
    ${FEATURE_SOURCES}
)

target_include_directories(forgery_detector PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(forgery_detector PRIVATE
    PkgConfig::FFMPEG
    ${OpenCV_LIBS}
    Threads::Threads
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(forgery_detector PRIVATE -O2 -Wall -Wextra)
endif()
