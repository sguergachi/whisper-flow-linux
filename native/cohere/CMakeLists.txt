cmake_minimum_required(VERSION 3.22)
project(whisper_flow_cohere_worker LANGUAGES C CXX)

# Cohere Transcribe runs in transcribe.cpp, not whisper.cpp. Its own worker,
# because transcribe.cpp vendors a patched ggml that cannot share a binary
# with the one whisper.cpp brings. Same pipe protocol as ../worker.cpp.
# The C++ runtime inside the worker, so it needs no redistributable.
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_INSTALL OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_USE_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
# Vulkan for the Windows GPU worker; the Linux worker is a CPU build.
option(WHISPER_FLOW_VULKAN "Build the worker with the Vulkan backend" ON)
set(TRANSCRIBE_VULKAN ${WHISPER_FLOW_VULKAN} CACHE BOOL "" FORCE)
include(FetchContent)
if(WHISPER_FLOW_VULKAN)
    find_package(SPIRV-Headers CONFIG REQUIRED)
endif()
FetchContent_Declare(transcribe
    GIT_REPOSITORY https://github.com/handy-computer/transcribe.cpp.git
    GIT_TAG fcdf11ce393741db1bf7a84c9d3b6d74c6684866)  # v0.6.0, Cohere Transcribe 2
FetchContent_MakeAvailable(transcribe)
# Upstream names its headers from CMAKE_SOURCE_DIR, which is ours here.
target_include_directories(transcribe PUBLIC $<BUILD_INTERFACE:${transcribe_SOURCE_DIR}/include>)
if(WHISPER_FLOW_VULKAN)
    target_link_libraries(ggml-vulkan PRIVATE SPIRV-Headers::SPIRV-Headers)
endif()
add_executable(whisper-flow-cohere-worker worker.cpp)
target_compile_features(whisper-flow-cohere-worker PRIVATE cxx_std_17)
target_link_libraries(whisper-flow-cohere-worker PRIVATE transcribe)
