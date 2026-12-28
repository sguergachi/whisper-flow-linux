cmake_minimum_required(VERSION 3.22)
project(whisper_flow_worker LANGUAGES C CXX)

# Compile the engine into our worker: no CUDA toolkit, CUDA DLL download,
# HTTP library, Python FFI structures, or MSVC installer on the user's PC.
# The C++ runtime inside the worker, so it needs no redistributable.
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
# Vulkan for the Windows GPU worker; the Linux worker is a CPU build.
option(WHISPER_FLOW_VULKAN "Build the worker with the Vulkan backend" ON)
set(GGML_VULKAN ${WHISPER_FLOW_VULKAN} CACHE BOOL "" FORCE)
include(FetchContent)
if(WHISPER_FLOW_VULKAN)
    find_package(SPIRV-Headers CONFIG REQUIRED)
endif()
FetchContent_Declare(whisper
    GIT_REPOSITORY https://github.com/ggml-org/whisper.cpp.git
    GIT_TAG 96ec4d9823e9d0211944172da35f9f29134af990)  # v1.9.6
FetchContent_MakeAvailable(whisper)
if(WHISPER_FLOW_VULKAN)
    target_link_libraries(ggml-vulkan PRIVATE SPIRV-Headers::SPIRV-Headers)
endif()
add_executable(whisper-flow-worker worker.cpp)
target_compile_features(whisper-flow-worker PRIVATE cxx_std_17)
target_link_libraries(whisper-flow-worker PRIVATE whisper parakeet)
