cmake_minimum_required(VERSION 3.24)
project(compar-project2 LANGUAGES CXX CUDA)

# Automatically detect the RTX 5070 (sm_120) natively
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(CUDAToolkit REQUIRED)

##############################################################
# Project configuration
##############################################################

# Output all binaries into the `bin/` directory
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)

# Include directories
include_directories(include)

##############################################################
# Reference implementation
##############################################################
add_executable(reference
        src/reference/reference.cpp
        src/common/rng.cpp
        src/reference/dump_test_case.cpp)

if(UNIX)
    target_link_libraries(reference PRIVATE m)
endif()
set_target_properties(reference PROPERTIES EXCLUDE_FROM_ALL TRUE)


##############################################################
# Tests
##############################################################

add_subdirectory(third_party)
include_directories(${GTEST_HOME}/googletest/include)
add_subdirectory(test)

##############################################################
# Assemble
##############################################################

# Kernel source files
set(KERNEL_SRCS
        src/project/gelu_forward.cu
        src/project/residual_forward.cu
        src/project/layernorm_forward.cu
        src/project/softmax_forward.cu
        src/project/attention_forward.cu
)

add_executable(block_forward
        src/assemble/block_forward.cu
        src/assemble/linear_forward.cu
        src/reference/reference.cpp
        src/common/rng.cpp
        src/common/check_tensor.cpp
        ${KERNEL_SRCS}
)

if(UNIX)
    target_link_libraries(reference PRIVATE m)
endif()
target_link_libraries(block_forward PRIVATE CUDA::cublas)
set_target_properties(block_forward PROPERTIES EXCLUDE_FROM_ALL TRUE)
