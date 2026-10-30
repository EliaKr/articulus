# A separate project using an installed Articulus package, the way an application would. It is
# configured by run.cmake and tests whichever components the package has.
cmake_minimum_required(VERSION 3.24)
project(articulus_install_consumer LANGUAGES CXX)

find_package(articulus 0.1 REQUIRED OPTIONAL_COMPONENTS urdf viewer cuda)
enable_testing()

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE articulus::articulus)
if(TARGET articulus::urdf)
    target_link_libraries(consumer PRIVATE articulus::urdf)
    target_compile_definitions(consumer PRIVATE CONSUMER_HAS_URDF=1)
endif()
if(TARGET articulus::viewer)
    target_link_libraries(consumer PRIVATE articulus::viewer)
    target_compile_definitions(consumer PRIVATE CONSUMER_HAS_VIEWER=1)
endif()
add_test(NAME consumer COMMAND consumer)

if(TARGET articulus::cuda)
    enable_language(CUDA)
    add_executable(cuda_consumer cuda_main.cu)
    target_link_libraries(cuda_consumer PRIVATE articulus::cuda)
    set_target_properties(cuda_consumer PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    add_test(NAME cuda_consumer COMMAND cuda_consumer)
    set_tests_properties(cuda_consumer PROPERTIES SKIP_RETURN_CODE 77)
endif()
