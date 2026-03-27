cmake_minimum_required(VERSION 3.18)
project(cuda_image_opt LANGUAGES CXX CUDA)

find_package(OpenCV REQUIRED)

add_executable(cuda_image_opt main.cu)

target_include_directories(cuda_image_opt PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(cuda_image_opt PRIVATE ${OpenCV_LIBS})