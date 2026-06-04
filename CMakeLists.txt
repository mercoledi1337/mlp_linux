cmake_minimum_required(VERSION 3.16)
project(MLP_Classifier CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 1. Force the binary to search for libraries in a relative "./lib" directory
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,-rpath,'$ORIGIN/lib'")

find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(mlp_app
        main.cpp
        Layer.cpp
        MLP.cpp
)

target_link_libraries(mlp_app PRIVATE ${OpenCV_LIBS})