cmake_minimum_required(VERSION 3.15)
project(sp_alternative CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(include)

file(GLOB SOURCES "src/*.cpp")

add_executable(sp_alternative ${SOURCES})
