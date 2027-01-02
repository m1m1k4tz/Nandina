cmake_minimum_required(VERSION 3.22.1)

project(nandina_stress LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_executable(nandina_stress
  nandina_stress.cpp
)

target_compile_definitions(nandina_stress PRIVATE
  _GNU_SOURCE
)

target_compile_options(nandina_stress PRIVATE
  -Wall
  -Wextra
  -fno-exceptions
  -fno-rtti
  -O2
)

target_link_libraries(nandina_stress PRIVATE
  Threads::Threads
)
