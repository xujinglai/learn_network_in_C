cmake_minimum_required(VERSION 3.16)

project(learn_network_in_C VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Eigen3 3.4 CONFIG REQUIRED)

add_subdirectory(src)

