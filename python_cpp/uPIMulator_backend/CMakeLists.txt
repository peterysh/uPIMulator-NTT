cmake_minimum_required(VERSION 3.16)

#set(CMAKE_CXX_COMPILER "/opt/rh/devtoolset-8/root/usr/bin/g++")
#set(CMAKE_CXX_COMPILER "/usr/bin/g++-8")
set(CMAKE_CXX_COMPILER "/usr/bin/g++")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_FLAGS "-O3")
#set(CMAKE_CXX_FLAGS  "-g")

set(PROJECT_NAME uPIMulator)

link_libraries(stdc++fs)

project(${PROJECT_NAME})
message("My project name is : ${PROJECT_NAME}")

add_subdirectory(src)
