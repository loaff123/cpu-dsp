# Builds the example against an installed dsp_sort:
#   cmake -S examples -B build-ex -DCMAKE_PREFIX_PATH=<install prefix>
cmake_minimum_required(VERSION 3.16)
project(dsp_sort_example C)
find_package(cpudsp_sort REQUIRED)
add_executable(modem_select modem_select.c)
target_link_libraries(modem_select PRIVATE cpudsp::sort m)
