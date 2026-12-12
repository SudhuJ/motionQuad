# NeurCross extractor (MIQ via libigl/CoMISo + QEx), server build (2026-12-12). Paths come from -D options; all inside
# ~/deform_quads. Same main.cpp and library versions as the laptop build (benchmark/tools/neurcross_extract).
cmake_minimum_required(VERSION 3.16)
project(neurcross_extract CXX C)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(LIBIGL_COPYLEFT_COMISO ON CACHE BOOL "" FORCE)
foreach(o GLFW OPENGL IMGUI EMBREE BUILD_TESTS BUILD_TUTORIALS COPYLEFT_TETGEN COPYLEFT_CGAL RESTRICTED_TRIANGLE)
  set(LIBIGL_${o} OFF CACHE BOOL "" FORCE)
endforeach()
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/libigl ${CMAKE_BINARY_DIR}/libigl)
add_executable(neurcross_extract main.cpp)
target_include_directories(neurcross_extract PRIVATE ${QEX_SRC}/interfaces/c ${QEX_SRC}/src ${OM_PREFIX}/include)
target_compile_definitions(neurcross_extract PRIVATE _USE_MATH_DEFINES)
target_link_libraries(neurcross_extract PRIVATE igl::core igl_copyleft::comiso ${QEX_LIB}
  ${OM_PREFIX}/lib/libOpenMeshTools.so ${OM_PREFIX}/lib/libOpenMeshCore.so)
