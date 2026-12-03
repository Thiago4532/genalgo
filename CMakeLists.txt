cmake_minimum_required(VERSION 3.22)

project(genalgo CXX CUDA)

if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "" FORCE)
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

find_package(SFML 2.6 COMPONENTS window system graphics REQUIRED)
find_package(OpenMP REQUIRED)

add_library(genalgoIncludes INTERFACE)
target_compile_features(genalgoIncludes INTERFACE cxx_std_17)
target_include_directories(genalgoIncludes INTERFACE src/)

add_library(cudaFitnessEngine STATIC src/CudaFitnessEngine.cu src/CudaLayerFit.cu)
# Match the host's unfused alpha compositing when sampling the resident drawing.
set_source_files_properties(src/CudaLayerFit.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
target_compile_options(cudaFitnessEngine PRIVATE
  "-lineinfo"
)
target_link_libraries(cudaFitnessEngine
  PUBLIC genalgoIncludes
)

add_library(cpuFitnessEngine STATIC src/STFitnessEngine.cpp src/MTFitnessEngine.cpp src/CpuTileFitness.cpp)
target_link_libraries(cpuFitnessEngine
  PRIVATE OpenMP::OpenMP_CXX
  PUBLIC genalgoIncludes
)

add_library(genalgoCore OBJECT
  src/Image.cpp
  src/globalRNG.cpp
  src/Triangle.cpp
  src/Individual.cpp
  src/Population.cpp
  src/FitnessEngine.cpp
  src/PoorProfiler.cpp
  src/JSONSerializer.cpp
  src/JSONDeserializer.cpp
  src/GlobalConfig.cpp
  src/GreedySearch.cpp
  src/BufferedSearch.cpp
  src/ColorRefit.cpp
  src/LayerFit.cpp
  src/studio/SearchSession.cpp
  src/studio/Brush.cpp
  src/studio/BrushSearch.cpp
  src/studio/PaintPlayback.cpp
)
target_compile_features(genalgoCore PUBLIC cxx_std_20)
target_link_libraries(genalgoCore PUBLIC genalgoIncludes sfml-graphics OpenMP::OpenMP_CXX)

add_executable(genalgo
  src/main.cpp
  src/SFMLRenderer.cpp
  src/SignalHandler.cpp
  src/studio/Animation.cpp
  src/studio/FilePicker.cpp
  src/studio/Gallery.cpp
  src/studio/Studio.cpp
  src/studio/WebWorker.cpp
)

target_compile_features(genalgo PRIVATE cxx_std_20)
target_include_directories(genalgo PRIVATE src/)

target_link_libraries(genalgo
  genalgoCore
  sfml-window
  sfml-system
  sfml-graphics
  cudaFitnessEngine
  cpuFitnessEngine
  genalgoIncludes
  OpenMP::OpenMP_CXX
)

include(CTest)
if(BUILD_TESTING)
  add_executable(genalgo_studio_animation_test tests/studio_animation.cpp src/studio/Animation.cpp)
  target_compile_features(genalgo_studio_animation_test PRIVATE cxx_std_20)
  target_link_libraries(genalgo_studio_animation_test PRIVATE genalgoIncludes)
  add_test(NAME genalgo_studio_animation COMMAND genalgo_studio_animation_test)

  add_executable(genalgo_studio_search_test tests/studio_search.cpp)
  target_link_libraries(genalgo_studio_search_test PRIVATE genalgoCore)
  add_test(NAME genalgo_studio_search COMMAND genalgo_studio_search_test
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/monalisa/monalisa.png)

  add_executable(genalgo_triangle_gradient_test tests/soft_triangle.cpp)
  target_compile_features(genalgo_triangle_gradient_test PRIVATE cxx_std_20)
  target_link_libraries(genalgo_triangle_gradient_test PRIVATE genalgoIncludes)
  add_test(NAME genalgo_triangle_gradient COMMAND genalgo_triangle_gradient_test)

  add_executable(genalgo_layer_fit_test tests/layer_fit.cpp src/LayerFit.cpp src/Image.cpp)
  target_compile_features(genalgo_layer_fit_test PRIVATE cxx_std_20)
  target_link_libraries(genalgo_layer_fit_test PRIVATE genalgoIncludes sfml-graphics)
  add_test(NAME genalgo_layer_fit COMMAND genalgo_layer_fit_test)

  add_executable(genalgo_tile_fitness_test tests/tile_fitness.cpp src/FitnessEngine.cpp
    src/GlobalConfig.cpp src/Image.cpp src/LayerFit.cpp src/PoorProfiler.cpp)
  target_compile_features(genalgo_tile_fitness_test PRIVATE cxx_std_20)
  target_link_libraries(genalgo_tile_fitness_test PRIVATE genalgoIncludes sfml-graphics
    cpuFitnessEngine cudaFitnessEngine)
  set(TILE_TEST_IMAGE ${CMAKE_CURRENT_SOURCE_DIR}/examples/monalisa/monalisa.png)
  foreach(engine ST MT)
    add_test(NAME genalgo_tile_fitness_${engine} COMMAND genalgo_tile_fitness_test ${engine} ${TILE_TEST_IMAGE})
    set_tests_properties(genalgo_tile_fitness_${engine} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  endforeach()

  option(GENALGO_TEST_CUDA "Run CUDA regression tests on the local GPU" OFF)
  if(GENALGO_TEST_CUDA)
    add_test(NAME genalgo_tile_fitness_CUDA COMMAND genalgo_tile_fitness_test CUDA ${TILE_TEST_IMAGE})
  endif()

  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME genalgo_cpu_regression
      COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/regression.py $<TARGET_FILE:genalgo>)
    set_tests_properties(genalgo_cpu_regression PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
    if(GENALGO_TEST_CUDA)
      add_test(NAME genalgo_cuda_regression
        COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/regression.py $<TARGET_FILE:genalgo> --cuda)
    endif()
  endif()
endif()

# vim: et ts=8 sts=2 sw=2
