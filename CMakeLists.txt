# FortInfer — portable build (Linux, macOS, Windows/MinGW).
#
#   cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/cmake -j
#   ctest --test-dir build/cmake --output-on-failure
#
# Options:
#   -DFORTINFER_ARCH=native        value for -march (x86) / -mcpu (arm64); "" = none.
#                                   Release packages use a portable baseline (x86-64-v3, apple-m1).
#   -DFORTINFER_OPENMP=ON          OpenMP threads
#   -DFORTINFER_STATIC_RUNTIME=ON  bundle libgfortran/libgomp (fully -static on Windows)
#   -DFORTINFER_PTX=OFF            regenerate src/fortinfer_cuda_ptx.f90 from gpu/kernels.cu
#                                   with nvcc (the generated file is checked in; not needed to build)
cmake_minimum_required(VERSION 3.20)
project(FortInfer VERSION 0.1.0 LANGUAGES Fortran)

if(NOT CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
  message(WARNING "FortInfer is developed with gfortran; ${CMAKE_Fortran_COMPILER_ID} is untested")
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(FORTINFER_ARCH "native" CACHE STRING "-march / -mcpu value (empty = compiler default)")
option(FORTINFER_OPENMP "Use OpenMP threads" ON)
option(FORTINFER_STATIC_RUNTIME "Link the Fortran/OpenMP runtimes statically" ON)
option(FORTINFER_PTX "Regenerate the embedded PTX with nvcc" OFF)

# do concurrent locality specifiers (local / shared / default(none)) need gfortran >= 15
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU" AND CMAKE_Fortran_COMPILER_VERSION VERSION_LESS 15)
  message(FATAL_ERROR "gfortran >= 15 is required (found ${CMAKE_Fortran_COMPILER_VERSION}); "
                      "pass -DCMAKE_Fortran_COMPILER=gfortran-15")
endif()
set(FI_STD -std=f2023)

set(FI_FLAGS ${FI_STD} -fimplicit-none -Wall -Wno-maybe-uninitialized)
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  list(APPEND FI_FLAGS -O0 -g -fcheck=all -fbacktrace -ffpe-trap=invalid,zero)
else()
  list(APPEND FI_FLAGS -O3 -ffast-math -funroll-loops)
  if(FORTINFER_ARCH)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
      list(APPEND FI_FLAGS -mcpu=${FORTINFER_ARCH})
    else()
      list(APPEND FI_FLAGS -march=${FORTINFER_ARCH})
    endif()
  endif()
endif()
if(FORTINFER_OPENMP)
  list(APPEND FI_FLAGS -fopenmp)
endif()

# ---------------------------------------------------------- embedded PTX --
set(FI_PTX_F90 ${CMAKE_CURRENT_SOURCE_DIR}/src/fortinfer_cuda_ptx.f90)
if(FORTINFER_PTX)
  find_program(NVCC nvcc REQUIRED)
  set(PTX61 ${CMAKE_CURRENT_BINARY_DIR}/kernels.ptx)
  set(PTX80 ${CMAKE_CURRENT_BINARY_DIR}/kernels_sm80.ptx)
  add_executable(embed_ptx tools/embed_ptx.f90)
  target_compile_options(embed_ptx PRIVATE ${FI_STD} -O2)
  add_custom_command(
    OUTPUT ${FI_PTX_F90}
    COMMAND ${NVCC} -ptx -arch=compute_61 -O3 -Wno-deprecated-gpu-targets
            ${CMAKE_CURRENT_SOURCE_DIR}/gpu/kernels.cu -o ${PTX61}
    COMMAND ${NVCC} -ptx -arch=compute_80 -O3
            ${CMAKE_CURRENT_SOURCE_DIR}/gpu/kernels.cu -o ${PTX80}
    COMMAND embed_ptx ${FI_PTX_F90} cuda_ptx_source ${PTX61} cuda_ptx_sm80 ${PTX80}
    DEPENDS gpu/kernels.cu embed_ptx
    COMMENT "Regenerating src/fortinfer_cuda_ptx.f90 from gpu/kernels.cu"
    VERBATIM)
endif()

# --------------------------------------------------------------- library --
add_library(fortinfer_lib STATIC
  src/fortinfer_types.f90
  src/fortinfer_os.F90
  src/fortinfer_math.f90
  src/fortinfer_lora.f90
  src/fortinfer_loader.f90
  src/fortinfer_tokenizer.f90
  ${FI_PTX_F90}
  src/fortinfer_cuda.F90
  src/fortinfer_transformer.f90
  src/fortinfer_sampler.f90
  src/fortinfer_capi.f90
  src/fortinfer_finetune.f90)
set_target_properties(fortinfer_lib PROPERTIES
  OUTPUT_NAME fortinfer
  Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mod)
target_include_directories(fortinfer_lib PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/mod)
target_compile_options(fortinfer_lib PUBLIC ${FI_FLAGS})
# ~1 MB of string literals: no optimisation and no line-length limit
set_source_files_properties(${FI_PTX_F90} PROPERTIES
  COMPILE_OPTIONS "-O0;-ffree-line-length-none")

# gfortran defines no Windows macro; fortinfer_os / fortinfer_cuda key on _WIN32
if(WIN32)
  target_compile_definitions(fortinfer_lib PUBLIC _WIN32)
  target_link_libraries(fortinfer_lib PUBLIC shell32)
else()
  # dlopen/dlsym for libcuda.so.1 (in libc on glibc >= 2.34 and on macOS)
  target_link_libraries(fortinfer_lib PUBLIC ${CMAKE_DL_LIBS})
endif()

# ---------------------------------------------------------- static runtime --
set(FI_LINK_OPTS "")
if(FORTINFER_STATIC_RUNTIME AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
  if(WIN32)
    list(APPEND FI_LINK_OPTS -static)
  else()
    # A fully static glibc binary cannot dlopen the NVIDIA driver, so only the
    # compiler runtimes are bundled; libc / libm / libdl stay shared.
    list(APPEND FI_LINK_OPTS -static-libgfortran -static-libgcc)
    if(FORTINFER_OPENMP)
      execute_process(COMMAND ${CMAKE_Fortran_COMPILER} -print-file-name=libgomp.a
                      OUTPUT_VARIABLE FI_LIBGOMP OUTPUT_STRIP_TRAILING_WHITESPACE)
      if(IS_ABSOLUTE "${FI_LIBGOMP}" AND EXISTS "${FI_LIBGOMP}")
        # link libgomp.a instead of -lgomp (the compile still uses -fopenmp)
        set(FI_STATIC_GOMP ${FI_LIBGOMP})
      endif()
    endif()
    execute_process(COMMAND ${CMAKE_Fortran_COMPILER} -print-file-name=libquadmath.a
                    OUTPUT_VARIABLE FI_LIBQM OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(IS_ABSOLUTE "${FI_LIBQM}" AND EXISTS "${FI_LIBQM}")
      set(FI_STATIC_QM ${FI_LIBQM})
    endif()
  endif()
endif()

function(fortinfer_link target)
  target_link_libraries(${target} PRIVATE fortinfer_lib)
  if(FI_STATIC_GOMP)
    # -fopenmp on the link line would add -lgomp (shared); give the archive instead
    target_link_options(${target} PRIVATE ${FI_LINK_OPTS})
    # FindThreads needs C/CXX enabled; libgomp only needs the driver's -pthread
    target_link_libraries(${target} PRIVATE ${FI_STATIC_GOMP})
    target_link_options(${target} PRIVATE -pthread)
    if(FI_STATIC_QM)
      target_link_libraries(${target} PRIVATE ${FI_STATIC_QM})
    endif()
  else()
    target_link_options(${target} PRIVATE ${FI_LINK_OPTS} $<$<BOOL:${FORTINFER_OPENMP}>:-fopenmp>)
  endif()
endfunction()

add_executable(fortinfer app/main.f90)
fortinfer_link(fortinfer)

include(CTest)
if(BUILD_TESTING)
  add_executable(test_math test/test_math.f90)
  fortinfer_link(test_math)
  add_test(NAME test_math COMMAND test_math)
endif()

install(TARGETS fortinfer RUNTIME DESTINATION bin)
install(FILES README.md LICENSE DESTINATION share/doc/fortinfer OPTIONAL)
