# Build the static library `levenshtein` and the program `check` that checks its distances.
# `LEV_ALGORITHMS` selects any combination of Myers, WagnerFischer, WagnerFischerTiled and Packed (default: all four).
# Myers and WagnerFischerTiled build one shared library for each CMake-enabled Alpaka API and select a
# backend at runtime. WagnerFischer is the CPU-only two_rows implementation.
# The launch options enable the backends.
#
#   CUDA + CPU:          cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=<for example 80>
#                              -Dalpaka_DEP_CUDA=ON -Dalpaka_DEP_OMP=OFF
#   CPU, OpenMP blocks:  cmake -S . -B build/omp -DCMAKE_BUILD_TYPE=Release
#   CPU, one thread:     cmake -S . -B build/serial -DCMAKE_BUILD_TYPE=Release -Dalpaka_DEP_OMP=OFF
cmake_minimum_required(VERSION 3.25)
project(levenshtein LANGUAGES CXX)

set(LEV_ALPAKA "${CMAKE_CURRENT_LIST_DIR}/third_party/alpaka" CACHE PATH "The alpaka checkout")
set(LEV_WARPS_PER_BLOCK 1 CACHE STRING "Maximum warps of a thread block on a GPU, capped by device properties")
set(LEV_ALGORITHMS "Myers;WagnerFischer;WagnerFischerTiled;Packed" CACHE STRING "Enabled algorithms: Myers, WagnerFischer, WagnerFischerTiled, Packed")
set(LEV_SOURCE "" CACHE STRING "Legacy single-source override: multicore.cpp or a file in forms/. Use LEV_ALGORITHMS for Myers, WagnerFischer, WagnerFischerTiled, Packed.")
add_subdirectory("${LEV_ALPAKA}" alpaka)

# Keep old algorithm source selectors working, but expose LEV_ALGORITHMS as the primary switch.
set(LEV_LEGACY_SOURCE "")
if(LEV_SOURCE)
    get_filename_component(LEV_SOURCE_NAME "${LEV_SOURCE}" NAME)
    if(LEV_SOURCE_NAME STREQUAL "levenshtein.cpp")
        set(LEV_ALGORITHMS Myers)
    elseif(LEV_SOURCE_NAME STREQUAL "levenshtein_tiled.cpp")
        set(LEV_ALGORITHMS WagnerFischerTiled)
    elseif(LEV_SOURCE_NAME STREQUAL "two_rows.cpp")
        set(LEV_ALGORITHMS WagnerFischer)
    else()
        set(LEV_LEGACY_SOURCE "${LEV_SOURCE}")
    endif()
endif()

if(NOT LEV_LEGACY_SOURCE)
    set(LEV_KNOWN_ALGORITHMS Myers WagnerFischer WagnerFischerTiled Packed)
    list(REMOVE_DUPLICATES LEV_ALGORITHMS)
    if(NOT LEV_ALGORITHMS)
        message(FATAL_ERROR "LEV_ALGORITHMS is empty. Choose Myers, WagnerFischer, WagnerFischerTiled, or Packed.")
    endif()
    foreach(algorithm IN LISTS LEV_ALGORITHMS)
        if(NOT algorithm IN_LIST LEV_KNOWN_ALGORITHMS)
            message(FATAL_ERROR "Unknown algorithm '${algorithm}'. Choose Myers, WagnerFischer, WagnerFischerTiled, or Packed.")
        endif()
    endforeach()

    set(ALPAKA_API_LIST Host Cuda Hip OneApi)
    set(LEV_RUNTIME_APIS "")
    foreach(api IN LISTS ALPAKA_API_LIST)
        string(TOLOWER "${api}" api_lower)
        if(TARGET alpaka::${api_lower})
            list(APPEND LEV_RUNTIME_APIS "${api_lower}")
        endif()
    endforeach()

    set(LEV_ALGORITHM_LIB_TARGETS "")
    foreach(algorithm IN LISTS LEV_ALGORITHMS)
        if(algorithm STREQUAL "WagnerFischer")
            set(lib_target "levenshtein_wagner_fischer_alpaka_host")
            add_library(${lib_target} SHARED two_rows/two_rows.cpp wagner_fischer_backend.cpp)
            target_include_directories(${lib_target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
            target_compile_definitions(${lib_target} PRIVATE distances=wagner_fischer_distances)
            target_compile_features(${lib_target} PRIVATE cxx_std_20)
            target_compile_options(${lib_target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
            if(TARGET alpaka::host)
                target_link_libraries(${lib_target} PRIVATE alpaka::host)
            else()
                target_link_libraries(${lib_target} PRIVATE alpaka::alpaka)
            endif()
            alpaka_finalize(${lib_target})
            set_target_properties(${lib_target} PROPERTIES
                LINKER_LANGUAGE CXX
                OUTPUT_NAME "levenshtein_alpaka_host_wagner_fischer")
            list(APPEND LEV_ALGORITHM_LIB_TARGETS "${lib_target}")
        else()
            string(TOLOWER "${algorithm}" algorithm_lower)
            if(algorithm STREQUAL "Myers")
                set(algorithm_source "${CMAKE_CURRENT_SOURCE_DIR}/levenshtein.cpp")
                set(file_suffix "")
            elseif(algorithm STREQUAL "WagnerFischerTiled")
                set(algorithm_source "${CMAKE_CURRENT_SOURCE_DIR}/levenshtein_tiled.cpp")
                set(file_suffix "_wagner_fischer_tiled")
            else()
                set(algorithm_source "${CMAKE_CURRENT_SOURCE_DIR}/levenshtein_packed.cpp")
                set(file_suffix "_packed")
            endif()
            foreach(api IN LISTS ALPAKA_API_LIST)
                string(TOLOWER "${api}" api_lower)
                if(TARGET alpaka::${api_lower})
                    set(lib_target "levenshtein_${algorithm_lower}_alpaka_${api_lower}")
                    add_library(${lib_target} SHARED "${algorithm_source}")
                    target_include_directories(${lib_target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
                    target_compile_definitions(${lib_target} PRIVATE
                        ALPAKA_USE_API=${api}
                        LEV_WARPS_PER_BLOCK=${LEV_WARPS_PER_BLOCK})
                    target_link_libraries(${lib_target} PRIVATE alpaka::${api_lower})
                    target_compile_options(${lib_target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
                    alpaka_finalize(${lib_target})
                    set_target_properties(${lib_target} PROPERTIES
                        LINKER_LANGUAGE CXX
                        OUTPUT_NAME "levenshtein_alpaka_${api_lower}${file_suffix}")
                    list(APPEND LEV_ALGORITHM_LIB_TARGETS "${lib_target}")
                endif()
            endforeach()
        endif()
    endforeach()
    if(NOT LEV_ALGORITHM_LIB_TARGETS)
        message(FATAL_ERROR "No Alpaka algorithm library target is available")
    endif()

    string(REPLACE ";" "," LEV_ALGORITHMS_CSV "${LEV_ALGORITHMS}")
    string(REPLACE ";" "," LEV_RUNTIME_APIS_CSV "${LEV_RUNTIME_APIS}")
    add_library(levenshtein STATIC dispatcher.cpp)
    target_compile_features(levenshtein PUBLIC cxx_std_20)
    target_compile_definitions(levenshtein PRIVATE
        LEV_ALGORITHMS_BUILT="${LEV_ALGORITHMS_CSV}"
        LEV_ALPAKA_RUNTIME_APIS="${LEV_RUNTIME_APIS_CSV}")
    target_link_libraries(levenshtein PUBLIC ${CMAKE_DL_LIBS})
    add_dependencies(levenshtein ${LEV_ALGORITHM_LIB_TARGETS})
else()
    add_library(levenshtein STATIC "${LEV_LEGACY_SOURCE}")
    target_link_libraries(levenshtein PRIVATE alpaka::alpaka)
    target_compile_definitions(levenshtein PRIVATE LEV_WARPS_PER_BLOCK=${LEV_WARPS_PER_BLOCK})
    target_compile_options(levenshtein PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
    alpaka_finalize(levenshtein)
endif()

add_executable(check check.cpp)
target_compile_features(check PRIVATE cxx_std_20)
target_link_libraries(check PRIVATE levenshtein)
if(NOT LEV_LEGACY_SOURCE)
    target_compile_definitions(check PRIVATE LEV_RUNTIME_BACKEND)
    add_dependencies(check ${LEV_ALGORITHM_LIB_TARGETS})
endif()
