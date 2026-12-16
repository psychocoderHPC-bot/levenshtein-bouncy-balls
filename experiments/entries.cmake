# The same names select a standalone checker and entries in a comparison.
set(lev_final          levenshtein.cpp)
set(lev_blocks         experiments/forms/blocks_across_lanes.cpp)
set(lev_patterns       experiments/forms/patterns_across_lanes.cpp)
set(lev_multicore      experiments/multicore.cpp)
set(lev_route-a1       experiments/route_a1.cpp)
set(lev_route-a2       experiments/route_a2.cpp)
set(lev_route-c        experiments/route_c.cpp)
set(lev_bddicken-rules experiments/bddicken-rules/two_rows.cpp)

# The runtime experiment provides several algorithms through one dispatcher.
set(algorithm_runtime-myers Myers)
set(algorithm_runtime-tiled WagnerFischerTiled)
set(algorithm_runtime-myers-packed MyersPacked)
set(algorithm_runtime-myers-packed-split MyersPackedSplit)

function(lev_source name output)
    if(NOT DEFINED lev_${name})
        message(FATAL_ERROR "Unknown experiment '${name}'. See experiments/README.md")
    endif()
    if(name MATCHES "^(patterns|multicore|route-a1|bddicken-rules)$" AND
       (alpaka_DEP_CUDA OR alpaka_DEP_HIP OR alpaka_DEP_ONEAPI))
        message(FATAL_ERROR "${name} needs a CPU backend")
    endif()
    if(name STREQUAL "bddicken-rules" AND alpaka_DEP_OMP)
        message(FATAL_ERROR "bddicken-rules runs on one thread. Use -DLEV_BACKEND=serial")
    endif()
    set(${output} "${lev_${name}}" PARENT_SCOPE)
endfunction()
