// PrecisionTypes.hpp
#ifndef PRECISION_TYPES_HPP_
#define PRECISION_TYPES_HPP_

#include <Kokkos_Core.hpp>
#include <Kokkos_Half.hpp>

// ---Kokkos::Experimental::bhalf_t // BF16
// ---Kokkos::Experimental::half_t // FP16
// ---float//FP32
// ---double //FP64


using Real     = Kokkos::Experimental::half_t;
using Real_big = float;

// #include <cuda_bf16.h>
// using Real     = __nv_bfloat16;
// using Real_big = float;


// using Real     = float;
// using Real_big = float;


template <typename T>
KOKKOS_INLINE_FUNCTION float to_float(const T& val) {
    return static_cast<float>(val);
}

#endif // PRECISION_TYPES_HPP_