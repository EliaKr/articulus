#pragma once

#ifndef ARTICULUS_ENABLE_RUNTIME_VALIDATION
#define ARTICULUS_ENABLE_RUNTIME_VALIDATION 0
#endif

// ARTICULUS_HD is left off `= default` constructors: nvcc makes them host-device already, and CUDA
// 12 warns that the annotation is ignored (20012-D).
#if defined(__CUDACC__)
#define ARTICULUS_HD __host__ __device__
#define ARTICULUS_FORCEINLINE __forceinline__
#define ARTICULUS_DEVICE_FORCEINLINE __forceinline__
#define ARTICULUS_HOST_FORCEINLINE inline
#define ARTICULUS_HOST_LAMBDA_INLINE
#else
#define ARTICULUS_HD
#if defined(__GNUC__) || defined(__clang__)
#define ARTICULUS_FORCEINLINE inline __attribute__((always_inline))
#define ARTICULUS_DEVICE_FORCEINLINE inline __attribute__((noinline))
#define ARTICULUS_HOST_FORCEINLINE inline __attribute__((always_inline))
#define ARTICULUS_HOST_LAMBDA_INLINE __attribute__((always_inline))
#else
#define ARTICULUS_FORCEINLINE inline
#define ARTICULUS_DEVICE_FORCEINLINE inline
#define ARTICULUS_HOST_FORCEINLINE inline
#define ARTICULUS_HOST_LAMBDA_INLINE
#endif
#endif
