#pragma once

#ifndef ARTICULUS_ENABLE_RUNTIME_VALIDATION
#define ARTICULUS_ENABLE_RUNTIME_VALIDATION 0
#endif

#if defined(__CUDACC__)
#define ARTICULUS_HD __host__ __device__
#define ARTICULUS_FORCEINLINE __forceinline__
#else
#define ARTICULUS_HD
#if defined(__GNUC__) || defined(__clang__)
#define ARTICULUS_FORCEINLINE inline __attribute__((always_inline))
#else
#define ARTICULUS_FORCEINLINE inline
#endif
#endif
