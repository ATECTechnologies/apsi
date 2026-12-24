/* Apsi native runtime: apsi_gemm.c again for processors with AVX but no FMA (Sandy Bridge, Ivy Bridge): ANX's
 * 256-bit kernels with a multiply and an add (#pragma anx avx1). See apsi_gemm_avx.c. */
#if defined(__ANXC__) && defined(__x86_64__) && !defined(__AVX__)
#pragma anx avx1
#define __AVX__ 1
#define APSI_GEMM_AVX_COPY 2
#include "apsi_gemm.c"
#else
typedef int apsi_gemm_avx1_empty;
#endif
