/* Apsi native runtime: apsi_gemm.c again, with ANX's AVX2 / AVX-512 matrix kernels (#pragma anx avx: the code of
 * this file uses AVX2 and FMA). apsi_gemm.c's products come here only when the processor has them, so one runtime
 * runs on every x86-64 processor. Empty when the runtime is already built for this processor's AVX, and for other
 * compilers and processors. */
#if defined(__ANXC__) && defined(__x86_64__) && !defined(__AVX__)
#pragma anx avx
#define __AVX__ 1
#define APSI_GEMM_AVX_COPY 1
#include "apsi_gemm.c"
#else
typedef int apsi_gemm_avx_empty;
#endif
