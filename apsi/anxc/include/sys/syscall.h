#pragma once
#ifdef __APPLE__
#elif defined(__aarch64__)
#define SYS_gettid 178                                    /* (AArch64: the generic numbers) */
#define SYS_futex 98
#define SYS_getrandom 278
#define SYS_sched_getaffinity 123
#else
#define SYS_gettid 186
#define SYS_futex 202
#define SYS_getrandom 318
#define SYS_sched_getaffinity 204
#endif
