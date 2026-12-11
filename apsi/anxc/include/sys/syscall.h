#pragma once
#ifdef __APPLE__
#else
#define SYS_gettid 186
#define SYS_futex 202
#define SYS_getrandom 318
#define SYS_sched_getaffinity 204
#endif
