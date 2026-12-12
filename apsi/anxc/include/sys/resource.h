#pragma once
#include <sys/time.h>
typedef unsigned long rlim_t;
struct rlimit { rlim_t rlim_cur, rlim_max; };
struct rusage { struct timeval ru_utime, ru_stime; long ru_maxrss, ru_ixrss, ru_idrss, ru_isrss, ru_minflt, ru_majflt,
                ru_nswap, ru_inblock, ru_oublock, ru_msgsnd, ru_msgrcv, ru_nsignals, ru_nvcsw, ru_nivcsw; };
int getpriority(int, unsigned); int setpriority(int, unsigned, int);
#define PRIO_PROCESS 0
int getrlimit(int, struct rlimit *); int setrlimit(int, const struct rlimit *); int getrusage(int, struct rusage *);
#define RUSAGE_SELF 0
#define RLIM_INFINITY (~0UL)
#ifdef __APPLE__
#define RLIMIT_STACK 3
#define RLIMIT_NOFILE 8
#define RLIMIT_AS 5
#else
#define RLIMIT_STACK 3
#define RLIMIT_NOFILE 7
#define RLIMIT_AS 9
#endif
