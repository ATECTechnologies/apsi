#pragma once
struct sched_param { int sched_priority; };
int sched_yield(void);
int sched_getscheduler(int); int sched_getparam(int, struct sched_param *); int sched_setscheduler(int, int, const struct sched_param *);
#define SCHED_OTHER 0
#define SCHED_FIFO 1
#define SCHED_RR 2
typedef struct { unsigned long __bits[16]; } cpu_set_t;
