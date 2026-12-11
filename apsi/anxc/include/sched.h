#pragma once
struct sched_param { int sched_priority; };
int sched_yield(void);
typedef struct { unsigned long __bits[16]; } cpu_set_t;
