#pragma once
#include <time.h>
#include <sys/types.h>
#ifndef __ANX_TIMEVAL
#define __ANX_TIMEVAL
struct timeval { long tv_sec; suseconds_t tv_usec; };   /* (macOS: 32-bit microseconds, then padding) */
#endif
int gettimeofday(struct timeval *, void *);
