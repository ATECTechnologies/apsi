#pragma once
#include <time.h>
#ifndef __ANX_TIMEVAL
#define __ANX_TIMEVAL
struct timeval { long tv_sec; long tv_usec; };
#endif
int gettimeofday(struct timeval *, void *);
