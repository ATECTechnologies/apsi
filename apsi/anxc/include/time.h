#pragma once
#include <stddef.h>
#ifdef _WIN32
typedef long long time_t;
typedef long clock_t;
#define CLOCKS_PER_SEC 1000
#else
typedef long time_t;
typedef long clock_t;
typedef int clockid_t;
#define CLOCKS_PER_SEC 1000000
#endif
#ifndef __ANX_TIMESPEC
#define __ANX_TIMESPEC
struct timespec { time_t tv_sec; long tv_nsec; };
#endif
struct tm { int tm_sec, tm_min, tm_hour, tm_mday, tm_mon, tm_year, tm_wday, tm_yday, tm_isdst;
#ifndef _WIN32
            long tm_gmtoff; const char *tm_zone;
#endif
};
time_t time(time_t *); clock_t clock(void); double difftime(time_t, time_t); time_t mktime(struct tm *);
struct tm *localtime(const time_t *); struct tm *gmtime(const time_t *);
size_t strftime(char *, size_t, const char *, const struct tm *); char *asctime(const struct tm *); char *ctime(const time_t *);
#ifndef _WIN32
struct tm *localtime_r(const time_t *, struct tm *); struct tm *gmtime_r(const time_t *, struct tm *);
time_t timegm(struct tm *); int clock_gettime(clockid_t, struct timespec *); int nanosleep(const struct timespec *, struct timespec *);
char *strptime(const char *, const char *, struct tm *); void tzset(void);
#ifdef __APPLE__
#define CLOCK_REALTIME 0
#define CLOCK_MONOTONIC 6
#define CLOCK_PROCESS_CPUTIME_ID 12
#define CLOCK_THREAD_CPUTIME_ID 16
#else
#define CLOCK_REALTIME 0
#define CLOCK_MONOTONIC 1
#define CLOCK_PROCESS_CPUTIME_ID 2
#define CLOCK_THREAD_CPUTIME_ID 3
#define CLOCK_MONOTONIC_RAW 4
#endif
#endif
int timespec_get(struct timespec *, int);
#define TIME_UTC 1
