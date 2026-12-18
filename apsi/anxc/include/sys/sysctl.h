#pragma once
/* macOS: sysctl (only what Apsi's runtime asks: sysctlbyname) */
#include <stddef.h>
#include <stdint.h>
int sysctlbyname(const char *, void *, size_t *, void *, size_t);
int sysctl(int *, unsigned, void *, size_t *, void *, size_t);
struct xsw_usage { uint64_t xsu_total, xsu_avail, xsu_used; uint32_t xsu_pagesize; int xsu_encrypted; };
#define CTL_HW 6
#define HW_MEMSIZE 24
