#pragma once
#ifdef _WIN32
typedef unsigned long long size_t; typedef long long ptrdiff_t; typedef long long ssize_t;
#else
typedef unsigned long size_t; typedef long ptrdiff_t; typedef long ssize_t;
#endif
typedef unsigned short wchar_t_;
typedef struct { long long a; double b; } max_align_t;
#define NULL ((void *)0)
#define offsetof(t, m) __builtin_offsetof(t, m)
