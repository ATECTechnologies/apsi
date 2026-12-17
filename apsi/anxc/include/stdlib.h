#pragma once
#include <stddef.h>
void *malloc(size_t); void *calloc(size_t, size_t); void *realloc(void *, size_t); void free(void *);
void exit(int) __attribute__((noreturn)); void _exit(int) __attribute__((noreturn)); void abort(void) __attribute__((noreturn));
int atexit(void (*)(void)); char *getenv(const char *); int setenv(const char *, const char *, int); int unsetenv(const char *);
int atoi(const char *); long atol(const char *); long long atoll(const char *); double atof(const char *);
long strtol(const char *, char **, int); unsigned long strtoul(const char *, char **, int);
long long strtoll(const char *, char **, int); unsigned long long strtoull(const char *, char **, int);
double strtod(const char *, char **); float strtof(const char *, char **);
void qsort(void *, size_t, size_t, int (*)(const void *, const void *)); int abs(int); long labs(long);
long long llabs(long long); int system(const char *); int rand(void); void srand(unsigned);
char *realpath(const char *, char *); int getloadavg(double *, int); void *aligned_alloc(size_t, size_t);
int posix_memalign(void **, size_t, size_t); char *mkdtemp(char *); long random(void); void srandom(unsigned);
void *bsearch(const void *, const void *, size_t, size_t, int (*)(const void *, const void *)); double drand48(void);
typedef struct { int quot, rem; } div_t; typedef struct { long quot, rem; } ldiv_t; div_t div(int, int); ldiv_t ldiv(long, long);
int mblen(const char *, size_t); void quick_exit(int) __attribute__((noreturn)); int mkstemp(char *); int putenv(char *);
#define EXIT_SUCCESS 0
#define EXIT_FAILURE 1
#define RAND_MAX 2147483647
#ifdef _WIN32
void *_aligned_malloc(size_t, size_t); void _aligned_free(void *); int _putenv_s(const char *, const char *);
char *_fullpath(char *, const char *, size_t); char ***__p__environ(void); int *__p___argc(void); char ***__p___argv(void);
#define _environ (*__p__environ())
#define environ _environ
#define strtoll _strtoi64
#define strtoull _strtoui64
long long _strtoi64(const char *, char **, int); unsigned long long _strtoui64(const char *, char **, int);
#define _MAX_PATH 260
#endif
