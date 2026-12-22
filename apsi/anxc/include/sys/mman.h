#pragma once
#include <sys/types.h>
void *mmap(void *, size_t, int, int, int, off_t); int munmap(void *, size_t); int mprotect(void *, size_t, int);
int madvise(void *, size_t, int); int msync(void *, size_t, int); int mlockall(int); int munlockall(void);
#define MCL_CURRENT 1
#define MCL_FUTURE 2
#ifdef __APPLE__
#define MS_ASYNC 1
#define MS_SYNC 16
#define MS_INVALIDATE 2
#else
#define MS_ASYNC 1
#define MS_INVALIDATE 2
#define MS_SYNC 4
#endif
#define PROT_NONE 0
#define PROT_READ 1
#define PROT_WRITE 2
#define PROT_EXEC 4
#define MAP_SHARED 1
#define MAP_PRIVATE 2
#define MAP_FAILED ((void *)-1)
#ifdef __APPLE__
#define MAP_ANONYMOUS 0x1000
#define MAP_STACK 0
#else
#define MAP_ANONYMOUS 0x20
#define MAP_STACK 0x20000
#define MAP_NORESERVE 0x4000
#endif
#define MAP_ANON MAP_ANONYMOUS
